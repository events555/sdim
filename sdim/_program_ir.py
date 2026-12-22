"""Intermediate-representation construction for :class:`sdim.program.Program`."""

from __future__ import annotations
import math

from .program import (
    Circuit,
    DetectorData,
    NoiseModel,
    _BATCH_MIN_DETECTORS,
    _IR_BUILD_GATES,
    _IR_SPECIAL_TABLE,
    _NOISE_N1_KIND,
    _NOISE_N2_DIST,
    _NOISE_N2_UNIFORM,
    _NOISE_PAULI_CLASS,
    _NOISE_PAULI_TABLE,
    _NOISE_PER_SHOT,
    _add_detector_entry,
    _bulk_ir_fields,
    _detector_batch,
    _detector_caches,
    _event_probability_mode,
    _member,
    _noise_columns,
    _noise_gate_count,
    _params_ids,
    _prob_dist_cdf,
    _randint,
    _refuse_non_clifford_gates,
    _store_build_ir,
    _table_content,
    np,
    pauli_table_sampler,
    product,
)


def _build_ir(circuits: list[Circuit], extra_shots: int,
building_error_mechanism : bool = False, sample_noise : bool = True, num_qudits : int | None = None, rng=None) -> tuple[np.ndarray, np.ndarray, DetectorData] | tuple[np.ndarray, None, DetectorData, NoiseModel]:
    """
    Builds an intermediate representation (IR) for the given circuits and also precomputes
    an array of sampled Pauli noise outcomes for noise gates (if applicable)

    Args:
        circuits (list[Circuit]): A list of Circuit objects.
        extra_shots (int): The number of extra shots for which noise outcomes
                        will be sampled.
        building_error_mechanism (bool): Flag for sampling errors in the circuit to build error mechanisms in a detector-error model.
        sample_noise (bool): When False (and not building error mechanisms), no noise is sampled here.
            The noise output is None and a fourth element, a NoiseModel holding each noise gate's
            parameters, is returned so that simulate_frame can sample the noise as it runs.
        num_qudits (int, optional): The program's number of qudits, which negative qudit indices
            count back from.  Defaults to the number of qudits of the widest circuit.
        rng (np.random.RandomState, optional): Where the pre-sampled noise is drawn from.  Defaults to
            NumPy's global generator.

    Returns:
        tuple:
            - A NumPy array of IR instructions with each element as a tuple
            (gate_id, qudit_index, target_index, scalar).  Negative qudit indices from -num_qudits
            on are replaced by the qudit they count back to, and -1 stands for no qudit.
            - A NumPy array of shape (num_noise_gates, extra_shots, [x_block, z_block]) containing
            pre-sampled noise outcomes for each noise gate encountered.
            If no noise gate is present, an empty array is returned.
            With sample_noise=False this is None.
            - A DetectorData object containing runtime information for the detection events in the circuit.
            If no detectors are present, a default object is returned.
            - With sample_noise=False only: a NoiseModel with the parameters of each noise gate.

    Raises:
        ValueError: If a circuit holds T or T_INV, which the frame simulator cannot simulate
            (see sdim.magic), or a gate or detector is invalid.
    """
    if rng is None:
        rng = np.random
    # Before any other work: the frame simulator cannot run T or T_INV (see sdim.magic).
    _refuse_non_clifford_gates(circuits, "The Pauli frame simulator")
    from ._backend import compile_operations, is_store
    lazy_noise = not sample_noise and not building_error_mechanism
    ir_list  = []
    detector_list = []
    detector_data = []
    # Per expression: its record template (see _record_template), and per resolved source its
    # compiled function, so a detector repeated over the rounds is parsed and compiled once.
    # Both depend on the expression alone (and the function on q), so they are kept between
    # builds (see _detector_caches).
    record_templates, compiled_detectors = _detector_caches()
    # While every detector goes in by _detector_batch: per group of detectors with the same
    # expression, (function, indices in detector_data, (detectors, arguments) array), and per
    # batch whether its detectors are observables.  For _DetectorProgram.
    detector_groups = []
    detector_logical = []
    # (mode, log(1 - p)) per noise probability: most gates share a few probabilities.
    probability_modes = {}

    def _probability_mode(probability):
        mode = probability_modes.get(probability)
        if mode is None:
            mode = probability_modes[probability] = _event_probability_mode(probability)
        return mode
    dimension = circuits[0].dimension
    if num_qudits is None:
        num_qudits = max(circuit.num_qudits for circuit in circuits)
    # One circuit held as a store, with lazy noise or without noise gates: see _store_build_ir.
    if len(circuits) == 1 and not building_error_mechanism:
        built = _store_build_ir(circuits[0], num_qudits, dimension, lazy_noise, extra_shots)
        if built is not None:
            return built

    # Detector related counters
    seen_measurements = 0
    num_detector_events = 0
    num_logical_operators = 0

    # Offset to organize error mechanism sampler
    error_skip_offset = 0

    # Noise output: the sampled (or enumerated) noise array is allocated once and filled
    # gate by gate; with lazy noise, only each gate's parameters are kept.
    noise_array = None
    noise_counter = 0
    num_noise_gates = 0 if lazy_noise else sum(map(_noise_gate_count, circuits))
    if not lazy_noise and num_noise_gates:
        noise_array = np.zeros((num_noise_gates, extra_shots, 4), dtype=np.int64)
    # With lazy noise, one row per noise gate: (kind, mode, log_q, cdf_offset, table_offset,
    # table_size).  A row depends only on the gate and its params, which circuits often share
    # between gates, so it is computed once per (gate, params) object.
    noise_rows = []
    # The rows before, in order: lists of rows, and (rows, keys) for the gates of a bulk circuit,
    # each of which has the row rows[key].
    noise_segments = []
    noise_rows_by_params = {}
    cdf_parts = []
    cdf_offsets_by_distribution = {}
    cdf_offsets_by_content = {}
    cdf_size = 0

    # pauli_probs tables.  Each table object seen in this build is checked once and turned into
    # its sampling form, kept with the object (which keeps its id unique while the build runs)
    # and with its place in the NoiseModel's table arrays.  The arrays hold each distinct table
    # content once, found by the content key of the sampling form.  Everything here costs time
    # and memory in the number of listed entries, never in q.
    table_samplers = {}
    table_offsets_by_content = {}
    table_cdf_parts = []
    table_exponent_parts = []
    table_prob_parts = []
    table_entries = 0
    # Gates usually carry equal tables in separate dicts.  A dict whose items (keys and
    # values, with their types and reprs, in order) match one checked before gets that one's
    # sampling form: the check reads nothing else, so it would build the same form.
    table_samplers_by_content = {}

    def _table_entry(instruction, num_table_qudits):
        # [table, sampling form, offset in the table arrays or None until the lazy path asks]
        table = instruction.params['pauli_probs']
        memo = (id(table), num_table_qudits)
        entry = table_samplers.get(memo)
        if entry is None:
            content = _table_content(table, num_table_qudits)
            entry = None if content is None else table_samplers_by_content.get(content)
            if entry is None:
                name = "N1" if num_table_qudits == 1 else "N2"
                sampler = pauli_table_sampler(table, dimension, num_table_qudits, f"{name} pauli_probs")
                entry = [table, sampler, None]
                if content is not None:
                    table_samplers_by_content[content] = entry
            table_samplers[memo] = entry
        return entry

    def _table_offset(entry):
        nonlocal table_entries
        if entry[2] is None:
            sampler = entry[1]
            content = (sampler.num_qudits, sampler.key)
            offset = table_offsets_by_content.get(content)
            if offset is None:
                offset = table_offsets_by_content[content] = table_entries
                exponents = np.zeros((len(sampler), 4), dtype=np.int64)
                exponents[:, :sampler.exponents.shape[1]] = sampler.exponents
                table_cdf_parts.append(sampler.conditional)
                table_exponent_parts.append(exponents)
                table_prob_parts.append(sampler.probabilities)
                table_entries += len(sampler)
            entry[2] = offset
        return entry[2]

    def _pauli_table_noise(instruction, num_table_qudits):
        # One N1 or N2 gate with pauli_probs, in whichever of the three modes this build runs.
        nonlocal error_skip_offset
        entry = _table_entry(instruction, num_table_qudits)
        sampler = entry[1]
        width = 2 * num_table_qudits
        if lazy_noise:
            # The gate fires with the table's total probability, and the kernel then picks the
            # entry from its conditional cumulative distribution (and, for a class, draws the
            # starred exponents).
            mode, log_q = _event_probability_mode(sampler.total)
            noise_rows.append((_NOISE_PAULI_CLASS if sampler.uniform else _NOISE_PAULI_TABLE, mode, log_q,
                               -1, _table_offset(entry), len(sampler)))
        elif not building_error_mechanism:
            # One uniform draw per shot picks the entry, or the identity when it is at least
            # the table's total.
            draws = rng.uniform(0.0, 1.0, size=extra_shots)
            index = np.searchsorted(sampler.cumulative, draws, side='right')
            fired = index < len(sampler)
            rows = sampler.exponents[index[fired]]
            if sampler.uniform:
                # Each starred coordinate of a fired class gets an exponent uniform on
                # 1 .. q - 1, column by column (NumPy's randint is exact).
                for column in range(width):
                    starred = np.flatnonzero(rows[:, column])
                    rows[starred, column] = _randint(1, dimension, size=starred.shape[0], rng=rng)
            noise_array[noise_counter][fired, :width] = rows
        elif sampler.uniform:
            # One shot for each Pauli of each class, in the table's order, and within a class
            # with the last starred exponent fastest.  A class of k starred coordinates has
            # (q - 1)**k Paulis, and the count is checked against the shots before anything
            # is built, so the cost is at most the number of shots.
            sizes = [(dimension - 1) ** int(pattern.sum()) for pattern in sampler.exponents]
            if error_skip_offset + sum(sizes) > extra_shots:
                raise ValueError(f"Building error mechanisms needs a shot for each noise event, but the "
                                 f"N{num_table_qudits} pauli_probs gate of class keys has {sum(sizes)} Paulis "
                                 f"and {extra_shots - error_skip_offset} of the {extra_shots} shots are left. "
                                 "A class of k starred exponents has (d - 1)**k Paulis. "
                                 "sdim.dem.DetectorErrorModel.from_circuit compiles this channel at any d "
                                 "without listing its Paulis.")
            for pattern, size in zip(sampler.exponents, sizes):
                columns = np.flatnonzero(pattern)
                grid = np.indices((dimension - 1,) * columns.shape[0]).reshape(columns.shape[0], -1).T + 1
                block = noise_array[noise_counter, error_skip_offset:error_skip_offset + size]
                block[:, columns] = grid
                error_skip_offset += size
        else:
            # One shot for each listed entry, in the table's order.
            count = len(sampler)
            if error_skip_offset + count > extra_shots:
                raise ValueError(f"Building error mechanisms needs a shot for each noise event, but "
                                 f"{extra_shots} shots run out at the N{num_table_qudits} pauli_probs gate "
                                 f"after {error_skip_offset} events.")
            noise_array[noise_counter, error_skip_offset:error_skip_offset + count, :width] = sampler.exponents
            error_skip_offset += count

    # Common arrays used and re-used during computation.  The list of all q**4
    # two-qudit Pauli powers is only built when something needs it: building
    # error mechanisms for the legacy DEM.
    two_qudit_event_pauli_powers = None
    two_qudit_number_of_noise_events = (dimension ** 4)
    two_qudit_trivial_event = np.zeros(4, dtype=np.int64)

    def _check_two_qudit_powers():
        # Refuse to work with the q**4 two-qudit Paulis when listing them would be huge.
        if dimension ** 4 > 10 ** 7:
            raise ValueError(
                f"Listing all {dimension}**4 two-qudit Pauli operators would take too much memory. "
                "Use N2 with prob= and sdim.dem.DetectorErrorModel.from_circuit instead."
            )

    def _two_qudit_powers():
        # Build the q**4 list on first use, and refuse when it would be huge.
        nonlocal two_qudit_event_pauli_powers
        if two_qudit_event_pauli_powers is None:
            _check_two_qudit_powers()
            two_qudit_event_pauli_powers = list(np.ndindex((dimension, ) * 4))
        return two_qudit_event_pauli_powers


    # # If we're building a DEM out of this circuit, then we add 1 shot as our reference shot simulates trivial noise
    # extra_shots = extra_shots if not building_error_mechanism else extra_shots + 1

    def _mul_scalar(instruction):
        # MUL carries its multiplier in the IR scalar field.
        if instruction.params is None:
            raise ValueError("Multiplication gate requires an 'a' parameter.")
        scalar = instruction.params.get('a', instruction.params.get('scalar'))
        if scalar is None:
            raise ValueError("Multiplication gate requires an 'a' parameter.")
        # Only a mod q matters, and reducing it here keeps any integer a (even one
        # beyond int64) in the int64 IR field.  Same check as the tableau's multiply.
        scalar = int(scalar) % dimension
        if math.gcd(scalar, dimension) != 1:
            raise ValueError(f"Scalar {scalar} is not coprime with the dimension {dimension}.")
        return scalar

    def _add_detector(instruction, seen_measurements):
        # One DETECTOR or LOGICAL_OBSERVABLE, after `seen_measurements` measurements.
        nonlocal num_detector_events, num_logical_operators
        _add_detector_entry(instruction, seen_measurements, num_detector_events, num_logical_operators,
                            record_templates, compiled_detectors, dimension, detector_data, detector_list)
        if instruction.gate_id == 19:
            num_detector_events += 1
        else:
            num_logical_operators +=1

    # The IR of each circuit: a list of rows, or the arrays of _bulk_ir_fields.  A circuit of
    # plain int gate ids and indices goes in bulk, and then only the instructions that need
    # more than their row (noise, detectors, MUL) run through the loop, in circuit order,
    # with the number of measurements before each one taken from the arrays.
    ir_parts = []
    for circuit in circuits:
        circuit_operations = compile_operations(circuit)
        bulk = _bulk_ir_fields(circuit_operations, num_qudits)
        noise_keys = None       # in bulk with lazy noise: the noise rows wait for the end of the circuit
        if bulk is None:
            detector_groups = None
            instructions = circuit_operations
            ir_list = []
            ir_parts.append(ir_list)
        else:
            gid_array, qa_array, qb_array = bulk
            is_special = _member(gid_array, _IR_SPECIAL_TABLE)
            if lazy_noise:
                # A noise gate's row depends on its gate and params object only (see
                # noise_rows_by_params), so only the first gate of each pair runs through the
                # loop, and the rows of all of them are added after it, in circuit order.
                noise_positions = np.flatnonzero((gid_array == 17) | (gid_array == 18))
                if noise_positions.shape[0]:
                    params_ids = _params_ids(circuit_operations, noise_positions)
                if noise_positions.shape[0] and int(params_ids.max()) < 2 ** 63:
                    keys = params_ids * np.uint64(2) + (gid_array[noise_positions] == 18).astype(np.uint64)
                    unique_keys, first, noise_keys = np.unique(keys, return_index=True, return_inverse=True)
                    is_special[noise_positions] = False
                    is_special[noise_positions[first]] = True
            measured = (gid_array == 14) | (gid_array == 15)
            measured_through = np.cumsum(measured)
            detector_positions = np.flatnonzero((gid_array == 19) | (gid_array == 20))
            batch = None
            if detector_positions.shape[0] >= _BATCH_MIN_DETECTORS:
                # Records before a detector: the measurements before it (it is not one).
                batch = _detector_batch(circuit_operations, detector_positions, gid_array,
                                        measured_through[detector_positions] + seen_measurements,
                                        record_templates, compiled_detectors, dimension, len(detector_list))
            if batch is None:
                if detector_positions.shape[0]:
                    detector_groups = None
            else:
                # Their entries, in circuit order, as the loop below would add them.
                entries, functions, groups, logical = batch
                base = len(detector_list)
                detector_data.extend(entries)
                detector_list.extend(functions)
                if detector_groups is not None:
                    detector_groups.extend((function, rows + base, arguments) for function, rows, arguments in groups)
                    detector_logical.append(logical)
                count_logical = int(np.count_nonzero(logical))
                num_logical_operators += count_logical
                num_detector_events += logical.shape[0] - count_logical
                is_special[detector_positions] = False
            special = np.flatnonzero(is_special)
            measured_before = (measured_through - measured)[special].tolist()
            scalar_array = np.full(gid_array.shape[0], -1, dtype=np.int64)
            ir_parts.append((gid_array, qa_array, qb_array, scalar_array))
            operations = circuit_operations
            special = special.tolist()
            # The loop reads only the gate id, name and params of these, which a store's
            # operations share with the first of their block.
            instructions = (operations.heads_at(special) if is_store(operations)
                            else [operations[i] for i in special])
            measurements_before_circuit = seen_measurements

        #TODO: Repeater blocks for detectors that link detectors to earlier detector expressions
        for position, instruction in enumerate(instructions):
            gate_id = instruction.gate_id
            if bulk is not None:
                seen_measurements = measurements_before_circuit + measured_before[position]
                if gate_id == 22:
                    scalar_array[special[position]] = _mul_scalar(instruction)
                    continue
            else:
                if gate_id == 0:
                    continue

                control_index = instruction.qudit_index
                target_index = instruction.target_index
                # -1 means no qudit, so negative indices become the qudits they count back to;
                # out-of-range indices are left as they are.  The sign is tested first because
                # this runs for every instruction.
                if control_index is None:
                    control_index = -1
                elif control_index < 0 and control_index >= -num_qudits:
                    control_index += num_qudits
                if target_index is None:
                    target_index = -1
                elif target_index < 0 and target_index >= -num_qudits:
                    target_index += num_qudits
                scalar = _mul_scalar(instruction) if gate_id == 22 else -1

                ir_list.append((gate_id, control_index, target_index, scalar))

                # Count measurements here in order to properly track measurements in detector expressions
                if gate_id == 14 or gate_id == 15:
                    seen_measurements += 1
                    continue
            if gate_id not in _IR_BUILD_GATES:
                continue
            if lazy_noise and (gate_id == 17 or gate_id == 18):
                memo = (gate_id, id(instruction.params))
                row = noise_rows_by_params.get(memo)
                if row is not None:
                    if noise_keys is None:
                        noise_rows.append(row)
                    noise_counter += 1
                    continue

            if instruction.gate_id == 17 and instruction.params.get('pauli_probs') is not None:
                _pauli_table_noise(instruction, 1)
                noise_counter += 1

            elif instruction.gate_id == 17:
                # Always add a noise sample, but only actually sample non-identity with some probability.
                channel = instruction.params.get('noise_channel', instruction.params.get('channel', 'd'))
                if channel not in ('d', 'f', 'p'):
                    raise ValueError(f"N1 noise_channel must be 'd', 'f' or 'p', not {channel!r}.")
                if lazy_noise:
                    # The sampled path applies the error when U >= 1 - prob.
                    probability = float(instruction.params['prob'])
                    mode, log_q = _probability_mode(probability)
                    noise_rows.append((_NOISE_N1_KIND[channel], mode, log_q, -1, -1, 0))

                elif not building_error_mechanism:
                    if channel == 'd':
                        # Sample integer r from 1 to dimension**2 - 1 for each extra shot.
                        r = _randint(1, dimension**2, size=extra_shots, rng=rng)
                        a = r % dimension
                        b = r // dimension
                    elif channel == 'f':
                        a = _randint(1, dimension, size=extra_shots, rng=rng)
                        b = np.zeros(extra_shots, dtype=np.int64)
                    elif channel == 'p':
                        a = np.zeros(extra_shots, dtype=np.int64)
                        b = _randint(1, dimension, size=extra_shots, rng=rng)

                    # Roll to see if the channel applies on this each shot
                    shot_dice_rolls = rng.uniform(0.0, 1.0, size=extra_shots)
                    # Mask that checks for failure to clear threshold, aka applying I = X^0 Z^0
                    probability = float(instruction.params['prob'])
                    mask = shot_dice_rolls < 1.0 - probability

                    # Apply mask to both Pauli exponents
                    a[mask] = 0
                    b[mask] = 0

                    noise_array[noise_counter, :, 0] = a
                    noise_array[noise_counter, :, 1] = b

                else:

                    num_noise_events = 0
                    short_a = []
                    short_b = []

                    if channel == 'd':
                        num_noise_events = dimension**2 - 1
                        r = np.array( list( product(range(dimension), repeat=2) ) )
                        r = r[1:]
                        short_a = r[:, 0]
                        short_b = r[:, 1]


                    elif channel in ('f', 'p'):
                        num_noise_events = dimension - 1
                        r = np.array( range(1, dimension) )
                        short_a, short_b = (r, np.zeros(dimension - 1, dtype=np.int64)) if channel == 'f' else (np.zeros(dimension - 1, dtype=np.int64), r)


                    front_zero_pad =  np.zeros(error_skip_offset, dtype=np.int64)
                    back_zero_pad = np.zeros(extra_shots - (error_skip_offset + num_noise_events), dtype=np.int64)
                    a = np.concatenate((front_zero_pad, short_a, back_zero_pad))
                    b = np.concatenate((front_zero_pad, short_b, back_zero_pad))

                    noise_array[noise_counter, :, 0] = a
                    noise_array[noise_counter, :, 1] = b

                    error_skip_offset += num_noise_events

                noise_counter += 1


            if instruction.gate_id == 18 and instruction.params.get('pauli_probs') is not None:
                _pauli_table_noise(instruction, 2)
                noise_counter += 1

            elif instruction.gate_id == 18:
                distribution = instruction.params.get('prob_dist', None)

                if lazy_noise:
                    if distribution is None:
                        # The sampled path applies the error when U < prob.
                        probability = float(instruction.params.get('prob', 0.0))
                        mode, log_q = _probability_mode(probability)
                        noise_rows.append((_NOISE_N2_UNIFORM, mode, log_q, -1, -1, 0))
                    else:
                        offset = cdf_offsets_by_distribution.get(id(distribution))
                        if offset is None:
                            # The chain stream groups by offset. Equal tables must share one
                            # even if a circuit file round trip changes their object identities.
                            content = _prob_dist_cdf(distribution, dimension).tobytes()
                            offset = cdf_offsets_by_content.get(content)
                            if offset is None:
                                offset = cdf_offsets_by_content[content] = cdf_size
                                cdf = np.frombuffer(content, dtype=np.float64)
                                cdf_parts.append(cdf)
                                cdf_size += cdf.size
                            cdf_offsets_by_distribution[id(distribution)] = offset
                        noise_rows.append((_NOISE_N2_DIST, _NOISE_PER_SHOT, 0.0, offset, -1, 0))

                elif not building_error_mechanism:

                    if distribution is None:
                        # Two-qudit depolarizing: with probability prob, apply a uniformly random
                        # non-identity Pauli (a, b, c, d).  Redraw any all-zero rows, then zero out
                        # the shots where no error happens.
                        probability = float(instruction.params.get('prob', 0.0))
                        noise = noise_array[noise_counter]
                        noise[:] = _randint(0, dimension, size=(extra_shots, 4), rng=rng)
                        zero_rows = ~noise.any(axis=1)
                        while zero_rows.any():
                            noise[zero_rows] = _randint(0, dimension, size=(int(zero_rows.sum()), 4), rng=rng)
                            zero_rows = ~noise.any(axis=1)
                        noise[rng.uniform(0.0, 1.0, size=extra_shots) >= probability] = 0
                    elif len(distribution) == (dimension ** 4):
                        _check_two_qudit_powers()
                        noise_indices = rng.choice(a=dimension ** 4, size=extra_shots, p=distribution)
                        # Index i is the i-th tuple (x1, z1, x2, z2) of np.ndindex((q,) * 4), z2 fastest.
                        noise = noise_array[noise_counter]
                        for column in (3, 2, 1, 0):
                            noise[:, column] = noise_indices % dimension
                            noise_indices = noise_indices // dimension
                    else:
                        raise ValueError(
                            f"N2 prob_dist has length {len(distribution)} instead of the required {dimension ** 4}."
                        )

                else:
                    nontrivial_noise_events = np.array( _two_qudit_powers()[1:] )
                    front_zero_pad =  np.tile(two_qudit_trivial_event, (error_skip_offset, 1))
                    back_zero_pad = np.tile(two_qudit_trivial_event, (extra_shots - (error_skip_offset + two_qudit_number_of_noise_events - 1), 1))
                    noise = np.vstack([front_zero_pad, nontrivial_noise_events, back_zero_pad])
                    noise_array[noise_counter] = noise
                    error_skip_offset += two_qudit_number_of_noise_events - 1

                noise_counter += 1

            if lazy_noise and (gate_id == 17 or gate_id == 18):
                # The circuits keep the params objects, so their ids stay unique while the build runs.
                # In bulk, the rows are added after the loop (see noise_keys).
                noise_rows_by_params[memo] = noise_rows.pop() if noise_keys is not None else noise_rows[-1]
                continue

            if instruction.gate_id in (19, 20):
                _add_detector(instruction, seen_measurements)

        if bulk is not None:
            seen_measurements = measurements_before_circuit + int(measured.sum())
            if noise_keys is not None:
                rows = [noise_rows_by_params[(18 if key & 1 else 17, key >> 1)] for key in unique_keys.tolist()]
                if noise_rows:
                    noise_segments.append(noise_rows)
                    noise_rows = []
                noise_segments.append((rows, noise_keys.reshape(-1)))
                noise_counter += noise_keys.shape[0]

    ir_dtype = np.dtype([
        ('gate_id', np.int64),
        ('qudit_index', np.int64),
        ('target_index', np.int64),
        ('scalar', np.int64)
    ])

    parts = []
    for part in ir_parts:
        if type(part) is list:
            parts.append(np.array(part, dtype=ir_dtype))
        else:
            gid_array, qa_array, qb_array, scalar_array = part
            keep = gid_array != 0          # the identity has no IR row
            rows = np.empty(int(np.count_nonzero(keep)), dtype=ir_dtype)
            rows['gate_id'] = gid_array[keep]
            rows['qudit_index'] = qa_array[keep]
            rows['target_index'] = qb_array[keep]
            rows['scalar'] = scalar_array[keep]
            parts.append(rows)
    ir_array = parts[0] if len(parts) == 1 else np.concatenate(parts) if parts else np.array([], dtype=ir_dtype)

    if noise_array is None and not lazy_noise:
        noise_array = np.empty((1, extra_shots, 2), dtype=np.int64)

    detection_info = DetectorData(
        detector_data=detector_data,
        detector_functions=detector_list,
        total_measurements=seen_measurements,
        num_detector_events=num_detector_events,
        num_logical_operators=num_logical_operators
    )
    if detector_groups is not None:
        detection_info._groups = (detector_groups, np.concatenate(detector_logical) if detector_logical
                                  else np.zeros(0, dtype=np.bool_))

    if lazy_noise:
        if noise_rows:
            noise_segments.append(noise_rows)
        noise_kind, noise_mode, noise_log_q, noise_cdf_offset, noise_table_offset, noise_table_size = (
            _noise_columns(noise_segments))
        noise_model = NoiseModel(
            kind=noise_kind,
            mode=noise_mode,
            log_q=noise_log_q,
            cdf_offset=noise_cdf_offset,
            cdf_data=np.concatenate(cdf_parts) if cdf_parts else np.zeros(0, dtype=np.float64),
            table_offset=noise_table_offset,
            table_size=noise_table_size,
            table_cdf=(np.concatenate(table_cdf_parts) if table_cdf_parts
                       else np.zeros(0, dtype=np.float64)),
            table_exponents=(np.concatenate(table_exponent_parts) if table_exponent_parts
                             else np.zeros((0, 4), dtype=np.int64)),
            table_probs=(np.concatenate(table_prob_parts) if table_prob_parts
                         else np.zeros(0, dtype=np.float64)),
        )
        return ir_array, None, detection_info, noise_model

    #print(noise_array)
    return ir_array, noise_array, detection_info
