"""
sdim.program.Program's shots on the phase space engine (sdim/_phase_space.py): the raw records of
`sample_measurements(method="phase_space")`, and the frame samplers' reference shot with
`reference="phase_space"`.

A shot leaves its records and its last point.  `measurement_results` also holds which measurements
were deterministic, and `stabilizer_tableau` holds generators, and neither depends on the outcomes or
the noise.  So they wait until one of them is read (see Program._pending_reference): then one
noiseless tableau shot gives the flags and the X and Z blocks, and the point gives the phases.
"""

from __future__ import annotations

import copy
import operator
import random

import numpy as np

from . import _backend, _phase_space
from .program import (_check_bit_packed, _check_simulation, _compact_tableau, _FrameCache, _FramePlan,
                      _FrameShots, _FrameStream, _prepare_frame, _sample_dtype, _tableau_arrays)
from .tableau import tableau_prime
from .tableau.tableau_composite import WeylTableau
from .tableau.tableau_prime import ExtendedTableau, PendingIdentity


class PointCache(_FrameCache):
    """
    What the phase space shots of one Program keep between calls: the IR, the detectors and the
    compiled plans, with the snapshot of the circuits and initial tableau they came from.  A later
    call uses them while `matches` holds (see _FrameCache).
    """

    def __init__(self, program):
        """
        Raises:
            ValueError: If the dimension is even or 2**31 or more, the initial tableau is not of the
                program's size, it is neither |0...0> nor an ExtendedTableau whose destabilizers
                pair with its stabilizers, or Program._build_ir refuses the circuits.
        """
        size = n, q = program._tableau_size()
        if q % 2 == 0 or q >= 2 ** 31:
            raise ValueError(f"The phase space method needs an odd dimension below 2**31, not {q}.  At even "
                             "dimensions no such method is exact (see sdim/tableau/PHASE_SPACE.md).")
        initial = program._shot_initial()
        pending = type(initial) is PendingIdentity and tableau_prime.plain_copies()
        if not pending:
            initial = program.initial_tableau
            if type(initial) not in (ExtendedTableau, WeylTableau):
                raise ValueError("The phase space method needs an ExtendedTableau or a WeylTableau as the initial "
                                 f"tableau, not {type(initial).__name__}.")
        if (initial.num_qudits, initial.dimension) != size:
            raise ValueError(f"The initial tableau has size {(initial.num_qudits, initial.dimension)} and the "
                             f"program {size}.")
        # From |0...0> no start step is needed: its generators are Z's of phase 0, in any basis.
        self.start = None
        if not pending and ((initial.x_block % q).any() or (initial.phase_vector % q).any()):
            if type(initial) is WeylTableau:
                raise ValueError("The phase space method starts a WeylTableau, the tableau of composite dimensions, "
                                 "from |0...0> only (see sdim/tableau/PHASE_SPACE.md, section 6).")
            self.start = _phase_space.tableau_points(initial)
        ir_array, _, detector_info, noise_model = program._build_ir(program.circuits, 1, sample_noise=False,
                                                                    num_qudits=n)
        try:
            *snapshot, plain, store_params = _FrameCache.snapshot_and_kind(program.circuits, True)
            kept = None if pending else _tableau_copy(initial)
            self.kept = True
        except Exception:
            # Params or a tableau that can't be copied: the cache serves this call only, and the call
            # settles its shot at once, on the circuits and the tableau themselves.
            snapshot, plain, store_params, kept = ([], [], [], []), None, (), (initial, None)
            self.kept = False
        super().__init__(*snapshot, kept, size, ir_array, detector_info, noise_model, None, None, None, None, plain)
        self.store_params = store_params
        self.pending_size = size if pending else None
        self.live = None if self.kept else program.circuits
        gid = ir_array["gate_id"]
        self.record_qudit = np.asarray(ir_array["qudit_index"][(gid >= 14) & (gid <= 16)], dtype=np.int64)
        self.points = [None, None]

    def frozen_circuits(self) -> list:
        return super().frozen_circuits() if self.kept else self.live

    def point_plan(self, noisy: bool) -> _phase_space.PointPlan:
        """The compiled circuit, with or without its noise gates."""
        plan = self.points[noisy]
        if plan is None:
            ir = self.ir_array
            noise = (ir["gate_id"] == 17) | (ir["gate_id"] == 18)
            if not noisy and noise.any():
                ir = ir[~noise]
            plan = _phase_space.compile_ir(ir, *self.size, self.noise_model, self.start)
            self.points[noisy] = plan
            if not noise.any():
                self.points = [plan, plan]
        return plan

    def frame_plan(self, shots: int) -> _FramePlan:
        if self.plan is None:
            # No qudit has more rounds than the circuit has gates.
            self.plan = _prepare_frame(self.ir_array, self.ir_array.shape[0] + 1, *self.size, shots)
        plan = object.__new__(_FramePlan)
        plan.__dict__.update(self.plan.__dict__)
        plan.shots = shots
        return plan


def _tableau_copy(tableau) -> tuple:
    """The `initial` of a _FrameCache: a copy, and its arrays compacted."""
    kept = copy.deepcopy(tableau)
    return kept, _compact_tableau(_tableau_arrays(kept))


class PendingShot:
    """
    A shot whose results and tableau wait to be read, in the place of a _PendingReference: its
    outcomes in circuit order and its last point.
    """

    def __init__(self, cache: PointCache, values: np.ndarray, point: np.ndarray):
        self.cache = cache
        self.values = values
        self.point = point
        self.results = self.tableau = True

    def settle(self, helper) -> None:
        """Turns the noiseless tableau shot that `helper` ran into this shot."""
        if self.results:
            results = helper._measurement_results
            rounds = [0] * len(results)
            for qudit, value in zip(self.cache.record_qudit.tolist(), self.values.tolist()):
                results[qudit][rounds[qudit]][0].measurement_value = value
                rounds[qudit] += 1
        if self.tableau:
            tableau = helper._stabilizer_tableau
            phases = _phase_space.weyl_phases if type(tableau) is WeylTableau else _phase_space.tableau_phases
            tableau.phase_vector[:] = phases(tableau.x_block, tableau.z_block, self.point, tableau.dimension)


def _cache(program) -> PointCache:
    """The program's cache, made again after a change, and then simulate's checks of the circuits too."""
    cache = program.__dict__.get("_point_cache")
    if cache is None or not cache.matches(program):
        program.__dict__["_point_cache"] = None
        _check_simulation(program.circuits)
        cache = PointCache(program)
        if cache.kept:
            program.__dict__["_point_cache"] = cache
    return cache


def _leave(program, cache: PointCache, values: np.ndarray, point: np.ndarray) -> None:
    """Makes a shot the program's last one."""
    program._pending_reference = PendingShot(cache, values, point)
    program._measurement_results = program._stabilizer_tableau = None
    if not cache.kept:
        program._settle_reference()


def sample_measurements(program, shots, chunk_size, dtype, bit_packed: bool) -> np.ndarray:
    """Program.sample_measurements(method="phase_space")."""
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    if chunk_size is not None and operator.index(chunk_size) < 1:
        raise ValueError(f"chunk_size must be at least 1, not {chunk_size}.")
    dimension = program._tableau_size()[1]
    dtype = _sample_dtype(dtype, dimension)
    if bit_packed:
        _check_bit_packed(dimension)
    cache = _cache(program)
    plan = cache.point_plan(True)
    shape = shots, plan.records.shape[0]
    if shots == 0:
        return np.empty(shape, dtype=dtype)
    # One draw from each generator, so that random.seed and np.random.seed both change the shots.
    seed = random.getrandbits(64) ^ int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
    out = _backend.output_empty(shape, dtype)
    _, point = plan.run(seed, shots, out=out)
    _leave(program, cache, out[-1].astype(np.int64), point)
    return out


def frame_shots(program, shots: int) -> tuple:
    """
    Program._frame_shots with a reference shot from the engine: (its _FrameShots, the detector data,
    the cache).  The reference shot takes one 64-bit draw from `random`, and the frame's draws are
    those of the other reference shot.
    """
    if not program._starts_in_basis_state():
        raise ValueError('reference="phase_space" needs an initial tableau that is a computational basis state, '
                         'as the frame simulator does.  sample_measurements(method="phase_space") takes any.')
    cache = _cache(program)
    plan = cache.frame_plan(shots)
    points = cache.point_plan(False)
    values, point = points.run(random.getrandbits(64), 1)
    stream = _FrameStream(plan, cache.noise_model, cache.stream_noise)
    if cache.stream_noise is None:
        cache.stream_noise = stream.noise
    _leave(program, cache, values[0], point)
    return _FrameShots(stream, values[0]), cache.detector_info, cache
