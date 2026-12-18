# xtim features in sdim

Part of the [sdim documentation](../README.md).

This page lists every user-facing feature of [xtim](https://github.com/ikim-quantum/xtim) 4.4.0 (commit
`112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`, engine `xtim-engine-19`) and says where sdim stands on it. xtim simulates
qubits. sdim simulates qudits of prime dimension q, so each row also gives the qudit definition that sdim uses, and that
definition must reduce to xtim's at q = 2. Here q is the qudit dimension and d is the code distance.

The inventory was taken from xtim's public names (`xtim.__all__`, the `xtim.xdem`, `xtim.attempts`, `xtim.port` and
`xtim.gpu` modules), its circuit parser, its command line (`python -m xtim`), and its documents (`README.md`,
`docs/usage.md`, `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/xtim_postselected_logical_error_rate.md`,
`docs/twirl_record_sampler.md`, `docs/performance.md`, `examples/`).

The column "gating" says whether the row gates the 2.0.0 release: every feature about circuits with
non-Clifford gates, at every prime q, q = 2 included. Rows marked "no" ship in 2.0.0 if they are merged in
time, and otherwise in the next version. GPU sampling (row 6.11) is out of this release.

Status is one of the following:

- **has**: sdim offers it at every prime q, q = 2 included.
- **partial**: sdim offers part of it, or offers it only at some q. The notes say which part is missing.
- **missing**: sdim does not offer it.

The column "before" is the state of sdim at `32e5c9e` (branch `wp7-release-2.0`), when this page was written. The column
"now" is filled in as the work lands.

## 1. Circuit language

xtim reads Stim's circuit language plus its own instructions. sdim reads its own `.chp`-style format and builds circuits
with `Circuit.add_gate`. Rows 1.1 to 1.11 are the non-Clifford and classical-control instructions. Rows 1.12 onward are
the parts of Stim's language that xtim inherits.

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 1.1 | `T q`, `T_DAG q` | yes | partial | has | `T`, `T_INV` (alias `T_DAG`) | `T = diag(w^(k^3/6))` (q >= 5), `diag(1, xi, xi^-1)` with `xi = exp(2 pi i/9)` (q = 3), and xtim's `T = diag(1, exp(i pi/4))` at q = 2 (`T^2 = P = S`). `sdim.magic` analyzes and samples them at every prime q: phases mod q, mod 9 at q = 3 and mod 8 at q = 2 (section 19 of `MAGIC.md`). Its q = 2 laws equal xtim's on the stored line sets and live |
| 1.2 | `CS a b`, `CS_DAG a b` (controlled-S, symmetric) | yes | missing | has | `CS`, `CS_INV` (alias `CS_DAG`) | Controlled phase gate: `CS \|j,k> = \|j> P^j \|k>`, the phase `w^(j k (k-1)/2)` at odd q, with sdim's `P`. At q = 2, `P = S = diag(1, i)` and `CS = diag(1, 1, 1, i)`, xtim's gate. `sdim.magic` runs it as three weighted T rotations (section 16.3 of `MAGIC.md`) |
| 1.3 | `CCZ a b c` | yes | missing | has | `CCZ` | `CCZ \|a,b,c> = w^(abc) \|a,b,c>`. At q = 2 this is `diag(1,...,1,-1)`. `sdim.magic` runs it as seven weighted T rotations on sums of its qudits (section 16.3 of `MAGIC.md`) |
| 1.4 | `CH c t` (controlled-Hadamard) | yes | missing | | `CH` | xtim writes `CH(c,t) = T_Y CZ(c,t) T_Y^-1` on `t`, with `T_Y = W T W^dag`, `W = S H`, the T gate about `Y = W Z W^dag`. The qudit gate is the same product with the T gate about the Weyl operator `Y = w^(1/2) X Z` (`i X Z` at q = 2). It is the controlled power `\|j> U^j` of the Clifford `U = T_Y Z T_Y^dag`, which is `H` at q = 2. The controlled Fourier gate `\|j> H^j` is not used at odd q: `H^q != I` there, so it is not in the third level of the Clifford hierarchy (MAGIC.md gives the argument). sdim accepts two `CH` on one target with noise between them and gives their exact law (MAGIC.md 15.3 and 16.4, no merging). xtim's documentation lists that case under `NONCOMMUTING_MAGIC`, but xtim 4.4.0 accepted every such circuit tested, and its law of one of them agrees with sdim's (`tests/testdata/xtim/ch_tpp.json`, `two_ch_readout`) |
| 1.5 | `TPP P`, `TPP_DAG P` (Pauli-product pi/8 rotation) | yes | missing | | `TPP`, `TPP_INV` (alias `TPP_DAG`) | The T gate about a Pauli product: `T_P = sum_j t(j) Pi_j`, `Pi_j` the projector on `P = w^j`, with `P` in Weyl form (`X0*Z1^2*Y3`, powers allowed). `TPP Z0` is `T 0`. At q = 2 xtim's convention: the `-1` eigenspace of `P` gets `exp(i pi/4)`, and `!` negates a factor |
| 1.6 | `SPP P`, `SPP_DAG P` (Stim's Pauli-product S rotation) | yes | missing | | `SPP`, `SPP_INV` (alias `SPP_DAG`) | The P gate about a Pauli product: `sum_j p(j) Pi_j` with `p` the phase of sdim's `P`. At q = 2 this is Stim's `SPP`, and `TPP P` twice is `SPP P` |
| 1.7 | `CX rec[-k] q`, `CY rec[-k] q`, `CZ rec[-k] q` (Pauli feedback) | yes | missing | | record-controlled `CNOT`, `CZ` (and `CY` at q = 2) | Apply `X^m` (or `Z^m`) to `q`, with `m` the recorded value in Z_q. At q = 2 Stim's semantics. Needed with T gates as well: xtim makes feedback that reaches a non-Clifford gate coherent |
| 1.8 | `OUTPUT_QUBITS name q...` | yes | missing | | | Declares the output register that exact output fidelity scores (section 4) |
| 1.9 | `DECISION(k) rec[-j]` | no | missing | | | Marks a record as decision bit k, returned per shot next to detectors and observables |
| 1.10 | `PAULI_EXPECTATION` | no | missing | | | Declares a Pauli whose per-shot expectation becomes a DEM column |
| 1.11 | `IF` blocks, `INPUT_QUBITS` | no | missing | | | Circuits partitioned by decision bits (`PartitionedTwirlSampler`) and circuits that start from a given state |
| 1.12 | Stim Clifford gates (`H`, `S`, `S_DAG`, `CX`, `CZ`, `SWAP`, `SQRT_X`, `C_XYZ`, ...) | no | partial | has | `sdim.stim_io.from_stim`, `read_stim`, `to_stim` | Every Stim one- and two-qubit Clifford gate (`S`, `SQRT_X`, `C_XYZ`, `H_YZ`, `ISWAP`, `SQRT_XX`, `XCZ`, `CXSWAP`, ...) is read at q = 2 as a product of sdim's gates, each checked against Stim's unitary. At odd q the gates with a qudit meaning (`H`, `S`, `CX`, `CZ`, `SWAP`, `X`, `Z`). `to_stim` writes an sdim circuit at q = 2 back as Stim text |
| 1.13 | `M`, `MX`, `MY`, `MR`, `MPP`, `MXX`/`MYY`/`MZZ`, `M(p)`, `!` targets | no | partial | has | `from_stim`: `M`, `M_X`, ancilla | `MY` is `M` between basis changes. `M(p)`, `MPP`, `MXX`, `MYY`, `MZZ` go through one ancilla (copy the Pauli, flip it with `N1(f, p)`, measure), which gives the same record and post-measurement state. `!` targets by Pauli conjugation. `MR`, `MRX`, `MRY` measure then reset. sdim's own alias `MR` still means `RESET` |
| 1.14 | `R`, `RX`, `RY` | no | partial | has | `from_stim`: `RESET` and a basis change | `R`, `RX`, `RY` are `RESET` followed by a basis change |
| 1.15 | Noise channels: `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `DEPOLARIZE1`, `DEPOLARIZE2`, `PAULI_CHANNEL_1`, `PAULI_CHANNEL_2`, `E`/`ELSE_CORRELATED_ERROR` | no | partial | has | `from_stim`: `N1`, `N2` | `X_ERROR`, `Z_ERROR`, `DEPOLARIZE1`, `DEPOLARIZE2` are `N1`/`N2` channels, `Y_ERROR` a flip between `P_INV` and `P`, `PAULI_CHANNEL_1`/`_2` `pauli_probs` tables. An `E`/`ELSE_CORRELATED_ERROR` chain on at most two qubits is a table with the disjoint probabilities `p_k prod_{j<k}(1 - p_j)`, and a lone `E` on more qubits a flip of the ancilla with controlled Paulis. Refused by name: a chain of several alternatives on three or more qubits (no exact sdim noise gate) and heralded noise. Laws checked against Stim's DEM exactly and its sampler |
| 1.16 | `DETECTOR`, `OBSERVABLE_INCLUDE(k)` | no | has | has | `DETECTOR`, `LOGICAL_OBSERVABLE` with `expr=` | sdim takes a linear expression in the records mod q. `from_stim` writes observable k as the sum of every record its `OBSERVABLE_INCLUDE(k)` lines list |
| 1.17 | `REPEAT N { ... }` | no | missing | has | `from_stim` unrolls it | sdim circuits are flat lists, so `REPEAT` blocks are unrolled. Cost linear in the unrolled instructions |
| 1.18 | `QUBIT_COORDS`, `SHIFT_COORDS`, detector coordinates, `TICK` | no | partial | has | `StimInfo.qubit_coords`, `detector_coords`; `TICK` | `from_stim(..., return_info=True)` returns the coordinates with `SHIFT_COORDS` applied, as Stim flattens them |
| 1.19 | Stim circuit text as input | no | missing | has | `sdim.stim_io.from_stim(text, dimension=2)`, `read_stim(path)` | Stim circuit text at q = 2, and the subset with a qudit meaning at odd q |

## 2. Circuit object

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 2.1 | `xtim.Circuit(text)`, `Circuit.from_file`, `to_file`, `text` | no | partial | has | `sdim.stim_io.from_stim(text)`, `read_stim(path)`, `to_stim(circuit)`; `Circuit`, `circuit_io.read_circuit`, `write_circuit` | Stim circuit text, with xtim's instructions, reads at q = 2 and in its qudit subset at odd q (rows 1.12 to 1.19). sdim's own `.chp` text keeps every gate at every q |
| 2.2 | `append(name, targets, arg)`, `copy`, `+`, `*` | no | partial | has | `Circuit.add_gate`, `add_gates`, `copy`, `+`, `*` | `add_gate` takes one gate with its targets and parameters, `add_gates` many. `copy()` gives an independent circuit |
| 2.3 | `without_noise()` | no | missing | has | `Circuit.without_noise()`, `sdim.magic.without_noise` | Removes every `N1` and `N2` gate and keeps the other instructions in order |
| 2.4 | `num_qubits`, `num_measurements`, `num_detectors`, `num_observables`, `num_expectations`, `expectation_columns` | no | partial | has | `Circuit.num_qudits`; `StimInfo.num_measurements`, `num_detectors`, `num_observables`; `num_detectors`, `num_observables` of `MagicAnalysis`, `MagicDetectorErrorModel` and `DetectorErrorModel`; expectation columns of `sdim.magic.expectation_model` | The counts of a Stim circuit come with `from_stim(..., return_info=True)`. The model counts hold for every prime q |
| 2.5 | `get_detector_coordinates`, `get_final_qubit_coordinates` | no | missing | has | `StimInfo.detector_coords`, `StimInfo.qubit_coords` | Coordinates with `SHIFT_COORDS` applied, as Stim flattens them, from `from_stim(..., return_info=True)`. `python -m sdim analyze_errors` writes them into the DEM text |
| 2.6 | `extract_frame(operator, minimal=True)` | yes | missing | has | `sdim.magic.extract_frame(circuit, pauli, minimal=)` | The records and coefficients alpha (pairs (k, alpha) for `rec[-k]`) that fix the value of a Pauli at every prime q (section 22.8 of `MAGIC.md`). Differs from xtim on magic directions, which xtim gives an empty frame and sdim refuses as `RF_NO_FRAME`, and in which minimal frame it picks (docstring) |

## 3. Samplers

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 3.1 | `compile_twirl_sampler(text, p_factor, selfcheck, decisions)` | yes | partial | | `sdim.magic.compile_sampler` | Exact sampler of detectors and observables for the commuting class. Odd q only. Missing: q = 2, `p_factor` |
| 3.2 | `Circuit.compile_detector_sampler(seed)`, `TwirlDetectorSampler.sample(shots, separate_observables, append_observables, bit_packed, threads)` | yes | partial | | `MagicSampler.sample` | Returns detectors and observables as residues mod q. Missing: bit packing (q = 2), `append_observables` layout, OS-entropy seed reported back |
| 3.3 | `sample(..., postselect=mask_or_indices)` with counts `{attempts, passed, discarded, early}` | yes | partial | | `MagicSampler.sample(postselect=)` | Returns the discarded count only |
| 3.4 | `threads=` with byte-identical output | yes | partial | | blocks of 256 shots, seeding of `CompiledDemSampler` | Output does not depend on threads or splits. No `threads=` argument on `MagicSampler.sample` |
| 3.5 | `sample_barrier` (each shot keeps its exact output state), `buf.dets()`, `buf.decisions()` | yes | missing | partial | `OutputFidelity.sample` | `compile_fidelity(circuit).sample(shots, seed)` stands in for it: an `OutputShots` with the detectors, the observables and the fired faults of each shot, which `evaluate` scores. No packed buffer and no `decisions()`. It draws faults in Python until `MagicSampler` returns them |
| 3.6 | Noiseless prefix consistency contract (`NOISELESS_PREFIX_CONTRACT`) | no | missing | | | Stated for xtim's record engine and `DECISION`s |
| 3.7 | `xtim.attempts.compile`, `sample_until_accept` (repeat an attempt circuit until accept, aborts by stage) | no | missing | has | `sdim.attempts.compile_attempts` (alias `compile`), `sample_until_accept`, `UntilAccept`, `AttemptRefusal` | A stage rejects when one of its detectors is non-zero mod q (a fired detector at q = 2). The proof of P(accept) > 0 counts harmless faults, a bound at least xtim's (MAGIC.md 25.2). xtim's round rule and constants, one stream per call, no thread dependence. A Clifford circuit runs through `sdim.dem` at q = 2. Unchecked random detectors are refused, where xtim accepts them |
| 3.8 | `xtim.port` (`Consume`, `compile_segment`, `Segment`, `Result`) | no | missing | has | `sdim.port.Consume`, `compile_segment`, `Segment`, `Result` | Declared outputs only: detectors, observables, groups, model. The group key is the canonical bytes of the shot's fault totals (F, T), and each group has its exact coset law. xtim's plan contents and digests, layout-3 keys, `group_prefix` (P_rec), `group_outcomes`, `signs`, `born_dec`, `plan_structure`, `record_layout` and `output_wires` describe its engine's output state and have no sdim counterpart on this route (MAGIC.md 25.5). No `DECISION` columns yet (row 1.9) |
| 3.9 | `compile_twirl_sampler_from_ideal_state`, `bare_state_of`, `input_state_of`, `PartitionedTwirlSampler` | no | missing | | | Carried producer states and `IF`-partitioned circuits |
| 3.10 | `record_report()`, `engine_report()`, `live_state_bytes`, `state_budget_bytes` | no | partial | has | `sdim.reports.report`, `engine_report` | Sizes of the sparse model (axes, chains, runs, gauge columns, rows, entries, bytes) and counters of the port's record route (fired faults, rotating shots, terms, coins). sdim keeps no state vector, so the memory is the model's arrays |

## 4. Exact output state and fidelity

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 4.1 | `RecordFidelity(sampler).evaluate(buf, shot_index, correction, threads)` | yes | missing | partial | `OutputFidelity.evaluate`, `RecordFidelity` | Exact per-shot fidelity at every prime q, `q**-rho` or 0 (Theorem 22.3 of `MAGIC.md`). It conditions on the faults, detectors and observables, xtim on every record: single shots differ, and the means under post-selection on detectors and observables are equal (Proposition 22.5). `threads` is accepted and the values do not depend on it |
| 4.2 | `correction_from_observables(sampler, predictions, duals)` | yes | missing | has | `correction_from_observables(fidelity, predictions, duals)` | Residues mod q in place of xtim's bits |
| 4.3 | `output_candidates`, `output_is_deterministic`, `output_state` (`OutputState`: rotations, Pauli stabilizers, Clifford Paulis) | yes | missing | has | same names | At every prime q (sections 22.2, 22.3 and 22.7 of `MAGIC.md`). At q = 2 the Pauli stabilizers and the state equal xtim's on its examples, and a rotation may trade a Clifford with `\|S>` |
| 4.4 | Refusals `RF_*` (`RF_OUTPUT_NOT_STRICT`, ...) with frame-closing hints | yes | missing | has | `MagicCircuitError` with xtim's codes | `RF_NO_OUTPUT`, `RF_RECORD_ON_OUTPUT`, `RF_OUTPUT_NOT_STRICT`, `RF_OUTPUT_MEASURED`, `RF_OUTPUT_UNDECIDED`, `RF_OUTPUT_NOT_DETERMINISTIC`, `RF_CORRECTION_OFF_OUTPUT`, `RF_NO_FRAME` |

## 5. Detector error models

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 5.1 | `Circuit.detector_error_model()` as a `stim.DetectorErrorModel` | yes | partial | has | `detector_error_model_text`, `detector_error_model`, `pattern_lines(...).text()`, `LineForm.to_stim` | At q = 2 the text is Stim's DEM and xtim's: for a Clifford circuit, Stim's flattened DEM with the same lines, order and declarations (Stim's probabilities are off by up to 3.5e-13, sdim's are correctly rounded), and with T gates, xtim's text with the same lines and headers (the names in `loc=` and `alt=` follow sdim's circuit). The source may be Stim text. `detector_error_model` returns a `stim.DetectorErrorModel` (q = 2, needs stim). At q > 2 there is no Stim DEM, so the text is sdim's DEM syntax (`ERROR(pi) D0=1 ...`), which `DetectorErrorModel.read_from_file` reads (MAGIC.md 21.7) |
| 5.2 | `approximate_disjoint_errors`, `decompose_errors`, `ignore_decomposition_failures` | no | partial | partial | `approximate_disjoint_errors=` of `detector_error_model_text`, `pattern_lines`, `erasure_lines` | At every prime q, a channel is split exactly into independent lines when it has a split (Proposition 21.3), and a channel of plain shifts without one is refused unless `approximate_disjoint_errors=True`, which gives first-order lines, as in Stim. Missing: `decompose_errors` and `ignore_decomposition_failures` (graphlike decomposition). The reader takes `^` separators in DEM text |
| 5.3 | Faults with a Clifford residue as pattern lines, `clifford_cutoff=2` (default) or `math.inf` (exact), `# clifford ... dropped_mass=` header, `[clifford:f<id>]` tags | yes | missing | has | `pattern_lines(source, clifford_cutoff=2)`, `detector_error_model_text(..., clifford_cutoff=)`, `LineForm`, `CliffordRecord` | Every prime q. Without an offset the split is exact: one line per one-dimensional subspace of `W` at `1 - (1 - p)^(q^(1-v))`. With an offset, q^v lines hold the spread law (the offset spread over its non-zero multiples), which is the law itself at q = 2 (xtim's `x` and `qW`). At q > 2 the spread law differs from the law by `p (q - 2)/(q - 1)` in total variation, and no line form can hold more. The cutoff, the dropped mass and the headers are xtim's. The number of lines grows with q, so a closed-form count is checked against `max_lines` (10^6) before anything is enumerated (MAGIC.md 21) |
| 5.4 | `erasure=True`: one `erasure[clifford:f<id>](p) offset \| gen 1 \| ...` line per coset fault | yes | missing | has | `erasure_lines(source)`, `detector_error_model_text(..., erasure=True)` | Every prime q, exact: one line per record, its offset and the basis of `W`, at the record's probability. Each alternative of a rotating mechanism has its own law, so the number of records grows with q, and a budget refuses by count and names the forms that are flat in q (`to_generator_lines`, `MagicDetectorErrorModel`). At q = 2 the text is xtim's `erasure[clifford:f<id>](p) offset \| gen ...`, and at q > 2 it is `ERASURE(p) <offset> \| <gen 1> \| ...` in sdim's DEM syntax. As with xtim's, no decoder reads it |
| 5.5 | `detector_error_model_with_reject()` (`DemWithReject`, `PostselectFault`, `keep_mask`, `reject_detectors`, `clifford_faults`, `clifford_dropped_mass`) | yes | missing | has | `detector_error_model_with_reject`, `DemWithReject` (`dem`, `clifford_faults`, `clifford_dropped_mass`, `postselect_faults`, `reject_detectors`, `keep_mask`, `to_stim`), `PostselectFault` | Every prime q. By default xtim's rule: nothing is flagged for a circuit without expectation columns (those need 1.10). `flag_unmodelled=True` flags the records that the cutoff removes entirely and the lossy ones, whose coin space randomizes an observable that no detector sees. `to_stim` is q = 2 only (MAGIC.md 21.8) |
| 5.6 | `include_expectations`, `drop_gauge_observables` | no | missing | | | Need 1.10 |
| 5.7 | Pauli feedback in the DEM (made coherent when it reaches a non-Clifford gate, otherwise a record relabel) | yes | missing | | | Needs 1.7 |
| 5.8 | Faults across `CH` (a general Clifford error) | yes | missing | | | Needs 1.4 |

## 6. xdem files and the file-only sampler

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 6.1 | `detector_error_model_text(format="xdem")`: the xdem v1 text (`xdem 1` header, `axis` lines, `x`, `rot`, `late` fields) | yes | partial | has | `detector_error_model_text(circuit, format="xdem")`, `xdem_from_circuit`, `read_xdem`, `XdemModel` (`to_text`, `to_model`, `to_dem`) | The xdem format is xtim's qubit format, so sdim reads and writes it at q = 2. At odd q the same objects are in the `.qxdem` text of `MagicDetectorErrorModel`. The writer has one axis per T gate, splits each mechanism exactly on its operator vectors and merges lines by xtim's rule. Its files have the law of xtim's files (Proposition 23.1), with different bytes, since xtim has one axis per Pauli. The reader follows xtim's rules and refusal texts, and `to_model` gives sdim's q = 2 model by virtual gates (Proposition 23.2), except for a line that rotates an axis it does not shift (the CZ residue between two CCZ gates), whose file is kept with its exact law and sampler. (MAGIC.md 23) |
| 6.2 | `# xdem absorbed faults=N mass=p` comment | yes | missing | has | the writer's `# xdem absorbed` header, `XdemModel.absorbed`, `absorbed_faults(circuit)`, `LineForm.absorbed_faults` | The header counts the alternatives the file leaves out, as xtim's does. `absorbed_faults` counts, at every prime q, the alternatives that change no law (zero `(F, T)`), in closed form. The two can differ by alternatives with a strict shift, and sdim's header can differ from xtim's by a few alternatives on silent lines (`cultivation_d3_faithful`: 468 against 465), with the same law (MAGIC.md 21.10, 23.2) |
| 6.3 | `provenance=True`, `xtim.xdem.read_provenance` | yes | partial | has | `provenance=True` and `stim_info=` of `detector_error_model_text(format="xdem")`, `read_provenance` | q = 2, since it is part of the xdem file. One location per Pauli of each channel with its own probability, the absorbed ones on the none list, and `read_provenance` returns xtim's dicts. The gate names are sdim's ops (`N1[d]`, `N1[f]`, `N1[p]`, `N1`, `N2`) and the line is sdim's instruction index. With the Stim text or `stim_info`, a noisy measurement's flip reads `M rec<k> flip` and a `Y_ERROR` reads `Y`, as in xtim. The grouping equals xtim's on 8 of the 9 stored circuits (MAGIC.md 23.4). At odd q, `MagicDetectorErrorModel.source(m)` names the gate of each mechanism |
| 6.4 | `xtim.xdem.canonical_report(circuit)`, `require_canonical=True` | yes | missing | has | `canonical_report(circuit)`, `require_canonical=True` of `detector_error_model_text(format="xdem")` | `canonical_report` takes an sdim circuit at every prime q, or Stim text, on which its verdicts and reasons are xtim's (14 stored cases and live). `require_canonical` is an option of the xdem file, so q = 2 (MAGIC.md 21.9) |
| 6.5 | `XdemSampler(text)`, `from_file(path, sampler_only, threads)`, reads xdem or a plain Stim DEM | yes | partial | has | `XdemModel.from_file(path, sampler_only=, threads=)`, `read_xdem` (text or `stim.DetectorErrorModel`), `XdemModel.sample(shots, seed=, postselect=, threads=)`, `XdemModel.law` | q = 2 (xdem files), and `MagicDetectorErrorModel.from_text`, `read_from_file` and `compile_sampler` at odd q. `sampler_only=True` reads an xdem file in one pass and keeps the plain lines as arrays, and every method gives the full load's bytes (42 MB against 244 MB on 260,772 lines). A plain Stim DEM, or a file with a repeat block, is read in full, as in xtim. `sample` draws the coins of each block of 256 shots from a generator of the seed and the block alone, and runs the blocks on `threads` threads, so the rows do not depend on the thread count. The reader runs on the calling thread, and `from_file` checks `threads` as xtim does. The reader is Python, 15 to 30 times slower than xtim's. The sampler computes its laws in a numba kernel that releases the interpreter lock: 12 to 38 times slower than xtim's on one thread, and 15 times on 4 threads for a file with rotating lines (MAGIC.md 23.5) |
| 6.6 | `XdemSampler.sample(shots, seed, threads, postselect, fired, status, compute_cspace)` | yes | partial | | `MagicDetectorErrorModel.compile_sampler().sample` | Missing: the fired lines of each shot (`fired=True`), the per-shot status (space of undetermined observables given the detectors) |
| 6.7 | `XdemSampler.law(lines, postselect)` (`XdemLaw`: offset, coins, acceptance, observable marginals, `p_observables_all_zero`) | yes | partial | | `MagicModel.law`, `MagicAnalysis.law` (`CosetLaw`) | Offset and coin basis. Missing: post-selection, acceptance and marginals |
| 6.8 | Properties `num_gauge`, `num_hidden`, `num_axes`, `num_lines`, `num_rotating`, `tc`, `late_axes`, `r2b_available`, `invisible_residues`, `extended` | yes | partial | has | `MagicOperatorModel` and `MagicLoop`: `num_gauge`, `num_hidden`, `num_axes`, `tc`, `late_axes`, `r2b_available`, `invisible_residues`. `MagicLoop` and `MagicSampler`: `num_lines`, `num_rotating`; `XdemModel.extended`, `num_gauge`, `num_hidden`, `num_axes` of an xdem file | `num_gauge` of the operator model is the rank r of the reduced model, as xtim's. `tc` is an instruction of the circuit, not a line index. `late_axes` lists sdim's axes, one per T gate. `invisible_residues` groups the axes with one operator, as xtim's axes, and equals xtim's on the stored circuits. `extended` is a property of the file, `XdemModel.extended` (True for an `xdem 1` file with axes, False for a plain DEM) |
| 6.9 | `counters()` | yes | missing | | | |
| 6.10 | `score_plain(obs, flips)` | yes | missing | | | Plain comparison of predicted and sampled observables |
| 6.11 | GPU sampling (`device="gpu"`, `xtim.gpu`, Metal and CUDA) | out | missing | not in 2.0.0 | | Neither Metal nor CUDA can be built or tested in the development containers or on the CI runners, so GPU sampling is not in this version |

## 7. Decoder in the loop and corrections

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 7.1 | Decoders on the exported DEM (pymatching, tesseract with `merge_errors=False`) | yes | has | | shepherd's `union_find`, `pymatching`, `decode_shots_with_lines` | sdim decoders read the first-order lines and return the lines they fire |
| 7.2 | `correction="none"`: the hypothesis' law gives the observable prediction, lossy observables by the lexicographic tie rule | yes | has | | `compile_corrector`, `ExactCorrector.correct`, `exact_correction` | Odd q only. Same tie rule, MAGIC.md 14.3 |
| 7.3 | `correction="r2b"`: the hypothesis' late part as one Pauli at `t_c` | yes | missing | | | MAGIC.md 14.6 lists it as open |
| 7.4 | `correction="optimal"`: S and CZ gates that undo the hypothesis' rotation of the readout, with a Pauli frame | yes | missing | | | MAGIC.md 14.6 lists it as open |
| 7.5 | `XdemSampler.score(status, flips \| lines, correction)`: `pass = Pr(o = c \| s, E, K)` per shot | yes | missing | | | Needs the fired faults of each shot |
| 7.6 | `XdemSampler.infidelity(shots, decoder, seed, postselect, lines, correction)` (`InfidelityResult`: mean, stderr, accepted, give-up fraction) | yes | missing | | | |
| 7.7 | `XdemSampler.correction(status, lines, correction)` (`XdemCorrection`: axes, frame, pivots, lossy, late, applied) | yes | missing | | | The correction to apply physically |
| 7.8 | Give-up flag from the decoder, `lines_outside`, `lines_lossy` counts | yes | partial | | `ExactCorrection.lossy`, `.outside` | No give-up flag |

## 8. Analysis tools

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 8.1 | `postselected_logical_error_rate(circuit, p, shots, seed, p0)` (`PostselectedLER`: value, sem, upper_bound, acceptance, kept, warnings) | no | missing | has | `sdim.magic.postselected_logical_error_rate`, `PostselectedLER` | Discards every shot in which a detector fired and counts observable flips among the kept shots, with `sdim.magic`'s exact sampler for circuits with T gates and `sdim.dem`'s otherwise. Fields value, sem, upper_bound (rule of three when no error), acceptance, kept, shots, errors, warnings. Checked against exact statevector rates at q = 2, 3, 5 |
| 8.2 | `scale_noise(text, p, p0)`, `p_factor=` | no | missing | has | `sdim.magic.scale_noise(circuit, p, p0=1e-3)` | Multiplies every noise probability (`prob`, `pauli_probs` entries, the non-identity part of `prob_dist`) by `p / p0` |
| 8.3 | `load_example`, `list_examples`, `example_path` | no | partial | has | `sdim.examples.load_example`, `list_examples`, `example_path`, `example_stages` | sdim's own circuits (magic state verification, an encoded magic state, a surface memory with a T layer) and their Clifford twins, at any prime q. Not copies of xtim's |
| 8.4 | Merging: rotations that commute only after folding, and same-axis pairs that multiply to a Clifford (`T; H; T; T` accepted) | yes | missing | | | sdim tests commutation pairwise on the gates as written and refuses `T; H; T; T_INV` (MAGIC.md 8, 15.3) |
| 8.5 | The simulable class: one commuting layer of pi/8 rotations after folding, χ = 2^rank | yes | partial | | `sdim.magic.analyze` | Odd q, T gates only |
| 8.6 | Named refusals: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`, `LAW_LIMITATION_*`, `XtimDemError`, `XtimXdemError`, ... | yes | partial | | `MagicCircuitError` (`UNSUPPORTED_DIMENSION`, `NONCOMMUTING_T_GATES`, `NONDETERMINISTIC_DETECTOR`) | |

## 9. Command line

| # | xtim | gating | before | now | sdim name | qudit definition and notes |
|---|---|---|---|---|---|---|
| 9.1 | `python -m xtim detect --in C.stim --shots N [--seed] [--out] [--out_format 01\|b8\|dets\|r8] [--obs_out]` | no | missing | has | `python -m sdim detect --in C [--stim] [--dimension Q] --shots N [--seed] [--out] [--out_format 01\|b8\|dets\|r8\|txt] [--obs_out]` | At q = 2 the 01, b8, dets and r8 files equal Stim's `write_shot_data_file` byte for byte. At q > 2 the residues are written as text |
| 9.2 | `python -m xtim analyze_errors --in C.stim [--out] [--no-expectations] [--clifford-cutoff T\|inf] [--erasure]` | no | missing | has | `python -m sdim analyze_errors --in C [--dimension Q] [--out F] [--clifford-cutoff T\|inf] [--erasure] [--format dem\|xdem\|qxdem]` | Writes `sdim.magic.detector_error_model_text`: Stim's DEM text at q = 2 (equal to xtim's `analyze_errors` output up to rounding in the last digit, checked live), sdim's DEM syntax at q > 2. `--format xdem` writes xtim's extended file (q = 2), `--format qxdem` sdim's exact model at every q. sdim has no `--no-expectations`, since its DEM has no expectation columns. Exit codes as xtim's (row 9.3) |
| 9.3 | Exit codes 0, 1, 2 (parse), 3 (reject), 4 (no DEM) | no | missing | has | `python -m sdim` exit codes | 0 success, 1 other error, 2 parse error, 3 circuit refused, 4 no detector error model, as xtim |

## 10. Known gaps from sdim's own documents

These were listed before the inventory, in `docs/t-gates.md` ("Not covered") and in the "T gates" section of
`benchmarks/COMPARISON.md`. Each one is a row above:

| Gap | Rows |
|---|---|
| T gates at q = 2 | 1.1, 3.1, 6.1, 7.2 |
| `CS`, `CS_DAG`, `CCZ`, `CH`, `TPP`, `TPP_DAG` | 1.2 to 1.5, 5.8 |
| Merging of rotations | 8.4 |
| Clifford corrections before the readout (`"optimal"`, `"r2b"`) | 7.3, 7.4, 7.7 |
| A decoder in the loop (`score`, `infidelity`) | 7.5, 7.6 |
| Pattern lines for faults with a Clifford residue, `clifford_cutoff`, `erasure` | 5.3, 5.4 |
| Paulis controlled by measurement results with T gates | 1.7, 5.7 |
| xtim's xdem text at q = 2 | 6.1 |
