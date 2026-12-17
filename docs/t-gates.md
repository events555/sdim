# Non-Clifford circuits: qudit T gates

Part of the [sdim documentation](../README.md).

sdim samples noisy qudit Clifford+T circuits exactly at every prime q below 2**31, q = 2 and q = 3 included, for the class of circuits below. `sdim.magic` builds the extended detector error model of I. H. Kim ("Extended detector error model", arXiv 2612.09313, and its qubit implementation [xtim](https://github.com/ikim-quantum/xtim)) for qudits. The theory, with its proofs and the tests that check every formula against a statevector at q = 2, 3, 5 and 7 (and against xtim at q = 2), is in [`sdim/tableau/MAGIC.md`](https://github.com/events555/sdim/blob/main/sdim/tableau/MAGIC.md). Nothing in `sdim.magic` costs time or memory in q: phases are integers mod q (mod 9 at q = 3, mod 8 at q = 2), laws are found by elimination over F_q, and no q x q matrix and no loop over residues is built. The steps are:

1. `analyze(circuit)` checks that the circuit is in the accepted class and returns its sparse model.
2. `model(circuit)` adds the fault table of the noise gates.
3. `compile_sampler(circuit)` samples detectors and observables exactly.
4. `to_dem(circuit)` exports the model, and its `to_generator_lines(approximate=True)` is the first-order model that decoders read.
5. `compile_corrector(dem)` corrects a decoder's prediction with the exact law after decoding.

shepherd runs such circuits as tasks (see [Circuits with T gates](shepherd.md#circuits-with-t-gates)).

## The T gate

`T` and `T_INV` (alias `T_DAG`) are diagonal: `T = diag(1, xi, xi^-1)` with `xi = exp(2 pi i / 9)` at q = 3, and `T = diag(w^(k^3 / 6))` with `w = exp(2 pi i / q)` and 1/6 taken mod q for q >= 5. So T**3 = Z at q = 3 and T**q = 1 for q >= 5. For q >= 5 this is the third-level gate of Howard and Vala (Phys. Rev. A 86, 022316, equation (24)) with gamma' = 1, up to a diagonal Clifford and a global phase. At q = 3 it is their example (0, 1, 8) of equation (28), in units of 2 pi / 9. The other form found for qutrits, `diag(xi, 1, xi^-1)`, is `X T^dag X^dag`. `sdim.gatedata.t_phase_exponent` gives the phases as exact integers. `circuit_io` reads and writes T gates, and `circuit_to_cirq_circuit` exports them to Cirq.

## Gates beyond T

sdim has the gates of xtim beyond `T` at every prime q, q = 2 included. They are defined in section 16.2 of [`sdim/tableau/MAGIC.md`](https://github.com/events555/sdim/blob/main/sdim/tableau/MAGIC.md), and each one reduces to xtim's gate at q = 2. Here `P` is sdim's phase gate, `diag(w^(k (k - 1) / 2))` at odd q and `S = diag(1, i)` at q = 2, and a Pauli product is in Weyl form, `W(x, z) = w^(x z / 2) X^x Z^z` (`i^(x z) X^x Z^z` at q = 2, so `Y = i X Z`).

| Gate | Definition | `add_gate` | Circuit file |
|---|---|---|---|
| `T`, `T_INV` (alias `T_DAG`) | the qudit T gate, and `diag(1, exp(i pi / 4))` at q = 2 | `add_gate("T", q)` | `T 0` |
| `CS`, `CS_INV` (alias `CS_DAG`) | `CS |j, k> = |j> P^j |k>`: `diag(1, 1, 1, i)` at q = 2 | `add_gate("CS", c, t)` | `CS 0 1` |
| `CCZ` | `CCZ |a, b, c> = w^(a b c) |a, b, c>` | `add_gate("CCZ", [a, b, c])`, 3 k qudits for k gates, or `qudits=(a, b, c)` | `CCZ 0 1 2` |
| `CH` | `T_Y CZ T_Y^-1` with `T_Y` the T gate about `Y = W(1, 1)` on the target: the controlled Hadamard at q = 2 | `add_gate("CH", c, t)` | `CH 0 1` |
| `TPP`, `TPP_INV` (alias `TPP_DAG`) | the T gate about a Pauli product P: `sum_j t(j) Pi_j` with `Pi_j` the projector on `P = w^j`. `TPP Z0` is `T 0` | `add_gate("TPP", "X0*Y1*Z2")` or `pauli=` | `TPP X0*Y1*Z2` |
| `SPP`, `SPP_INV` (alias `SPP_DAG`) | the P gate about a Pauli product, a Clifford gate: Stim's `SPP` at q = 2 | `add_gate("SPP", "X0*Z1")` | `SPP X0*Z1` |
| Pauli controlled by a record (`FEEDBACK`) | `X^m` on q for `CNOT`, `X^-m` for `CNOT_INV`, `Z^m` for `CZ`, `Z^-m` for `CZ_INV`, `W(1, 1)^m` for `CY`, with m the recorded value | `add_gate("CNOT", "rec[-1]", q)` | `CNOT rec[-1] 3` |

A Pauli product is written as Stim writes the targets of `SPP`: factors joined by `*`, each `X`, `Y` or `Z`, the qudit, and an optional power, such as `X0^2*Z3^-1`. A power is taken mod q. A qudit takes one factor, except that at odd q it may take one `X` and one `Z` factor (`X0*Z0^2` is the label (1, 2) on qudit 0). At q = 2 a `!` before a factor negates the product, as in Stim. `sdim.gatedata.parse_pauli_product` reads a product, and the gate stores its canonical text in `params["pauli"]`. A record `rec[k]` counts from the first record for k >= 0 and back from the gate for k < 0, as in a `DETECTOR` expression.

```python
from sdim import Circuit

circuit = Circuit(3, 5)
circuit.add_gate("H", [0, 1, 2])
circuit.add_gate("CCZ", [0, 1, 2])
circuit.add_gate("CS", 0, 1)
circuit.add_gate("TPP", "X0*Y1*Z2^-1")
circuit.add_gate("M", 0)
circuit.add_gate("CNOT", "rec[-1]", 2)           # X^m on qudit 2, m the outcome of M 0
print(circuit.operations[-1].params)             # {'rec': -1, 'pauli': 'X'}
```

`sdim.unitary` has their matrices (`generate_cs_matrix`, `generate_ccz_matrix`, `generate_ch_matrix`, `generate_pauli_rotation_matrix`), `circuit_to_cirq_circuit` exports all but the Paulis controlled by records, and `str(Circuit)` writes the qudits of `CCZ`, `TPP` and `SPP` and the record of a Pauli controlled by one. The stabilizer simulators and `sdim.dem` refuse every one of them, `SPP` and the Paulis controlled by records included, and point to `sdim.magic`.

`sdim.magic` runs `CS`, `CS_INV`, `CCZ`, `CH`, `TPP`, `TPP_INV`, `SPP` and `SPP_INV` as products of sdim Clifford gates and weighted T gates on single qudits (`sdim/_magic_gates.py`, section 16.3 of `MAGIC.md`), so a circuit with them is accepted under the same two conditions as a circuit with T gates. A rotation `T^w` of weight w is stored with its axis: `MagicAnalysis.axis_sign` holds w as a signed residue (mod 8 at q = 2, mod 9 at q = 3, mod q otherwise), so `T` and `T_INV` keep +1 and -1, and the text form of `MagicDetectorErrorModel` writes an axis of another weight as `T^<w>` (format qxdem v3). `CCZ` is seven rotations of weight +-1 (+-2 at q = 3) on the sums of its qudits, and `CS` three rotations of weight +-1/2 and -1 (1, 1 and -2 at q = 3):

```python
from sdim import Circuit
from sdim.magic import analyze

circuit = Circuit(2, 5)
circuit.add_gate("H", [0, 1])
circuit.add_gate("CS", 0, 1)
circuit.add_gate("CS_INV", 0, 1)
circuit.add_gate("H_INV", [0, 1])
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[0]")
circuit.add_gate("DETECTOR", expr="rec[1]")
analysis = analyze(circuit)
print(analysis.axis_sign.tolist())               # [-2, -2, -1, 1, 2, 2]: 1/2 = 3 = -2 mod 5
```

`OUTPUT_QUBITS` (`add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])`) and `DECISION` (`add_gate("DECISION", index=0, rec=-1)`) are annotations that every simulator skips, like `TICK`.

## Which circuits are accepted

A circuit is accepted when all of the following hold:

- q is a prime below 2**31. At q = 2 the T gate is diag(1, e^{iπ/4}) and phases are kept mod 8 (section 19 of `MAGIC.md`).
- Its gates are sdim's Clifford gates, `T`, `T_INV`, `M`, `M_X`, `RESET`, and the noise gates `N1` and `N2` with every channel that `sdim.dem` compiles. A measured qudit can be used again, with or without a `RESET`. Paulis controlled by measurement records are accepted (see [Paulis controlled by measurements](#paulis-controlled-by-measurements)).
- Its detectors and observables are linear in the measurement records, as `sdim.dem` requires.
- The T gates commute. The axis of a `T` or `T_INV` gate is the Z of its qudit pushed forward through the later Clifford gates, and the axes of every pair of T gates must commute. When they do not, gates about one axis are merged first, as in xtim (see [Merged rotations](#merged-rotations)), and the test runs on what is left.
- Every detector and observable is deterministic without noise. The test is on the circuit with its T gates (conditions (D1) and (D2) of section 7 of `MAGIC.md`). A detector whose noiseless value is a non-zero constant is accepted, and its samples are shifts from that value like every sdim sample. Removing the T gates and asking `sdim.dem` is not the same test: an accepted circuit can fail it.

At a prime q, a circuit with no T gate is accepted exactly when `sdim.dem` accepts it, and its model is the one of `DetectorErrorModel.from_circuit`. For an accepted circuit, every finite set of Pauli faults gives detectors and observables whose joint law is uniform on a coset, an offset plus a coin space over F_q (Theorem of section 8 of `MAGIC.md`). That is what makes the sampler exact. Without commuting axes this fails: the tests hold a circuit with deterministic detectors and non-commuting axes in which some fault sets give a law that is not uniform on a coset.

## What is refused

Every refusal is a `ValueError` (`MagicCircuitError` is a subclass whose message starts with its name, also in `err.code`). Most are raised when a model, sampler or task is built, before anything is sampled; a mismatch between a decoder's lines and the model is found only when the lines are read (`read_lines`).

| Where | Refused | Error |
|---|---|---|
| `Circuit.add_gate`, circuit files | `T`, `T_INV` or any gate of [Gates beyond T](#gates-beyond-t) at composite q: sdim has no T gate there | `ValueError` |
| `Program` (tableau and Pauli frame simulators), `sdim.dem`, `sdim.dem_legacy` | any circuit with `T`, `T_INV` or a gate of [Gates beyond T](#gates-beyond-t), `SPP` and the Paulis controlled by records included, before any other work. The message names the gate and its instruction and points to `sdim.magic` | `ValueError` |
| `sdim.magic` | q = 2 (the qubit law is not in `sdim.magic` yet) or composite q (only a circuit without T gates gets this far, since `add_gate` refuses T there), or q >= 2**31 (not reachable through `Circuit`, which refuses that dimension first) | `MagicCircuitError` `UNSUPPORTED_DIMENSION` |
| `sdim.magic` | a gate of [Gates beyond T](#gates-beyond-t) that `sdim.magic` has no decomposition for yet. `err.gates` holds its instruction index | `MagicCircuitError` `UNSUPPORTED_GATE` |
| `sdim.magic` | two T gates whose axes do not commute after merging. The message names both gates, and `err.gates` holds their instruction indices. `T; H; T` on one qudit is refused, and so is `T; H; T; T` at q >= 5, where `T T` is not a Clifford gate | `MagicCircuitError` `NONCOMMUTING_T_GATES` |
| `sdim.magic` | two gates about one axis that would merge, and make the axes commute, but a noise gate between them can fire a fault that does not commute with their axis. `err.gates` holds the two gates and `err.noise_gates` the noise gate | `MagicCircuitError` `FAULT_BETWEEN_MERGED_GATES` |
| `sdim.magic` | detectors or observables that are random without noise. The message names them (`D0`, `L1`, ...), and `err.targets` holds every one | `MagicCircuitError` `NONDETERMINISTIC_DETECTOR` |
| `sdim.magic.model`, `to_dem`, `compile_sampler` | a noise gate that `sdim.dem` refuses, for example a `pauli_probs` channel of class keys with no exact split into independent mechanisms (`analyze` also refuses an `N2` on one qudit twice) | `ValueError` |
| `to_generator_lines()` | a model with table mechanisms (`pauli_probs` with Pauli keys, or `prob_dist`) unless `approximate=True` | `ValueError` |
| `compile_corrector(dem, lines=...)` | first-order lines of a model of another dimension or size | `ValueError` |
| `ExactCorrector.read_lines` | lines of the right sizes that do not belong to the model: a line that is not in the span of the outcomes of its mechanism | `ValueError` |
| shepherd `collect` | `sampling="fault_count"` for a task with T gates: the exact sampler draws no shots of a fixed fault count | `ValueError` |
| shepherd `collect` | a decoder that reads the fired mechanisms of each shot (`needs_fired`, the `genie`) for a task with T gates: the exact sampler reports none | `ValueError` |
| `shepherd.debug.failed_shots` | a task with T gates, for the same reason | `ValueError` |
| shepherd `Task` | `correction` other than `"first_order"` or `"exact"`, and `correction="exact"` for a circuit without T gates, whose first-order prediction is already exact | `ValueError` |
| shepherd `collect` and worker | `correction="exact"` with a decoder that does not name the lines of its correction: every registered decoder but `union_find` and `pymatching` (`none`, `pymatching_keppens`, ...), or a custom decoder without `decode_shots_with_lines` | `ValueError` |
| shepherd `Task.dem()` | a circuit with T gates outside the accepted class, with the error of `sdim.magic` | `MagicCircuitError` |

```python
from sdim import Circuit
from sdim.magic import MagicCircuitError, analyze

refused = Circuit(1, 5)
for gate in ["T", "H", "T", "M"]:            # the axes Z and X do not commute
    refused.add_gate(gate, 0)
refused.add_gate("DETECTOR", expr="rec[0]")
try:
    analyze(refused)
except MagicCircuitError as err:
    print(err.code, err.gates, err.twirl_class)   # NONCOMMUTING_T_GATES (0, 2) OUTSIDE_T_DEPTH_1
```

`err.twirl_class` is the class under which xtim refuses the same circuit at q = 2. The classes of xtim's `XtimTwirlRefusal` map to sdim as follows:

| xtim `twirl_class` | What xtim refuses | sdim |
|---|---|---|
| `OUTSIDE_T_DEPTH_1` | axes that do not commute after merging without faults | refused, `NONCOMMUTING_T_GATES` |
| `NONCOMMUTING_MAGIC` | axes that would commute after merging, but a fault between two gates about one axis does not commute with it | refused, `FAULT_BETWEEN_MERGED_GATES` |
| `LAW_LIMITATION_PROPAGATION` | circuits that the merge rule accepts, where xtim's gate-by-gate table meets a fault before two gates merge | accepted: the law is exact there (section 17.4 of `MAGIC.md`) |
| `LAW_LIMITATION_CARRIED_AXIS` | carried producer states (`compile_twirl_sampler_from_ideal_state`) | sdim has no carried states |
| `EXPECTATIONS_NOT_SERVED`, `RAW_RECORDS_NOT_SERVED` | `sample(return_expectations=True)`, `sample(return_measurements=True)` | `MagicSampler.sample` returns detectors and observables only |

xtim's twirl sampler samples a detector that is random without noise as a gauge detector, and its `detector_error_model()` refuses it (`XtimDemError`). sdim refuses it in every function of `sdim.magic` (`NONDETERMINISTIC_DETECTOR`, `err.twirl_class` is None).

Not covered, so not offered: the law at q = 2 (sdim has the qubit gates of [Gates beyond T](#gates-beyond-t), but `sdim.magic` refuses q = 2), and corrections that apply a Clifford gate before the readout (xtim's `"optimal"` and `"r2b"` rules, section 14.6 of `MAGIC.md`). shepherd samples tasks with T gates in dense batches, since the exact sampler has no sparse output.

## Merged rotations

A circuit whose T gates fail the commutation test as written is merged first, by the rule of xtim's static fixed-axis merge (section 17 of `MAGIC.md`), as follows:

1. Two gates link when their axes are the same Pauli up to a phase, no gate between them has an axis that fails to commute with theirs, and no noise gate between them can fire a fault that fails to commute with it. A chain of links is a run.
2. A run whose gates multiply to a Clifford gate becomes that gate, on the qudit of its first gate and in its place: `T T_INV = 1` at every q, `T^3 = Z` at q = 3, and a diagonal Clifford `P^a Z^b` when the axes of the run differ by a phase, as in `T; X; T_INV`. The axes of the earlier gates are pushed through it again.
3. Steps 1 and 2 repeat until the axes commute or no run is left to merge.

The gates of a run need not be next to each other or on one qudit: `T 0; SWAP 0 1; T_INV 1` is a run. A circuit whose gates commute as written is not merged, so its model and its samples are what they were before merging existed. `analysis.merged_gates` lists the runs that became Clifford gates, by instruction index.

Merging is exact for every fault set. A fault before or after a run meets it as one Clifford gate. A fault between two gates of a run commutes with their axis, so it can be moved past them. A fault that does not commute with the axis would give a law that is not uniform on a coset (section 15.3 of `MAGIC.md`), so its noise gate keeps the two gates apart. When that leaves axes that do not commute, the circuit is refused with `FAULT_BETWEEN_MERGED_GATES`. A channel that fires only `Z` faults between two gates about a Z axis keeps nothing apart.

```python
circuit = Circuit(1, 5)
for gate in ["H", "T", "H", "T", "T_INV", "H_INV", "T_INV", "H_INV", "M"]:
    circuit.add_gate(gate, 0)
circuit.add_gate("DETECTOR", expr="rec[0]")
analysis = analyze(circuit)
print(analysis.merged_gates, analysis.num_axes)   # ((3, 4),) 2

noisy = Circuit(1, 5)
for gate in ["H", "T", "H", "T"]:
    noisy.add_gate(gate, 0)
noisy.add_gate("N1", 0, prob=0.01)                 # X and Z faults between the gates 3 and 5
for gate in ["T_INV", "H_INV", "T_INV", "H_INV", "M"]:
    noisy.add_gate(gate, 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
try:
    analyze(noisy)
except MagicCircuitError as err:
    print(err.code, err.gates, err.noise_gates)   # FAULT_BETWEEN_MERGED_GATES (3, 5) (4,)
```

## Paulis controlled by measurements

`circuit.add_gate("CNOT", "rec[-1]", q)` applies `X^m` to qudit `q`, where `m` is the value of the latest record in Z_q. `CNOT_INV` applies `X^-m`, `CZ` and `CZ_INV` apply `Z^m` and `Z^-m`, and `CY` applies the Weyl operator of `(m, m)`, which is `Y = iXZ` at q = 2. The record is written as in a `DETECTOR` expression: `rec[-k]` counts back from the records before the gate and `rec[k]` with k >= 0 is record k. At q = 2 these are Stim's `CX rec[-1] q`, `CZ rec[-1] q` and `CY rec[-1] q`, as xtim reads them.

`sdim.magic` follows such a Pauli exactly, with or without T gates in the circuit, and also when the Pauli reaches a T gate (section 18 of `MAGIC.md`). In the deferred form of the circuit the record is a qudit of its own and the feedback is a coherent `CNOT` or `CZ` from it, as xtim makes feedback that reaches a non-Clifford gate coherent. The backward sweep reads it as a change of which records each detector, observable and T-gate axis reads, so it costs what a two-qudit gate costs, and nothing depends on q. `Program` and `sdim.dem` refuse these gates and point to `sdim.magic`.

```python
reset = Circuit(1, 5)
reset.add_gate("H", 0)
reset.add_gate("M", 0)                       # a random record m
reset.add_gate("CNOT_INV", "rec[-1]", 0)     # X^-m: back to |0>
reset.add_gate("N1", 0, prob=0.01)
reset.add_gate("T", 0)
reset.add_gate("M", 0)
reset.add_gate("DETECTOR", expr="rec[1]")
print(analyze(reset).reference.tolist())     # [0]
```

## The analysis

`sdim.magic.analyze` is the first step. It takes no part of the noise gates into the analysis, and only refuses an `N2` that acts on one qudit twice:

```python
from sdim import Circuit
from sdim.magic import analyze

circuit = Circuit(2, 3)
circuit.add_gate("H", [0, 1])
circuit.add_gate("T", 0)
circuit.add_gate("T_INV", 0)
circuit.add_gate("CNOT", 1, 0)
circuit.add_gate("T", 0)
circuit.add_gate("M_X", 1)
circuit.add_gate("T_INV", 0)
circuit.add_gate("M_X", 0)
circuit.add_gate("DETECTOR", expr="rec[0]")
circuit.add_gate("DETECTOR", expr="rec[1]")

analysis = analyze(circuit)
print(analysis.num_axes, analysis.reference.tolist())  # 4 [0, 0]
```

The result holds the sparse objects of the note. The analysis costs the same at q = 3 and at q = 2147483629 and grows linearly with the circuit when detectors compare consecutive rounds (2.5 million gates in 16 s, 13 s of it compiling the detector expressions). With detectors that read a single round, the sweep costs the (detector, gate) pairs that meet, about d**3 for a memory, as the DEM build of `sdim.dem` does.

## The model of a noisy circuit

`sdim.magic.model(circuit)` reads the noise gates. It returns a `MagicModel` with the analysis, a sparse fault table and the mechanisms of the noise gates, held as flat arrays. Each row of the table is a unit fault with its shift `f` of the detectors and observables, as in `sdim.dem`, and its shift `tau` of the axes of the later T gates. `N1` and `N2` are read by the parser of `sdim.dem`, with every channel it supports, and a circuit without T gates gives exactly the mechanisms of `DetectorErrorModel.from_circuit`. `model.law(faults)` and `analysis.law(F, T)` give the exact law of a set of fired faults as an offset and a basis of the coin space over F_q:

```python
from sdim import Circuit
from sdim.magic import model

noisy = Circuit(2, 3)
noisy.add_gate("H", [0, 1])
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)  # X and Z faults between the two T gates
noisy.add_gate("T_INV", 0)
noisy.add_gate("CNOT", 1, 0)
noisy.add_gate("T", 0)
noisy.add_gate("M_X", 1)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
noisy.add_gate("DETECTOR", expr="rec[1]")

m = model(noisy)
x, z = m.rows(0)                 # the two generators of the one mechanism
print(m.f(x), m.tau(x))          # {} {1: 1, 2: 1, 3: 1}: the X fault rotates three later axes
print(m.f(z), m.tau(z))          # {0: 2, 1: 1} {}: the Z fault is a plain shift
print(m.law([(0, (1, 0))]))      # CosetLaw(offset={}, basis=[{0: 1, 1: 2}]): a fair three-sided coin
```

A fault that rotates an axis leaves a law whose offset is quadratic in its coefficient, plus a uniform coin, so it is not one "offset plus subgroup" mechanism of `sdim.dem`. A fault that only acts on a freshly prepared qudit, or on the eigenstate that a measurement left, changes nothing although its row is not zero. The model leaves such rows out (see `MagicModel`).

## Sampling

`sdim.magic.compile_sampler(circuit, seed=...)` samples the detectors and observables of such a circuit exactly, as shifts from their noiseless values like every sdim sampler:

```python
from sdim import Circuit
from sdim.magic import compile_sampler

noisy = Circuit(1, 3)
noisy.add_gate("H", 0)
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
sampler = compile_sampler(noisy, seed=5, dtype="auto")
detectors, observables = sampler.sample(100_000)
```

`postselect=` keeps the shots in which every listed detector is 0, as for `CompiledDemSampler.sample`, and returns the number of discarded shots as well. The shot count is the number of attempted shots, and the kept rows are the rows of the call without the mask, in order:

```python
from sdim import Circuit
from sdim.magic import compile_sampler

noisy = Circuit(1, 3)
noisy.add_gate("H", 0)
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
sampler = compile_sampler(noisy, seed=5, dtype="auto")
detectors, observables, discarded = sampler.sample(100_000, postselect=range(sampler.num_detectors))
```

The notebook [`examples/magic_state_verification.ipynb`](https://github.com/events555/sdim/blob/main/examples/magic_state_verification.ipynb) checks a noisy magic state several times and post-selects it through shepherd at q = 3, 5 and 2147483629, and times the sampler as the circuit grows.

The faults of a shot come from the walk of `sdim.dem`'s compiled sampler, with the same seeding by blocks of 256 shots, so the rows do not depend on the number of threads, and on a circuit whose faults rotate no T gate's axis the rows are those of `CompiledDemSampler` for the same seed. A shot adds the rows `f` of its faults and their rows `tau`. If a summed `tau` is not zero, the shot draws a uniform coin for each gauge column it reads and adds the rotation term of section 6.4 of `sdim/tableau/MAGIC.md`. The model keeps the axes in chain form (section 15 of the note): the T gates of one qudit form a chain, the rows store the differences between consecutive gates, and a `T` and the `T_INV` that undoes it cost nothing unless a fault falls between them. So a shot costs its fired faults and the terms of their law, each term reading one row `img` and one gauge row at most one entry longer than the per-axis row of its gates, the size of the model is linear in the rounds of T gates on a qudit that is checked many times, and nothing depends on q. `MagicModel.tau(r)` and `MagicAnalysis.kappa(g)` return the rows per axis.

## Export and the first-order decoder model

`sdim.magic.to_dem(noisy)` (or `model.to_dem()`) exports the mechanisms exactly as a `MagicDetectorErrorModel`: the fault table with its rows `f` and `tau`, and the sign, phase, `img`, `kappa` and chain parent of every T gate's axis. It samples and gives laws as the model does, and its text form (`str`, `from_text`, `write_to_file`, `read_from_file`) reads back to an equal object. A model with chain parents writes them as `parent=A<h>` (format qxdem v2), and a model without them writes qxdem v1. Its `to_generator_lines(approximate=True)` is the first-order decoder model, a `GeneratorLineModel` that shepherd's decoders take as they take any detector error model. Each mechanism becomes the lines of a basis of the smallest span of the outcomes of its faults. The lines contain the support of the exact law and do not keep the law, whose offset is quadratic in the fault (section 6.6 of `sdim/tableau/MAGIC.md`). A circuit without T gates gets the lines of `sdim.dem`. Sampling always uses the exact form:

```python
from sdim import Circuit
from sdim.magic import MagicDetectorErrorModel, to_dem

noisy = Circuit(1, 3)
noisy.add_gate("H", 0)
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
dem = to_dem(noisy)
assert MagicDetectorErrorModel.from_text(str(dem)) == dem   # write_to_file / read_from_file use this text
lines = dem.to_generator_lines(approximate=True)             # the input of a decoder
```

## Exact correction after decoding

A decoder compiled on these lines ignores how the lines of a rotating fault are tied together. `sdim.magic.compile_corrector(dem)` adds the second step of xtim's decoding (section 14 of `sdim/tableau/MAGIC.md`). The lines that the decoder fired are read as faults of the exact model, the hypothesis. Given the hypothesis and the syndrome, the observables are uniform on a coset, and the prediction is a point of that coset, so it has the largest probability given those faults and the syndrome:

- `lossy` marks shots whose readout the hypothesis and the syndrome do not determine. Every point of the coset is then equally likely, and the point whose difference from a reference prediction is lexicographically least, observable 0 first, is returned. The reference is `first_order`, the decoder's own prediction, when it is given, so the decoder's prediction is kept whenever it is in the coset.
- `outside` marks shots whose syndrome the hypothesis cannot produce. The reference prediction is kept there.
- Without T gates, and on every shot whose hypothesis rotates no axis that reaches a detector or observable, the result is the decoder's prediction, unless the reading drops a part of a fired line (along the quadratic or coin directions B and w of section 14.4 of `MAGIC.md`) that touches an observable. That did not happen on any shot measured.

shepherd's `union_find` and `pymatching` decoders return their lines with `decode_shots_with_lines`:

```python
from sdim import Circuit
from sdim.magic import compile_corrector, to_dem
from shepherd.decoders.union_find import QuditUnionFindDecoder

noisy = Circuit(1, 3)
noisy.add_gate("H", 0)
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
dem = to_dem(noisy)
corrector = compile_corrector(dem)
decoder = QuditUnionFindDecoder().compile_decoder_for_dem(corrector.lines)
det, obs = dem.sample(1000, seed=1)
predictions, shot_ptr, line, power = decoder.decode_shots_with_lines(det)
result = corrector.correct(det, corrector.read_lines(shot_ptr, line, power), first_order=predictions)
print(result.predictions.shape, result.lossy.shape, result.outside.shape)  # (1000, 0) (1000,) (1000,)
```

`sdim.magic.exact_correction(dem, syndromes, hypothesis)` is the one-call form for a `Hypothesis` built by hand, and shepherd's `Task(circuit, decoder, correction="exact")` runs the same steps in its workers.

What it measured: the exact correction has not beaten first-order decoding on any circuit measured so far. It never changed a prediction there (`benchmarks/README.md`, "Exact correction after decoding"):

- On the surface memory with a T layer, at d = 3 and 5, q = 3, 5 and 7 and p = 0.005, with union-find and with matching (100,000 exact samples each), the logical error rates with and without it are equal, and no shot was lossy or outside. Every rotating fault of that circuit has a law that depends only on the square of its coefficient, so no fired line reads as one, and the hypotheses hold Clifford faults only.
- On one copy of the magic state verification protocol at p = 0.01 (50,000 shots at q = 3, 5 and 7), the hypothesis holds one rotating fault on 7.4% to 9.1% of the shots, and never two, and both decoders still predict exactly as first order. A single rotating fault has, on the circuits measured here, an offset equal to its first-order shift, so there a change needs two read faults on a common axis. Other circuits differ: on some random circuits of the tests one read fault already has a determined law whose observable part is not its first-order shift (section 14.4 of `MAGIC.md`). Union-find and matching explain a syndrome with as few lines as they can and do not name such pairs: on the 458 syndromes of pairs at q = 3 whose exact prediction differs from first order, neither named a rotating fault, while the exact correction of the true pair would have changed the prediction on about half of them.

So exact correction is only as good as the decoder's hypothesis. It is exact and cheap. On the d = 7 surface memory it costs about 0.4 us plus 0.09 us per fired row per shot at both q = 3 and q = 2147483629, 1.3% to 31% on top of union-find decoding, the larger figure at the lowest noise. Where coins survive and the elimination runs (64 copies of the magic state protocol) it costs about 0.8 us plus 0.3 us per row. No search over hypotheses and no Clifford correction is made (section 14.6 of `MAGIC.md`).
