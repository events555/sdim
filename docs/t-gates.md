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

### CH, TPP and SPP in sdim.magic

Sections 16.4 to 16.6 of `MAGIC.md` give the decompositions of these gates, their proofs at q = 2, q = 3 and q >= 5, the axes each gate adds, and the error a fault leaves when it crosses a `CH`.

- `CH c t` is two rotations on its target: a `T_INV` (rotation 1) and a `T` (rotation 2) around the `CZ`, in the list `S_Z(1)^dag, H, T_INV, H_INV, CZ, H, T, H_INV, S_Z(1)` with `S_Z(1) = diag(w^(k^2 / 2))`. That is 9 gates at q = 2, where the list is xtim's, 11 at q = 3 and 15 at q >= 5, exact with no global phase. Right after the `CH` the axes of the two rotations are `Z_c Y_t` and `Y_t`. So a magic state fed into a `CH` must have an axis that commutes with `Y` on the target, as xtim requires: prepare it with `TPP Y0` (or `H`, `T`, `H_INV`, `S_Z(1)`), not with a bare `T`.
- `TPP P` is one rotation, whose axis at the gate is the product `P` itself: a basis change onto the qudit of the first factor, a `CNOT` ladder, `T` there, and the ladder undone. At q = 2 this is xtim's ladder gate for gate, and a negated product (`TPP !X0*Y1`) is `TPP_INV` of the product up to a global phase, as xtim parses it. The list is linear in the number of factors and does not grow with q. The product is the Weyl operator of the summed label, not the operator product of its factors: `X0*Z0` and `Z0*X0` both read as `W(1, 1) = w^(1/2) X Z`. The gate depends on the scalar of the product, since the scalar relabels its eigenspaces, so `TPP X0*Z0` is the T gate about `w^(1/2) X Z` and not about `X Z`.
- `SPP P` is the same list with `P` in place of `T`. It is Clifford and adds no axis.

No noise gate sits inside these lists, so a fault acts before or after the whole gate. A fault that crosses a `CH` leaves a Clifford error on the control and the target (rotations about its two axes), not a Pauli. `sdim.magic` treats it like any fault that rotates an axis: the law is exact, the sampler draws it, and `to_dem` exports it with its first-order lines. The commutation test refuses a `CH` or `TPP` whose axis does not commute with another rotation and names the gate.

```python
from sdim import Circuit
from sdim.magic import MagicCircuitError, analyze, compile_sampler

# Three CH checks of a qudit prepared in T_Y |0> = TPP Y0 |0>: the qudit form of xtim's ch_cultivation.
circuit = Circuit(4, 5)
circuit.add_gate("TPP", "Y0")
for check in (1, 2, 3):
    circuit.add_gate("H", check)
    circuit.add_gate("N1", [0, check], prob=0.001)
    circuit.add_gate("CH", check, 0)
    circuit.add_gate("M_X", check)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
print(analyze(circuit).axis_sign.tolist())       # [1, -1, 1, -1, 1, -1, 1]: TPP, then 2 rotations per CH
detectors, observables = compile_sampler(circuit, seed=7).sample(100_000)

refused = Circuit(2, 5)
refused.add_gate("H", 0)
refused.add_gate("T", 0)                         # axis Z on the target, which does not commute with Y
refused.add_gate("H", 1)
refused.add_gate("CH", 1, 0)
refused.add_gate("M_X", 1)
refused.add_gate("DETECTOR", expr="rec[0]")
try:
    analyze(refused)
except MagicCircuitError as err:
    print(err.code, err.gates)                   # NONCOMMUTING_T_GATES (1, 3): the T and the CH
```

The prep `T` and rotation 1 of the first `CH` have the same axis and opposite signs, and so do rotation 2 of each `CH` and rotation 1 of the next. So the chain form of section 15 of `MAGIC.md` keeps the model linear in the number of checks, and noise on the target between two checks is exact without merging any gates. Two `CH` gates on one target with noise between them are accepted in the same way. xtim's documentation lists that case under `NONCOMMUTING_MAGIC`, a limit of its merging of same-axis gates, but xtim 4.4.0 accepted every such circuit tested, and its law of one of them agrees with sdim's. xtim's laws of such circuits at q = 2, and of circuits with `TPP` and `SPP`, are stored in `tests/testdata/xtim/ch_tpp.json` and checked against the statevector and against `sdim.magic` in `tests/test_magic_ch_tpp.py`.

`OUTPUT_QUBITS` (`add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])`) and `DECISION` (`add_gate("DECISION", index=0, rec=-1)`) are annotations that every simulator skips, like `TICK`.

## Which circuits are accepted

A circuit is accepted when all of the following hold:

- q is a prime below 2**31. At q = 2 the T gate is diag(1, e^{iπ/4}) and phases are kept mod 8 (section 19 of `MAGIC.md`).
- Its gates are sdim's Clifford gates, `T`, `T_INV`, `M`, `M_X`, `RESET`, and the noise gates `N1` and `N2` with every channel that `sdim.dem` compiles. A measured qudit can be used again, with or without a `RESET`. There is no feedback.
- Its detectors and observables are linear in the measurement records, as `sdim.dem` requires.
- The T gates commute. The axis of a `T` or `T_INV` gate is the Z of its qudit pushed forward through the later Clifford gates, and the axes of every pair of T gates must commute. The test is pairwise on the gates as written.
- Every detector and observable is deterministic without noise. The test is on the circuit with its T gates (conditions (D1) and (D2) of section 7 of `MAGIC.md`). A detector whose noiseless value is a non-zero constant is accepted, and its samples are shifts from that value like every sdim sample. Removing the T gates and asking `sdim.dem` is not the same test: an accepted circuit can fail it.

At a prime q, a circuit with no T gate is accepted exactly when `sdim.dem` accepts it, and its model is the one of `DetectorErrorModel.from_circuit`. For an accepted circuit, every finite set of Pauli faults gives detectors and observables whose joint law is uniform on a coset, an offset plus a coin space over F_q (Theorem of section 8 of `MAGIC.md`). That is what makes the sampler exact. Without commuting axes this fails: the tests hold a circuit with deterministic detectors and non-commuting axes in which some fault sets give a law that is not uniform on a coset.

## What is refused

Every refusal is a `ValueError` (`MagicCircuitError` is a subclass whose message starts with its name, also in `err.code`). Most are raised when a model, sampler or task is built, before anything is sampled; a mismatch between a decoder's lines and the model is found only when the lines are read (`read_lines`).

| Where | Refused | Error |
|---|---|---|
| `Circuit.add_gate`, circuit files | `T`, `T_INV` or any gate of [Gates beyond T](#gates-beyond-t) at composite q: sdim has no T gate there | `ValueError` |
| `Program` (tableau and Pauli frame simulators), `sdim.dem`, `sdim.dem_legacy` | any circuit with `T`, `T_INV` or a gate of [Gates beyond T](#gates-beyond-t), `SPP` and the Paulis controlled by records included, before any other work. The message names the gate and its instruction and points to `sdim.magic` | `ValueError` |
| `sdim.magic` | q = 2 (the qubit law is not in `sdim.magic` yet) or composite q (only a circuit without T gates gets this far, since `add_gate` refuses T there), or q >= 2**31 (not reachable through `Circuit`, which refuses that dimension first) | `MagicCircuitError` `UNSUPPORTED_DIMENSION` |
| `sdim.magic` | a Pauli controlled by a measurement record (`CNOT rec[-1] q` and the like, `FEEDBACK`). `err.gates` holds its instruction index | `MagicCircuitError` `UNSUPPORTED_GATE` |
| `sdim.magic` | two T gates whose axes do not commute. The message names both gates, and `err.gates` holds their instruction indices. Gates that multiply to a Clifford are not merged first, so `T; H; T; T_INV` on one qudit at q = 5 and `T; H; T; T; T` at q = 3 are refused although their last gates cancel or make `Z`; merge such gates by hand | `MagicCircuitError` `NONCOMMUTING_T_GATES` |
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
for gate in ["T", "H", "T", "T_INV", "M"]:   # the last two T gates cancel, but are not merged
    refused.add_gate(gate, 0)
refused.add_gate("DETECTOR", expr="rec[0]")
try:
    analyze(refused)
except MagicCircuitError as err:
    print(err.code, err.gates)               # NONCOMMUTING_T_GATES (0, 2)
```

Not covered, so not offered: the law at q = 2 (sdim has the qubit gates of [Gates beyond T](#gates-beyond-t), but `sdim.magic` refuses q = 2), Paulis controlled by measurement results in `sdim.magic`, and corrections that apply a Clifford gate before the readout (xtim's `"optimal"` and `"r2b"` rules, section 14.6 of `MAGIC.md`). shepherd samples tasks with T gates in dense batches, since the exact sampler has no sparse output.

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

## Line forms for decoders

The first-order generator lines above do not depend on q, and they hold the support of each fault but not its law. xtim offers two more forms for faults with a Clifford residue, and `sdim.magic` offers both at every prime q (section 21 of `sdim/tableau/MAGIC.md`). A fault that reaches a T gate leaves a Clifford error, and the law of one alternative of its channel (one Pauli of the channel) is uniform on a coset `c + W` of dimension v over F_q. Alternatives of one channel with the same law form one Clifford record.

- `pattern_lines(source, clifford_cutoff=2)` splits each record into independent lines, xtim's default form. Without an offset (c in W) the split is exact: one line per one-dimensional subspace of W, each with probability `1 - (1 - p) ** (q ** (1 - v))`. With an offset there are q**v lines, each with probability `1 - (1 - p q / (q - 1)) ** (q ** -v)`. They hold, to first order, the spread law: the law with its offset spread over its non-zero multiples, which is the law itself at q = 2. Its exact split also needs lines of order p**2 with a negative probability, which the header reports (`qW`). At q > 2 the spread law differs from the law at first order, by p (q - 2) / (q - 1) in total variation, and no line form can hold more, because every line form looks the same under scaling a line. A line is kept when it touches at most `clifford_cutoff` detectors, and the dropped mass is reported. `clifford_cutoff=None` or `math.inf` keeps every line. Pass the result's `dem` to a decoder.
- `erasure_lines(source)` writes each record as one line, its law: the offset plus a uniform element of the span of the v generators, with the record's probability. It is exact, and W is not enumerated. Decoders, Stim and `DetectorErrorModel.read_from_file` do not read it.

The text form is xtim's at q = 2 (Stim's DEM with `# clifford` headers and `error[clifford:f<id>]` lines) and sdim's DEM syntax at q > 2, with the record headers as comments, so `DetectorErrorModel.read_from_file` reads the pattern lines back:

```python
from sdim import Circuit
from sdim.magic import erasure_lines, pattern_lines

noisy = Circuit(3, 3)
noisy.add_gate("N1", 0, prob=0.02, noise_channel="f")   # X or X^2 on qudit 0
noisy.add_gate("H", [1, 2])
noisy.add_gate("T", [1, 2])
noisy.add_gate("CNOT", 0, 1)                             # the fault fans out between the T gates
noisy.add_gate("CNOT", 0, 2)
noisy.add_gate("T_INV", [1, 2])
noisy.add_gate("M_X", [1, 2])
noisy.add_gate("M", 0)
for k in range(3):
    noisy.add_gate("DETECTOR", expr=f"rec[{k}]")
lines = pattern_lines(noisy)                 # clifford_cutoff=2
text = lines.text() + "\n" + erasure_lines(noisy).text()
```

The pattern form and then the erasure form, `text`, are

```
DIMENSION 3
DETECTORS 3
OBSERVABLES 0
# clifford faults=1 cutoff=2 dropped_mass=0.0088888888888888889
# clifford f0: p=0.02 v=2 offset=1 qW=-3.4477596211853476e-05 support=D0,D1,D2 loc=N1[f]@0:q0 alt=X0|X0^2 kept=5 dropped=0.0088888888888888889
ERROR(0.003378635908311459) D0=1 D2=1 # clifford:f0
ERROR(0.003378635908311459) D0=1 D2=2 # clifford:f0
ERROR(0.003378635908311459) D1=1 D2=1 # clifford:f0
ERROR(0.003378635908311459) D1=1 D2=2 # clifford:f0
ERROR(0.003378635908311459) D2=1 # clifford:f0

DIMENSION 3
DETECTORS 3
OBSERVABLES 0
# clifford faults=2 cutoff=2 dropped_mass=0 mode=erasure
# clifford f0: p=0.01 v=2 offset=1 support=D0,D1,D2 loc=N1[f]@0:q0 alt=X0 kept=1 dropped=0
ERASURE(0.01) D2=1 | D0=1 | D1=1 # clifford:f0
# clifford f1: p=0.01 v=2 offset=1 support=D0,D1,D2 loc=N1[f]@0:q0 alt=X0^2 kept=1 dropped=0
ERASURE(0.01) D2=2 | D0=1 | D1=1 # clifford:f1
```

The fault X^a randomizes D0 and D1 (v = 2) and shifts D2 by a. The four lines of weight 3 are dropped at the cutoff 2. The pattern form joins X and X^2, whose spread laws are equal, and the erasure form keeps their two laws.

### The pattern form grows with q

The exact pattern form of a record has (q**v - 1) / (q - 1) lines, or q**v with an offset, because each one-dimensional subspace of W is its own independent line: the product of the laws of the lines is the law of the record only when every subspace has its line. A mechanism of rank r has q**r - 1 alternatives, so a depolarizing gate before a T gate has q**2 - 1 laws to split. Both numbers grow with q, and so does the number of lines of a Pauli mechanism, (q**k - 1) / (q - 1) for k generators. So the pattern form and the erasure form (one line per record, but every alternative is read) have one budget, `max_lines` (10**6 by default). They count in closed form first, and above the budget they refuse before enumerating anything, with an error that names the counts. A finite cutoff lowers the count of the pattern form to the lines of weight at most the cutoff, which still grows like q to the power of the cutoff. The forms whose size does not depend on q are the first-order generator lines (`to_generator_lines(approximate=True)`) and the exact model itself (`MagicDetectorErrorModel` and its qxdem text).

### Stim DEM text at q = 2

At q = 2, `detector_error_model_text(source)` is the text xtim writes, and `detector_error_model(source)` the same as a `stim.DetectorErrorModel`. Stim and pymatching read it. On a Clifford circuit it is Stim's own flattened DEM, line for line: same lines, same order, and probabilities that agree with Stim's to about 1e-13, the size of Stim's own rounding error (sdim's are within a few ulps of the real numbers). Pass `detector_coordinates=info.detector_coords` from `from_stim(..., return_info=True)` to get Stim's coordinate lines too. Against xtim's text the lines, their order and the headers are the same, the `loc=` and `alt=` names follow sdim's circuit, and the probabilities agree to a few ulps. A circuit in Stim text goes through `sdim.stim_io.from_stim`:

```python
import stim
from sdim.magic import detector_error_model_text
from sdim.stim_io import from_stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                 after_clifford_depolarization=0.001)
text = detector_error_model_text(from_stim(str(circuit)))
dem = stim.DetectorErrorModel(text)          # also pymatching.Matching.from_detector_error_model(dem)
```

The Pauli alternatives of a channel that also has Clifford alternatives are solved alone into independent lines, as in xtim, and written as first-order lines when they do not factor. A channel whose alternatives are all plain shifts with no exact split into independent lines (a `PAULI_CHANNEL_1` with large probabilities, for example) is refused unless `approximate_disjoint_errors=True`, as in Stim.

### The reject list, the canonical form and absorbed faults

- `detector_error_model_with_reject(source)` returns a `DemWithReject`: the pattern lines (`dem`), the records (`clifford_faults`, `clifford_dropped_mass`), the faults to post-select (`postselect_faults`, `reject_detectors`) and `keep_mask(dets)`, which keeps the shots in which no reject detector fired. As in xtim, nothing is flagged for a circuit without expectation columns. `flag_unmodelled=True` flags the records the line model does not hold: those the cutoff removes entirely, and lossy ones, whose coin space randomizes an observable that no detector sees.
- `canonical_report(circuit)` checks xtim's canonical single-stage form: every observable reads a record measured after the last detector record, and no noise acts between that point and the last non-Clifford gate after it. It returns `(True, None)` or `(False, reason)`. It takes an sdim circuit or Stim text, and on Stim text its verdicts and reasons are xtim's.
- `absorbed_faults(circuit)` returns `(N, mass)`: the channel alternatives that change no law, which the model leaves out (section 5.3 of `MAGIC.md`), and their total probability, xtim's `# xdem absorbed faults=N mass=p`. The count costs one rank per noise gate, whatever q is.

### xtim's xdem files at q = 2

`read_xdem` reads an xdem file of xtim (`xdem 1`), a plain Stim DEM or a `stim.DetectorErrorModel` into an `XdemModel`, and `XdemModel.from_file(path)` reads one from disk. The reader follows xtim's rules and refuses what xtim refuses, with xtim's message. `law(lines)` gives the law of the detectors and observables when exactly those lines fire, as xtim's `XdemSampler.law` does. It reads the file alone (section 23 of `MAGIC.md`). `sample(shots, seed=...)` samples the file exactly, and `to_text()` writes it back byte for byte. The file below is xtim's for one qubit through `T`, `T_DAG`, `T`, `T_DAG` with an X error before each gate. Line 1 alone makes the detector a fair coin, and lines 1 and 3 together cancel their rotations:

```python
from sdim.magic import read_xdem

xdem = read_xdem("""xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 4
axis Q0 img D0 gauge g0
error(0.2) x Q0
error(0.1) x Q0 rot -Q0
error(0.15) x Q0
error(0.12) x Q0 rot -Q0
""")
print(xdem.law([1]).coins.tolist())      # [[1]]
print(xdem.law([1, 3]).coins.tolist())   # []
xdets, xobs = xdem.sample(1000, seed=1)
```

`from_file(path, sampler_only=True)` keeps the lines as flat arrays and objects only for the lines with `x`, `rot` or `late`. Every method gives the same bytes as the full load. On a file of 260,772 lines the peak memory after the load drops from 244 MB to 42 MB. `to_model()` gives sdim's model at q = 2 with the same law for every set of lines, and `to_dem()` gives the lines of a file without rotations as a `DetectorErrorModel`. sdim writes the file of a circuit with `detector_error_model_text(circuit, format="xdem")`, and with `provenance=True` it adds xtim's provenance comments, which `read_provenance(text)` reads. The reader and the sampler run in Python. On xtim's `cultivation_d5` file the sampler takes about 1.9 s for 100,000 shots where xtim takes 0.02 s.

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

## Sampling until accept

A protocol that prepares a magic state runs until one run passes all its checks. `sdim.attempts` samples this at every prime q, q = 2 included, as xtim's `xtim.attempts` does. Each detector gets a stage, or -1 when it is not checked. A stage rejects an attempt when one of its detectors is non-zero, that is when the detector differs from its noiseless value mod q. At q = 2 this is a fired detector. An attempt aborts at the smallest stage that rejects it, and it is accepted when no stage does.

```python
from sdim.attempts import compile_attempts, sample_until_accept
from sdim.examples import example_stages, load_example

circuit = load_example("magic_state_verification", dimension=5)
program = compile_attempts(circuit, example_stages(circuit))     # [0, 1, 2]: one stage per check
until = sample_until_accept(program, rows=4096, seed=7, min_round="auto")
until.attempts      # int64[4096]: the attempts of each row, up to its first accept
until.aborts        # int64[4096, 3]: the aborts of each row by stage
```

- `compile_attempts` reads a circuit with T gates through `sdim.magic` and any other circuit through `sdim.dem`, so a Clifford circuit runs at q = 2 too. Both are exact samplers. Both refuse a circuit with a detector that is random without noise, where xtim accepts it when the detector is not checked.
- It proves that an attempt is accepted with positive probability, or refuses with `AttemptRefusal` `ATTEMPT_ACCEPT_NOT_PROVABLE` and names the mechanism. The proof counts, for each mechanism, the probability `h` of a harmless fault: one that changes no checked detector and rotates no T gate axis that a checked detector sees. Then `P(accept) >= prod h` (section 25 of `MAGIC.md`). A subgroup mechanism always has `h > 0`, since it adds zero with probability at least `q**-rank`. So only a table that fires with probability 1 and whose every row is harmful is refused. xtim's proof uses the probability that a mechanism does not fire, which is never larger, so every circuit that xtim accepts is accepted here. `program.accept_lower_bound` and `log10_accept_lower_bound` keep the bound.
- The round rule is xtim's, with its constants (`min_round="auto"`: 24 and 4096). Each row reads its own shots of one stream up to its first accept, so the attempts of a row are geometric with parameter P(accept), the stages of its aborts follow the law of an abort, and rows are independent. The stream is that of `program.compile_sampler(seed)`, whose values do not depend on how its shots are split or on the number of threads. The result is a function of (program, seed, rows, `min_round`), and these rules are frozen: a different rule gets a new value of `min_round`.
- `p_factor=` scales the noise of a circuit first, as xtim's does.

The statistics agree with xtim's at q = 2 on the examples below, the magic forms and their Clifford twins (`tests/test_attempts.py`, with stored xtim data and a live comparison when `SDIM_XTIM_PYTHON` is set).

## The segment port

`sdim.port` is xtim's `xtim.port`: a consumer declares what it reads, and gets that and nothing else.

```python
from sdim.port import Consume, compile_segment

segment = compile_segment(circuit, Consume(detectors=True, groups=True))
run = segment.run(shots=10_000, seed=42)
run.detectors, run.group_id, run.num_groups, run.group_keys
run.group_law(0)          # the exact law of the shots of group 0 (a CosetLaw)
run.group_totals(0)       # their totals (F, T)
```

`detectors` and `observables` come from the exact sampler. `groups` runs the record route: it draws the faults of each shot, adds their rows into the totals (F, T) of section 4 of `MAGIC.md`, and groups the shots by their totals. Shots with equal totals have one law, so the group key, the canonical bytes of the totals, is the sdim counterpart of xtim's record keys. The route draws each shot exactly from its group's law, a second exact stream of the same law, as xtim's record surface is. `model` puts the model on the segment. xtim's plan contents, layout-3 keys, `group_prefix`, `group_outcomes`, `signs` and plan read model describe its engine's stored output state, which sdim does not keep. Section 25.5 of `MAGIC.md` gives the sdim meaning of each.

## Reports

`sdim.reports.report(obj)` gives the sizes of a model, sampler, attempt program or port segment, and the counters of a port result: the axes, chains, runs and runs with a net sign of section 15, the gauge columns, the rows and entries of the fault table, the bytes the arrays hold, and for the record route the fired faults, the shots that rotate an axis, the terms of section 15.3 and the coins drawn. `engine_report(obj)` names the code that serves the object (`sdim.magic` or `sdim.dem`, native or numba). These are sdim's counterparts of xtim's `record_report()`, `engine_report()`, `live_state_bytes` and `state_budget_bytes`. sdim keeps no state vector, so its memory is the model's arrays and, per call, the output.

## Examples

`sdim.examples` bundles circuits with the package:

```python
from sdim.examples import example_path, example_stages, list_examples, load_example

list_examples()
circuit = load_example("surface_memory_t_layer", dimension=7)
```

| Example | What it is | Stages |
|---|---|---|
| `magic_state_verification` | T\|+> on one qudit, checked 3 times with an ancilla that controls T X T^-1, then rotated back and read in X | one per check |
| `encoded_magic_state` | a distillation-like protocol: a magic state in a repetition code of 3 qudits, with 2 rounds of its logical X check (stage 0) and its Z checks (stage 1) | 0 and 1 |
| `surface_memory_t_layer` | a distance-3 rotated surface code memory in the Z basis, 3 rounds, with `T` then `T_INV` on every data qudit after round 0 | one per round, and the final checks |

Each has a Clifford twin with the suffix `_clifford`, with `P` for `T` and `P_INV` for `T_INV`, sampled by `sdim.dem`. Both forms run at every prime q, q = 2 included. Every gate has depolarizing noise of 1e-3, and every detector is labelled with its stage, which `example_stages` reads. The files are written at q = 3 and load at any prime q. The builders (`sdim.examples.magic_state_verification` and the others) take the size, the rounds and the noise as arguments.

Speed against xtim at q = 2, on one core, for 200,000 rows or shots of the Clifford twins (`benchmarks/bench_attempts.py`, best of 5 alternating runs, noise 0.02, 0.01 and 0.002):

| Example | `sample_until_accept` | port, detectors | port, groups |
|---|---|---|---|
| `magic_state_verification_clifford` | 0.76 | 0.52 | 2.18 |
| `encoded_magic_state_clifford` | 0.90 | 0.74 | 2.33 |
| `surface_memory_t_layer_clifford` | 0.90 | 1.19 | 1.58 |

The numbers are sdim's time over xtim's, so below 1 means sdim is faster. The record route of the port is slower: most of its time is the list of fired mechanisms that the walk of `sdim.dem` returns, which costs about ten times the walk itself.
