# Noise gates

Part of the [sdim documentation](../README.md).

`N1` applies a random Pauli X^a Z^b to one qudit and `N2` applies X^a1 Z^b1 X^a2 Z^b2 to two. The parameters of the gate set the law of that Pauli. Every form below runs exactly in every simulator path of `Program`: the frame simulator (which `sample_detectors` uses), `raw_detector_output`, the tableau and `building_error_mechanism`, and `DetectorErrorModel.from_circuit` compiles every form into an exact DEM or refuses the gate with a `ValueError` that names it.

| Form | Parameters | Cost of one gate | DEM | `to_lines` |
|---|---|---|---|---|
| `N1` depolarizing | `noise_channel='d'`, `prob` | constant | one subgroup mechanism with 2 generators | exact |
| `N1` flip or phase | `noise_channel='f'` or `'p'`, `prob` | constant | one subgroup mechanism with 1 generator | exact |
| `N2` depolarizing | `prob` | constant | one subgroup mechanism with 4 generators | exact |
| `N2` full table | `prob_dist` | q^4 entries | one table mechanism | first order, marked approximate |
| Listed Paulis | `pauli_probs` with Pauli keys | its entries | one table mechanism | first order, marked approximate |
| Classes of Paulis | `pauli_probs` with class keys | its entries, nothing in q | up to 3 (`N1`) or 15 (`N2`) subgroup mechanisms | exact |

A subgroup mechanism with probability pi adds, when it fires, a uniformly random combination of its generators, the responses of the gate's unit X and Z faults. A table mechanism fires with the total of its table and then applies one row with its share of that total. `dem.sample` and `dem.compile_sampler` draw both kinds from their exact law. The last column is about the line models that decoders read (see [Detector error models](dem.md)). `to_lines` splits a subgroup mechanism exactly but needs (q^k - 1)/(q - 1) lines for rank k, so at large q decoders use `to_generator_lines`, which is exact for rank 1 and approximate from rank 2 on, for the subgroup mechanisms of every form. A table has no exact split into lines at any q.

## Depolarizing, flip and phase noise
`add_gate('N1', q, noise_channel='d', prob=p)` applies, with probability p, a uniformly random one of the q^2 - 1 non-identity Paulis. `'f'` applies X^a and `'p'` applies Z^b, with the exponent uniform on 1 .. q - 1. `add_gate('N2', q0, q1, prob=p)` applies a uniformly random one of the q^4 - 1 non-identity two-qudit Paulis. The defaults are `noise_channel='d'` and `prob=0.01`. These forms cost one number per gate whatever q is, so they are the compact forms for very large q. Each compiles to one subgroup mechanism, with pi = p / (1 - 1/q^(2n)) for depolarizing noise on n qudits and pi = p / (1 - 1/q) for flip and phase noise, and the gate is refused above full mixing, where pi would pass 1. The single generator of a flip or phase mechanism is merged with the generators of other mechanisms that are multiples of it.

## Tables of Paulis
`pauli_probs` gives one probability per non-identity Pauli. On `N1` a key is a word X^a Z^b, written `X`, `X2`, `Z3`, `XZ` or `X2Z` (an omitted exponent is 1, and `X^2Z` with a caret is accepted too), or the tuple `(a, b)`. On `N2` a key is two words joined by a comma, with `I` for the identity on one qudit, such as `Z,Z`, `X2Z,I` or `I,Z3`, or the tuple `(a1, b1, a2, b2)`. Exponents run from 1 to q - 1 in words and from 0 to q - 1 in tuples. `sdim.pauli_channel.parse_pauli_key` reads one key and lists the keys it refuses. The entries are disjoint outcomes, so their sum is the probability that the gate applies a non-identity Pauli and must not exceed 1. `pauli_probs` replaces `noise_channel`, `prob` and `prob_dist` and cannot be combined with them. `write_circuit` writes it as `pauli_probs="Z:0.01 X:0.001"`, with the keys in sorted order, and `read_circuit` reads it back exactly.

These probabilities are absolute, not conditional on an error. For example, two `N1` gates with `pauli_probs={"X": 0.01}` and `pauli_probs={"X": 0.2}` both apply X when they fire, but the first fires on 1% of shots and the second on 20%.

`N2` with `prob_dist` is the older form of the same channel: a list of q^4 probabilities, one per exponent tuple (x1, z1, x2, z2) in lexicographic order. It costs q^4 entries in the circuit, and `add_gate` refuses one of more than 10^7 entries, so the largest prime q it takes is 53. `pauli_probs` lists only the Paulis that can occur, so a table costs its entries whatever q is. It cannot say "every power of X" at large q, which is what class keys are for.

`from_circuit` compiles both into a table mechanism. Gates with equal tables share one `PauliTable`, which a DEM file writes once as a `TABLE` line. The DEM is exact, and `dem.sample` draws a table mechanism with two random draws plus the entries of its generators, whatever q and the number of rows. A general Pauli channel has no exact split into independent lines, so `to_lines` and `to_generator_lines` refuse a table mechanism unless they are called with `approximate=True`. Then the rows of a table are grouped by the line their shift spans, rows that shift nothing are dropped, and a group of total probability r becomes one line with probability `min(1, r q / (q - 1))`, at most one line per row. The lines keep, to first order, the probability that each line of detector space is hit and so the probability that each detector changes. Within a line the values become uniform, which matches the table to first order only at q = 2 or when the rows are uniform on the line. The result has `approximate` set to `True`, which `merge_lines`, `str`, `write_to_file` and `read_from_file` keep (as an `APPROXIMATE` line in the file), and `sample` and `compile_sampler` refuse an approximate model.

```python
from sdim import Circuit
from sdim.dem import DetectorErrorModel

circuit = Circuit(2, 3)
circuit.add_gate("RESET", [0, 1])
circuit.add_gate("N1", 0, pauli_probs={"X": 0.01, "X2": 0.002, "Z": 0.01})
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("N2", 0, 1, pauli_probs={"I,X": 0.001, "X,X2": 0.001})
circuit.add_gate("M", [1, 0])
circuit.add_gate("DETECTOR", expr="rec[-2]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")

dem = DetectorErrorModel.from_circuit(circuit)
print(dem)
print(dem.to_lines(approximate=True), end="")
```
prints
```plaintext
DIMENSION 3
DETECTORS 1
OBSERVABLES 1
TABLE T0 2 0.01:0,1 0.01:1,0 0.002:2,0
TABLE T1 4 0.001:0,0,1,0 0.001:1,0,2,0
ERROR[T0] D0=1 L0=1 | 0 # N1@2:q0
ERROR[T1] L0=1 | 0 | D0=1 | 0 # N2@4:q0,q1

DIMENSION 3
DETECTORS 1
OBSERVABLES 1
APPROXIMATE
ERROR(0.018000000000000002) D0=1 L0=1 # N1@2:q0
ERROR(0.0015) D0=1 # N2@4:q0,q1
ERROR(0.0015) D0=1 L0=2 # N2@4:q0,q1
```
A `TABLE` line lists the rows as `probability:exponents`, X then Z on each qudit, and an `ERROR[Tk]` line gives one generator per coordinate, `0` when no detector or observable sees that fault. The Z row of the `N1` table shifts nothing, so it makes no line. Its X and X^2 rows shift along one line and make one line with q = 0.012, and the two rows of the `N2` table shift along two different lines.

## Classes of Paulis for large q
A class key writes `*` in place of the exponents: `X*`, `Z*` and `X*Z*` on `N1`, and two such words or `I` on `N2`, such as `Z*,Z*`, `X*,I` or `X*Z*,X*Z*` (a caret is allowed, `X^*`). It names the Paulis whose non-zero exponents sit exactly on its starred letters, and its probability is their total, spread uniformly over them: `{"X*": p}` applies each X^a, a = 1 .. q - 1, with probability p / (q - 1). Its tuple form holds the string `"*"` on each starred coordinate and 0 elsewhere, such as `("*", 0)`. One mapping holds class keys only or Pauli keys only. A class costs one entry whatever q is, so this is the form of a biased channel at large q. The simulators pick a class and then draw each starred exponent uniformly, at a cost that does not depend on q.

`from_circuit` splits a channel of class keys exactly into independent subgroup mechanisms, one for each subgroup with a positive rate, at most 3 for `N1` and 15 for `N2`, named like `N1[X*Z*]@3:q0`. The split costs a fixed number of terms per distinct table whatever q is. These are ordinary subgroup mechanisms, so sampling, `merge_lines`, `to_lines`, `to_generator_lines` and the decoders take them with no approximation beyond what they make of any subgroup mechanism. Not every class channel has such a split. `{"X*": 1e-3, "Z*": 1e-2}` would need a negative rate on `X*Z*`, and then `from_circuit` raises a `ValueError` that names the gate and the class and says how much weight the class needs. At small q, a table that lists every Pauli compiles exactly instead.

```python
from sdim import Circuit
from sdim.dem import DetectorErrorModel

circuit = Circuit(2, 1000003)
circuit.add_gate("RESET", [0, 1])
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)  # A Bell pair on qudits 0 and 1
circuit.add_gate("N1", 0, pauli_probs={"Z*": 0.01, "X*": 0.001, "X*Z*": 0.0001})
circuit.add_gate("CNOT_INV", 0, 1)
circuit.add_gate("H_INV", 0)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[-2]")  # Sees the Z part of a fault on qudit 0
circuit.add_gate("DETECTOR", expr="rec[-1]")  # Sees the X part

dem = DetectorErrorModel.from_circuit(circuit)
print(dem)
detectors, observables = dem.sample(10_000, seed=1)
print(dem.to_generator_lines().approximate)  # True, from the rank-2 X*Z* mechanism

refused = Circuit(1, 1000003)
refused.add_gate("N1", 0, pauli_probs={"X*": 0.001, "Z*": 0.01})
refused.add_gate("M", 0)
refused.add_gate("DETECTOR", expr="rec[-1]")
try:
    DetectorErrorModel.from_circuit(refused)
except ValueError as error:
    print(error)
```
prints
```plaintext
DIMENSION 1000003
DETECTORS 2
OBSERVABLES 0
ERROR(0.0010102039703011815) D1=1 # N1[X*]@4:q0
ERROR(0.010011022035230955) D0=1 # N1[Z*]@4:q0
ERROR(8.988793484528131e-05) D1=1000002 | D0=1 # N1[X*Z*]@4:q0

True
N1@0:q0 pauli_probs: this channel of class keys has no exact split into independent subgroup mechanisms. It gives X*Z* the probability 0, but its other parts, as independent mechanisms, already put 1.01e-05 there (about p(X*) p(Z*)), and an independent X*Z* part can only add to that. Give X*Z* at least about 1.01e-05, or at small d list every Pauli in a pauli_probs table, which compiles to an exact table mechanism.
```
The three mechanisms reproduce the channel exactly. Their rates differ from the class totals because independent X* and Z* mechanisms that fire together already make an X*Z* Pauli. shepherd builds its biased noise models from class keys, so one model works at every q (see [Per-Pauli and biased noise](shepherd.md#per-pauli-and-biased-noise)).
