# WP2. General Pauli noise channels, exact through the DEM

Lead: model B. Read `plans/README.md` first.

The user's requirement: a channel is given by a probability for each individual Pauli, for example
p(X), p(X^2), ..., p(X^2 Z), on one qudit, and the same on two qudits. A three-number
(px, py, pz) form is not acceptable for qudits.

Sources: xtim `cpp/src/noise_chain.cpp` (a channel is one mechanism with alternatives and an alias
table, walked with geometric skipping) and `cpp/src/dem_solve_channel.cpp` (turning a channel into
independent mechanisms; used here only for task 2.7).

## Design

### Circuit API

    circuit.add_gate("N1", 0, pauli_probs={"X": 1e-3, "X2": 1e-3, "Z": 1e-2, "X2Z": 5e-4})
    circuit.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4})

- A single-qudit word is `X^a Z^b`, written `X`, `X2`, `Z`, `Z3`, `XZ`, `X2Z`, `XZ4`, `X2Z3`. An
  omitted exponent is 1. `X^2Z` with a caret is accepted too. Exponents run from 1 to d - 1.
- A two-qudit key is two words joined by a comma. `I` is the identity on that qudit.
- Tuple keys of exponents are accepted too: `(a, b)` for N1 and `(a1, b1, a2, b2)` for N2, the order
  the existing `prob_dist` uses.
- The entries are disjoint outcomes. Their sum is the probability that the gate applies a
  non-identity Pauli and must not exceed 1. The identity key is rejected. Zero entries are dropped.
- `pauli_probs` cannot be combined with `noise_channel`, `prob` or `prob_dist`.
- The existing N1 `'d'`, `'f'`, `'p'` and N2 `prob` forms stay, on their current code paths, with
  byte-identical output. They remain the compact forms for very large d.

### The law

A gate with `pauli_probs` fires with probability P = sum of the entries. When it fires it applies
Pauli e with probability p_e / P. Frames are linear, so the detectors and observables move by
sum_j e_j g_j, where g_j are the gate's unit-fault responses (X then Z on each qudit) that
`sdim.dem` already computes.

### DEM representation: a table mechanism

One mechanism per noise gate, as today. Gates with the same `pauli_probs` share one table.

    @dataclass
    class PauliTable:
        num_coords: int             # 2 for N1 (x, z), 4 for N2 (x1, z1, x2, z2)
        coefficients: np.ndarray    # (alternatives, num_coords), residues mod d
        probabilities: np.ndarray   # (alternatives,), sum = firing probability

`ErrorMechanism` gains `table: PauliTable | None`. With a table, `generators` is positional (one per
coordinate, possibly empty) and `probability` is the table's total.

File format, added to the existing one:

    TABLE T0 2 0.001:1,0 0.001:2,0 0.01:0,1 0.0005:2,1
    ERROR[T0] D0=1 L0=2 | D1=1          # N1@3:q0
    ERROR[T0] D4=1 | 0                  # an empty generator is written 0

TABLE lines come before the first ERROR line. A reader that meets a TABLE line in a file with a
composite dimension follows the existing `check_dimension_prime` rule.

### Why not independent mechanisms

A general per-Pauli channel has no exact product form. If X is in the table and X^2 is not, the
second-order term of the exact decomposition gives X^2 a negative rate (the qudit version of stim's
`approximate_disjoint_errors` case). The table mechanism samples the exact law. Decoders get
first-order lines, see task 2.5.

## Tasks

### 2.1 Circuit API and circuit files (model A)
`sdim/circuit.py` (`_GATE_PARAMS` near line 11, validation near line 200), `sdim/gatedata.py`
(defaults), `sdim/circuit_io.py` (write and read `pauli_probs`, round trip exact). A parser
`parse_pauli_key(key, d, num_qudits) -> tuple` lives in one place and every later task uses it.
Tests: key grammar, rejections, file round trip.

### 2.2 Simulators (model A), after 2.1
`sdim/program.py`: a new noise kind next to `_NOISE_N2_DIST` (kinds near line 103). The gate fires
with probability P through the existing geometric mode. `_apply_sampled_pauli` (near line 417) picks
the alternative from the table's cumulative distribution and applies its exponents with `_add_one`.
The single-shot tableau path gets the same channel. Tests: the empirical Pauli distribution of one
gate matches the table (chi-square); `'d'`, `'f'`, `'p'` outputs unchanged for a fixed seed.

### 2.3 DEM model, compiler and file format (model B), after 2.1
`sdim/dem.py`: `PauliTable`, the `ErrorMechanism.table` field, `_plain_noise_gate` (near line 1960),
the noise parsing in `_compile` (near line 2437), `_N1_CODES` / `_PROBE_*` (table gates probe X and Z
on every qudit, like codes 0 and 3), `_Compiled.mechanisms` (near line 2266), `__str__`,
`write_to_file`, `read_from_file`. `merge_lines` leaves table mechanisms alone. N2 `prob_dist` is
converted to a table, so `from_circuit` accepts it; update the docstring limitation.
Tests: an oracle `tests/_law.py` that computes the exact joint law of a small DEM by enumeration, and
the same law by propagating every Pauli of every gate through the frame rules; they must agree.

### 2.4 Sampler (model B), after 2.3 and after WP1 task 1.2 is merged
`_flatten`, `_sample_plan` (near line 3369) and `_sample_chunks` (near line 3449). A table mechanism
sits in the same probability bins as the others, keyed by its total probability. When it fires, one
draw picks the alternative through a Vose alias table stored once per `PauliTable`; each non-zero
coefficient then adds c_j g_j with the existing Montgomery product. Existing models must draw the
same stream as before for a fixed seed.
Tests: sampled law against the `tests/_law.py` oracle (chi-square) at d = 2, 3, 5; frame simulator
against DEM sampler detector statistics on a small noisy repetition code; at d = 2 the law equals the
law of stim's DEM for `PAULI_CHANNEL_1` and `PAULI_CHANNEL_2` (stim's DEM is independent mechanisms;
convolve them and compare distributions).

### 2.5 Lines for decoders (model A), after 2.3
`to_lines(approximate=False)` raises a named `ValueError` on a table mechanism. With
`approximate=True` it groups the alternatives by the projective line of their image, sums their
probabilities q, and emits a line with pi = min(1, q d / (d - 1)). The result carries
`approximate = True`. shepherd's union-find and both pymatching decoders call it that way and record
it. Tests: first-order agreement of the line model's law with the exact law at small p.

### 2.6 shepherd noise models (model A), after 2.2, 2.4 and 2.7
`shepherd/src/shepherd/noise_model.py`: a `"pauli"` channel kind whose JSON carries the
`pauli_probs` mapping; `_emit` passes it to N1 or N2; `NoiseModel.biased_circuit_level(q, p, bias)`
builds a Z-biased model from per-Pauli tables; a `surface_biased` study in `studies.py`.
Tests in `shepherd/tests`.

### 2.7 Uniform shorthand for large d (model B), required, after 2.4
Keys with a `*` exponent (`"X*"`, `"Z*"`, `"X*Z*"`, `"Z*,Z*"`) give a total probability spread
uniformly over the non-zero exponents. Such a channel is class-uniform, and its exact split into
ordinary `ERROR(pi)` subgroup lines exists whenever every pi is non-negative:
F(U) = sum_S p_S (-1/(d-1))^|S and U|, then a Moebius inversion of log F. Prototype with brute-force
checks: `plans/prototypes/class_solve.py`, `class_solve2.py`. When a pi is negative, raise and name
the gate. This is the only biased form that works at d = 1000003.

### 2.8 Docs (model A), last
README section on noise gates, the `sdim/dem.py` module docstring, CHANGELOG.

## Scaling requirements for this work package (added 2026-12-08)

Read "Scaling requirement" in `plans/README.md`. For this work package it means:

- A table holds the entries the user listed and nothing else. Its cost is the number of listed
  entries, whatever d is. Nothing builds an array of d**2 or d**4 Paulis. The `'d'`, `'f'`, `'p'`
  and N2 `prob` forms never become tables.
- `sdim/circuit_io.py` near line 312 and `sdim/program.py` near line 2248 loop over all residues
  today. Any path this work package touches loses those loops. Report the ones left elsewhere.
- Task 2.7 is no longer optional. A listed table cannot express "every X power" at d = 1000003, so
  the `*` shorthand is the biased-noise form for large d. The class solve costs 2**2 or 2**4 terms
  whatever d is. Use `log1p` and `expm1`, since 1/(d - 1) is tiny. Test it at d = 1000003 and
  d = 2147483629 against the exact law of one gate.
- `NoiseModel.biased_circuit_level(q, p, bias)` in task 2.6 is built from the `*` shorthand, so the
  same call works at q = 3 and at q = 1000003.
- Task 2.5: a table mechanism gives at most one line per listed alternative. Work package 3 task
  3.4 adds `to_generator_lines()`, the form decoders use at large d. Whichever of 2.5 and 3.4 merges
  second makes table mechanisms work in it, with the same grouping rule.
- Every task has a test at d = 65537, 1000003 and 2147483629.
