# Detector error models and sampling

Part of the [sdim documentation](../README.md).

## Building and sampling a model
`sdim.dem` turns a circuit with noise, detectors and logical observables into a detector error model (DEM). Each noise gate becomes one error mechanism, or up to 15 for a gate with class keys (see [Noise gates](noise.md)), so the model does not grow with the qudit dimension. A mechanism adds a random combination of its generators, the changes that the gate's unit X and Z faults make to the detectors and observables. At prime q, mechanisms with a single generator (from N1 `'f'` and `'p'` gates, or from any gate only one of whose unit faults reaches a detector or observable) are merged when their generators are multiples of each other; mechanisms with more generators, such as most N1 `'d'` and N2 gates, are kept as they are. The tests include q = 1000003 and q = 2147483629.
```python
from sdim import Circuit
from sdim.dem import DetectorErrorModel

circuit = Circuit(3, 1000003)
circuit.add_gate('RESET', [0, 1, 2])
circuit.add_gate('N1', [0, 1], noise_channel='f', prob=0.01) # Flip errors on the two data qudits
circuit.add_gate('CNOT', 0, 2)
circuit.add_gate('CNOT_INV', 1, 2) # Ancilla 2 now holds x0 - x1
circuit.add_gate('N2', 1, 2, prob=0.001) # Two-qudit depolarizing
circuit.add_gate('M', [2, 0, 1])
circuit.add_gate('DETECTOR', expr='rec[-3]')
circuit.add_gate('DETECTOR', expr='rec[-3] - rec[-2] + rec[-1]')
circuit.add_gate('LOGICAL_OBSERVABLE', expr='rec[-1]')

dem = DetectorErrorModel.from_circuit(circuit)
detectors, observables = dem.sample(100_000) # int64 arrays of values mod q, shapes (100_000, 2) and (100_000, 1)
dem.write_to_file('model.qdem')

sampler = dem.compile_sampler(seed=7) # Packs the model once, for drawing many small batches
detectors, observables = sampler.sample(256)

detectors, observables = dem.sample(100_000, seed=7, dtype='auto') # Same values as int64 in uint32, half the memory
```

Circuit (`.chp`) and detector-model (`.qdem`, `.qxdem`, legacy `.sdem`) files are written in UTF-8
with LF line separators on every platform. The readers also accept CRLF files. Numeric fields in
`.qdem` and `.qxdem` use ASCII digits (`0`–`9`); labels and comments can contain Unicode.

Seeded DEM and `sdim.magic` samples can differ from releases before `43ab3c2`. The distribution is unchanged; see "Seeded outputs change" in the `CHANGELOG.md`.

## Large dimensions and distances
`N2` with `prob` uses four Pauli exponents, not a table of q^4 probabilities. The fixed-width simulator uses q below 2**31 so that products of residues fit in signed 64-bit integers. Increasing distance still increases the work. For example, a rotated surface code with d rounds has d(d^2 - 1) detectors per shot. At d = 31 and q = 2147483647, `dtype="auto"` needs 119,040 bytes per shot for the detectors alone.

For repeated dense batches, `sample_into` overwrites the same two arrays without allocating a new output for each call. Use a multiple of 256 shots to avoid keeping a partial block. The arrays must have the sampler's dtype and be writable, aligned, C-contiguous and non-overlapping. The stream is the same as `sample` with the same seed and `fast` setting.

```python
import numpy as np

sampler = dem.compile_sampler(seed=7, dtype="auto")
det = np.empty((512, sampler.num_detectors), dtype=sampler.dtype)
obs = np.empty((512, sampler.num_observables), dtype=sampler.dtype)
nonzero = 0
for _ in range(10):
    sampler.sample_into(det, obs)
    nonzero += np.count_nonzero(det)
```

Use `sample_sparse` instead if the consumer needs only nonzero detectors. It avoids writing every detector of each shot.

## Arbitrary-precision detector shifts
`sdim.wide` takes a Clifford circuit as a template and computes the detector and logical observable **changes from their noiseless values** at a new integer dimension q >= 2. It does not simulate a full tableau, return raw measurements or run a decoder. For prime q below 2**31, `sdim.dem` is usually much faster.

```python
from sdim import Circuit
from sdim.wide import compile_sampler

template = Circuit(2, 3)
template.add_gate("N2", 0, 1, prob=0.01)
template.add_gate("CNOT_INV", 0, 1)
template.add_gate("M", [0, 1])
template.add_gate("DETECTOR", expr="rec[-2]")
template.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
sampler = compile_sampler(template, dimension=2**127 - 1, seed=7)
det, obs = sampler.sample(256)  # Object arrays of Python integers
first = next(sampler.iter_sparse(1))  # Next shot: two dicts, missing entries are zero
```

The template dimension validates the original gates, not the new arithmetic. Use explicit inverses and signed expressions. For example, `2*rec[-1]` means twice the record, not its negative at the new q. `MUL` must be invertible there. Use `prob` or `pauli_probs` for noise. As in `sdim.dem`, a `prob` above the fully mixing value at the new q (`1 - 1/q` for N1 'f' and 'p', `1 - 1/q**2` for N1 'd', `1 - 1/q**4` for N2) is refused. Listed exponents must fit both dimensions. `prob_dist`, T gates, nonlinear expressions, mixed absolute and relative references in one expression, and checks that fail the noiseless determinism test are refused. Use signed sums of integer multiples of records.

One backward pass propagates sparse responses modulo q. An `N2` site retains four unit responses, not a table of q⁴ errors. Depolarizing noise draws four uniform exponents by rejection and retries only the all-zero tuple. A `pauli_probs` channel chooses one listed alternative per hit, with independent nonzero exponents for its stars.

For large groups of sites with the same low error probability, the sampler jumps between hits using a geometric distribution. Integer bounds and extra random bits at ambiguous boundaries preserve the supplied binary probabilities, even below 2⁻⁶⁴. A group of N sites uses O(log N) lookup tables of bounded size and normally at most O(log N) lookups per hit or final gap. Smaller or noisier groups compare random bits in parallel. The seed stream differs from `sdim.dem`. Splitting the same shots across calls gives the same stream. Calls from several threads take turns, as with `sdim.dem`'s compiled sampler: a `sample` call draws all its rows at once, and `iter_sparse` draws each row whole. A sampler cannot be copied or pickled. To sample in several threads at once, compile one sampler per thread, each with its own seed.

For large distances, compile once and consume `iter_sparse` one shot at a time. It stores only nonzero shifts for the current shot. Dense `sample` must allocate one entry per detector and observable per shot. Neither form removes the cost of compiling the circuit, processing the responses of fired sites or working with integers whose bit length grows with q.

## The mechanisms that fired
A compiled sampler can also return which mechanisms fired in each shot and what each drew, which a decoder test or a look at one failed shot needs.
```python
from sdim.dem import DetectorErrorModel, ErrorMechanism

dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 2: 1}], "flip"),
                                   ErrorMechanism(0.1, [{1: 1}], "check")])
sampler = dem.compile_sampler(seed=7)
detectors, observables, fired = sampler.sample(256, return_fired=True)
shot = 0
for e in range(fired.offsets[shot], fired.offsets[shot + 1]):
    mechanism = dem.mechanisms[fired.mechanism_index[e]]
    drawn = fired.coefficients[fired.coefficient_offsets[e]:fired.coefficient_offsets[e + 1]]
    print(mechanism.source, drawn) # One coefficient per generator, or the row of a table mechanism

replayed_detectors, replayed_observables = dem.apply_fired(fired) # The same values as detectors and observables
replayed_detectors, replayed_observables = sampler.apply_fired(fired) # The same, for repeated calls on a few shots
```
`fired` is a `FiredMechanisms`, four int64 arrays in CSR form: `offsets` (one entry per shot and one more), `mechanism_index` (indices into `dem.mechanisms`, increasing within a shot), `coefficient_offsets` and `coefficients`. A subgroup mechanism lists the coefficient of each of its generators, zeros included, and a table mechanism lists the row it drew. A mechanism with probability 1 or more and at least one generator entry is in every list, and a mechanism without any generator entry is in none. The detector and observable values and the random stream are the same with and without `return_fired`, and calls of both kinds continue one stream. The four arrays use 8 bytes per shot, 16 per fired mechanism and 8 per drawn coefficient, plus two final 8-byte offsets per batch. `sampler.sample_with_fault_count(k, shots, return_fired=True)` returns the same structure. `dem.apply_fired` also takes lists that you write yourself, with any mechanism of the model in any order. Every call of `dem.apply_fired` reads the whole model, so it suits one large batch. `sampler.apply_fired` reads the sampler's packed model on its first call and keeps the generator entries, about 16 bytes per entry, so a later call costs only the entries of the listed mechanisms and the result rows: about 0.15 ms for one shot of the q = 3, d = 31 surface-code model, where `dem.apply_fired` takes 130 ms. It replays the model as it was when the sampler was compiled, and refuses a mechanism with probability 0 or less, which the sampler never fires.

## Post-selection
Both samplers take `postselect=`, the detectors that must be 0 in a kept shot, as a bool array of length `num_detectors` or an array of distinct detector indices:
```python
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism

dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 2: 1}], "flip"),
                                   ErrorMechanism(0.1, [{1: 1}], "check")])
sampler = dem.compile_sampler(seed=7)

detectors, observables, discarded = sampler.sample(10_000, postselect=[0, 1])
mask = np.zeros(dem.num_detectors, dtype=bool)
mask[1] = True
detectors, observables, fired, discarded = sampler.sample(10_000, return_fired=True, postselect=mask)
```
The shot count is the number of attempted shots. The kept rows are the rows of `sampler.sample(10_000)` with the discarded ones left out, in order, and the stream moves on by 10,000 as in the call without the mask, so a seed gives the same kept rows however you split the calls. With `return_fired` the lists cover the kept shots only. The check reads the masked detectors of each shot and stops at the first non-zero one, and the dense sampler compacts its own output arrays in place. It uses a boolean keep mask; filtering fired lists also takes temporary storage. An integer array is read as indices, so a mask of 0s and 1s must be a bool array. On the q = 3 surface code at d = 31 with every detector post-selected, it takes 39 us per attempted shot against 33 us for the plain call and 60 us for the plain call followed by a NumPy filter. `dem.sample` and `sampler.sample_with_fault_count` take the same argument. shepherd's worker uses it for the postselection of a task.

## Sparse detectors
`sampler.sample_sparse(shots)` returns the same shots with the detectors in CSR form, for large circuits where most detectors of a shot are 0:

```python
from sdim.dem import DetectorErrorModel, ErrorMechanism

dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 2: 1}], "flip"),
                                   ErrorMechanism(0.1, [{1: 1}], "check")])
sampler = dem.compile_sampler(seed=7)
sparse, observables = sampler.sample_sparse(10_000)
first = sparse.detector_index[sparse.offsets[0]:sparse.offsets[1]]  # non-zero detectors of shot 0, increasing
values = sparse.value[sparse.offsets[0]:sparse.offsets[1]]           # their values, never 0
for sparse, observables in sampler.iter_sample_sparse(10**6, chunk_size=10_000):
    ...                                                              # one chunk in memory at a time
```

It reads the same random numbers as `sample`, so its rows are the non-zero entries of `sample`'s rows for the same seed, and calls of either kind continue one stream. It takes `return_fired` and `postselect` as `sample` does, and the post-selection check reads only the listed detectors of a shot. A shot costs its fired mechanisms and a sort of the detectors they touched, not the number of detectors. The CSR arrays use 8 bytes per shot plus one final 8-byte offset, and 8 bytes and one value per non-zero detector. The observables are dense. On the q = 3 surface code with p = 0.003 and 4 threads, at d = 7, 21, 31 and 41, it takes 0.24, 9.7, 39 and 112 us per shot, against 0.47, 19, 110 and 598 us for dense int64 and 0.21, 7.9, 36 and 92 us for dense `dtype="auto"`, and it returns 119, 3,435, 11,290 and 26,350 bytes per shot, against 2,696, 73,930, 238,100 and 551,000 for dense int64. Both forms draw the same random numbers, and those draws dominate the time. So when speed alone matters, dense output with dtype uint8 (`dtype="auto"` up to q = 256) is faster. Use `sample_sparse` for its memory, which follows the non-zero count, and for decoders that take sparse syndromes. `sampler.iter_sample(shots, chunk_size=...)` does the same chunking for dense rows. shepherd's worker uses the sparse form for decoders that have `decode_shots_sparse`, such as `union_find`.

## Bit-packed rows, the fast walk and dtypes
At q = 2, `dem.sample`, `sampler.sample` and the frame samplers below take `bit_packed=True`, which returns the rows packed as stim's `bit_packed=True` does: uint8 rows of ceil(n / 8) bytes for n columns, column c in bit c % 8 of byte c // 8 (least significant bit first), so `np.unpackbits(rows, axis=1, bitorder="little", count=n)` gives the values back. The values and the random stream are those of the same call without it, so calls with and without it continue one stream. At any other q it raises a `ValueError`.

`dem.compile_sampler(seed, fast=True)` and `dem.sample(shots, seed, fast=True)` draw with the fast walk of `sdim.dem_fast`: the same law as the default walk, from another random stream, so the rows differ from the default's under the same seed and selecting it does not change the default walk. It visits each block of 256 shots mechanism by mechanism, which keeps the block's rows in cache, and draws its geometric skips without the platform's math library, so its rows are the same on every platform. On the rotated surface code memory circuit at q = 2 with p = 0.001 and one thread, at distance 5, 11 and 21, `sample(n, bit_packed=True)` takes 0.021, 0.20 and 1.4 us per shot against 0.081, 0.72 and 6.5 us for the default walk. A fast sampler draws dense and bit-packed rows, with and without `postselect`. For fired lists, sparse rows, fault-count draws or qubit mechanisms with more than 65,535 generators, compile one without `fast`.

`sample` and `compile_sampler` take `dtype=`, any native-endian integer dtype that holds q - 1, or `'auto'` for the narrowest of uint8, uint16 and uint32 that does (uint8 up to q = 256, uint16 up to 65536). For a fixed seed every dtype gives the same values, and a narrow one samples faster. NumPy subtraction on unsigned arrays wraps around (in `np.uint8`, `(0 - 1) % 3` is 0), so convert to a signed dtype before you subtract.

## Line models for decoders
[Noise gates](noise.md) describes each form of `N1` and `N2`, what it costs, and how the DEM and the decoders represent it.

The dimension has to be prime, every detector and observable must be deterministic without noise, and noise can go up to full mixing (for example `prob <= 1 - 1/q` for flip errors). `from_circuit` checks all three and raises a `ValueError` otherwise. For small q, `dem.to_lines()` splits every mechanism into independent line mechanisms, each adding a uniformly random multiple of a single vector. At q = 2 these match stim's error models for `DEPOLARIZE1` and `DEPOLARIZE2` up to a factor of two: a line adds a uniformly random multiple of its vector, zero included, so a line printed with probability p flips its detectors with probability p/2, which is the number stim prints. At large q that expansion cannot be built, since a mechanism with k generators has (q^k - 1)/(q - 1) lines. `dem.to_generator_lines()` returns one line per basis vector of each mechanism instead, each with the mechanism's own probability, so its size does not depend on q. The basis prefers vectors that touch at most two detectors. The result is an approximation for every mechanism of rank 2 or more: each line alone has the exact law of its coordinate, but the lines of one mechanism fire independently where the mechanism fires them together. The returned `GeneratorLineModel` has `approximate` set to `True` when that is the case, and `line_mechanism` maps each line to its source mechanism. It is decoder input, not a model to sample: `sample` and `compile_sampler` raise a `ValueError` on an approximate result. The docstring at the top of [`sdim/dem.py`](https://github.com/events555/sdim/blob/main/sdim/dem.py) explains the math and the file format.

## Fault-count sampling
Direct sampling spends most of its shots near the typical number of faults. `sdim.fault_count` samples by the number K of mechanisms that fire in a shot instead. K counts the mechanisms with a probability strictly between 0 and 1. A mechanism with probability 1 fires in every shot and is not counted.
```python
from sdim.fault_count import stratified_logical_error_rate
from sdim.dem import DetectorErrorModel, ErrorMechanism

dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 2: 1}], "flip"),
                                   ErrorMechanism(0.1, [{1: 1}], "check"),
                                   ErrorMechanism(0.1, [{0: 1, 1: 1}], "pair")])
sampler = dem.compile_sampler(seed=7)
probabilities, below, above = dem.fault_count_distribution(1, 3) # Exact P(K = k) for k = 1 .. 3, P(K < 1) and P(K > 3)
detectors, observables = sampler.sample_with_fault_count(2, 1000) # Shots in which exactly 2 mechanisms fire

decode = lambda detectors: detectors[:, :1] * 0 # Any function from detector values to predicted observables
result = stratified_logical_error_rate(dem, decode, kmax=3, shots=10_000, seed=7)
print(result.estimate, result.standard_error, result.tail) # sum_k P(K = k) f_k, its error, and P(K > 3)
```
`fault_count_distribution(kmax)` covers the counts 0 to `kmax`, and `fault_count_distribution(kmin, kmax)` a window, which is the form to use for a large circuit, where K is in the thousands. `sample_with_fault_count` draws from the exact law of a shot given K = k, on its own random stream, so `sampler.sample` returns the same values with or without it. `stratified_logical_error_rate` takes a model or a compiled sampler and a `decode(detections)` function such as the `decode_shots` method of a shepherd decoder, and an optional `kmin`. It returns the failure rate f_k of every k in the window with its shots, failures and standard error. The true logical error rate lies between `result.estimate` and `result.upper_bound`, up to sampling error, since the strata outside the window add at most P(K < kmin) + P(K > kmax) and the strata without failures at most `result.zero_failure_bound`.

Mechanisms with equal probability are handled as one group, and a circuit has only a few distinct probabilities. The distribution costs about (groups) x (window) x (width of a group's binomial). For a shot with K = k, choosing the k mechanisms costs about k draws and a sort for a circuit model, whatever the number of mechanisms and whatever q, and firing them costs their entries. A model with very many distinct probabilities is drawn by a rejection method that costs about sqrt(2 pi k) x k draws per shot instead. The returned arrays are dense, one row of (detectors + observables) values per shot in the sampler's dtype (int64 unless `compile_sampler` was given another), which is the larger part for a big circuit, so draw a large model in several calls. The first call for a new k builds its tables, and later calls cost their shots only. A sampled stratum without failures adds the rule-of-three bound P(K = k) x 3 / shots to `result.upper_bound` (`result.zero_failure_bound`). [`benchmarks/bench_fault_count.py`](https://github.com/events555/sdim/blob/main/benchmarks/bench_fault_count.py) sweeps the code distance and the dimension.

## The Pauli frame simulator
`Program(circuit).sample_detectors(shots)` samples detectors with the Pauli frame simulator instead. It returns `(detectors, observables)` in the layout of `dem.sample`, arrays of values mod q with shape (shots, detectors) and (shots, observables). The simulator computes or reuses a noiseless reference shot, which `shots` does not count and the arrays do not include. `Program(circuit).sample_measurements(shots)` returns the measurement outcomes as one array of shape (shots, records), with one column for each M, M_X and RESET in circuit order. Both take `dtype=` (int64 by default, `'auto'` for the narrowest of uint8, uint16 and uint32 that holds q - 1) and `chunk_size=`, the most shots simulated at a time. `iter_detectors` and `iter_measurements` yield the same values one chunk at a time, so their memory follows the chunk and not the number of shots. The reference shot draws from Python's `random` module and the frame simulator from NumPy's global generator, so seed both to reproduce a sample:
```python
import random
import numpy as np
from sdim import Circuit, Program

circuit = Circuit(3, 1000003)
circuit.add_gate('RESET', [0, 1, 2])
circuit.add_gate('N1', [0, 1], noise_channel='f', prob=0.01)
circuit.add_gate('M', [2, 0, 1])
circuit.add_gate('DETECTOR', expr='rec[-2]')
circuit.add_gate('DETECTOR', expr='rec[-1]')
circuit.add_gate('LOGICAL_OBSERVABLE', expr='rec[-1]')

random.seed(1)
np.random.seed(1)
detectors, observables = Program(circuit).sample_detectors(10_000, dtype='auto') # uint32 at q = 1000003
outcomes = Program(circuit).sample_measurements(10_000) # Shape (10_000, 6): the three RESETs, then M on qudits 2, 0 and 1
for detectors, observables in Program(circuit).iter_detectors(1_000_000, chunk_size=50_000):
    pass # 20 chunks of 50_000 shots
```

Under the same seeds these give the values that `Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)` returns for the shots after its reference shot, whatever `chunk_size` and `dtype` are. `simulate` also builds a `MeasurementResult` for every outcome, which makes it about 50 times slower on a distance-7 surface code at q = 3, and its detector arrays are indexed the other way round, (detector, shot).

`sample_measurements(shots, method='tableau')` runs every shot on the stabilizer tableau instead, noise included, as `simulate(shots=1)` does, and returns the same array layout without building a `MeasurementResult` per outcome. Row s holds the outcomes of the s-th of `shots` successive `simulate(shots=1)` calls under the same seeds, with the same draws from both generators, and `measurement_results` and `stabilizer_tableau` are then those of the last shot:
```python
import random
import numpy as np
from sdim import Circuit, Program

circuit = Circuit(3, 3)
circuit.add_gate('H', [0, 1, 2])
circuit.add_gate('M', [0, 1, 2])
circuit.add_gate('M', [0, 1, 2])
random.seed(1)
np.random.seed(1)
outcomes = Program(circuit).sample_measurements(1, method='tableau') # Shape (1, 6): circuit order (0, 1, 2, 0, 1, 2), not grouped by qudit as in simulate(shots=1)
```

At odd q, prime or composite, `sample_measurements(shots, method='phase_space')` returns noisy shots with the same law as `method='tableau'`, at the cost of a few additions per gate. The values under one seed are others than the tableau's. `sample_measurements`, `sample_detectors` and their iterators also take `reference='phase_space'`, which makes the frame simulator's reference shot in the same way. The detector values stay the same under the same NumPy seed, and the raw outcomes do not. See [PHASE_SPACE.md](../sdim/tableau/PHASE_SPACE.md):

```python
import random
import numpy as np
from sdim import Circuit, Program
circuit = Circuit(2, 3)
circuit.add_gate('H', 0)
circuit.add_gate('CNOT', 0, 1)
circuit.add_gate('M', [0, 1])
random.seed(1)
np.random.seed(1)
outcomes = Program(circuit).sample_measurements(1000, method='phase_space')
assert (outcomes[:, 0] == outcomes[:, 1]).all()
```

## Threads, forks and iterators
Threads sharing a `Program` take turns running it and reading its results or tableau. Each read sees the last completed state, not necessarily the reading thread's own shot. Calls to `Circuit.add_gate` and `add_gates` on a program's circuits can run between simulations, not midway through a run. Programs using the same circuit also take turns. For parallel simulations use separate circuits and programs. Python and NumPy still use their process-wide random streams: thread scheduling determines draw order, so serialize calls and seeding for reproducibility.

A process can fork while other threads run sdim calls. In the child those calls do not finish and their locks are released: their circuits and programs can be used and keep what the calls did so far, and a tableau or results that a call had not set yet are the program's initial ones.

An iterator does not hold a lock between chunks. Use one consumer per iterator. For a non-basis initial state, chunks run on the program's tableau, so leave the circuits and initial state unchanged until the iterator finishes. Synchronize direct edits to lists, instructions, params, results and tableau arrays yourself; the locks do not protect objects after a read returns them.

## Faster detector sampling
`sample_detectors(shots, method="dem")` and `iter_detectors(shots, method="dem")` sample the program's detector error model with the fast walk instead of running the frame simulator: the law of the detectors and observables is the same, the random stream is another one, and the rows are those of `DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True)` for one draw s from NumPy's global generator. It needs a computational basis initial state and what `from_circuit` needs (a prime q, and detectors that are deterministic without noise). On the rotated surface code memory circuit above at q = 2, it takes 0.021, 0.20 and 1.4 us per shot with `bit_packed=True` at distance 5, 11 and 21.

At q = 2 and 3 the frame simulator packs 64 shots into each machine word, one bit plane per word at q = 2 and two at q = 3, so a gate costs a few bitwise operations per 64 shots. It draws the same random numbers in the same order as the one-value-per-shot kernel, which every other q keeps, so the values are the same for the same seeds. Circuits with dense noise (many noise events per shot per other gate) keep the one-value-per-shot kernel, which is faster there. On the rotated surface code memory circuit with p = 0.001 and one thread, at distance 5, 11 and 21, `sample_detectors(shots, dtype='auto')` takes 0.23, 2.6 and 25 us per shot at q = 2 (stim's `compile_detector_sampler().sample` takes 0.49, 4.1 and 27 us) and 0.41, 4.6 and 42 us at q = 3, against 0.93, 10.9 and 102 us before. With `bit_packed=True` it takes 0.22, 2.3 and 23 us at q = 2, against 0.33, 3.5 and 29 us for stim's. [`benchmarks/bench_packed_sampling.py`](https://github.com/events555/sdim/blob/main/benchmarks/bench_packed_sampling.py) runs these timings for sdim, stim and xtim.
