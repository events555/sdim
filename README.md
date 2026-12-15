# sdim

## Project Overview

sdim simulates stabilizer circuits for **qudits** (multi-level quantum systems). For a statevector approach, see [Cirq](https://quantumai.google/cirq/build/qudits).

Here q is the qudit dimension and d is the code distance. Parameter names and examples follow the API.

The following are relevant details for the project:
- Simulates Clifford circuits, and samples noisy Clifford+T circuits exactly at odd prime dimensions when their T gates commute and their detectors are deterministic (see [Non-Clifford circuits](#non-clifford-circuits-qudit-t-gates)).
- Works in dimensions from 2 through 2**31 - 1. Prime dimensions use an extended tableau; composite dimensions use a Weyl tableau whose measurements are computed exactly, see the [notes on composite dimensions](https://github.com/events555/sdim/blob/main/sdim/tableau/COMPOSITE.md).
- Does not currently support `.stim` circuit notation, only a variant based on Scott Aaronson's original `.chp`
- Runs on Python 3.11 to 3.14, tested with the newest releases of its dependencies and with the oldest ones it supports.

## Project Installation
You can install the `sdim` Python module directly from [PyPI](https://pypi.org/project/sdim/) using `pip install sdim`. It needs Python 3.11 or newer (on Python 3.9 and 3.10, `pip install sdim` installs the old sdim 1.1.0 without an error) and installs numpy, sympy, numba (0.59 or newer) and cirq-core. sdim only uses cirq-core; install `cirq` as well if you want Cirq's hardware vendor packages.

The release build targets CPython 3.11 to 3.14 on manylinux (x86_64, aarch64), macOS (x86_64, arm64) and Windows (AMD64), not musllinux, i686 or win32. These platform wheels include an optional C++ extension (there is no macOS x86_64 wheel for Python 3.14, because numba has no Intel macOS wheels after 0.62.1, which stops at Python 3.13), which picks the widest instruction set the CPU supports (AVX-512, AVX2, SSE2, NEON or portable code) when it runs. Building it from source, as `pip install .` in a checkout does, needs a C++20 compiler (GCC 10, Clang 13, MSVC 2019 16.11 or newer); pip installs nanobind and fetches CMake if needed. Without a compiler, or with `SDIM_NO_NATIVE=1` set at build time, the install is pure Python and sdim runs its numba kernels, with the same results. With `SDIM_REQUIRE_NATIVE=1` set at build time, a build that cannot make the extension fails instead. pip prints the build messages, including why the extension was left out, only with `pip install -v`. On Linux and macOS the build uses the compiler named by `CXX`, or else the one Python was built with (`python -c "import sysconfig; print(sysconfig.get_config_var('CXX'))"`), not the newest one on `PATH`: if that one is too old for C++20, set for example `CXX=g++-13`. `SDIM_NO_NATIVE=1` at run time switches an installed extension off, and `python -c "import sdim._backend as b; print(b.report())"` shows which one runs (`SDIM_NATIVE_ISA` picks another instruction set). An editable install (`pip install -e .`) builds the extension into `sdim/` in the checkout; run it again after changing the C++ sources in `native/`.

`import sdim` loads the public classes, functions and submodules on first access. Native sampling paths need not load numba. The first use of a numba kernel can take seconds or minutes to compile, depending on the kernel and machine. Later runs load it from numba's cache. To populate the cache ahead of time, run `python -m sdim.precompile` after installing (also covering shepherd's decoders when shepherd is installed). numba keeps the cache in the package's `__pycache__` directories, or in the user-wide cache directory (`~/.cache/numba` on Linux) when the install is read-only, or in `NUMBA_CACHE_DIR` if it is set.

## How to use sdim?
Take a look at the notebooks in [`examples/`](https://github.com/events555/sdim/tree/main/examples) for in-depth examples.
```python
from sdim import Circuit, Program

# Create a new quantum circuit
circuit = Circuit(4, 2) # Create a circuit with 4 qubits and dimension 2

# Add gates to the circuit
circuit.add_gate('H', 0)  # Hadamard gate on qubit 0
circuit.add_gate('CNOT', 0, 1)  # CNOT gate with control on qubit 0 and target on qubit 1
circuit.add_gate('CNOT', 0, [2, 3]) # Short-hand for multiple target qubits, applies CNOT between 0 -> 2 and 0 -> 3
circuit.add_gate('MEASURE', [0, 1, 2, 3]) # Short-hand for multiple single-qubit gates
# add_gates is the bulk form; it checks the gate and its parameters once per call.
# Both read a NumPy integer array of qudits in one step: circuit.add_gates('CNOT', controls, targets)

# Create a program and add the circuit
program = Program(circuit) # Must be given an initial circuit as a constructor argument

# Execute the program
result = program.simulate(show_measurement=True) # Runs the program and prints the measurement results. Also returns the results as a list of MeasurementResult objects.
```

Besides the Clifford gates (`H`, `P`, `CNOT`, `CZ`, `SWAP`, `X`, `Z` and their inverses), `M` measures in the computational basis, `M_X` in the X basis and `RESET` returns a qudit to |0>. `MUL` multiplies a qudit by a scalar `a` coprime to q, for example `circuit.add_gate('MUL', 0, a=2)` at q = 5. Negative qudit indices count from the end, like Python lists.

A circuit can also hold the non-Clifford gates `T` and `T_INV` (alias `T_DAG`) at every odd prime q, q = 3 included: T = diag(w^(k^3/6)) with w = exp(2 pi i / q) for q >= 5, and T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9) at q = 3 (see `sdim.gatedata.t_phase_exponent`). `circuit_io` reads and writes them, and `circuit_to_cirq_circuit` exports them to Cirq. The stabilizer simulators and the detector error models cannot run them: `Program` and `sdim.dem` raise a `ValueError` that points to `sdim.magic`, which samples them (see [Non-Clifford circuits](#non-clifford-circuits-qudit-t-gates)). At q = 2 and at composite q, `add_gate` refuses them.

## Detector error models
`sdim.dem` turns a circuit with noise, detectors and logical observables into a detector error model (DEM). Each noise gate becomes one error mechanism, or up to 15 for a gate with class keys (see [Noise gates](#noise-gates)), so the model does not grow with the qudit dimension. A mechanism adds a random combination of its generators, the changes that the gate's unit X and Z faults make to the detectors and observables. At prime q, mechanisms with a single generator (from N1 `'f'` and `'p'` gates, or from any gate only one of whose unit faults reaches a detector or observable) are merged when their generators are multiples of each other; mechanisms with more generators, such as most N1 `'d'` and N2 gates, are kept as they are. The tests include q = 1000003 and q = 2147483629.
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

Seeded DEM and `sdim.magic` samples can differ from releases before `0989e45`. The distribution is unchanged; see "Seeded outputs change" in the `CHANGELOG.md`.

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

At q = 2, `dem.sample`, `sampler.sample` and the frame samplers below take `bit_packed=True`, which returns the rows packed as stim's `bit_packed=True` does: uint8 rows of ceil(n / 8) bytes for n columns, column c in bit c % 8 of byte c // 8 (least significant bit first), so `np.unpackbits(rows, axis=1, bitorder="little", count=n)` gives the values back. The values and the random stream are those of the same call without it, so calls with and without it continue one stream. At any other q it raises a `ValueError`.

`dem.compile_sampler(seed, fast=True)` and `dem.sample(shots, seed, fast=True)` draw with the fast walk of `sdim.dem_fast`: the same law as the default walk, from another random stream, so the rows differ from the default's under the same seed and selecting it does not change the default walk. It visits each block of 256 shots mechanism by mechanism, which keeps the block's rows in cache, and draws its geometric skips without the platform's math library, so its rows are the same on every platform. On the rotated surface code memory circuit at q = 2 with p = 0.001 and one thread, at distance 5, 11 and 21, `sample(n, bit_packed=True)` takes 0.021, 0.20 and 1.4 us per shot against 0.081, 0.72 and 6.5 us for the default walk. A fast sampler draws dense and bit-packed rows, with and without `postselect`. For fired lists, sparse rows, fault-count draws or qubit mechanisms with more than 65,535 generators, compile one without `fast`.

`sample` and `compile_sampler` take `dtype=`, any native-endian integer dtype that holds q - 1, or `'auto'` for the narrowest of uint8, uint16 and uint32 that does (uint8 up to q = 256, uint16 up to 65536). For a fixed seed every dtype gives the same values, and a narrow one samples faster. NumPy subtraction on unsigned arrays wraps around (in `np.uint8`, `(0 - 1) % 3` is 0), so convert to a signed dtype before you subtract.

[Noise gates](#noise-gates) describes each form of `N1` and `N2`, what it costs, and how the DEM and the decoders represent it.

The dimension has to be prime, every detector and observable must be deterministic without noise, and noise can go up to full mixing (for example `prob <= 1 - 1/q` for flip errors). `from_circuit` checks all three and raises a `ValueError` otherwise. For small q, `dem.to_lines()` splits every mechanism into independent line mechanisms, each adding a uniformly random multiple of a single vector. At q = 2 these match stim's error models for `DEPOLARIZE1` and `DEPOLARIZE2` up to a factor of two: a line adds a uniformly random multiple of its vector, zero included, so a line printed with probability p flips its detectors with probability p/2, which is the number stim prints. At large q that expansion cannot be built, since a mechanism with k generators has (q^k - 1)/(q - 1) lines. `dem.to_generator_lines()` returns one line per basis vector of each mechanism instead, each with the mechanism's own probability, so its size does not depend on q. The basis prefers vectors that touch at most two detectors. The result is an approximation for every mechanism of rank 2 or more: each line alone has the exact law of its coordinate, but the lines of one mechanism fire independently where the mechanism fires them together. The returned `GeneratorLineModel` has `approximate` set to `True` when that is the case, and `line_mechanism` maps each line to its source mechanism. It is decoder input, not a model to sample: `sample` and `compile_sampler` raise a `ValueError` on an approximate result. The docstring at the top of [`sdim/dem.py`](https://github.com/events555/sdim/blob/main/sdim/dem.py) explains the math and the file format.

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

Threads sharing a `Program` take turns running it and reading its results or tableau. Each read sees the last completed state, not necessarily the reading thread's own shot. Calls to `Circuit.add_gate` and `add_gates` on a program's circuits can run between simulations, not midway through a run. Programs using the same circuit also take turns. For parallel simulations use separate circuits and programs. Python and NumPy still use their process-wide random streams: thread scheduling determines draw order, so serialize calls and seeding for reproducibility.

A process can fork while other threads run sdim calls. In the child those calls do not finish and their locks are released: their circuits and programs can be used and keep what the calls did so far, and a tableau or results that a call had not set yet are the program's initial ones.

An iterator does not hold a lock between chunks. Use one consumer per iterator. For a non-basis initial state, chunks run on the program's tableau, so leave the circuits and initial state unchanged until the iterator finishes. Synchronize direct edits to lists, instructions, params, results and tableau arrays yourself; the locks do not protect objects after a read returns them.

`sample_detectors(shots, method="dem")` and `iter_detectors(shots, method="dem")` sample the program's detector error model with the fast walk instead of running the frame simulator: the law of the detectors and observables is the same, the random stream is another one, and the rows are those of `DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True)` for one draw s from NumPy's global generator. It needs a computational basis initial state and what `from_circuit` needs (a prime q, and detectors that are deterministic without noise). On the rotated surface code memory circuit above at q = 2, it takes 0.021, 0.20 and 1.4 us per shot with `bit_packed=True` at distance 5, 11 and 21.

At q = 2 and 3 the frame simulator packs 64 shots into each machine word, one bit plane per word at q = 2 and two at q = 3, so a gate costs a few bitwise operations per 64 shots. It draws the same random numbers in the same order as the one-value-per-shot kernel, which every other q keeps, so the values are the same for the same seeds. Circuits with dense noise (many noise events per shot per other gate) keep the one-value-per-shot kernel, which is faster there. On the rotated surface code memory circuit with p = 0.001 and one thread, at distance 5, 11 and 21, `sample_detectors(shots, dtype='auto')` takes 0.23, 2.6 and 25 us per shot at q = 2 (stim's `compile_detector_sampler().sample` takes 0.49, 4.1 and 27 us) and 0.41, 4.6 and 42 us at q = 3, against 0.93, 10.9 and 102 us before. With `bit_packed=True` it takes 0.22, 2.3 and 23 us at q = 2, against 0.33, 3.5 and 29 us for stim's. [`benchmarks/bench_packed_sampling.py`](https://github.com/events555/sdim/blob/main/benchmarks/bench_packed_sampling.py) runs these timings for sdim, stim and xtim.

## Noise gates
`N1` applies a random Pauli X^a Z^b to one qudit and `N2` applies X^a1 Z^b1 X^a2 Z^b2 to two. The parameters of the gate set the law of that Pauli. Every form below runs exactly in every simulator path of `Program`: the frame simulator (which `sample_detectors` uses), `raw_detector_output`, the tableau and `building_error_mechanism`, and `DetectorErrorModel.from_circuit` compiles every form into an exact DEM or refuses the gate with a `ValueError` that names it.

| Form | Parameters | Cost of one gate | DEM | `to_lines` |
|---|---|---|---|---|
| `N1` depolarizing | `noise_channel='d'`, `prob` | constant | one subgroup mechanism with 2 generators | exact |
| `N1` flip or phase | `noise_channel='f'` or `'p'`, `prob` | constant | one subgroup mechanism with 1 generator | exact |
| `N2` depolarizing | `prob` | constant | one subgroup mechanism with 4 generators | exact |
| `N2` full table | `prob_dist` | q^4 entries | one table mechanism | first order, marked approximate |
| Listed Paulis | `pauli_probs` with Pauli keys | its entries | one table mechanism | first order, marked approximate |
| Classes of Paulis | `pauli_probs` with class keys | its entries, nothing in q | up to 3 (`N1`) or 15 (`N2`) subgroup mechanisms | exact |

A subgroup mechanism with probability pi adds, when it fires, a uniformly random combination of its generators, the responses of the gate's unit X and Z faults. A table mechanism fires with the total of its table and then applies one row with its share of that total. `dem.sample` and `dem.compile_sampler` draw both kinds from their exact law. The last column is about the line models that decoders read (see [Detector error models](#detector-error-models)). `to_lines` splits a subgroup mechanism exactly but needs (q^k - 1)/(q - 1) lines for rank k, so at large q decoders use `to_generator_lines`, which is exact for rank 1 and approximate from rank 2 on, for the subgroup mechanisms of every form. A table has no exact split into lines at any q.

### Depolarizing, flip and phase noise
`add_gate('N1', q, noise_channel='d', prob=p)` applies, with probability p, a uniformly random one of the q^2 - 1 non-identity Paulis. `'f'` applies X^a and `'p'` applies Z^b, with the exponent uniform on 1 .. q - 1. `add_gate('N2', q0, q1, prob=p)` applies a uniformly random one of the q^4 - 1 non-identity two-qudit Paulis. The defaults are `noise_channel='d'` and `prob=0.01`. These forms cost one number per gate whatever q is, so they are the compact forms for very large q. Each compiles to one subgroup mechanism, with pi = p / (1 - 1/q^(2n)) for depolarizing noise on n qudits and pi = p / (1 - 1/q) for flip and phase noise, and the gate is refused above full mixing, where pi would pass 1. The single generator of a flip or phase mechanism is merged with the generators of other mechanisms that are multiples of it.

### Tables of Paulis
`pauli_probs` gives one probability per non-identity Pauli. On `N1` a key is a word X^a Z^b, written `X`, `X2`, `Z3`, `XZ` or `X2Z` (an omitted exponent is 1, and `X^2Z` with a caret is accepted too), or the tuple `(a, b)`. On `N2` a key is two words joined by a comma, with `I` for the identity on one qudit, such as `Z,Z`, `X2Z,I` or `I,Z3`, or the tuple `(a1, b1, a2, b2)`. Exponents run from 1 to q - 1 in words and from 0 to q - 1 in tuples. `sdim.pauli_channel.parse_pauli_key` reads one key and lists the keys it refuses. The entries are disjoint outcomes, so their sum is the probability that the gate applies a non-identity Pauli and must not exceed 1. `pauli_probs` replaces `noise_channel`, `prob` and `prob_dist` and cannot be combined with them. `write_circuit` writes it as `pauli_probs="Z:0.01 X:0.001"`, with the keys in sorted order, and `read_circuit` reads it back exactly.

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

### Classes of Paulis for large q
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
The three mechanisms reproduce the channel exactly. Their rates differ from the class totals because independent X* and Z* mechanisms that fire together already make an X*Z* Pauli. shepherd builds its biased noise models from class keys, so one model works at every q (see [Per-Pauli and biased noise](#per-pauli-and-biased-noise)).

## Non-Clifford circuits: qudit T gates

sdim samples noisy qudit Clifford+T circuits exactly at every odd prime q below 2**31, q = 3 included, for the class of circuits below. `sdim.magic` builds the extended detector error model of I. H. Kim ("Extended detector error model", arXiv 2612.09313, and its qubit implementation [xtim](https://github.com/ikim-quantum/xtim)) for qudits. The theory, with its proofs and the tests that check every formula against a statevector at q = 3, 5 and 7, is in [`sdim/tableau/MAGIC.md`](https://github.com/events555/sdim/blob/main/sdim/tableau/MAGIC.md). Nothing in `sdim.magic` costs time or memory in q: phases are integers mod q (mod 9 at q = 3), laws are found by elimination over F_q, and no q x q matrix and no loop over residues is built. The steps are:

1. `analyze(circuit)` checks that the circuit is in the accepted class and returns its sparse model.
2. `model(circuit)` adds the fault table of the noise gates.
3. `compile_sampler(circuit)` samples detectors and observables exactly.
4. `to_dem(circuit)` exports the model, and its `to_generator_lines(approximate=True)` is the first-order model that decoders read.
5. `compile_corrector(dem)` corrects a decoder's prediction with the exact law after decoding.

shepherd runs such circuits as tasks (see [Circuits with T gates](#circuits-with-t-gates)).

### The T gate

`T` and `T_INV` (alias `T_DAG`) are diagonal: `T = diag(1, xi, xi^-1)` with `xi = exp(2 pi i / 9)` at q = 3, and `T = diag(w^(k^3 / 6))` with `w = exp(2 pi i / q)` and 1/6 taken mod q for q >= 5. So T**3 = Z at q = 3 and T**q = 1 for q >= 5. For q >= 5 this is the third-level gate of Howard and Vala (Phys. Rev. A 86, 022316, equation (24)) with gamma' = 1, up to a diagonal Clifford and a global phase. At q = 3 it is their example (0, 1, 8) of equation (28), in units of 2 pi / 9. The other form found for qutrits, `diag(xi, 1, xi^-1)`, is `X T^dag X^dag`. `sdim.gatedata.t_phase_exponent` gives the phases as exact integers.

### Which circuits are accepted

A circuit is accepted when all of the following hold:

- q is an odd prime below 2**31.
- Its gates are sdim's Clifford gates, `T`, `T_INV`, `M`, `M_X`, `RESET`, and the noise gates `N1` and `N2` with every channel that `sdim.dem` compiles. A measured qudit can be used again, with or without a `RESET`. There is no feedback.
- Its detectors and observables are linear in the measurement records, as `sdim.dem` requires.
- The T gates commute. The axis of a `T` or `T_INV` gate is the Z of its qudit pushed forward through the later Clifford gates, and the axes of every pair of T gates must commute. The test is pairwise on the gates as written.
- Every detector and observable is deterministic without noise. The test is on the circuit with its T gates (conditions (D1) and (D2) of section 7 of `MAGIC.md`). A detector whose noiseless value is a non-zero constant is accepted, and its samples are shifts from that value like every sdim sample. Removing the T gates and asking `sdim.dem` is not the same test: an accepted circuit can fail it.

At an odd prime q, a circuit with no T gate is accepted exactly when `sdim.dem` accepts it, and its model is the one of `DetectorErrorModel.from_circuit`. For an accepted circuit, every finite set of Pauli faults gives detectors and observables whose joint law is uniform on a coset, an offset plus a coin space over F_q (Theorem of section 8 of `MAGIC.md`). That is what makes the sampler exact. Without commuting axes this fails: the tests hold a circuit with deterministic detectors and non-commuting axes in which some fault sets give a law that is not uniform on a coset.

### What is refused

Every refusal is a `ValueError` (`MagicCircuitError` is a subclass whose message starts with its name, also in `err.code`). Most are raised when a model, sampler or task is built, before anything is sampled; a mismatch between a decoder's lines and the model is found only when the lines are read (`read_lines`).

| Where | Refused | Error |
|---|---|---|
| `Circuit.add_gate`, circuit files | `T` or `T_INV` at q = 2 or at composite q: sdim has no T gate there | `ValueError` |
| `Program` (tableau and Pauli frame simulators), `sdim.dem`, `sdim.dem_legacy` | any circuit with `T` or `T_INV`, before any other work. The message names the gate and its instruction and points to `sdim.magic` | `ValueError` |
| `sdim.magic` | q = 2 or composite q (only a circuit without T gates gets this far, since `add_gate` refuses T there), or q >= 2**31 (not reachable through `Circuit`, which refuses that dimension first) | `MagicCircuitError` `UNSUPPORTED_DIMENSION` |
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

Not covered, so not offered: q = 2 (xtim simulates qubits), the gates CS and CCZ, Paulis controlled by measurement results, and corrections that apply a Clifford gate before the readout (xtim's `"optimal"` and `"r2b"` rules, section 14.6 of `MAGIC.md`). shepherd samples tasks with T gates in dense batches, since the exact sampler has no sparse output.

### The analysis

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

### The model of a noisy circuit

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

### Sampling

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

### Export and the first-order decoder model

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

### Exact correction after decoding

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


## shepherd: large-scale studies
shepherd is sdim's large-scale study tool. It builds qudit error-correction experiments for codes over a prime dimension q, turns them into detector error models with `sdim.dem`, samples and decodes them in parallel, keeps the statistics in resumable results files, and turns those into threshold plots and crossing estimates. It lives in [`shepherd/`](https://github.com/events555/sdim/tree/main/shepherd), next to the `sdim` package, as its own project: sdim is the core simulator, shepherd the task automation on top of it.

shepherd is not on PyPI yet. Install it from a checkout of this repository, after sdim:
```bash
pip install -e .                    # sdim
pip install -e "./shepherd[plot]"   # shepherd, with plotting; add mwpm for the pymatching decoders:
                                    #   pip install -e "./shepherd[plot,mwpm]"
cd shepherd && python -m pytest     # shepherd's tests (sdim's run from the repository root)
```

It can then be invoked with the `shepherd` command (the same as `python -m shepherd`), or from Python, where the main names import from the package directly: `from shepherd import Study, run_study, NoiseModel, surface_code`.

### Running a threshold study
```bash
shepherd list                                   # built-in studies
shepherd run surface_cc --dry-run               # the tasks, and what is already done
shepherd run surface_cc --workers 8 --max-errors 50   # quick coarse pass
shepherd plot surface_cc                        # look; adjust the grid if needed
shepherd run surface_cc --workers 8             # full budget (tops up the coarse pass)
shepherd status surface_cc                      # per-task shots, errors, LER
```

- Results go to `results/<study>.jsonl`; plots, point tables and crossing tables go to `plots/<study>/`, one PNG per (family, noise, q, decoder).
- `run` can be stopped at any time and restarted; it resumes from the results file.
- `--where q=3 --where n=12,16` restricts a run to matching tasks (any metadata key, or `decoder`). `--ps 0.02,0.03` replaces the study's noise strengths. `--max-shots` and `--max-errors` override the study's budget.
- Run one process per results file at a time.

### What the logical error rate means
The `"ler"` experiment is a **Z-basis memory**. The data starts in the product state `|0...0>` with no encoding circuit, Z checks are measured for the given number of rounds, and the data is read out in the Z basis. A shot fails if the predicted shift of *any* of the k Z logicals is wrong. So:

- Only logical shift (X-type) errors are counted. Label results "Z-basis memory".
- `experiment_params={"basis": "X"}` builds the **X-basis memory** instead, which counts logical phase (Z-type) errors. The data is prepared in `|+...+>` (`H` on each qudit), each round measures the X checks (H_X) with an ancilla prepared by `H`, SUM gates from the ancilla to the data, and `H_INV` before its `M`, and the data is read out in the X basis (`H` then `M`). The observables are a basis of the X logicals, the rows of `CSSCode.logical_x_rref()`, which span the same classes as L_X. The circuit is the Hadamard conjugate of the Z-basis memory of the code with H_X and H_Z exchanged: with any model whose channels the Hadamard maps to the conjugate model (depolarizing to depolarizing, a Z bias to an X bias), the two give the same detector error model, provided the model leaves `H` and `H_INV` noiseless (every built-in model but `standard`) or charges them alike. Under the X basis, a model that lists `H` and not `H_INV` gives `H_INV` the rule of `H`, so `standard` charges both. A shift on I does nothing to the X-basis memory, so `code_capacity` and `phenomenological` would leave its data noiseless: the X basis refuses a `"flip"` channel on I with a `ValueError`. `z_memory_circuit(code, p=..., basis="X")` puts a phase on I instead. Task metadata records the basis, `"Z"` as before for the default, so default task ids are unchanged. Any other basis raises a `ValueError`.
- Starting from `|0...0>` instead of an encoded `|0-bar>` is exact here, because only Z-type quantities are measured. This is the standard memory-experiment convention; the argument and references are in the docstring of [`benchmarking/ler.py`](https://github.com/events555/sdim/blob/main/shepherd/src/shepherd/benchmarking/ler.py).
- For k > 1 the rate is per shot ("any logical wrong") and tends to 1 - 1/q^k at high p.
- A check coefficient other than 1 or -1 needs more than one gate. With `experiment_params={"coefficient_layout": "repeat"}`, the default, a coefficient with representative s in (-q/2, q/2] is |s| SUM or SUM_INV gates, and a code with |s| above 256 is refused with a `ValueError` (every q below 512 builds). `"multiply"` puts one SUM between a `MUL` by the coefficient and a `MUL` by its inverse on the data qudit (the inverse first in the X-basis memory), so the gate count does not depend on q. The built-in families have only 1 and -1 in H_Z and get the same circuit from both. For other codes the two are different circuits under circuit-level noise: `"multiply"` has one two-qudit gate per coefficient, and its `MUL` gates are charged as single-qudit Cliffords. `NoiseModel.mul_rule` picks the rule: the model's own `MUL` entry, else the first of `H`, `P`, `X` and `Z` it lists, else `I` when the model puts noise on a two-qudit gate. So `circuit_level` and `standard` put depolarizing noise after each `MUL`, and `code_capacity` and `phenomenological`, whose gates are perfect, leave it noiseless. The charged model has its own fingerprint, so `"multiply"` tasks get their own ids and the default layout keeps its ids. Task metadata records `coefficient_layout` only when it is `"multiply"`.

### The pieces
Modules are in [`shepherd/src/shepherd/`](https://github.com/events555/sdim/tree/main/shepherd/src/shepherd).

| Module | What it is |
|---|---|
| `qecc.py`, `codes/` | `QECC` registry and `PauliString`. A code supplies its stabilizers; logical operators are derived from them by default. `codes/css.py`: `CSSCode` (any H_X, H_Z mod q), the hypergraph product, and the repetition, surface and LaCross families. The checks are kept sparse (`H_X_sparse`, `H_Z_sparse`, see `gf_q_sparse.py`) and the logical operators come from sparse elimination, so a distance 51 surface code takes milliseconds. Also `five_qudit`, `rotated_memory_z` (work in progress: no stabilizers yet) and the placeholder `qrm_self_dual` |
| `experiment.py`, `benchmarking/` | `Experiment` registry; `"ler"` builds the noiseless Z-basis or X-basis memory circuit of a CSS code for 0 (code capacity) or more rounds; `"lrb"` and `"msd"` are placeholders |
| `noise_model.py` | `NoiseModel`: a JSON-serializable noise spec, `apply(circuit)` to make a circuit noisy, and `code_capacity`, `phenomenological`, `circuit_level`, `biased_circuit_level` |
| `study.py`, `studies.py` | `Study` (codes x noise strengths x decoders, with per-task budgets), `run_study`, and the built-in studies |
| `task.py`, `collect.py`, `stats.py` | one task (circuit + decoder), the parallel resumable collector, and its statistics |
| `decoder.py`, `decoders/` | `Decoder` registry: `union_find` (qudit union-find, hyperedges included), `pymatching`, `pymatching_keppens` (up to 2**20 matching nodes and 2**21 edges before merging), `none`, and `genie`, which is told each shot's errors and never fails (for testing); `trellis` and `perfect` are registered placeholders that raise `NotImplementedError` |
| `analysis.py` | results to tables, threshold crossings, and plots |

### Your own study
```python
# mystudy.py
from shepherd.study import Study
from shepherd.noise_model import NoiseModel
from shepherd.codes.css import CSSCode

H_X = []
H_Z = [[1, -1, 0], [0, 1, -1]]
S = Study(
    name="my_code_phenom", description="my code, phenomenological",
    experiment="ler", experiment_params={"rounds": "d"},
    codes=lambda: [CSSCode(3, H_X, H_Z, distance=3, label="mine_n3", family="mine")],
    noise=NoiseModel.phenomenological,            # (q, p) -> NoiseModel
    ps=[0.005, 0.01, 0.02],
    decoders=["union_find"], max_shots=50_000, max_errors=300)
```

```bash
shepherd run mystudy.py:S --workers 8
```

`noise` can be any function returning a `NoiseModel`, including one loaded from JSON (`NoiseModel.load("model.json")`). Each task's metadata records the noise model's name and fingerprint, so results from different models never mix.

### Per-Pauli and biased noise
A gate entry with `"channel": "pauli"` gives a per-Pauli channel in `"pauli_probs"`, which reaches sdim's `N1` or `N2` as its `pauli_probs` (see [Noise gates](#noise-gates)). The keys are written as sdim's circuit files write them, Paulis such as `"X2Z"` and `"Z,Z"` or classes such as `"Z*"` and `"Z*,Z*"`:

```json
"I":    {"channel": "pauli", "when": "after",
         "pauli_probs": {"Z*": 0.001, "X*": 3e-05, "X*Z*": 2e-05}},
"CNOT": {"channel": "pauli", "when": "after", "two_qudit_channel": true,
         "pauli_probs": {"I,Z*": 0.001, "Z*,I": 0.001, "Z*,Z*": 0.001}}
```

The model checks the keys against its dimension, and every gate given an equal table shares one stored dict. A table of class keys compiles to exact independent mechanisms when its split has no negative rate, so decoders read it exactly at any q. A table of Pauli keys compiles to a table mechanism, which decoders read to first order (`approximate_tables`).

`NoiseModel.biased_circuit_level(q, p, bias, axis="Z")` is `circuit_level` with Z-biased noise on I and SUM, built from class keys, so one call works at every q. Each channel applies a Pauli with probability p: a depolarizing part of p / bias and a Z part of p (1 - 1/bias) spread uniformly over the Paulis that are powers of Z only (`Z*` on one qudit, `Z*,I`, `I,Z*` and `Z*,Z*` on two). bias divides the probability outside the Z classes, so bias = 1 is `circuit_level` and the ratio of the Z classes to the rest is about bias - 1 at large q. A per-Pauli bias would not work at large q: the Z-only Paulis are about 1/q of the one-qudit Paulis and 1/q**2 of the two-qudit Paulis, so at q = 1000003 a channel with every Z-only Pauli 1000 times as likely as every other Pauli is still nearly depolarizing. The model refuses a bias below 1, a p at which a part is fully mixing, and a table whose rounded weights sdim's split refuses, which happens only within rounding of those limits. So `DetectorErrorModel.from_circuit` compiles the I and SUM channels of every model it builds. The shift before M and after RESET is `circuit_level`'s, which `from_circuit` refuses above 1 - 1/q, as it does for `circuit_level`. `axis="X"` puts the biased part on the X classes instead (`X*`; `X*,I`, `I,X*` and `X*,X*`) with the same weights. The `"ler"` memory is a Z-basis memory that counts shift errors, which Z errors never cause, so it sees an X bias and not a Z bias. The `surface_biased` study therefore runs `axis="X"` at bias 100. At q = 3 its crossings sit near p = 0.0065 to 0.007, and at the same p its logical error rate is higher than `circuit_level`'s, since nearly all of its gate noise is a shift. The `surface_biased_z_xmem` study runs the Z bias (`axis="Z"`) on the X-basis memory, which sees phase errors. It is the Hadamard conjugate of `surface_biased`, and the surface code is its own X/Z swap up to a relabeling of qudits, so the two studies run the same circuit up to a relabeling of qudits and detectors. A Z bias spares the Z-basis memory: on a small surface code at bias 100, the Z-basis memory fails far less often than the X-basis memory.

### Decoders at large q
`union_find` and `pymatching` read independent line mechanisms, and take an `edges` setting that says where those come from:

- `"lines"`: `dem.to_lines()`. Exact, with (q^k - 1)/(q - 1) lines for a mechanism with k generators, so it cannot be built at large q.
- `"generators"`: `dem.to_generator_lines()`, one line per basis vector of each mechanism. Its size does not depend on q. It is an approximation for mechanisms of rank 2 or more.
- `"auto"` (the default): for `union_find`, `"generators"` for every model at every q. For `pymatching`, decided per mechanism: `"lines"` when no single subgroup mechanism makes more than 8 lines, and `"generators"` otherwise. This depends on q and on the ranks the noise model produces, not on the size of the code, so a distance sweep at fixed q uses one edge model from end to end. Rank 2 at q up to 7 stays on `"lines"`, and rank 2 at q = 11 or rank 3 at q = 3 uses `"generators"`.

A model with table mechanisms (gates with Pauli keys in `pauli_probs`, or an `N2` with `prob_dist`, but not gates with class keys) is read through `to_lines(approximate=True)` or `to_generator_lines(approximate=True)` under every setting, and by `pymatching_keppens` too: each table becomes first-order lines, at most one per row, the same under both settings, and tables do not count for the `"auto"` of `pymatching`. The compiled decoder then has `approximate_tables = True`, and the task's results rows have `"approximate_tables": true` in `decoder_settings`. A model without tables decodes as before and its rows have no such key.

`"lines"` is never picked for `union_find` unless it is set explicitly, as in `QuditUnionFindDecoder(edges="lines")`. The reason is the following measurement. For union-find the generators span the same syndromes as the lines, so cluster validity over the whole model loses nothing. Clusters grow along basis vectors only, and a fault along a combination of two basis vectors costs two edges in the solution where it cost one. That would suggest lines decode better, but they do not. Measured at p = 0.006 on eight seeds of 40,000 shots, the same shots for both (d = 7 and 9, q = 3, 5, 7), `union_find` made 2.1 to 5.3 times fewer errors with generators than with lines, fewer on every seed, and decoded 2.3 to 5.1 times faster, and at p = 0.003 it was equal or better on generators at every q in the table below. The full table is in the `QuditUnionFindDecoder` docstring. On a model whose mechanisms all have rank 1 the two edge models are the same lines. For `pymatching` an edge that is a basis vector keeps the weight it has with lines, and edges that exist only as combinations are missing from the graph, so its `"auto"` keeps the exact lines where they are small.

For q > 2 use `union_find`: `pymatching` sees only which detectors fired, so some pairs of faults fail at any distance. Use `union_find` at large q. `pymatching` matches on binarized syndromes (which detectors fired, not by how much), and that loses most of what a qudit syndrome says once q is large. It still compiles and decodes at any q, but from distance 7 on it is worse than not decoding at large q (numbers below the table). Measured logical error rates on circuit-level surface codes (`LogicalErrorRate(rounds="d")`, `NoiseModel.circuit_level(two_qudit="N2")`, p = 0.003, same shots for every column of a row):

| d | q | no decoding | `pymatching`, lines | `pymatching`, generators | `union_find`, lines | `union_find`, generators |
|---|---|---|---|---|---|---|
| 3 | 3 | 0.046 | 0.0149 | 0.0149 | 0.0037 | 0.0031 |
| 3 | 5 | 0.051 | 0.0289 | 0.0292 | 0.0038 | 0.0032 |
| 3 | 7 | 0.054 | 0.0352 | 0.0352 | 0.0043 | 0.0028 |
| 3 | 17 | 0.058 | 0.0461 | 0.0465 | 0.0045 | 0.0018 |
| 5 | 3 | 0.112 | 0.0371 | 0.0370 | 0.0004 | 0.0004 |
| 5 | 5 | 0.127 | 0.0722 | 0.0731 | 0.0013 | 0.0005 |
| 5 | 7 | 0.134 | 0.0920 | 0.0931 | 0.0002 | 0.0002 |
| 5 | 17 | 0.145 | 0.1211 | 0.1230 | 0.003 | 0 in 1000 |

The `pymatching` and no-decoding columns are from 200,000 shots. The `union_find` columns are from 40,000 shots at d = 3 (20,000 at q = 7, 4,000 at q = 17) and 10,000 down to 1,000 at d = 5, so their d = 5 entries are a handful of errors each. At q = 65537 and q = 2147483629, where only generators can be built, `pymatching` gives 0.146 and 0.147 at d = 5 against 0.155 and 0.151 without decoding (20,000 shots). `union_find` on generators at those large q (p = 0.003, 40,000 shots) makes 5 to 9 errors at d = 5 against about 6,140 without decoding, and 0 to 4 at d = 7 against about 10,800, at 4 and 10 microseconds per shot. The small gain of `pymatching` at d = 5 turns into a loss as the code grows. At large q `pymatching` measured 0.29 to 0.30 at d = 7 against 0.25 to 0.275 without decoding, and 0.69 to 0.77 at d = 11 against 0.49 to 0.54. At q = 257 and d = 7 it made 596 errors on lines and 577 on generators in 2,000 shots, against 547 without decoding.

The compiled decoder holds the resolved choice in its `edges` attribute, and every results row of a decoder with settings has a `decoder_settings` entry with the settings as they resolved for that task (`{"edges": "generators"}`, never `"auto"`). A task names its decoder by a string, which builds it with default settings. To pick a setting, pass an instance under its own name: `collect(..., custom_decoders={"uf_gen": QuditUnionFindDecoder(edges="generators")})`. No decoder setting is part of a task's id, so give decoders with different settings different names. Every results row records the settings it was decoded with, and rows of one id whose settings differ in a setting that changes predictions, such as `edges`, are refused when they are summed. A setting that changes no prediction, such as `max_cluster_cells`, may differ. When the process knows the decoder (it is registered, or passed to `collect`), only the settings that decoder declares count as such. The names a row carries count only for a decoder the process has not seen. `union_find` is at version 4 since its `"auto"` moved to generators, and `pymatching` at version 2 since the edge model left the id, so results written by earlier versions keep ids of their own. `collect` refuses to resume a results file whose rows for a task record other settings than the run would use.

### Fast decoding at q = 2
`MatchingDecoder(fast=True)` lets PyMatching break ties its own way, which makes the `pymatching` decoder faster at q = 2. It is off by default. Pass it under its own name: `collect(..., custom_decoders={"pymatching_fast": MatchingDecoder(fast=True)})`.

At q = 2 the decoder decodes a block of shots with one call of PyMatching's `decode_batch`. By default the graph has 65 fault ids, so that `decode_batch` reads each observable off the same matched edges as the shot-by-shot lift, and a prediction does not depend on the path that computed it. With `fast=True` the graph has one fault id per observable, as stim's graphs have, and `decode_batch` reads the observables off 64-bit masks. On the comparison's rotated surface code memory at p = 0.001 (`benchmarks/compare`, one thread, the median of 15 timed calls in 3 interleaved rounds), `fast=True` decodes in 0.049, 0.35, 4.8 and 45 us per shot at d = 3, 5, 11 and 21. The default takes 0.067, 0.47, 7.1 and 76 us, and stim's PyMatching `decode_batch` on bit-packed shots takes 0.051, 0.34, 4.5 and 45 us, so the fast setting is within 0.95 to 1.08 times stim's time.

The correction it picks has the same total weight. On a shot with two or more minimum-weight corrections that move the observables differently, PyMatching may pick another of them, so that shot's prediction may differ from the default's. Where the minimum-weight correction is unique, the predictions are equal. We measured this on the same shots for both settings as follows:
1. On 42,000,000 shots of the comparison's memory circuits (`benchmarks/compare`: rotated, unrotated and repetition codes, noise `dep` and `biased`, 10^6 shots each), no prediction differs. They ran at d = 3, 5, 11 and 21 at the noise rates of the comparison's logical-error-rate cells (p = 0.005 for the surface codes, 0.01 for the repetition code), and at d = 3, 5 and 11 at p = 0.01 and 0.03.
2. On shepherd's surface code memories at the even distances 4 and 6 (`NoiseModel.circuit_level`, p = 0.01 and 0.03, 10^6 shots each), where an even distance makes such ties common, 1,459 predictions differ. Each one is a tie: PyMatching reports the same matching weight for both settings, and a shortest-path search on PyMatching's integer edge weights finds both observables among the corrections of that weight.
3. The logical error rates agree within statistical error on every circuit (two-proportion |z| <= 0.35). On the same shots, ties can still lean one way: at d = 4 and p = 0.01, 205 shots fail only with `fast=True` and 127 only with the default, out of 25,628 failures.

The setting changes nothing at q >= 3, where every pass lifts the matched edges to powers in Z_q and only `decode_to_edges_array` returns them. It also changes nothing with more than 64 observables, for a graph with an edge weight that PyMatching rounds to 0, and with `correction="exact"`. Since q >= 3 and more than 64 observables structurally prevent the fast path, those models omit `"fast"` from their resolved `decoder_settings`, so this option does not make their settings conflict with the default. For other cases where decoding falls back to the default, such as a zero-weight edge or `correction="exact"`, the explicitly selected setting remains recorded. Its predictions are deterministic, and a shot's prediction does not depend on the other shots of its block.

### Circuits with T gates
A `Task` whose circuit has a `T` or `T_INV` gate is sampled exactly by `sdim.magic` (see [Non-Clifford circuits](#non-clifford-circuits-qudit-t-gates)). Its `dem()` is the circuit's `MagicDetectorErrorModel`, decoders are compiled from its first-order lines (`to_generator_lines(approximate=True)`), and `postselection` works as for a Clifford task. The lines are built once per model, in the collecting process, and not at all for a decoder with `reads_mechanisms = False` such as `"none"`, which is compiled from the exact model. The exact sampler has no sparse form, so such tasks are sampled in dense batches. A task without T gates gets the model and the id it had before, and a `Study` whose experiment emits T gates gets the same tasks. The exact sampler draws neither shots of a fixed fault count nor the mechanisms that fired in a shot, so for a task with T gates `collect` refuses `sampling="fault_count"` and a decoder that sets `needs_fired` (the `genie`, below) with a ValueError before anything is sampled, and `shepherd.debug.failed_shots` refuses the task.

`Task(circuit, decoder, correction="exact")` corrects each prediction after decoding with `sdim.magic.ExactCorrector` (above): the worker decodes with `decode_shots_with_lines`, reads the fired lines as faults and predicts the readout of largest probability given them and the syndrome. It needs a decoder that names its lines (`Decoder.names_lines`: `"union_find"` and `"pymatching"`; every other decoder is refused, see [What is refused](#what-is-refused)), and is refused for a circuit without T gates, whose first-order prediction is already exact. The default `correction="first_order"` keeps every id; an exact task has its own id, and its rows record `"correction": "exact"` in their decoder settings. On the memories and the T state verification circuit measured so far the exact prediction equals the first-order one on every shot, so it has not lowered a logical error rate yet (see [Exact correction after decoding](#exact-correction-after-decoding) and `benchmarks/README.md`).

### Rare events: fault-count sampling, the genie and failed shots
At low noise almost every shot has a fault count K near its mean and decodes correctly, so direct sampling needs about 100 / LER shots for 100 failures. `collect(..., sampling="fault_count")` samples each task by K instead. For each k of a window it draws shots in which exactly k mechanisms fire (`sample_with_fault_count`), decodes and post-selects them as the direct mode does, and estimates the logical error rate as sum_k P(K = k) f_k, with P(K = k) exact.

```python
from sdim import Circuit
from shepherd.task import Task
from shepherd.collect import FaultCountSampling, collect

circuit = Circuit(2, 3)
circuit.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[0] - rec[1]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
tasks = [Task(circuit, "union_find")]
stats = collect(tasks=tasks, num_workers=0, max_shots=10_000, save_resume_filepath="fc.jsonl",
                sampling=FaultCountSampling(tail_tolerance=1e-12, allocation="neyman"))
e = stats[0].fault_count.estimate()      # estimate, standard_error, upper_bound, per-k rates
```

- The window. By default it runs from the largest kmin with P(K < kmin) <= `tail_tolerance` to the smallest kmax with P(K > kmax) <= `tail_tolerance` (default 1e-9), so it sits around the mean of K. `kmin` and `kmax` fix it by hand. The mass outside goes into the results as `below` and `tail` and into `upper_bound`, so set the tolerance well below the rate you expect.
- The shots per k. `max_shots` counts the shots of all strata of a task. `max_errors` counts effective errors, r**2 (1 - r) / s**2 for the estimate r and its standard error s, about 1 / (relative standard error)**2, as the errors of direct sampling are; the raw errors of the strata would stop a task early, since most come from strata of many faults. The first batch of a task in a run covers `start_batch_shots` shots per stratum, and later ones follow `max_batch_shots` and `target_batch_seconds`. `allocation="even"` (the default) gives every stratum the same number of shots. `"neyman"` gives shots in proportion to P(K = k) sqrt(g_k (1 - g_k)) with g_k = (errors + 1) / (kept + 2), which moves them to the strata that dominate the estimate as failures show up. Without always-on mechanisms, K = 0 gets one shot, which gives f_0 exactly.
- Post-selection. A discarded shot is neither a failure nor a kept shot. With a_k and b_k the fractions of stratum k that failed and that were kept, the estimate is the rate among kept shots, sum_k P(K = k) a_k / (1 - sum_k P(K = k) (1 - b_k)), with a delta-method standard error. Strata that were not sampled count as kept without failure. Without discards it is sum_k P(K = k) f_k. `sdim.fault_count.estimate_from_counts` has the details.
- The results file. Each row has a `fault_count` object with the window, `below`, `tail`, the per-k columns `k`, `probabilities`, `shots`, `errors`, `discards`, `rates` and `rate_errors`, and the `estimate`, `standard_error`, `zero_failure_bound` and `upper_bound` of the row's shots. Summing rows adds the counts per k and computes the rest again, so a run resumes as in the direct mode. A fault-count task has its own id (`task.strong_id("fault_count")`), so one file can hold both modes of a task, and `TaskStats.logical_error_rate` and `analysis.load_results` give the stratified estimate for it. The raw `shots`, `errors` and `discards` of such a row follow the split among strata, so `load_results` also gives `discard_rate`, `effective_shots` and `effective_errors` (`TaskStats.effective_counts`), and the threshold fit and crossings read those, so fault-count rows are fitted like direct ones.
- Speed. On the q = 3 surface code with p = 0.003 and union-find, one worker decodes about 26,000 fault-count shots per second at d = 7 (window 0 .. 30) and 2,000 at d = 21 (window 158 .. 345), against 131,000 and 2,900 direct shots. A fault-count shot costs more because the window reaches well above the mean of K, where shots have more defects. It still pays off at low rates, where each stratum near the failures gets its share of the shots.

The `genie` decoder predicts each shot's observables by replaying the mechanisms that fired in it (`CompiledDemSampler.apply_fired`), so its rate is exactly 0. It sets `needs_fired = True`, so the worker draws the fired lists for its tasks and calls `decode_shots_fired(detections, fired, sampler)`. Other decoders do not get lists, and their path and speed are as before. By default the genie also checks that each list replays to its row's detectors, so a pipeline that mixes up shots fails loudly. Run it next to a real decoder on the same tasks to separate decoder failures from pipeline errors.

`shepherd.debug.failed_shots(task, shots, seed, limit=10, *, fault_count=None, custom_decoders=None)` replays a seeded batch of a task and returns the shots its decoder gets wrong, each with its non-zero detectors, the predicted and true observables, and the mechanisms that fired with their `source` (the noise gate), probability and coefficients. The seed fixes the batch, and `fault_count=k` draws shots with exactly k firings, where failures are common.

### Results that must not be mixed
A task's id (its `strong_id`) hashes its detector error model, its decoder and the decoder's `version`, its postselection and its metadata. Results are added together only when all of these match, so:

- bump a decoder's `version` whenever a change alters its output;
- a new sdim release that changes DEM text starts new ids, and so new results;
- adding a metadata key orphans the results collected without it.

## Primary References
<a id="1">[1]
</a> Aaronson, Scott, and Daniel Gottesman. “Improved Simulation of Stabilizer Circuits.” Physical Review A, vol. 70, no. 5, Nov. 2004, p. 052328. arXiv.org, https://doi.org/10.1103/PhysRevA.70.052328.

<a id="2">[2]
</a>de Beaudrap, Niel. “A Linearized Stabilizer Formalism for Systems of Finite Dimension.” Quantum Information and Computation, vol. 13, no. 1 & 2, Jan. 2013, pp. 73–115. arXiv.org, https://doi.org/10.26421/QIC13.1-2-6.

<a id="3">[3]
</a>Gottesman, Daniel. “Fault-Tolerant Quantum Computation with Higher-Dimensional Systems.” Chaos, Solitons & Fractals, vol. 10, no. 10, Sept. 1999, pp. 1749–58. arXiv.org, https://doi.org/10.1016/S0960-0779(98)00218-5.

## Secondary References

<a id="1a">[4]
</a>Farinholt, J. M. “An Ideal Characterization of the Clifford Operators.” Journal of Physics A: Mathematical and Theoretical, vol. 47, no. 30, Aug. 2014, p. 305303. arXiv.org, https://doi.org/10.1088/1751-8113/47/30/305303.

<a id="2a">[5]
</a>Greenberg, H. (1971). *Integer Programming*. Academic Press. Chapter 6, Sections 2 and 3.

<a id="3a">[6]
</a>Extended gcd and Hermite normal form algorithms via lattice basis reduction, G. Havas, B.S. Majewski, K.R. Matthews, Experimental Mathematics, Vol 7 (1998) 125-136


