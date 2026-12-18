# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Common Changelog](https://common-changelog.org/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-09-19

### Added

- Initial release of sdim
- Added MEASURE_RESET gate.

### Changed

- Move `sdim` module to parent level
- Update `README.md` to include PyPI information and example circuit.

### Removed

- Remove `/src/` folder


[1.0.0]: https://github.com/events555/sdim/releases/tag/v1.0.0

## [1.1.0] - 2024-09-19

### Added

- Allow `Program.simulate()` to take argument `shots`
- Modified return of `Program.simulate()` to be multidimensional list when `shots>1`

### Changed
- Update `print_measurements()` to support `shots==1` and `shots>1`
- Rename `composite.md` to `COMPOSITE.md`

[1.1.0]: https://github.com/events555/sdim/releases/tag/v1.1.0

## [1.2.0] - 2024-11-19

### Fixed

- Fix incorrect phase calculation on H_INV implementation in `tableau_prime.py`
- Fix incorrect tableau conjugations for P_INV and H_INV for documentation
- Fix implementation in prime dimensions for SWAP gate 

### Added
- Add empty `surface_code.ipynb` to examples
- Add Optional `stabilizer_tableau` to `MeasurementResult` dataclass 
- Add `record_tableau` argument to `simulate()` to record final stabilizer tableau before measurement
- Add unit test for SWAP gate
- Add automated GitHub action workflow for PyPi deployment from `main` and `dev` branch to PyPi and TestPyPi respectively

[1.2.0]: https://github.com/events555/sdim/releases/tag/v1.2.0

## [1.3.0] - 2025-02-18

### Added
- Add noise validation with `test_noise_and_io.py` using PyTest framework.
- Add Cirq definitions for CZ and its inverse gates.
- Add PauliFrame simulator to sample from measurement distribution faster
- Add tests for syndrome extraction
- Add arguments to GateData for noise support
- Add TODO.md
- Add helper functions for integrated PauliFrame simulator (ie. convert to numpy array to MeasurementResult list)

### Changed
- Update `circuit_io.py`  to support named parameters single-qudit gates.
- Included support for inverse symbol of Hadamard in the Cirq circuit diagram.
- Update .gitignore
- Change numpy version requirements

### Fixed
- Fix reset gate not properly working for dimensions greater than 2
- Fix sign convention on CZ, where prior CZ_INV was being treated as CZ and vice versa

[1.3.0]: https://github.com/events555/sdim/releases/tag/v1.3.0

## [1.3.1] - 2025-04-05

### Added
- Add `CITATION.cff`
- Add a test for RESET in the Pauli frame sampler

### Fixed
- Fix RESET in frame mode (`shots > 1`) not recording its measurement round, so later rounds of that qudit were shifted by one and the last round held uninitialized values

[1.3.1]: https://pypi.org/project/sdim/1.3.1/

## [1.3.2] - 2026-01-23

### Changed
- Two-qudit gates keep their keyword parameters in `params`; they were dropped before

### Added
- Add the two-qudit Pauli noise gate `N2` (alias `NOISE2`). Its `prob_dist` gives the probability of each of the d**4 two-qudit Paulis (x1, z1, x2, z2) in lexicographic order. Like `N1`, it is only sampled by the Pauli frame simulator

### Fixed
- Fix `write_circuit` printing "Gate is ..." for every gate

[1.3.2]: https://pypi.org/project/sdim/1.3.2/

## [1.3.3] - 2026-01-26

### Changed
- `N2` raises a ValueError when `prob_dist` does not have d**4 entries, instead of acting as the identity

### Fixed
- Fix the default `N2` distribution, which summed to d**8 instead of 1, so `N2` without `prob_dist` failed in frame mode. It is now uniform over all d**4 two-qudit Paulis

[1.3.3]: https://pypi.org/project/sdim/1.3.3/

## [1.3.4] - 2026-06-01

### Changed
- **Breaking:** `Program.simulate(shots > 1)` in frame mode returns `(measurements, detectors)`. `detectors` is a dict whose `'detectors'` and `'logicals'` lists hold a `{'label', 'data'}` entry per gate, with one value per frame shot (the reference shot is not included)
- `Circuit.add_gate` can add a gate without qudits, for the detector gates
- `write_circuit` quotes parameter values and `read_circuit` splits lines with `shlex`, so detector expressions with spaces and gates without qudits can be read back
- `N2` with a `prob_dist` of the wrong length acts as the identity again instead of raising

### Added
- Add `DETECTOR` (aliases `DETECT`, `D`) and `LOGICAL_OBSERVABLE` (aliases `LO`, `LOGICALOBSERVABLE`, `OBSERVABLE`) gates. They take an `expr` over earlier M and M_X records, such as `"rec[-1] - rec[-2]"`, and an optional `label`, and are evaluated mod d on the measurement flips of each frame shot
- Add a `TICK` gate, which does nothing

### Fixed
- Fix frame mode (`shots > 1`) failing with "Empty or invalid measurement results format" when qudit 0 is never measured

[1.3.4]: https://pypi.org/project/sdim/1.3.4/

## [1.4.0] - 2026-10-06

### Changed
- **Breaking:** `M_X` leaves the measured qudit in the matching X eigenstate (H_INV, M, H), so repeating `M_X` repeats its outcome. A single `M_X` gives the same outcomes as before
- **Breaking:** `N2` takes `prob=` for two-qudit depolarizing noise (a uniformly random non-identity two-qudit Pauli with probability `prob`) and defaults to `prob=0.01`. Without parameters it used to apply a uniform distribution over all d**4 Paulis. A dense `prob_dist` is still accepted
- **Breaking:** `circuit * n` returns a new circuit and leaves `circuit` unchanged (it used to extend `circuit` in place and return it); `circuit *= n` repeats in place
- Depend on `cirq-core` instead of the `cirq` metapackage and drop the unused `Diophantine` and `networkx` dependencies; install `cirq` yourself if you need its vendor packages. The dependency floors are the oldest releases that pass the tests: numpy 1.23.2, sympy 1.9, cirq-core 1.0 and numba 0.57
- **Breaking:** `add_gate` rejects a target on a one-qudit gate (`add_gate('X', 0, 1)` used to drop the target silently; give several qudits as a list). `read_circuit` and `Circuit.from_operation_list` go through `add_gate`, so a .chp line such as `M 0 1` written by an earlier version no longer loads: write it as `M 0` and `M 1`
- `add_gate` rejects unknown noise parameters, malformed `prob_dist`, out-of-range probabilities, a two-qudit gate given one qudit or the same qudit twice, a one-qudit gate given no qudit, `None` in a list of qudits, and a `MUL` scalar that is not an integer coprime to d; a qudit index that is not an integer raises TypeError
- Compile the prime-dimension tableau, the Pauli frame sampler and the DEM sampler with numba. A 400-qudit, 13k-gate noisy circuit at d = 1000003 takes about 0.1 s per tableau shot and about 0.5 s for 2000 frame shots. The first run after installing compiles the kernels once (a few seconds for each part of sdim used, up to about 20 s in all); later runs load them from numba's cache, and an install where numba cannot write a cache compiles them in each process
- Sample noise lazily in the frame sampler, so memory no longer grows with shots times noise gates
- Detector expressions reject out-of-range `rec[...]` indices with a ValueError instead of wrapping them around the number of records
- Negative qudit indices count from the end of the program's qudits in every simulation mode, and indices outside the program raise
- `Program(circuit, tableau=...)` with an initial state other than a computational basis state samples the shots after the reference shot with the tableau, with the same output as the frame sampler
- `read_circuit` takes a path as given (absolute or relative to the working directory) before trying it relative to the directory above the package (the repository root in a source checkout), `write_circuit` writes to `circuits/` in the working directory instead of next to the installed package, and both read and write .chp files as UTF-8
- Dimensions must be below 2**31

### Added
- Add `sdim.dem`: compact, exact detector error models for prime dimensions (`DetectorErrorModel.from_circuit`, `sample`, `compile_sampler`, `to_lines`, `merge_lines`, `write_to_file`, `read_from_file`), one mechanism per noise gate independent of the dimension. `sample` and `compile_sampler` take an int, a sequence of ints or a `np.random.SeedSequence` as seed; each block of 256 shots starts from SplitMix64 outputs of the seed and the block index, so a seeded stream gives the same rows for any thread count and batch sizes and does not repeat within 2**70 shots. A `CompiledDemSampler` cannot be copied or pickled; compile one per consumer, each with its own seed
- Add `sdim.dem_legacy`, the enumerating detector error model for small dimensions
- Add the multiplication gate `MUL` (aliases `MULT`, `MULTIPLY`), which takes the scalar as `a`
- Add `raw_detector_output=True` to `Program.simulate`, which returns the detector and observable data as two arrays indexed (index, shot)
- Add a GitHub Actions workflow that runs the tests on Python 3.11 to 3.14, at the declared dependency floors, from the built wheel, weekly, and on the next Python with pre-releases; warnings from sdim's own code fail the tests
- Add a surface-code memory example to `examples/surface_code.ipynb`, which was empty

### Removed
- Remove the column-reduction heuristic and the Diophantine solver from composite-dimension measurement, which is now always exact; `simulate(exact=...)` is accepted but has no effect

### Fixed
- Fix `N1` and `N2` being ignored by the tableau simulator (`shots == 1`, `force_tableau=True` or `record_tableau=True`)
- Fix `N1` without `noise_channel`, or with the older `channel` key, raising a KeyError in frame mode
- Fix `Circuit` building a d**4 array for the default `N2` distribution, which took about 10 s at d = 101 and needed 32 GiB at d = 257
- Fix int64 overflow in the tableau and the frame sampler at large dimensions, which silently changed measurement outcomes
- Fix frame-sampler detector and observable values that left int64: unreduced coefficients (such as `(10**13 + 7)*rec[-1]` at d = 1000003), dimensions near 2**31, and products or powers of records gave wrong values without an error, and integer literals of 2**63 or more raised OverflowError under NumPy 2 (below 2**64 they gave wrong values under NumPy 1.x). Detector expressions made of integer literals, `rec[j]`, `+`, `-`, `*`, `**` by a non-negative literal and `%` by a literal that d divides are now evaluated exactly mod d, also when written over several lines; other expressions are evaluated with NumPy int64 arithmetic as before, which is exact as long as their intermediate values stay within int64
- Fix frame-sampler measurement outcomes under NumPy 1.x for d > 2**30, which added the records to the reference outcome in int32
- Fix composite-dimension tableaus: periodic reduction mod d flipped signs for even d, measurement could return impossible outcomes, and M, M_X and RESET on a negative qudit index measured in the wrong basis
- Fix detector expressions that combined absolute indices (`rec[2] + rec[0]` read one record twice) or, in appended circuits, used the first circuit's detectors
- Fix frame mode for `Program(circuit, tableau=...)`, which assumed the all-zero state and returned random outcomes flagged deterministic
- Fix `append_circuit` with a circuit that has more qudits, which raised IndexError in every mode, and stop it from modifying the appended circuits
- Fix `simulate(show_measurement=True)` running a one-shot circuit a second time to print it, and reprinting every earlier shot with `force_tableau=True`
- Fix `simulate(shots=n, show_measurement=True)` printing only the first, noiseless reference shot with the Pauli frame sampler, and with an initial tableau that is not a computational basis state: every shot is now printed once, numbered 1 to n, with the values returned
- Fix a two-qudit gate given one qudit, which made the frame sampler apply the missing half of the gate to the last qudit
- Fix NumPy integer dimensions and qudit indices breaking `MUL`, composite-dimension measurement and `add_gate`
- Fix `import sdim` failing on a read-only install with no writable cache directory, and overflow warnings with `NUMBA_DISABLE_JIT=1`
- Fix RESET recording the noiseless outcome in frame mode
- Fix frame mode (`shots > 1`) failing on circuits without measurements
- Fix circuit files losing `prob_dist` and other gate parameters on a write/read round trip
- Fix `read_circuit` dropping negative qudit indices, `Circuit.from_operation_list` dropping gate parameters, and SWAP and N2 in `generate_random_clifford_circuit(gate_set=...)`
- Fix `circuit_to_cirq_circuit` for SWAP, M_X, RESET, N2 and the detector gates, and the inverses and powers of sdim's cirq gates (`cirq.inverse` of Z gave Z)
- Fix `dem_legacy.from_circuit` printing progress lines and failing on circuits with no noise or a single noise outcome
- Fix `pip install sdim` failing on Python 3.15, and package metadata that named only the first author and listed contradictory GPL classifiers
- Fix the documentation workflow

[1.4.0]: https://pypi.org/project/sdim/1.4.0/

## [2.0.0] - 2026-12-15

Each entry below compares its change with the build before it, so "unchanged" or "byte for byte the
same" in one entry can be undone by a later one. In particular, the seeded rows of the DEM samplers
and of `sdim.magic`'s sampler change (see "Seeded outputs change"), the last bit of merged
probabilities and of some rank >= 2 line probabilities changes (see "Merging independent
mechanisms"), seeded results on Windows change once (see "Draw random Pauli exponents"), and the
frame samplers' seeded rows change (see "The frame samplers draw a chain stream").

- `sdim.wide.compile_sampler` samples Clifford detector shifts from signed circuit templates at arbitrary integer dimensions with Python integers. The fixed-width circuit and DEM APIs keep their existing dimension checks. As with `sdim.dem`'s compiled sampler, calls from several threads take turns, a sampler cannot be copied or pickled, and N1 and N2 probabilities above full mixing are refused. `iter_sparse` checks its shot count when it is called, not at the first `next()`.
- `CompiledDemSampler.sample_into(detectors, observables)` reuses dense output buffers across batches without changing the seeded stream.
- The frame samplers draw a chain stream (`sdim.frame_chain`), so their seeded rows change:
  `Program.sample_detectors` and `iter_detectors`, `sample_measurements` and `iter_measurements`,
  dense and `bit_packed=True`, and the frame shots of `simulate`, at q = 2 and q > 2. The law of
  the rows is unchanged, and `sample_detectors(shots)` still gives the frame values of
  `simulate(shots + 1)`. Each block of frame shots draws from xoshiro256** generators keyed by the
  stream's seed (still one draw from NumPy's global generator) and the block: one fill generator
  for the frame's random rows, and four skip lanes and an aux generator for each group of noise
  mechanisms with equal noise. Groups go by the content of their tables and distributions, not by
  where they are held. No group's draws depend on another's, so the detector samplers walk only
  the groups whose mechanisms reach a detector or observable, and never draw a fill. The skips
  keep the precision rule of `sdim._geometric`. At q = 2 the vector of a mechanism on two or four
  coordinates takes the 11 low bits of its skip draw first, which the skip does not read. A
  one-qudit `pauli_probs` table (class keys at any q, X, Y and Z at q = 2) that fires by geometric
  skipping is split into independent subgroup mechanisms on X, Z and the full group when it has
  such a split. Their rates are computed exactly from the table's float probabilities, with
  Fractions, and each is rounded once to the nearest float. A rate of exactly 0 drops its
  mechanism (the X mechanism of a channel with equal X and Y weight at q = 2), and a negative rate
  or a non-positive Fourier coefficient keeps the table as one categorical mechanism.
  `NoiseModel.table_probs` carries the probabilities; a noise model without them keeps its tables
  whole. In the biased repetition memories, the Z-only mechanism reaches no detector, so it is
  never walked. Native and numba kernels give the same bytes on every instruction set, and
  `SDIM_FRAME_CHAIN=0`, or a shot count beyond int64, keeps the previous stream. The new native
  runners are `ChainRunner` (q = 2) and `ChainRunnerQ` (q > 2), and `PackedDraw2.set_chain` makes
  the packed draw pass draw the chain stream. The 179 changed fingerprint keys, all frame-sampler
  outputs, are listed in `benchmarks/fingerprints-changes-frame-chain.txt`, and
  `benchmarks/compare/frame_stream_check.py` compares the two streams' detector statistics.
- Documentation notation: q is now the qudit dimension and d the code distance
  (previously d and L). Parameter names, CLI options, error messages, benchmark and
  fingerprint keys and earlier changelog entries are unchanged. Python docstrings and
  comments use the same notation, and so do the tables and headings that the comparison
  harness writes into `benchmarks/COMPARISON.md`.
- Documentation layout: the README is a short overview again, in the layout of 1.x. The detailed
  guides that had grown inside it moved, unchanged apart from headings and links, to `docs/`:
  `installation.md`, `dem.md` (detector error models and sampling), `noise.md`, `t-gates.md`
  (non-Clifford circuits, whose examples `tests/test_readme_magic.py` runs) and `shepherd.md`.
- shepherd: `get_study("path/to/file.py:NAME")` splits at the last colon, so Windows paths with a
  drive letter and POSIX paths containing a colon load the file. A name with a colon after `.py:`
  (such as `x.py:A:B`) is now looked up as a built-in study and raises "unknown study".
- Reading `Circuit.operations` makes the list of `CircuitInstruction`s, which is the circuit's from
  then on. Later compilations (DEM, frame sampler) walk that list and are slower than from the
  packed operations that `add_gate` and `add_gates` keep: 2.8x for the DEM compilation of a 150-round
  repetition code and 3.2x for the frame sampler's first call, which are still 3.2x and 2.7x
  faster than before these changes.
- `Program.initial_tableau` is a property that makes the default initial tableau the first time
  it is read. Reading, setting, deleting and pickling it work as for the attribute it was.
- Known behaviour: for a shot count of 2**63 or more, which no array can hold, the frame samplers
  (`sample_detectors`, `sample_measurements`, `iter_detectors`, `iter_measurements`) raise an
  exception whose type depends on whether the numba kernel that seeds the noise has already been
  compiled in the process (in a fresh process ValueError, OverflowError or numba's TypingError,
  depending on the sampler and the count; after any ordinary call, OverflowError "int too big to
  convert").  This predates the extension and is identical with and without it, after the same
  draws: with the extension, such a call in a process whose ordinary calls have not yet seeded the
  noise runs, in the calling thread, as without the extension, and afterwards it raises that
  OverflowError (before, the extension raised OverflowError or a nanobind TypeError in a fresh process).

- `sample_measurements(method="tableau")` now copies a custom initial tableau once per shot,
  just like `simulate()`, even when the compiled runner declines the tableau. A copy hook no
  longer consumes extra randomness or raises one shot early.

- Reading `Circuit.operations` no longer forces small, noiseless single shots back to the
  gate-by-gate loop with the native extension. The exposed list and detector expressions are
  checked afresh on every call. The packed qubit engine skips untouched rows during collapse
  and reuses X support between measurements. `simulate()` still returns a list of real
  `MeasurementResult` objects; on the stock qubit path it defers wrapping each result in a
  one-shot list until `measurement_results` is read or the program is copied or pickled.
- The tableau array path uses the same stock-generator draws as the object path. A fresh
  identity shot with stock draws no longer compiles a numba reduction for an already reduced
  native tableau.
- Noiseless native shots from the default identity at odd prime dimensions can now keep
  the final tableau in private storage until read. Only released storage is reused; reading
  the tableau still gives independent, mutable NumPy arrays.
- Native tableau compilation writes exposed instruction lists directly into program rows.
  Ordinary instructions and their measured indices are prepared in one pass without
  caching mutable instructions. On exposed lists the Clifford and detector checks
  share a gate-ID scan, still refusing T gates before parsing any detector.
  Unusual rows still use the general compiler.
  Repeated runs on an unexposed circuit check the cached Clifford and record results
  together, still re-reading detector expressions and invalidating both on append.
  The up-front detector check handles simple relative record indices without a regex pass,
  keeping the full Python parser for other expressions.
- Packed shots starting from the default qubit state reuse a known Z measurement until a
  gate can change it. RESET still records the pre-correction value and applies the correction.
  During runs of qubit projections, the native engine skips groups of rows with no
  support in the pivot column and rebuilds its index after entangling gates.
- The native one-shot path makes and initializes the first stock `MeasurementResult`, then
  allocates all the others before calling the dataclass's `__init__` on each. CPython 3.12
  then runs the collection those allocations schedule once, at the second result, instead
  of every ~700 results, each promoting the results made so far: at rotated d = 31
  (59,521 results) the previous build ran a generation-2 collection on 14 of 24 calls, this
  build 2 in 41 calls. The first result is initialized first because each new instance
  shrinks the class's shared attribute keys: with all of them allocated before any stored a
  field, every instance in the process would hold a dict of its own. A replaced class,
  initializer or initializer body is still called, also when it was replaced before
  `sdim.program` was first imported. A runner cached on a circuit no longer keeps that
  circuit's later `operations` list alive.

- `Program.sample_measurements(shots, method="tableau")` runs each shot on the stabilizer tableau,
  noise included, as `simulate(shots=1)` does, and returns the outcomes as an array (one column per
  M, M_X and RESET in circuit order, as the default `method="frame"`) without building a
  `MeasurementResult` per outcome. Row s holds the values of the s-th of `shots` successive
  `simulate(shots=1)` calls, with the same draws from `random` and `np.random`; afterwards
  `measurement_results` (made when first read) and `stabilizer_tableau` are those of the last shot.
  `simulate` itself is unchanged. `iter_measurements` has no `method` argument.
- A tableau shot whose random draw raises now leaves the same tableau, phases included, as the
  gate-by-gate loop at q = 2 too: the packed engine (native and numba) set the measured row's phase
  before the draw, so the phase of that row differed.
- `simulate` and the array samplers keep the result of the detector record-reference check of an
  operation store until its next append, used while its detector params hold the same expressions
  (read in one native pass), so a repeated call does not parse them again.

- The one-shot q = 2 tableau `simulate` draws its random outcomes in C++ when the generator is
  stock: `random.Random` (or a subclass that keeps its `choice`, `_randbelow` and `getrandbits`),
  as the module's or `private_draws`'s generator. It calls the generator's own `getrandbits` as
  `random.Random._randbelow` does, so the outcomes and the generator state are unchanged; any other
  generator or a patched `random.choice` is still called per draw, in the gate loop as before, which
  keeps each outcome as the draw returns it (a float, a NumPy integer, an int past int64). The shot makes its
  `MeasurementResult` objects in the same native call (no record arrays), with an operation-to-qudit
  table and a presized flat list. Types, attributes, pickles and the results kept before a draw
  that raises are as before. `tableau_run` step of `benchmarks/compare`, ms, before / after:
  rep d = 3 0.040 / 0.038; rotated d = 17 5.04 / 4.32; unrotated d = 17 12.4 / 11.4 (Stim 0.004,
  2.12, 5.73). Most of the d = 17 time left is making the results (about 0.16 us each, 18497 at
  unrotated d = 17); the engine alone is 1.8 and 5.0 ms.

- `Program(circuit)` makes its default tableau (the identity `ExtendedTableau(n, d)` and its copy
  as the initial tableau) when either is first read, not in `__init__`. A one-shot `simulate` that
  never reads it starts the packed q = 2 engine, or the q > 2 shot, from the identity directly.
  Attributes, `vars()` order after a read, pickles, copies and the sharing between the two tableaus
  are as before. One shot of a single circuit takes the native shot at any size (it was the numba
  loop under a work threshold), and the q = 2 engine's gates and `det_phase` touch only the words
  they need. `Program.simulate` documents its seeding (seed `random` for measurements and
  `np.random` for noise). `tableau_run` step of `benchmarks/compare`, ms, before / after: rep
  d = 3 0.202 / 0.040; rotated d = 17 9.99 / 5.04; unrotated d = 17 24.1 / 12.4 (Stim 0.004, 2.12, 5.73).

- The q = 2 event frame sampler (`sdim.frame_events`) runs in C++ when the extension is present
  (`EventRunner`, native/src/frame_events.cpp): the same xoshiro256** draws in the same order,
  Lemire's draws, the libm-free skips of `sdim._geometric` (compiled with `-ffp-contract=off`) and
  the same jumps over the fill runs, so the bytes are those of the numba kernel, which remains the
  path without the extension. The generator's outputs and the logarithms of the skips are made in
  batches (AVX-512 when the extension's instruction set is avx512, the same correctly rounded
  operations otherwise), the firing gates of a block come from per-block buckets (or a scan of
  every gate where most of them fire), a gate's columns are toggled as up to eight inline entries,
  and bit-packed rows are written in place. All 1726 fingerprints are equal in every mode, with
  `XLIBM_MODE=2` too, and 756 randomized cases (q = 2, 3, 5, 65537; three codes; four noise models;
  0 to 20000 shots; int64, auto and bit-packed; arrays and iterators) are byte-identical to the
  previous build. One thread, median of 3 processes of `benchmarks/bench_frame_scale.py`, us per
  shot before / after / xtim, unpacked then packed: rotated d = 25 13.9 / 7.92 / 10.1 and 10.2 /
  5.17 / 6.95; unrotated d = 25 36.8 / 17.5 / 20.5 and 25.4 / 12.3 / 14.8; repetition d = 25
  0.275 / 0.184 / 0.236 and 0.193 / 0.095 / 0.095 (a tie).

- The event frame sampler also runs at q > 2 (any q below 2**31) with the C++ extension
  (`EventRunnerQ` and `frame_events_analyze_q`, native/src/frame_events_q.cpp, a file of its own so
  that the q = 2 runner compiles as before). The analysis is the transpose of the frame kernels mod
  q, and an event adds its exponent times a coefficient mod q to each of its columns. A fill's
  Lemire draw on q can reject, so it cannot be jumped over: the runner makes every fill output,
  several generator lanes at a time, marks the ones a fill rejects, counts past them and discards
  them. The noise draws and skips are the frame kernels', so seeded outputs are unchanged. All
  1726 fingerprints are equal in every mode (5 modes at q = 2 and 3, and under `XLIBM_MODE=1` and
  `2`), and 1638 randomized cases (q = 2, 3, 5, 7, 65537, 2147483629; three codes; all noise forms;
  0 to 20000 shots; int64, auto and bit-packed; arrays and iterators) are byte-identical to the
  previous build under every instruction set and without the extension. Bit-packed outputs, and
  q > 2 without the extension, keep the frame kernels. One thread, median of 3 processes of
  `benchmarks/bench_frame_scale.py`, unpacked, us per shot before / after: q = 3 rotated d = 11
  5.83 / 1.58 and d = 25 117 / 22.7; unrotated d = 11 11.7 / 3.14 and d = 25 364 / 54.4;
  repetition d = 11 0.253 / 0.052 and d = 25 1.34 / 0.274; q = 5 rotated d = 25 270 / 22.9,
  unrotated d = 25 693 / 54.4, repetition d = 25 3.47 / 0.264. q = 2 is unchanged (bit-packed
  repetition d = 25 / 35 / 49 / 71, sdim / xtim: 0.095 / 0.097, 0.198 / 0.189, 0.394 / 0.396,
  0.812 / 0.874; both grow as about d**2, as the number of noise gates does).

- Faster q = 2 frame sampling; seeded outputs are unchanged. The event runner makes its generator
  outputs in larger chunks and snapshots the stream instead of replaying it. A gate whose detector
  columns lie in one or two 8-byte windows of the row toggles them with one or two 64-bit XORs of
  precomputed masks (XOR commutes, so the bytes are the same). Bit-packed q = 2 measurement
  sampling draws and writes the rows in C++ (native/src/frame_packed.cpp) with the frame kernels'
  draws, and the cached reference shot of `Program` uses the record path. Evidence: all 1726
  fingerprints are equal in 5 modes (q = 2 and 3) and with `XLIBM_MODE=2`. 4860 randomized
  detector cases are byte-identical to the previous build under avx512, avx2, sse2, scalar and
  `SDIM_NO_NATIVE=1`, and 1512 packed measurement cases are equal between the C++ and numba draws.
  One thread, fresh processes, `benchmarks/bench_frame_sampling.py`, us per shot before / after /
  best of stim and xtim:
  - detectors, packed: rotated d = 7 0.0975 / 0.0857 / 0.103, d = 11 0.378 / 0.358 / 0.451,
    d = 17 3.79 / 1.68 / 1.93; unrotated d = 7 0.177 / 0.161 / 0.186, d = 17 2.97 / 3.12 / 4.42;
    repetition d = 17 0.045 / 0.040 / 0.055
  - detectors, unpacked: rotated d = 17 4.02 / 2.51 / 3.12; unrotated d = 17 4.70 / 4.86 / 6.31
  - measurements (stim): rotated d = 11 packed 4.00 / 2.97 / 4.63, unpacked 7.50 / 3.42 / 7.58;
    unrotated d = 11 packed 8.81 / 5.90 / 8.10, unpacked 15.7 / 7.20 / 13.1

  Every q = 2 detector cell (repetition, rotated and unrotated, d = 3 to 17) is faster than stim
  and xtim by at least 14%. Unrotated d = 17 measurements are still slower than stim at the
  benchmark's 0.2 s calls (packed 47.7 against 29.0 us per shot): each call re-runs the tableau
  reference shot (about 60 ms). At about 1 s calls sdim is faster (31.1 against 35.7 packed, 32.4
  against 50.1 unpacked).
- Faster repeated `Program` measurement sampling; seeded outputs are unchanged. The reference
  shot is not a constant of the circuit: it depends on the random outcomes drawn on the way, but
  affinely (mod q). Each outcome is a fixed affine function of the earlier draws, and Clifford
  updates are linear in the Pauli frame. The frame cache therefore keeps a model, outcomes =
  b + A r, where r is the vector of random draws. A comes from noise-free frame shots by
  Gauss-Jordan elimination on the random records; it is unique, so it is the same for any seed.
  b comes from one tableau shot. The model is built once, then published by a single assignment.
  A call that starts from a new random state then evaluates the model instead of re-running the
  tableau. The model is skipped when numba is disabled.
  - q = 2 fill words are drawn in 8 jump-ahead lanes (AVX2/AVX-512). The xoshiro256** step is
    linear over GF(2), so lane i starts from a precomputed jump and the words are the same.
  - The per-call cache checks are cheaper: a large, mostly-zero initial tableau is compared by
    its nonzeros, and the packed drawer is reused.
  - Evidence: 1080 calls over 135 programs (q = 2, 3, 5) are byte-identical with the model on
    and off. 1296 randomized calls are identical under avx512, avx2, sse2, scalar and
    `SDIM_NO_NATIVE=1`, and 1512 packed cases are equal at caps 0 and 3000.
  - Fresh processes, `benchmarks/bench_frame_sampling.py`, us per shot before (round above) /
    after / stim: unrotated d = 17 measurements packed 47.7 / 24.6 / 28.8, unpacked 50.1 (1 s
    calls) / 24.0 / 47.9; rotated d = 17 (after / stim) packed 9.88 / 15.5, unpacked 10.5 / 25.4.
    Detectors stay
    ahead of xtim, e.g. unrotated d = 17 packed 3.19 against 5.47 and unpacked 5.01 against 6.37.
  - The call that builds the model costs about 0.14 s once at unrotated d = 17 (stim's calls take
    about 0.03 s).
- Cheaper first calls and faster packed measurement sampling; seeded outputs are unchanged.
  - The q = 2 affine model is built record-major: A is found by elimination over packed bit
    words, using a Four-Russians table. The build takes about 0.02 s at unrotated d = 17 once numba's
    kernels are loaded. The first cached call that samples measurements from a new state of `random`
    builds it from the cache's own reference shot, also for Programs sharing a cache, so no second
    tableau shot runs and calls that only sample detectors never build it. Its kernels make no
    arrays, so loading them from numba's cache does not import numba's array support (about 20 ms).
    A record whose bits equal an earlier record's (a stabilizer measured again; 817 distinct among
    9521 at unrotated d = 17) takes that record's row of A instead of computing it again.
  - A lazily created identity initial tableau is no longer materialised or compared on each
    call. Reference-shot `random.choice` draws are taken in batches from the same Mersenne
    Twister words, so the values are the same. If a `copyreg` entry for `ExtendedTableau` is
    registered after the cache was made, the next call still makes the tableau through that
    entry, as before, and so for a copy hook set on the class (`__deepcopy__`, `__setstate__`,
    `__reduce_ex__`), which every shot's copy runs as before. Such a cache makes the identity tableau itself only when a reference shot
    or a comparison needs it, and checks for plain params dicts more cheaply. When every params
    dict of the circuits holds only plain values, the cache checks them once, in C, and copies them
    with `dict.copy`: making the cache's snapshot went from 7.9 to 3.0 ms at unrotated d = 17 (9660
    params dicts) and from 4.5 to 1.7 ms at rotated d = 17. The params of a circuit still held as an
    operation store are listed in one flat native list when the cache is made, and each later call
    compares them in one native pass (type-exact equality where a pointer differs); params edited in
    place through `sdim.circuit.operations_of` still miss the cache.
  - The packed q = 2 writer transposes 256 shots per column tile. The packed super-block and its
    event cap are larger: 4 MB of frame, and 2^18 events. Scratch memory per sampler is now up
    to about 8 MB. Outputs do not depend on either size.
  - The q = 2 detector event model builds faster, and the model is unchanged. Its record
    lists are made with numpy. The analysis keeps each bit row's word range tight, so rows whose
    bits cancelled are no longer scanned and XORed over their old span. Its kernel makes no
    arrays: it gets its scratch from the caller and runs again with more room when the column
    lists do not fit. The gate records of its sampler (the inline columns and their slot codes)
    come from one kernel that makes no arrays, instead of NumPy passes over 32 entries per gate
    (about 26 ms down to 3 ms at unrotated d = 17, 74,003 noise gates).
  - The jumps of the event sampler's generator no longer find its characteristic polynomial at
    first use: the polynomial is kept as a constant, and a test checks it against Berlekamp-Massey.
    All jump polynomials come from one kernel call that makes no arrays.
  - The q = 2 event sampler computes the logarithms of its geometric skips four at a time with
    AVX2 when the extension's instruction set is avx2 (before, only avx512 had a vector path; CPUs
    without AVX-512, such as AMD Zen 3, ran them one at a time). The operations are the scalar
    `ln_fast`'s, each correctly rounded, in the same order, without FMA, so the values are the
    same bits: a harness compared them over 125,152 edge inputs and 400 million random generator
    outputs, and a test runs the sampler under every instruction set against the non-native kernel.
    Packed detector samples with depolarizing noise on the benchmark node (AMD Zen 3, avx2; median
    of 5 interleaved fresh processes on one core under its lock), µs per shot before and after:
    rotated surface code d = 9 0.248 to 0.210, d = 13 0.789 to 0.676, d = 17 1.876 to 1.622;
    unrotated d = 9 0.482 to 0.412, d = 13 1.558 to 1.344, d = 17 3.347 to 2.911; repetition
    d = 81 1.205 to 1.069 (xtim, packed: 0.195, 0.601, 1.376, 0.366, 1.110, 2.876, 0.869).
  - A Program's first frame call can keep its cache, which before was kept from the second call
    on, so its second call skips the reference shot and the build. It applies only when the
    initial tableau is still the lazily created identity (no `copyreg` entry for
    `ExtendedTableau`), the frame plan's arrays take at least 512 KiB
    (`_FIRST_CALL_CACHE_MIN_PLAN_BYTES`; a smaller plan comes from a call of about 2 ms or less,
    rotated d = 9 or unrotated d = 7 and up at q = 2), and the cache is estimated at most 64 MiB
    (`_FIRST_CALL_CACHE_BYTES = _FIRST_CALL_CACHE_CAP`; 0 turns first-call caches off).
    Otherwise caching starts at the second call, as before. The estimate (4 times the frame
    plan's arrays, plus 300 bytes per instruction or store block, plus 128 KiB) is 1.3 to 2.9
    times the RSS measured for caches at d = 17 and 21, q = 2 and 3, after every kind of call.
    Such a cache of a single-circuit store is also published to the one shared slot (the old rule
    published from the second call). The slot keeps a cache and its circuit until the next call
    that runs a reference shot on such a circuit, which now lets go of it before its reference
    shot, so a process that samples many circuits holds one cache at a time. A first call that
    keeps nothing leaves the Program as before, and results and random draws are the same on
    every call, on or off. A first call whose plan cannot reach the floor (bounded from above
    before the reference shot by 8 bytes per array entry, at most one entry per instruction and
    per qudit) no longer takes the two copies of `random`'s state that a cache keeps (about
    10 µs each). Single use, measured as below (9 fresh processes per arm), ms per call before and
    after: repetition d = 3 0.238 to 0.203, rotated d = 3 0.298 to 0.261, rotated d = 5 0.510 to
    0.473, unrotated d = 5 0.728 to 0.691 (detectors; measurements 5 to 13% faster as well).
  - A cache no longer replays the reference shot's draws when it is made: that check runs once,
    at the cache's first use, on a private generator, and a cache that fails it is not used. The
    affine model's random rows are made with the model. A cache made at a first call and never
    used costs about 0.03 to 0.05 ms (before: 0.14 to 0.17 ms).
  - Single use, first-call caches on against off. A warm process makes one call on each of 7 new
    circuit objects, so no call finds a cache; each arm is the median of 9 fresh processes,
    interleaved on one core of the benchmark node under its lock. Plans below the floor
    (repetition d = 21 and 29) run the same code either way and stay within noise (+1.3%, +2.2%).
    Above it no cell is more than 1.5% slower (repetition d = 33, measurements), and the larger
    ones are faster, ms per call: unrotated d = 17 33.3 to 25.9 (detectors) and 33.3 to 25.5
    (measurements), rotated d = 17 12.6 to 11.8 and 13.6 to 11.5, rotated d = 11 4.31 to 3.63 and
    3.56 to 3.38. (The slot lets go of the last cache before the next reference shot, whose arrays
    then reuse that memory: fewer page faults.)
  - One-time checks of a process move to where they pay off. `_choice_draws` makes a process's
    first 2048 reference-shot draws with `random.choice` itself, and checks its batched draws
    (about 2 ms) only after that. A cache's first use compares `random.getstate()`; its later uses
    build the state key, which checks the generator reader once per process (about 2 ms). A cache
    made at a first call and never used pays neither.
  - Evidence:
    - Randomized tests check that the affine model equals the tableau reference shot over random
      circuits at q = 2, 3 and 5.
    - A test checks that a model which mispredicts falls back to the tableau.
    - 1296 randomized calls are identical under avx512, avx2, sse2, scalar and
      `SDIM_NO_NATIVE=1`. 1080 calls are identical with the model on and off. 1512 packed cases
      are equal at caps 0 and 3000.
  - Fresh processes, us per shot after / stim (xtim for detectors):
    - unrotated d = 17 measurements: packed 18.4 / 28.0, unpacked 25.1 / 47.6
    - rotated d = 17 measurements: packed 8.82 / 15.6, unpacked 11.5 / 25.5
    - unrotated d = 17 detectors: packed 2.97 / 3.65, unpacked 4.62 / 5.67
  - First calls at unrotated d = 17, 1000 packed shots, seconds, sdim / stim:
    - compile: 0.21 / 0.048
    - first call: 0.16 / 0.030
    - first call from a new random state (builds the model): 0.17 / 0.029
    - later calls: 0.022 / 0.028
    - measured again after the changes above (a Program's calls of 16, then 4 x 1024 packed
      measurement shots, fresh processes, median of 7, one core): 0.112, 0.072, 0.037 (the call
      that builds the model), 0.017 / stim 0.0017, 0.031, 0.031, 0.030. Packed detectors:
      0.119, 0.081, 0.0075, 0.0069 / stim 0.0017, 0.032, 0.0285, 0.0277.

    Most of the compile gap is importing numba (about 0.17 s).
- Cheaper repeated q = 2 frame calls (`sample_detectors`, `sample_measurements`) on a cached
  program; seeded outputs are unchanged.
  - The sampled noise gates are seeded in C++ (`init_sampled_noise`): splitmix64 fills the stream,
    then each geometric gate takes one output for its first hit, as the numba kernel does. When
    the output is far enough from the shot count to need no logarithm, that test replaces it. Any
    other argument (non-finite or non-negative log q, overlapping arrays) leaves the numba kernel
    to run.
  - The packed apply pass copies a pass's events when they are already in gate order (one block
    per pass), instead of counting them over every noise gate, and checks the plan's ops without
    a branch per check.
  - Evidence: a test compares the native seeding with the numba kernel at random seeds, shot
    counts and gate mixes. Fingerprints (`--check --all-modes`), the frame and tableau tests
    native and with `SDIM_NO_NATIVE=1`, and the shared and unshared stress runs are unchanged.
  - `Program(c).sample_detectors(1)` on a cached program, ms per call, fresh processes, median of
    7 x 5, before / after / stim: rotated d = 11 0.568 / 0.440 / 0.140, rotated d = 17 1.65 /
    1.17 / 0.509, unrotated d = 11 0.944 / 0.689 / 0.246, unrotated d = 17 3.06 / 2.07 / 0.892.
    stim's detector sampler takes no reference shot; sdim's API returns one.
- The q = 2 packed frame run keeps a compact form of the plan's ops with its drawer, so a
  repeated call checks three bounds instead of every op and its apply pass reads only the ops that
  change a row; seeded outputs are unchanged.
  - The form is made when a call's plan and layout arrays are other objects (or other data or
    lengths) than the kept ones, on their second run or on a first run of more than one
    super-block: once per cached program. It holds those arrays, as exact ndarrays.
    It is used only when every index fits 32 bits and the noise gates' kinds rise with the op, as in
    the plans sdim makes. Otherwise the arrays are checked and followed as before. Arrays written in
    place after a call are not read again; sdim never writes them.
  - The draw pass checks its fill slots against one kept maximum.
  - Evidence: a test runs `packed_run2` and the Python `_run_native` on copies of real layouts and
    compares them in four cases: kept arrays, equal copies, permuted noise kinds (the form is not
    used), and an out-of-range qudit or record (nothing runs). The 24-circuit native/Python loop test,
    fingerprints, the frame and tableau tests and the stress runs are unchanged.
  - `Program(c).sample_detectors(1)` on a cached program, ms per call, fresh processes, median of
    7 x 5, before / after / stim: rotated d = 11 0.436 / 0.296 / 0.139, rotated d = 17 1.16 /
    0.671 / 0.500, unrotated d = 11 0.698 / 0.448 / 0.246, unrotated d = 17 2.08 / 1.10 / 0.896.
    The q = 3 path and uncached calls are unchanged within noise.
- Cheaper uncached q = 2 frame calls (a new `Program` per call, or `_SHARE_FRAME_CACHES = False`);
  seeded outputs and random consumption are unchanged.
  - A first run of a plan and layout within one super-block only marks them, so a drawer that runs
    once (as an uncached call's does) no longer builds the compact form of the ops above. The run
    checks and follows the arrays themselves, as for any arrays without the form. Evidence: the
    compact-ops test now also runs each case twice: the first run of equal copies marks them (or
    makes the form, past one super-block), the second makes it, and both equal the Python loop.
  - The reference shot of the fused native path (`frame_reference_prep`, then the native
    tableau reference run) draws its random measurement outcomes with the stock generator's
    `getrandbits` from C++, as `random.Random` does (`getrandbits(d.bit_length())` until below
    `d`), instead of calling `measurement_outcome` once per outcome. It does so only where
    `stock_getrandbits` allows it (stock `measurement_outcome` and a stock generator); any other
    draw function is still called, with the reference shot run in the gate loop as before
    (`_fused_reference` returns None), which keeps each outcome as the draw returns it (a float
    used to raise `RuntimeError: std::bad_cast` from `sample_detectors`). Evidence: a test runs uncached calls at q = 2 (lazy and
    materialised identity tableau) and q = 3 with and without the fast draw and compares outputs,
    records, final tableau and generator state. `stock_getrandbits` reads the thread's generator
    from the thread-local's own dict instead of `getattr` with a default, which raised and caught
    an AttributeError on every call without a private generator: the check had made the
    fresh-object rep-3 call about 5 µs slower than b12a (0.196 to 0.202 ms on the bench node) and
    now costs about as much as before it (+0.3 µs median, login node, interleaved). A test checks
    the generator it reads in this thread, inside `private_draws`, in another thread, and for a
    generator whose `getrandbits` is not stock.
  - `packed_frame_setup` makes its slot count, shot capacity and rate checks before it builds
    the plan's targets and layout, so a call that must first ask Python for the exact rate (as
    every uncached unrotated d = 17 call does) no longer builds them twice. The replies and the
    final setup are unchanged. Evidence: the existing bounded-versus-exact rate test (600 cases,
    q = 2 and 3) still passes.
  - The fused native path keeps the native detector batch's entry list (`DetectorData.detector_data`)
    unmade: the frame sampler reads only the batch's linear rows, so the list of `(index, label,
    args, is_logical)` tuples is made the first time anything reads the field (or copies the
    `DetectorData`), from the same arrays and with the same function as the eager build, under a
    lock so concurrent first reads share one list. Evidence: a test runs uncached calls at q = 2
    and 3 with a batch for every circuit, checks that the field is pending until read and that
    the read, copies and later reads share one list equal (values and types) to the eager build's.
  - `prepare_frame` makes the frame plan in two passes over the IR (sizes, then the arrays with
    their checks) and the z-liveness pass, instead of about a dozen, and writes its outputs once
    into uninitialised buffers. Its errors keep their order (qudit, target, rounds, then a MUL
    factor without an inverse). `frame_reference_prep` runs it on the store IR's rows directly
    instead of copying them into four columns first. Evidence: the random-IR native/Python test
    (valid and invalid IR) still passes, and a new test compares the fused path's plan, gate ids
    and use of Z with `prepare_frame` on the IR's columns at every tested dimension.
  - The native detector batch of a circuit store reads each detector's params object from the
    store's per-block list (`params_expressions_at`) instead of building a list of one per
    detector, and an expression seen before takes its index without a new int. The batch pads the
    expressions' arguments with one masked assignment instead of a loop of row slices, gathers
    each detector's function through an object array, and, with entries left unmade, makes the
    padded table of the entries only when they are made. About 1.2 ms of 3.2 ms off
    `_detector_batch` at unrot-17 (q = 2, login node, pinned). Evidence: a new test compares
    `params_expressions_at` and `params_expressions` with a Python reference on random params
    (odd objects, labels, equal strings that are distinct objects, blocks out of range), and the
    native/loop setup tests and the lazy-entries test, which run the padded entries, still pass.
  - Bounds of the expected noise events per shot now also decide the packed super-block where
    the event cap sets it: `packed_frame_setup` takes the super-block that both ends of the
    bounds give, and asks Python for the exact rate only where they differ. Before, any call where
    the cap could bind asked for the rate and made a second call, as every unrotated distance-17
    qubit call did. The layout and every value are unchanged, since the shot capacity is
    non-decreasing in the rate's quotient. `native_setup` at unrot-17, rot-17 and rot-11 (q = 2)
    goes from 1.59, 0.85 and 0.27 ms to 0.84, 0.47 and 0.15 ms (login node, pinned). Evidence: the
    bounded-versus-exact test now also runs with a small event cap and requires more than 20
    decided cases where the cap sets the super-block (187 at q = 2 and 66 at q = 3; 0 before).
  - The linear rows of a frame sampler's detectors on the batch path (256 detectors or more) come
    from one native pass (`linear_groups`) instead of NumPy concatenations, a stable sort and a
    gather. The arrays are the same, since a detector's column rises with its index. Groups that
    are not linear still go through Python, and anything the pass does not take (int32 record
    rows, a place out of range) falls back to the NumPy code. `_DetectorProgram._from_groups` at
    unrot-17 and rot-17 (q = 2) goes from about 1.0 and 0.73 ms to 0.33 and 0.23 ms (line-traced,
    login node, pinned). Evidence: a new test compares the native rows and other lists with the
    NumPy gather on circuits that mix linear, nonlinear, observable and absolute-record
    expressions, at every tested dimension.

- **Seeded outputs change** for the DEM sampler (`CompiledDemSampler.sample` in every form,
  `DetectorErrorModel.sample`, and `sdim.magic`'s sampler, which runs the same walk). The walk now
  draws each candidate's geometric skip before its coefficients. At q = 2 the first 11 coefficients
  of a binned mechanism are the low 11 bits of the skip's draw, and other coefficients use both
  32-bit halves of each draw. The C++ walk also runs four independent shot lanes interleaved and
  uses fixed-length flip lists. The distribution is unchanged. The skip reads only the top 53 bits
  of its draw, so the low 11 bits are uniform and independent of it. The two 32-bit halves of a
  uniform word are independent and uniform, and Lemire rejection is exact on each. The coin, skip
  and coefficients therefore use disjoint independent bits, and the next candidate depends only on
  the skip (see `_walk_kernel` in `sdim/dem.py`). Output still does not depend on how shots are
  split across calls or threads (per-256-shot SplitMix64 blocks), on the SIMD level, on native
  versus numba, or on libm. Evidence: old versus new walk
  (`benchmarks/compare/dem_stream_check.py`) on rep/rot/unrot, d = 3, 5, q = 2, 3, 5, 65537,
  dep/biased/dep1, 10^6 shots: 1,130,358 per-detector, pairwise, per-value and linear-combination
  tests, max |z| 5.02 vs Bonferroni threshold 6.13 (family-wise 1e-3). A 10^7-shot run at d = 3
  had max |z| 3.95 vs 5.37. `benchmarks/compare/run.py` agrees with stim (54/54) and xtim (48/48),
  and the frame-vs-DEM self check agrees (65/65). Changed fingerprint keys (422 of 1726, all DEM-walk
  outputs or decoder predictions on them) are listed in
  `benchmarks/fingerprints-changes-dem-stream.txt`. At q = 2 the DEM sampler is 1.1–3.1× faster
  than before. It is faster than stim in every cell of `benchmarks/bench_dem_sampling.py`, and
  faster than xtim in every unpacked cell. Some packed cells are still slower than xtim
  (repetition d ≥ 11, rotated d = 5–17, unrotated d = 5). q > 2 runs at the previous speed.
- The DEM sampler's bit-packed rows at q = 2 are written faster, and q > 2 is faster too; seeded
  outputs are unchanged. A fired mechanism now flips its detectors with one 64-bit XOR per
  generator and 8-byte window (at most 4 generators and 2 windows a mechanism), or with
  pre-decoded byte and bit records when it needs more. The four lanes' draws are transposed
  through a ring buffer, and the padding of the fixed-length flip lists cycles over the mechanism's
  own targets. At q > 2 the walk writes coefficients to a buffer without a size check per
  generator. XOR accumulation does not depend on order, and each window lies inside its own row,
  so the bytes are those of the previous build. Evidence: all 1726 fingerprints are equal in 5 modes
  (q = 2 and 3) and with `XLIBM_MODE=1` and `2`. Randomized identity cases are byte-identical under
  every instruction set and with `SDIM_NO_NATIVE=1`. One thread, fresh processes,
  `benchmarks/bench_dem_sampling.py`, packed, us per shot before / after / xtim:
  - repetition d = 11: 0.0155 / 0.0114 / 0.0135
  - repetition d = 17: 0.0333 / 0.0254 / 0.0296
  - repetition d = 25: 0.0731 / 0.0540 / 0.0619
  - rotated d = 5: 0.0251 / 0.0172 / 0.0225
  - rotated d = 17: 0.945 / 0.90 / 0.92 (a tie within noise)
  - unrotated d = 5: 0.0374 / 0.0300 / 0.0347

  Rotated d = 11 packed is still about 4% slower than xtim (0.227 / 0.218). Every other q = 2 cell
  is faster than xtim, and every cell is faster than stim. q = 3 and q = 5 (unpacked) are 1.0–1.1×
  faster, for example q = 3 rotated d = 11 goes from 0.858 to 0.788.
- The DEM sampler's bit-packed rows at q = 2 are written faster again on medium and large codes;
  seeded outputs are unchanged. Byte records pack the byte, the generator bits and the shift into
  one word, so a fired mechanism flips each byte with a shift, an AND and an XOR. The apply loop is
  out of line, which frees registers in the walk. Mechanisms of up to 3 windows (rotated d = 11)
  take the 64-bit word records. Evidence: all 1726 fingerprints are equal in 5 modes (q = 2 and 3)
  and with `XLIBM_MODE=1` and `2`. Randomized identity cases and large packed hashes are
  byte-identical under every instruction set and with `SDIM_NO_NATIVE=1`. One thread, fresh
  processes, packed, us per shot before / after / xtim (medians of 4 runs):
  - rotated d = 11: 0.224 / 0.212 / 0.218
  - rotated d = 17: 0.911 / 0.871 / 0.913
  - unrotated d = 11: 0.426 / 0.402 / 0.434
  - unrotated d = 17: 1.90 / 1.77 / 1.98
  - unrotated d = 25: 7.74 / 7.57 / 8.21

  Every q = 2 cell of `benchmarks/bench_dem_sampling.py` is now faster than xtim and stim.
- The DEM sampler at q > 2 runs the four-lane walk of q = 2 on small codes; seeded outputs are
  unchanged. A lane draws a fired mechanism's coefficients from its own stream in the order the
  per-shot walker does, and adds the mechanism's fixed 64-byte record (at most 8 targets, 4
  generators) into a per-shot scratch row that is copied out whole. Addition mod q does not depend
  on order, so the rows are the previous build's. It is used while a shot's row is at most 1024
  bytes (rotated d ≤ 9, unrotated d ≤ 7, repetition d ≤ 25 at q ≤ 255). Larger rows keep the previous path, which is
  faster there. Evidence: all 1726 fingerprints are equal in 5 modes and with `XLIBM_MODE=1` and
  `2`. 888 q > 2 circuit cases (rep/rot/unrot, d = 3, 5, 11; q = 3, 5, 7, 11, 65537;
  dep/dep1/biased; 5 dtypes; split calls) are byte-identical to the previous build under every
  instruction set and with `SDIM_NO_NATIVE=1`. One thread, fresh processes, unpacked, us per shot
  before / after (medians of 3):
  - q = 3: repetition d = 3 / 5 / 11: 0.0080 / 0.0045, 0.0172 / 0.0119, 0.0664 / 0.0530; rotated:
    0.0279 / 0.0189, 0.101 / 0.082, 0.783 / 0.771; unrotated: 0.0387 / 0.0267, 0.159 / 0.142,
    1.49 / 1.48
  - q = 5: repetition 0.0075 / 0.0048, 0.0175 / 0.0115, 0.0687 / 0.0534; rotated 0.0283 / 0.0189,
    0.103 / 0.079, 0.799 / 0.788; unrotated 0.0389 / 0.0260, 0.161 / 0.137, 1.54 / 1.51
  - q = 7: repetition 0.0076 / 0.0037, 0.0167 / 0.0108, 0.0682 / 0.0523; rotated 0.0276 / 0.0188,
    0.102 / 0.079, 0.792 / 0.800; unrotated 0.0381 / 0.0291, 0.165 / 0.138, 1.54 / 1.51

  `benchmarks/bench_dem_sampling.py` has a `quickqudits` tool and `--noise` / `--fresh` options.
  QuickQudits 1.0.1 has no detector error model, so it times its Pauli frame sampler plus the
  detector computation on the fresh-ancilla DEP1 circuit (not like for like). There, at q = 3, 5
  and 7, d = 3 and 5, sdim's DEM sampler takes 0.004–0.17 us per shot against QuickQudits'
  2.3–184 us (500–1160 times faster), for example rotated d = 5 at q = 3: 0.102 against 78.9.
  At q = 2, rotated d = 11 packed is 0.210 against xtim's 0.218 (medians of 4 alternating runs,
  sdim faster in all 4), about 4% and not yet the 10% aimed for.
- The DEM sampler is a little faster on large q > 2 rows and on q = 2 packed rows; seeded outputs
  are unchanged. Above the 1024-byte limit of the four-lane walk, a q > 2 shot adds each fired
  mechanism from a fixed 64-byte record indexed by the mechanism (the four-lane walk's records)
  instead of following its offset into the packed model: about 3–5% (rotated d = 11 at q = 3:
  0.77 to 0.75 us per shot; unrotated d = 11 at q = 5: 1.56 to 1.48; rotated d = 17 at q = 3:
  3.06 to 2.90, means of 3 alternating runs). The q = 2 packed walk prefetches every cache line of
  a mechanism's word record, not only its first and last: rotated d = 11 packed 0.214 to 0.205
  against xtim's 0.215 (3 alternating runs, about 5%, still short of 10%). Prefetching 16 events
  ahead instead of 8 was slower, and so was the four-lane walk above 1024 bytes. Bit-packed output
  stays q = 2 only.
- The DEM sampler's q = 2 walk is faster on CPUs with AVX2 but without AVX-512 (for example AMD
  Zen 3); seeded outputs are unchanged. Its vector code was AVX-512 only, so such CPUs ran the
  scalar walk. The four-lane walk and the draw logarithm now have an AVX2 form, the uniform's
  integer part is computed with integer arithmetic, a lane allocates its stream only when it is
  busy, and the skip windows stay AVX-512 only. Evidence: 9232 grid keys (seeds, shot
  counts, split calls, q, `bit_packed`) are byte-identical to the previous build under the scalar,
  SSE2 and AVX2 paths and with `SDIM_NO_NATIVE=1`, and all fingerprints are equal in every mode and
  with `XLIBM_MODE=1` and `2`. `benchmarks/compare` cells (distance d, d rounds), one thread on a
  Zen 3 node, fresh interleaved processes, ns per shot before / after, medians of 3 (default
  uint8 rows; bit-packed rows with xtim's packed time beside them):
  - rotated d = 7, depolarizing: 133 / 120; packed 101 / 86 (xtim 43)
  - rotated d = 7, biased: 279 / 250; packed 222 / 197 (xtim 54)
  - unrotated d = 7, biased: 519 / 424; packed 416 / 325 (xtim 92)
  - repetition d = 33, depolarizing: 287 / 268; packed 173 / 154 (xtim 72)

  xtim is still 2–3.7x faster on these packed cells. `dem_compile` is unchanged apart from the
  smallest models (repetition d = 3: 20.6 / 16.0 us per compile and one shot; Stim 9.8 us).
- The DEM sampler makes fewer draws it does not use and builds its sampling plan with fewer passes;
  seeded outputs are unchanged. A walk block's refills were 64, 128, ... 1024 draws whatever it had
  taken before; they are now sized from the draws the stream's previous block took, plus a margin of
  1/32 of that and 16, so a block ends with few unused draws. The plan's class table is sized by the
  number of classes, and the flip and value packing make fewer passes and allocations. Evidence: the
  same 9232 grid keys are byte-identical to the b11 wheel under the scalar, SSE2 and AVX2 paths and
  with `SDIM_NO_NATIVE=1`, and all fingerprints are equal in every mode and with `XLIBM_MODE=1` and
  `2`. `benchmarks/compare` cells as above, on a second, exclusive Zen 3 node (one thread, fresh
  interleaved processes, medians of 5), b11 wheel / this build (with the AVX2 change above):
  - dem_sample, ns per shot (bit-packed with xtim's time beside it):
    - rotated d = 7, depolarizing: 134 / 115; packed 102 / 81 (xtim 44)
    - rotated d = 7, biased: 284 / 249; packed 226 / 192 (xtim 54)
    - unrotated d = 7, biased: 527 / 431; packed 422 / 332 (xtim 94)
    - repetition d = 33, depolarizing: 293 / 263; packed 176 / 146 (xtim 73)
  - dem_compile, us per compile and one shot (Stim beside it): rotated d = 7, depolarizing: 316 / 285
    (Stim 571); repetition d = 33: 545 / 495 (Stim 302); repetition d = 3: 20.3 / 14.6 (Stim 9.9).
- The DEM sampler's lane walk (models with few probability classes) refills its draws when fewer than
  2 are left instead of 34, with at least 16 new draws instead of 64; seeded outputs are unchanged. A
  lane step reads at most 2 draws past its position; 34 is what the one-block walk needs, which keeps
  it. A small block (rotated d = 3: about 98 draws) no longer takes a second refill. Same evidence as
  above (9232 grid keys byte-identical to the b11 wheel on every path; fingerprints equal in every
  mode). Same node and method, build with the change above / with this one too, ns per shot
  (bit-packed with xtim's time beside it): rotated d = 3, depolarizing: 8.6 / 7.7; packed 8.2 / 7.3
  (xtim 6.9); repetition d = 3: 2.7 / 2.3; packed 3.3 / 2.9 (xtim 5.5); the larger cells by 0-2%.
- Compiling a DEM sampler is 6–12 % faster, and the default (unpacked) rows of models with many
  probability classes (biased noise) are written 13 % faster; seeded outputs and random-number
  consumption are unchanged. The C++ sampler core gathers the model into growable buffers in one pass,
  writes the walk's flip lists in one pass, compares the q = 2 probability classes 8 at a time, and
  hands the walk plain spans instead of creating ten nanobind array views per compile. At q = 2 the
  one-block walk now flips the bytes of the zeroed default rows in place, as the lane walk already
  did, instead of building a bit row per shot and expanding all of it. The lane walks start on a
  64-byte boundary under GCC and Clang (same machine code; a start at 32 mod 64 cost 1–2 % per shot on
  Zen 3). Evidence: 9982 grid keys (seeds 0, 1, 12345 and 2^63 + 5; shot counts 0 to 1000 including
  1 and odd counts; split calls, q, `bit_packed`) are byte-identical to the previous build under the
  scalar, SSE2 and AVX2 paths and with `SDIM_NO_NATIVE=1`, and so are 540 keys over every integer
  dtype under the scalar and AVX2 paths; all fingerprints are equal in every mode and with
  `XLIBM_MODE=1` and `2`. `benchmarks/compare` cells (distance d, d rounds), one thread on an
  exclusive Zen 3 node, fresh interleaved processes, medians of 5, previous build / this one:
  - dem_compile, us per compile and one shot (Stim, xtim beside it): rotated d = 3: 41.6 / 36.7 (28.5,
    85.0); rotated d = 7, depolarizing: 473 / 424 (581, 1456); rotated d = 7, biased: 686 / 620 (347,
    896); unrotated d = 7, biased: 1195 / 1067 (658, 1697); repetition d = 3: 24.0 / 20.9 (10.0,
    15.4); repetition d = 33: 834 / 781 (305, 600).
  - dem_sample, ns per shot, default rows (xtim bit-packed / xtim unpacked beside it): rotated d = 7,
    biased: 249 / 215 (54 / 80); unrotated d = 7, biased: 431 / 370 (93 / 186). The depolarizing cells
    are 0–2 % faster, bit-packed rows within 2 %.
- The geometric skips of the DEM sampler (default walk, fired lists, sparse and bit-packed rows,
  `sdim.magic`), the frame sampler's sampled noise and the fault-count sampler's Poisson rejection
  no longer call the platform's `log` or `log1p`. A skip is floor(fl(ln u) / ln(1 - p)) with both
  logarithms correctly rounded (`sdim._geometric`): ln(1 - p) once per probability with integer
  arithmetic (`sdim._class_math`), and ln(u) per draw with the table-and-polynomial logarithm of
  `sdim.dem_fast`, falling back to a double-double logarithm only when the quotient is within a
  rigorous error bound of an integer. glibc's default `log` is correctly rounded for almost every
  input, so the seeded output on Linux is unchanged (all 1726 fingerprints of
  `benchmarks/fingerprints.py` are equal), while glibc's non-FMA variant, other C libraries and
  NumPy's SIMD logarithm (which the kernels used with `NUMBA_DISABLE_JIT=1`) could move a skip that
  lies near an integer and desynchronize the stream: with p = 0.12948431274539846 and seed 19100
  the first firing moved from row 2 to row 1. `tests/test_geometric_skip.py` checks golden skips,
  near-boundary draws against `decimal`, and equal output without the JIT with NumPy's and
  `math`'s `log` and `log1p` moved by one unit in the last place.
- The C++ wheel converts large `SparseDetectors` batches to dense rows directly from their
  offsets, without allocating a row index per entry. The result is identical to the NumPy
  fallback. `benchmarks/bench_sparse_rows.py` compares the installed paths on seeded sampler output.

### Added
- The frame simulator behind `Program.sample_detectors`, `sample_measurements`, `iter_detectors` and `iter_measurements` packs 64 shots into each uint64 word at d = 2 (one bit plane) and d = 3 (two bit planes), so a gate is a few bitwise operations per 64 shots. It draws the same random numbers in the same order as the int64 kernel and gives the same values for the same seeds (the fingerprints of `benchmarks/fingerprints.py` are unchanged). Every other d keeps the int64 kernel at the same speed. On the rotated surface code memory circuit with p = 0.001 and one thread, at distance 5, 11 and 21, a shot with `dtype='auto'` takes 0.23, 2.6 and 25 us at d = 2 and 0.41, 4.6 and 42 us at d = 3, against 0.93, 10.9 and 102 us before; stim's `compile_detector_sampler().sample` takes 0.49, 4.1 and 27 us. Circuits with dense noise (more expected noise events per shot than 0.2 per other op at d = 2, or 0.04 at d = 3) keep the int64 kernel, where packing does not pay, and the packed kernel's scratch memory is bounded (about 2 MB of noise events plus 1 MB of frame) whatever the noise density. `tests/test_frame_packed.py` checks the values against the int64 kernel
- Add `bit_packed=` to `Program.sample_detectors`, `sample_measurements`, `iter_detectors`, `iter_measurements`, `DetectorErrorModel.sample` and `CompiledDemSampler.sample`. At d = 2, `bit_packed=True` returns uint8 rows of ceil(n / 8) bytes, column c in bit c % 8 of byte c // 8, as stim's `bit_packed=True` does; the values and the random stream are those of the call without it. At any other d it raises a ValueError before anything is drawn. The frame simulator writes the packed rows from its words, 0.22, 2.3 and 23 us per shot at distance 5, 11 and 21 against stim's 0.33, 3.5 and 29 us, and the DEM sampler writes them in its walk, 0.079, 0.70 and 5.6 us per shot against 0.14, 1.34 and 10.4 us for uint8 rows and stim's 0.32, 3.6 and 31 us. `benchmarks/bench_packed_sampling.py` times sdim, stim and xtim. Tests in `tests/test_frame_packed.py` and `tests/test_dem_bit_packed.py`
- Add `fast=True` to `DetectorErrorModel.compile_sampler` and `DetectorErrorModel.sample`: the fast walk of `sdim.dem_fast`, which draws the law of the default walk from another random stream, so its rows differ from the default's under the same seed. The `CompiledDemSampler` constructor also takes the keyword-only argument `fast=False`. Its read-only `fast` property reports the choice. At q = 2 the fast walk raises `ValueError` for an active mechanism with more than 65,535 generators; use the default walk for these models. The fast walk visits each block of 256 shots mechanism by mechanism within bins of one probability class, kind and number of generators, so it reads the model in order and writes into one block of rows that stays in cache. A subgroup mechanism of r generators fires with p (1 - q**-r) and adds a coefficient vector drawn among the q**r - 1 that are not all 0, which is the same law. Its geometric skips use a logarithm made of integer steps, a table and a polynomial (error below 4e-16 max(1, |ln u|)), and ln(1 - p) of each bin is rounded correctly with `decimal`, so no platform math library reaches its rows. A fast sampler draws dense and bit-packed rows, with and without `postselect`, and refuses fired lists, sparse rows and fault-count draws with a ValueError. On the rotated surface code memory circuit at q = 2, p = 0.001 and one thread, at distance 5, 11 and 21, `sample(n, bit_packed=True)` takes 0.021, 0.20 and 1.4 us per shot, against 0.081, 0.72 and 6.5 us for the default walk. `tests/test_dem_fast.py` checks the logarithm against `decimal`, the law against the exact law at q = 2, 3, 5 and 7, the rows across splits, dtypes, output forms and threads, large q without enumeration, and equal rows without the JIT
- Add `method="dem"` to `Program.sample_detectors` and `Program.iter_detectors`. Both default to `method="frame"`. The `"dem"` method needs a computational-basis initial state and a circuit accepted by `DetectorErrorModel.from_circuit`. It samples the program's detector error model with the fast walk: its rows are those of `DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True)` for one uint64 draw s from NumPy's global generator, and their law is the frame simulator's. The program keeps the packed model while its circuits are unchanged. At distance 5, 11 and 21 (q = 2, as above) it takes 0.021, 0.20 and 1.4 us per shot with `bit_packed=True`. `tests/test_sample_detectors_dem.py` compares the rows with the model's and the law with the frame simulator's at q = 2, 3, 5, 7, 65537, 1000003 and 2147483629, and with the exact law of small circuits
- shepherd: `MatchingDecoder` takes `fast=False`. `True` lets PyMatching break ties its own way at q = 2. A prediction can differ when minimum-weight corrections disagree on the observables. The default preserves the lift's tie breaking and can also use certified predictions. The fast setting is not a guaranteed speedup: it beat the default in 3 of 24 decode cells in the b12a comparison. Each setting beat Stim with PyMatching in 21 of 24 cells. The option accepts Python and NumPy booleans; other values raise `ValueError`. Old pickles without `fast` use `False`. Resolved settings omit `fast` when q != 2 or the model has zero or more than 64 observables. At q = 2 with 1 to 64 observables, they record an explicit `fast=True` even when an edge weight rounds to zero or `correction="exact"` requires the lift. The comparison adapter accepts `decoder_settings`.
- Add an optional C++20 extension, `sdim._native`, built with nanobind and scikit-build-core, and `sdim._backend`, which selects the backend. The wheels for Linux (x86_64, aarch64), macOS (x86_64, arm64) and Windows (x86_64) hold the extension, and its kernels choose AVX-512, AVX2 or SSE2 on x86-64, NEON on AArch64, or portable C++ when they run, so one wheel runs on every CPU of its platform. When the extension is absent or `SDIM_NO_NATIVE=1` is set before the first backend lookup, sdim uses its numba, Python and NumPy implementations. `SDIM_NATIVE_ISA` selects a supported instruction set; `sdim._backend.report()` shows the active backend. The first kernel, `sdim._backend.axpy_mod` (y = y + c x mod q, Montgomery multiplication for odd q), sets up the build and its tests: nothing in sdim calls it yet, so no output changes, and `import sdim` loads neither module. `tests/test_native.py` checks that the native kernel gives the same bytes as its numba implementation for every instruction set the CPU has, at q = 2 to 7, 65537, 1000003, 2147483629, 2**31 - 1 and 2**30.
- Add `benchmarks/fingerprints.py`, which prints SHA-256 hashes of seeded outputs (frame sampler, tableau runs, DEM text, DEM sampler, every shepherd decoder's predictions and shepherd task ids) at q = 2, 3, 5, 7, 65537, 1000003 and 2147483629 on small memory circuits, and with `--check` compares them against `benchmarks/fingerprints.json`, so that a change meant to keep every output can show that it does.
- `.github/workflows/wheels.yml` targets CPython 3.11-3.14 on manylinux x86_64 and aarch64, macOS arm64 and Windows AMD64, and 3.11-3.13 on macOS x86_64. It skips musllinux, i686 and win32. The CPython 3.13 wheel jobs run all-mode fingerprints, which fail the job on every platform, and the sdim tests except `test_tomography.py`. The no-compiler job also excludes tomography and runs a subset after the editable install. The Linux tests workflow runs tomography on manual dispatch, on pushes to main and on pull requests into main. The wheels workflow also exercises source builds with and without the extension and builds the sdist and pure-Python wheel. `publish.yml` (pushes to main) and `publish_test.yml` (pushes to dev) call the tests and wheels workflows and upload the wheels and sdist of the same run only after every job of both passed. `publish.yml` first checks that the version is consistent, then compares the built files with what PyPI has for the version (`.github/scripts/pypi_release_state.py`): it uploads everything when PyPI has nothing, nothing when PyPI has every file with the same sha256, the rest when it has some of them (so re-running a failed upload finishes the release), and fails when a file differs, since the version must then be bumped. A push that keeps the version, such as a documentation fix after a release, is judged by file names instead: it uploads nothing when PyPI has every name, everything when it has none, and fails when it has only some, since a release was then left half done by another run. On pull requests into main it runs the same chain without the upload and reports the comparison as a notice. Every action is pinned to a commit, every job gets read access to the repository at most, except the Pages deployment, and the lint job runs actionlint and zizmor on the workflows.
- Add `Circuit.building()`, an optional context manager that yields the circuit. Gates are appended immediately, just as outside the block
- Add `benchmarks/PROFILE.md`, which splits the time of every step where sdim loses in `benchmarks/COMPARISON.md` (circuit build, frame compile and sample, DEM build and compile, decoder compile and decode) into Python set-up, numba compile or cache load, and kernel time at q = 2 and 3 and d = 5, 11 and 21, with a scoreboard of the comparison's cells, the garbage-collection cost of circuit building, the frame sampler's fixed cost per call, import times and candidate fixes ranked by measured payoff. The scripts are `benchmarks/profile_*.py`; `python benchmarks/profile_run.py` reruns them and rewrites the tables (`--quick` for a short run)
- Add `tests/test_readme_magic.py`, which runs the code of the README's non-Clifford section in order and checks that each `print` prints what its comment says, and checks the sdim refusals that the section lists (Program, `sdim.dem`, `add_gate` at d = 2 and 9, and the three `MagicCircuitError` names) at d = 3, 5 and 2147483629.
- Add `postselect=` to `MagicSampler.sample`, `MagicModel.sample` and `MagicDetectorErrorModel.sample`, with the meaning it has for `CompiledDemSampler.sample`: a bool array of length `num_detectors` or an array of distinct detector indices. A call with a mask keeps the shots in which every detector of the mask is 0 and returns `(detectors, observables, discarded)`, and `shots` counts the attempted shots. The kept rows are the rows of the same call without the mask, in order, and the stream moves on by `shots` either way, so a seed gives the same kept rows however the shots are split between calls. The filter is the one of `sdim.dem` and costs at most the masked detectors per shot, at any d. `tests/test_magic_verification.py` checks the rows against the unfiltered stream at d = 3, 5, 65537, 1000003 and 2147483629, and checks the acceptance and the joint law of acceptance and observable of a noisy T-state verification circuit against the statevector at d = 3 and 5
- shepherd: a task whose circuit has a `T` or `T_INV` gate is sampled exactly by `sdim.magic`. Its `dem()` is `sdim.magic.to_dem(circuit)`, a `MagicDetectorErrorModel` (a circuit outside the class of `sdim.magic` is refused with its `MagicCircuitError`), its id hashes that model's text, its decoder is compiled from the first-order lines `to_generator_lines(approximate=True)` (`shepherd.task.decoder_model`), and its postselection goes to `MagicSampler.sample`. Its batches take the dense path of `run_batch`, since the exact sampler has no `sample_sparse`. A task without T gates keeps its model and its id. The lines take seconds to build for a large circuit, so `decoder_model` builds them once per model and `collect` sends them to the workers in the new `WorkerTask.decoder_model`. They are not built at all for a decoder that sets the new `Decoder.reads_mechanisms = False` ("none" does; it is then compiled from the exact model) or for the settings of a decoder that keeps the default `resolved_params`. At 256 checks a "none" task went from 40 s to 0.4 s and a "union_find" task from 39 s to 26 s, for 1000 shots. `Study.points` builds each model with the new `shepherd.task.circuit_model`, as `Task.dem` does, so a study whose experiment has T gates runs too. Fault-count sampling and a decoder that reads fired lists are refused for such a task with a ValueError, before anything is sampled or built, since the exact sampler draws neither shots of a fixed fault count nor the mechanisms that fired in a shot: `collect` refuses `sampling="fault_count"` and a decoder whose class or object sets the new `Decoder.needs_fired = True` (the `genie` does), the worker refuses a compiled decoder with `needs_fired` and a fault-count batch for it, and `shepherd.debug.failed_shots` refuses it. Tests in `shepherd/tests/test_magic_tasks.py`, including one that counts the builds
- Add the example notebook `examples/magic_state_verification.ipynb`: a qudit magic state checked several times under circuit-level noise and post-selected through shepherd. It shows the T gate convention, the acceptance and the output error against p at d = 3, 5 and 2147483629 (post-selected, raw and union-find decoded), and sweeps in the number of checks and of copies with the time per shot, the size of the fault table and fitted exponents. In the sweep in checks the axes come in equal pairs with opposite signs (a `T` and the next `T_INV`), whose `tau` entries cancel for every fault before both gates: all but R + 2 of the about R^2 entries cancel, and the notebook names merging equal axes as the step that would make the table linear in the number of checks
- Add `sdim.fault_count.estimate_from_counts(probabilities, shots, failures, discards=None, *, kmin, below, tail, exact_zero)`, the arithmetic of `stratified_logical_error_rate` for counts drawn elsewhere, which that function now uses. With discards it returns the failure rate among kept shots, A / D with A = sum_k P(K = k) failures_k / shots_k and D = 1 - sum_k P(K = k) discards_k / shots_k, with a delta-method standard error, and strata that were not sampled count as kept without failure. Without discards it returns what `stratified_logical_error_rate` returned before. `FaultCountEstimate` gains `discards` and `kept_probability` (1.0 without discards), and `upper_bound` divides the mass outside the sampled strata by `kept_probability`
- shepherd: `collect(..., sampling="fault_count")`, or a `FaultCountSampling(kmin, kmax, tail_tolerance=1e-9, allocation="even")`, samples each task by its fault count K and estimates the rate as sum_k P(K = k) f_k. The default window runs from the largest kmin with P(K < kmin) <= `tail_tolerance` to the smallest kmax with P(K > kmax) <= `tail_tolerance`, found by bisection with calls of `fault_count_distribution` on one count. `allocation="even"` gives the strata equal shots and `"neyman"` gives shots in proportion to P(K = k) sqrt(g_k (1 - g_k)) with g_k = (errors + 1) / (kept + 2). Post-selected shots are counted as in `estimate_from_counts`. Each results row has a `fault_count` object with the window, both tails, the per-k columns `k`, `probabilities`, `shots`, `errors`, `discards`, `rates` and `rate_errors`, and the estimate, standard error, zero-failure bound and upper bound of its shots. Rows sum per k and resume as direct rows do, and files without the key read as before. A fault-count task has its own id, `Task.strong_id("fault_count")`, and direct ids do not change. `TaskStats.logical_error_rate`, `error_rate_interval` and `analysis.load_results` give the stratified estimate for such a task. The worker decodes fault-count rows on the sparse path when the decoder has `decode_shots_sparse`. On the q = 3 surface code with p = 0.003 and union-find, one worker decodes 26,000 fault-count shots per second at L = 7 and 2,000 at L = 21, against 131,000 and 2,900 direct shots. The window search and the plan cost the number of distinct mechanism probabilities times the window, and nothing in the mode depends on d. A `kmin` above the number of counted mechanisms is refused with a ValueError. The first batch of a task in a run covers `start_batch_shots` shots per stratum, and later batches obey `max_batch_shots` and `target_batch_seconds`; direct batches are sized as before. `max_errors` counts effective errors in this mode, e = r**2 (1 - r) / s**2 for the estimate r and its standard error s (`TaskStats.effective_counts`), about 1 / (relative standard error)**2. `analysis.load_results` gives a fault-count row `discard_rate`, `effective_shots` and `effective_errors`, and the threshold fit and crossings read those in place of the raw counts, which follow the split among strata; on the q = 3 surface code at L = 3 and 5 both kinds of rows give the same crossing within its bootstrap interval. The worker draws each stratum in chunks of at most 2**22 detector and observable values (a multiple of 256 shots), which returns the shots of one call
- shepherd: add the `genie` decoder, which predicts each shot's observables by replaying its fired mechanisms with `CompiledDemSampler.apply_fired`, so its logical error rate is exactly 0. A compiled decoder with `needs_fired = True` gets `decode_shots_fired(detections, fired, sampler)` from the worker, in direct and fault-count batches, and every shot is decoded without syndrome deduplication. The genie checks by default that each list replays to its row (`check_detections`, a setting that changes no prediction). Other decoders keep their path, and the direct path runs at the same speed as before (131,000 against 128,000 shots per second at L = 7, 2,900 against 2,600 at L = 21, within run-to-run noise)
- shepherd: add `shepherd.debug.failed_shots(task, shots, seed, limit=10, *, fault_count=None, custom_decoders=None)`, which replays a seeded batch of a task with its post-selection and decoder and returns the shots the decoder gets wrong as `FailedShot` records: the shot's index among kept shots, its non-zero detectors, the predicted and true observables, and each fired mechanism with its index, `source`, probability and coefficients. `fault_count=k` draws shots with exactly k firings
- Add `sdim.magic.MagicDetectorErrorModel`, made by `MagicModel.to_dem()` or `sdim.magic.to_dem(circuit or model)`: the mechanisms of a `MagicModel` exactly, in residue form. It holds the fault table (probabilities, rows `f` and `tau`, tables and names) and, for the axis of every T gate, the sign sigma_g, the phase b_g and the rows `img` and `kappa`, also for an axis whose row `img` is empty, since its `tau` entries belong to the fault table. Its `law`, `totals`, `sample` and `compile_sampler` give what the `MagicModel` gives, sample for sample for one seed, and `MagicSampler` and `compile_sampler` take it. Its text form (`str`, `from_text`, `write_to_file`, `read_from_file`) reads back to an equal object: header lines with the counts of detectors, observables, axes and gauge columns, one `AXIS` line per axis, `TABLE` lines as `sdim.dem` writes them, and `ERROR(p)` and `ERROR[Tk]` lines whose rows list `D`, `L` and `A` entries. The constructor checks every array in time linear in its length. `ErrorMechanism` and `sdim.dem` are unchanged
- Add `to_generator_lines(approximate=...)` to `MagicModel` and `MagicDetectorErrorModel`, the first-order decoder model. Each mechanism becomes one line per basis vector of the smallest span of the outcomes of its faults, each line with the mechanism's probability, by the basis rule of `DetectorErrorModel.to_generator_lines`. For rows (f_i, tau_i) that span is generated by A_i = f_i + lam sum_g sigma_g tau_ig b_g img_g, B_ii' = sum_g sigma_g tau_ig tau_i'g img_g and w_ik = sum_g sigma_g tau_ig kappa_gk img_g, since the offset of a fault c is sum_i c_i A_i plus a quadratic form in c with the B as coefficients and its coin rows are sum_i c_i w_ik (section 6.6 of `sdim/tableau/MAGIC.md`). The lines contain the support of the exact law and do not keep the law. A table mechanism with a row of its table that rotates an axis gets, per row of its table, the line of the row's shift or offset and the lines of its coin space, grouped by line with pi = min(1, q d / (d - 1) + s), q and s the totals of the rows that have the line as a shift and as a coin line. Axes with an empty row `img` are left out. The result is a `GeneratorLineModel`, so shepherd's decoders take it as they take a detector error model. A mechanism that rotates no axis gets the lines of `sdim.dem`, so a circuit without T gates gives exactly the lines of `DetectorErrorModel.from_circuit(circuit).to_generator_lines()`. A result with a rotating mechanism is marked `approximate` and refuses to sample: sampling uses the exact form. A mechanism with r rows whose rotated axes touch K gauge columns gives at most r + r (r + 1) / 2 + r K generators, and nothing depends on d. The sampler and the decoder model read the fault table through one shared helper, and samples for a fixed seed are unchanged
- Test the export and the decoder model in `tests/test_magic_dem.py`: the text form reads back to an equal object with equal laws and samples at d = 3, 5, 7, 65537, 1000003 and 2147483629, table mechanisms and merged lines included; the lines of every mechanism that rotates no axis are exact and equal those of `sdim.dem`, also on random circuits without T gates; and for every rotating mechanism the support of the exact law lies in the span of its lines shifted by the quadratic offset, checked against `MagicModel.law` at the six dimensions (every coefficient of each row at d = 3, 5, 7) and against the statevector at d = 3, 5, 7. The lines of a rotating subgroup mechanism have the rank of the set of all its outcomes, enumerated over every coefficient vector at d = 3, 5, 7, and the lines of a table mechanism have the exact marginals wherever each row of the table is a point or a coin line through 0. `shepherd/tests/test_magic_decoder_model.py` decodes exact samples with union-find and matching built from the decoder model, and on the surface code memory with T gadgets they predict what they predict from the circuit without the gadgets, shot for shot. `benchmarks/bench_magic_dem.py` times export, text, parse and lines on the repetition memory and the surface code memory with a T layer. On the repetition memory at L = 161 (77604 mechanisms, 336655 entries, 7.0 MB of text) they take 0.11 s, 0.27 s, 0.58 s and 0.87 s at d = 3 and 0.10 s, 0.23 s, 0.59 s and 1.01 s at d = 2147483629, about 0.3, 0.8, 1.7 and 2.6 us per entry. The fitted exponents against the entries of the model are 0.81 to 1.08 for the times and 1.03 to 1.07 for the peak memory, on both circuits and at both d. With `--ler` it measures the logical error rate of a decoder on exact samples, decoded with the decoder model and with the detector error model of the circuit without its T gates. On the surface code memory at L = 3, p = 0.003, d = 3, 5, 7, whose T gadgets act as the identity and add no noise, union-find and matching give the same prediction from both models on every shot (union-find 0.25 to 0.36 percent, matching 0.57 to 0.82 percent). On the repetition memory at L = 5, p = 0.01, union-find gives the same prediction on every shot (2.5 to 2.7 percent). Matching, which weighs its edges, differs on 0.5 to 1.2 percent of the shots there, because the circuit with T gates has noise after them that the circuit without them lacks, and the decoder model has 0.5 to 0.8 percent fewer errors (4.04 against 4.06 percent at d = 3, 6.76 against 6.81 percent at d = 7)
- Add exact correction after decoding for Clifford+T circuits: `sdim.magic.compile_corrector(model)` returns an `ExactCorrector`, and `exact_correction(model, syndromes, hypothesis)` is its one-call form. A `Hypothesis` gives, per shot, the rows of the exact export's fault table that a decoder believes fired, with coefficients; `ExactCorrector.read_lines(shot_ptr, line, power)` reads them from the lines of `to_generator_lines(approximate=True)` that a decoder fired. `correct(syndromes, hypothesis, first_order=None)` returns an `ExactCorrection`: the prediction of the observables with the largest probability given the hypothesis and the syndrome, and per shot `lossy` (the readout is not determined; the tie is broken by the least difference from the decoder's prediction), `outside` (the hypothesis's law cannot give the syndrome; the decoder's prediction is kept) and the rank of the undetermined part. A numba kernel over the shots, in modular arithmetic only, for every prime 3 <= d < 2**31: its cost per shot is linear in the entries of the hypothesis and the axes it rotates, with an elimination per component of coin rows that share a target, and does not grow with d. On a circuit without T gates the result is the decoder's prediction, shot for shot. The theory, checked against the statevector oracle at d = 3, 5, 7, is section 14 of `sdim/tableau/MAGIC.md`; tests are in `tests/test_magic_correction.py`.
- shepherd: the `union_find` and `pymatching` decoders have `decode_shots_with_lines(detections)`, which returns the predictions of `decode_shots` together with the lines of the compiled model behind each shot's correction, as `(predictions, shot_ptr, line, power)`. `shepherd.decoders.edges.edge_sources(dem, keys)` maps each edge to the most probable line of the model that gives it. `decode_shots` and every other existing output are unchanged; fixed-seed predictions are identical before and after. Tests are in `shepherd/tests/test_magic_exact_correction.py`.
- shepherd: `Task(..., correction="exact")` for a circuit with T gates corrects each prediction after decoding: the worker decodes with `decode_shots_with_lines`, reads the lines with `ExactCorrector.read_lines` and predicts with `ExactCorrector.correct` (`shepherd.worker.decode_exact`). The default `"first_order"` keeps every strong_id and fixed-seed stream; an exact task's id also covers the word `"exact"`, and its rows hold `"correction": "exact"` in `decoder_settings`. `Decoder.names_lines` (True for `union_find` and `pymatching`) lets `collect` refuse any other decoder before anything runs, the worker refuses a custom compiled decoder without `decode_shots_with_lines`, and `Task` refuses an unknown value and `"exact"` on a circuit without T gates. `sdim.magic.compile_corrector` and `ExactCorrector` take `lines=`, the first-order model the decoder was compiled from, so it is not built twice.
- `benchmarks/bench_magic_dem.py --correction` times the exact correction against first-order decoding alone, per noise rate and against the number of rows in the hypothesis, and `--ler` adds the exact prediction's logical error rate and the lossy and outside fractions.
- Add `CompiledDemSampler.sample_sparse(shots, return_fired=False, *, postselect=None)`. It returns the non-zero detectors of each shot as a `SparseDetectors` in CSR form, with int64 `offsets` (shots + 1 entries) and `detector_index` (strictly increasing within a shot) and `value` in the sampler's dtype (residues 1 .. d - 1, never 0), followed by the observables as a dense (shots, num_observables) array. It draws the same random numbers as `sample`, so its rows are the non-zero entries of the rows of `sample` for the same seed, and calls of either kind continue one stream, including the leftover block a call ends in. `return_fired` and `postselect` behave as for `sample`. Post-selection reads the listed detectors of a shot against a bool lookup and stops at the first masked one. A shot costs its fired mechanisms, plus a sort of the t detectors they touched, the cheaper of a radix sort (about t + 256 steps per byte of the largest detector index) and a walk over a bitmap of one bit per detector (one word per 64 detectors), and never reads all the detector values: on the q = 3 surface code at L = 31 the time per shot goes as the fired count to the power 0.90 when p goes from 0.003 down to 0.0001, while dense int64 stays above 22 us. The CSR arrays use 8 bytes per shot plus a final 8-byte offset, and 8 bytes and one value per non-zero detector. Observables are dense. Each drawing thread keeps a scratch row of 8 bytes and 1 bit per detector plus one entry of the narrowest dtype that holds d - 1. The faster format depends on the circuit and machine. Sparse detector storage follows the non-zero count and can feed decoders that accept sparse syndromes. `SparseDetectors.to_dense(num_detectors)` gives the dense rows back
- Add `CompiledDemSampler.iter_sample(shots, chunk_size=4096, ...)` and `iter_sample_sparse(...)`, which yield the results of consecutive `sample` or `sample_sparse` calls of at most `chunk_size` attempted shots. The chunks together are the result of one call, and only one chunk is in memory at a time
- shepherd: `run_batch` samples sparse rows and decodes them with `decode_shots_sparse` when the decoder has that method (union-find does). Shots without a defect share one decoded row. For a fixed seed the shots, errors, discards and `sparse_path_shots` are those of the dense path. Other decoders keep the dense path
- shepherd: add `basis="X"` to the `ler` experiment (`LogicalErrorRate`, `z_memory_circuit`), an X-basis memory that counts logical phase errors. The data starts in `|+...+>` (`H` on each qudit), each round measures the X checks (H_X) through an ancilla prepared with `H`, SUM gates from the ancilla to the data and `H_INV` before its `M`, and the data is read out with `H` then `M`. The observables are the rows of the new `CSSCode.logical_x_rref()`, the X logicals in reduced row echelon form before the change of basis that gives L_X, so no dense k x k inverse is needed. Both coefficient layouts work. Under `"multiply"` a coefficient c becomes `MUL c^-1`, SUM, `MUL c` on the data qudit. The circuit is the Hadamard conjugate of the Z-basis memory of the code with H_X and H_Z exchanged, and the tests check that the two give the same detector error model (each mechanism's probability and span) under `circuit_level`, two-qudit depolarizing, and a Z bias against an X bias, at q = 2, 3, 5, 7 and 65537, with both layouts. The symmetry needs a model that leaves `H` and `H_INV` noiseless or charges them alike. Under the X basis, `LogicalErrorRate.noise_model` gives `H_INV` the rule of `H` when a model lists only `H` (as `standard` does), and refuses a `"flip"` channel on I with a `ValueError`: the X-basis memory does not see the shift that `code_capacity` and `phenomenological` put on I, so their results would be a logical error rate of 0 or of readout flips only. `z_memory_circuit(..., basis="X")` puts a phase on I instead. An unknown basis raises `ValueError` (before, any basis other than `"Z"` raised `NotImplementedError`). The basis is recorded in task metadata as before, so the circuits, metadata and ids of every default task are unchanged: the 167 tasks of the 13 built-in studies at q = 2, 3, 5, 7 and p = 0.01 keep their strong ids. Add the `surface_biased_z_xmem` study, Z-biased noise at bias 100 on the X-basis memory. The build costs O(rounds x nnz + n + m) operations, as for the Z-basis memory, with nothing that grows with q
- Add `sdim.magic.compile_sampler(circuit or model, seed=..., dtype=...)`, an exact sampler of the detectors and observables of a noisy Clifford+T circuit at an odd prime d, and `MagicModel.compile_sampler` and `MagicModel.sample`. It returns a `MagicSampler` whose `sample(shots)` gives detector and observable values as shifts from their noiseless values, in the dtype of `sdim.dem` (`dtype="auto"` included). The faults of a shot come from the walk of `sdim.dem.CompiledDemSampler` (the same probability bins, geometric skips, coefficient draws and table rows), with its seeding by blocks of 256 shots from SplitMix64 and its threads, so a fixed seed gives the same rows on any number of threads and however the shots are split between calls. A shot adds the rows `f` and `tau` of its faults without sorting them. If every summed `tau` is zero the shot is the plain shift; otherwise it draws a uniform coin for each gauge column of the rotated axes and adds the rotation term of equation (6.4) of `sdim/tableau/MAGIC.md`. An axis whose row `img` is empty is dropped when the sampler is compiled. On a model in which no fault rotates an axis (a circuit without T gates, say) the rows equal those of `CompiledDemSampler` for the same seed. Every value is a residue below d < 2**31 and every product is reduced before the next, so nothing depends on d. A shot costs the walk, the entries of its fired generators, and the rows `kappa` and `img` of the axes it rotates. `sdim.dem` is unchanged. Tested against the statevector at d = 3, 5, 7 (the law of the per-shot code for every unit fault and for sets of faults of every channel, and a chi-square test on samples of whole noisy circuits), against `CompiledDemSampler` and `MagicModel.law` at d = 65537, 1000003 and 2147483629, and on samples at those d that must lie in the coset of the law with uniform coins. `benchmarks/bench_magic_sampler.py` sweeps a repetition memory and a surface code memory with a T layer at p = 0.001. With one thread and `dtype="auto"`, the time per shot follows the dense output rows, as for `CompiledDemSampler`: fitted exponents against the detector count of 1.09 to 1.16 for the magic sampler and 1.10 to 1.15 for `CompiledDemSampler` on the circuit without its T layer, at d = 3 and d = 2147483629. On the repetition memory at L = 641 (4.5 million instructions, 410240 detectors) a shot takes 699 us at d = 3 and 780 us at d = 2147483629, and `CompiledDemSampler` 558 us and 977 us. Interleaved runs of the two samplers on the same T-free circuit differ by 2% or less. On the surface code memory at L = 21 (9240 detectors, 1682 T gates, 8 to 9 fired faults per shot that rotate an axis) a shot takes 10.2 us at d = 3 and 16.0 us at d = 2147483629, and `CompiledDemSampler` 7.2 us and 12.5 us, measured with one thread on an idle machine. The T circuit costs 20 to 60 percent more per shot than the T-free model because the T layer keeps rows with equal f and different tau apart (7051 against 6051 mechanisms at L = 11, and a packed model 1.7 times larger), so a shot reads about 20 percent more entries at the same fault rate, and the rotation term adds 5 to 15 percent. At the largest point measured, the surface code memory at L = 71 and p = 0.01 at d = 3 (7.5 million instructions, 3859 fired faults per shot that rotate an axis), a shot takes 8.7 ms against 6.5 ms for `CompiledDemSampler`. Packing the model costs 1.1 s at L = 641, with an exponent of 0.77 to 0.96 against the detector count
- Add `postselect=` to `CompiledDemSampler.sample`, `CompiledDemSampler.sample_with_fault_count` and `DetectorErrorModel.sample`. It takes a bool array of length `num_detectors` or an array of distinct detector indices, keeps the shots in which every one of those detectors is 0 and returns the number of discarded shots last: `(det, obs, discarded)`, or `(det, obs, fired, discarded)` with `return_fired=True`. `shots` counts the attempted shots. The kept rows are the rows of the call without the mask with the discarded ones left out, in order, and the stream moves on by `shots`, so a seed gives the same kept rows however the calls are split and whatever the number of threads. The fired lists cover the kept shots only. An empty mask keeps every shot. A mask that is not one-dimensional, is neither bool nor integer, is a bool mask of the wrong length, or holds an index twice or outside the detectors raises ValueError before anything is drawn. The check stops at the first non-zero masked detector of a shot and can run on several threads. The dense sampler compacts its own output arrays in place, with a boolean keep mask. Filtering fired lists also uses temporary arrays. An integer mask is read as indices, so a mask of 0s and 1s must be a bool array. The cost is the plain call plus, per attempted shot, the masked detectors read up to the first non-zero one, plus one row move per kept shot after the first discarded one, and nothing in d. On the q = 3 surface code (4 cores, `dtype="auto"`), with every detector post-selected, it takes 0.41, 7.8 and 39 us per attempted shot at L = 7, 21 and 31, where the plain call followed by a NumPy filter took 1.45, 18 and 60 us. With four detectors post-selected it takes 0.21, 7.0 and 33 us against 0.25, 9.1 and 40 us. Calls without `postselect` return what they returned, from the same stream, in the same time
- shepherd: `run_batch` passes the task's postselection to the sampler instead of filtering the rows with NumPy. For a fixed seed the shots, errors and discards are the same as before, and the results file has the same fields
- Add general Pauli noise channels to `N1` and `N2` with `pauli_probs`, which gives one probability per non-identity Pauli, such as `add_gate("N1", 0, pauli_probs={"X": 1e-3, "X2": 1e-3, "Z": 1e-2, "X2Z": 5e-4})` or `add_gate("N2", 0, 1, pauli_probs={"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4})`. A key is a word `X^a Z^b` (`X`, `Z3`, `XZ4`, `X^2Z`), two words joined by a comma on `N2` with `I` for the identity on one qudit, or a tuple of exponents `(a, b)` or `(a1, b1, a2, b2)`. The entries are disjoint outcomes, and their sum, the probability that the gate applies a non-identity Pauli, must not exceed 1. `pauli_probs` replaces the other parameters of the channel and cannot be combined with them. `add_gate` stores the channel as a dict from exponent tuples to floats in sorted order, and `write_circuit` and `read_circuit` keep it exactly, written as `pauli_probs="Z:0.01 X:0.001 X2:0.001 X2Z:0.0005"`. A table costs time and memory in the number of listed entries, whatever d is. Gates given a table that is already in the stored form, and the gates of a file whose `pauli_probs` text is the same, share one dict, and `read_circuit` parses each distinct text once. `sdim.dem_legacy` does not support these channels and raises a ValueError for them
- Add `sdim.pauli_channel` with `parse_pauli_key`, which reads one Pauli key into its exponents and refuses a key it would have to guess at (an exponent of 0 or at least d, the identity, Z before X, whitespace, the wrong number of words or exponents), `format_pauli_key`, which writes exponents as the shortest key, and `canonical_pauli_probs`, which checks a whole mapping
- Add class keys to `pauli_probs`, the form of a biased channel at large d: `X*`, `Z*` and `X*Z*` on `N1`, and two such words or `I` on `N2` (`Z*,Z*`, `X*,I`, `X*Z*,X*Z*`), with an optional caret (`X^*`). A class key gives the total probability of the Paulis whose non-zero exponents sit exactly on its starred letters, spread uniformly over them, so `{"X*": p}` applies each X^a, a = 1 .. d - 1, with probability p / (d - 1). Its tuple form, and the stored form, holds the string `"*"` (`sdim.pauli_channel.STAR`) on each starred coordinate and 0 elsewhere, such as `("*", 0)` for `X*` and `(0, "*", 0, "*")` for `Z*,Z*`, and a stored table of class keys is sorted by its 0 / 1 support patterns (`Z*`, `X*`, `X*Z*` on `N1`). `write_circuit` writes such a table as `pauli_probs="Z*:0.01 X*:0.001"` and `read_circuit` reads it back exactly. One mapping holds class keys only or Pauli keys only, and a mix is refused with a `ValueError`, as are `*` on `I` (`I*`) and `*` mixed with a fixed exponent (`X*Z`, `X*,Z`). `parse_pauli_key`, `format_pauli_key` and `canonical_pauli_probs` read and write class keys, and `sdim.pauli_channel.is_class_table` tells the two kinds of stored table apart. A key such as `X*` used to be refused
- `Program.simulate` runs `N1` and `N2` gates with `pauli_probs` on every path: the frame simulator, `raw_detector_output`, the tableau (one shot, `force_tableau`, `record_tableau` and an initial state that is not a basis state), and `building_error_mechanism`, which lists one shot per listed entry. In the frame simulator the gate fires with the sum of its entries through the geometric skipping that the other noise gates use, and one draw with a binary search over the table then picks the entry, so a gate that fires costs a logarithm of the number of entries and nothing in d. Each distinct table content is prepared once, and gates whose tables have equal content draw the same samples as gates that share one table. A table changed after `add_gate` is checked again each time a simulation reads it and refused with a ValueError if its sum now exceeds 1. The other noise forms give the same samples as before for a fixed seed
- `Program.simulate` runs channels of class keys on every path. The gate fires with the total of its table and picks a class from the table's cumulative distribution, as for a table of Paulis, and then draws each starred exponent uniformly from 1 .. d - 1: the frame kernel with its exact `_rng_below` (a new noise kind 6, whose table rows are the 0 / 1 support patterns), the pre-sampled path with NumPy's `randint`, and the tableau with `random.randrange` (`N1`) or NumPy's `randint` (`N2`). Every draw is exact for every d below 2**31 and costs O(1) per fired gate whatever d is. `building_error_mechanism=True` lists every Pauli of each class, one shot each, and refuses with a `ValueError` before it builds anything when the (d - 1)**k Paulis of a class of k starred coordinates do not fit in the shots. Circuits without class keys draw the same streams as before
- Add `sdim.pauli_channel.pauli_table_sampler`, which checks a `pauli_probs` table again and returns its `PauliTableSampler`: the entries as exponent arrays with their cumulative probabilities, and `pick(u)`, which turns one uniform draw into an entry or the identity
- `sdim.dem.DetectorErrorModel.from_circuit` compiles `N1` and `N2` gates with Pauli keys in `pauli_probs` into table mechanisms, the exact form of a general Pauli channel. `ErrorMechanism` has a new `table` field that holds a `PauliTable` (`num_coords`, `coefficients`, `probabilities`): with the probability of a row the mechanism adds the row's combination of its generators, one generator per coordinate (X then Z on each qudit), and with 1 minus the total it adds nothing. Gates whose tables have the same rows share one `PauliTable`, and a table costs its listed rows whatever d is. `NoiseLocation` has the same `table` field
- `from_circuit` accepts `N2` with `prob_dist` and keeps its non-zero entries as a table mechanism. It used to refuse the gate. A `prob_dist` of more than 10**7 entries is refused with a message that points to `pauli_probs`
- DEM files write each table once as a `TABLE Tk n p:c_1,...,c_n ...` line before the first `ERROR` line and a table mechanism as `ERROR[Tk] g_1 | ... | g_n`, with an empty generator written `0`. `read_from_file` reads them back exactly. Models without tables are written as before
- `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler.sample_with_fault_count` draw table mechanisms from the exact law of the channel. They used to refuse a model that has one. A table mechanism fires with the total of its table, in the same probability bins as the other mechanisms, and then draws one row from an alias table and adds that row's combination of its generators. The new `PauliTable.alias_table()` builds the alias table by Vose's method, once per table and in time linear in its rows. A firing costs two random draws and the entries of the generators, whatever the number of rows and whatever d. Equal tables are packed once. A model without a table mechanism returns the same samples for a fixed seed as before, in every dtype
- `DetectorErrorModel.from_circuit` splits a channel of class keys exactly into independent subgroup mechanisms. It computes F(U) = sum_S p_S (-1/(d - 1))**|S and U| for every support U, solves log F(U) = -sum over T meeting U of lambda_T by a Moebius inversion over the subsets, and makes each T with pi_T = 1 - exp(-lambda_T) > 0 an ordinary subgroup mechanism whose generators are the unit responses of the coordinates in T, named like `N1[X*Z*]@3:q0` or `N2[Z*,Z*]@7:q1,q2`. These are exact, so sampling, `merge_lines`, `to_lines`, `to_generator_lines`, the decoders and `sdim.magic.model` take them as they take any other subgroup mechanism, with no approximation that is particular to the class split. The solve sums the transform exactly in fractions and then takes `log1p` or `log`, so it keeps its precision at large d and near full mixing. It costs about 40 microseconds per distinct `N1` table and 0.4 ms per distinct `N2` table whatever d is, and agrees with a 50-digit computation to about 1e-16 of the largest |log F(U)| at d = 65537, 1000003 and 2147483629. A rate far below that largest value keeps its absolute precision, not its relative precision. A rate whose size is at most `sdim.dem.CLASS_SPLIT_TOLERANCE` (2**-44) times the largest |log F(U)| is rounding and becomes 0, which moves no log F(U) by more than 1e-12 of that scale. A channel whose split needs a negative rate, or that is fully mixing on a subgroup, raises a `ValueError` that names the gate. For the most negative rate it names the class, gives the class's weight and the weight that the channel's other parts, as independent mechanisms, already put there (about p(X*) p(Z*) for `X*Z*`, so `{"X*": 1e-3, "Z*": 1e-2}` gives X*Z* 0 against 1.01e-05), asks for at least that weight, and points to a table that lists every Pauli, which compiles exactly at small d. At d = 2 the split is stim's model of `PAULI_CHANNEL_1` to 1e-12, but it covers fewer channels than stim's split into lines (PAULI_CHANNEL_1(0.001, 0.002, 0.01) has no subgroup split), and stim's model of `PAULI_CHANNEL_2` is first order only (`approximate_disjoint_errors`), so there the split agrees with stim's sampler and with stim's model to first order. A Z-biased two-qudit depolarizing channel has a split at d = 3, 5, 7, 101 and 1000003 for every bias from 1 to 1000. `NoiseLocation` has one entry per subgroup of such a gate, with the class key of the subgroup as its channel
- `DetectorErrorModel.to_lines` and `to_generator_lines` raise a ValueError for a model with a table mechanism, whose message points to `approximate=True`, and `merge_lines` leaves table mechanisms as they are. Add `approximate=` (keyword only, default False) to both methods. With True each table mechanism becomes first-order lines: the rows are grouped by the line their shift spans, rows that shift nothing are dropped, and a group of total probability q becomes one line with pi = min(1, q d / (d - 1)). That is at most one line per row, whatever d is, in time linear in the rows times the entries of the generators. The lines keep the probability that each line of detector space is hit, and so that each detector changes, to first order. The values within a line become uniform, which agrees with the table to first order only at d = 2 or for rows uniform on the line. A model without tables gives the same result as without the argument
- Add `DetectorErrorModel.approximate` (default False), True on a model that approximates another: a result of `to_lines` or `to_generator_lines` that replaced a table mechanism, or a mechanism of rank 2 or more in `to_generator_lines`. `merge_lines` keeps it, both methods pass it on, and `str`, `write_to_file` and `read_from_file` keep it as an `APPROXIMATE` line after the counts. A model that is not approximate is written as before. `sample` and `compile_sampler` raise a ValueError on an approximate model, as they did on an approximate `GeneratorLineModel`, whose `approximate` is now this attribute. `GeneratorLineModel.sample` now takes `dtype=` as the base method does
- shepherd: the `union_find`, `pymatching` and `pymatching_keppens` decoders read a model with table mechanisms (from Pauli keys or `prob_dist`, not from class keys) through `to_lines(approximate=True)` or `to_generator_lines(approximate=True)`. They used to refuse it. The compiled decoder has `approximate_tables` (True for such a model, False otherwise), and `resolved_params`, so every results row, adds `"approximate_tables": true` for it. A model without tables gives the same edges, predictions and results rows as before. Table mechanisms do not count for `edges="auto"`, since they make the same lines under both settings, and `pymatching_keppens` counts rows * (q - 1) (line, power) pairs for a table toward its cap
- shepherd: noise models take a `"pauli"` channel, whose JSON gives sdim's `pauli_probs` table with string keys written as sdim's circuit files write them, Pauli keys (`"X2Z"`, `"Z,Z"`) or class keys (`"Z*"`, `"Z*,Z*"`), and no `"p"`. `apply` passes it to `N1` or `N2`, and every gate given an equal table, however its keys are spelled, shares one stored dict. JSON and `to_dict` round trips are exact. Models without `"pauli"` channels build the same circuits and JSON as before. Add `NoiseModel.biased_circuit_level(q, p, bias, two_qudit=, axis=)`, circuit-level noise with Z bias (or X bias, with `axis="X"`) on class totals: a depolarizing part of p / bias and a biased part of p (1 - 1/bias) on the Paulis that are powers of the axis letter only, so bias = 1 is `circuit_level` and the bias means the same at every q. It refuses a bias below 1, a p at which a part is fully mixing, and weights that sdim's split refuses after rounding, so the I and SUM channels of every model it builds have an exact split into independent mechanisms. The shift before M and after RESET is `circuit_level`'s and is refused above 1 - 1/q, as there. Add the `surface_biased` study, X-biased at bias 100, which the Z-basis memory sees
- Add `sdim.magic.model(circuit)`, the extended detector error model of a noisy Clifford+T circuit at an odd prime d, as a `MagicModel` of flat arrays: the analysis of `analyze`, a sparse fault table and the mechanisms of the noise gates. A row of the table is a unit fault (or a merged line of unit faults) with its shift `f` of the detectors and observables and its shift `tau` of the axes of the later T gates, both in CSR form, so a fault lists only the axes it rotates. The quadratic Pauli term of `sdim/tableau/MAGIC.md` is a function of the summed `tau` of a shot and is computed from it, not stored. `N1` and `N2` are read by the parser of `sdim.dem`, with every channel it supports (`'d'`, `'f'`, `'p'`, two-qudit depolarizing noise, `pauli_probs` and `prob_dist`) and the same errors. On a circuit without T gates the model holds exactly the mechanisms of `DetectorErrorModel.from_circuit`: the same mechanisms in the same order with the same generators, probabilities and names, with or without `merge`. A unit fault whose row is a multiple of the column of one gauge event (a Z right before an `M`, an X right before an `M_X`, a Z on a freshly prepared qudit) changes no outcome and is left out of the table. `MagicAnalysis.law(F, T)` and `MagicModel.law(faults)` return the exact law of a set of fired faults as a `CosetLaw`, an offset and a basis of the coin space over F_d in canonical form, by elimination with modular inverses. The unit faults are read in the sweep of the analysis, so `Program._build_ir` runs once. Nothing depends on d, and time and memory are linear in the gates plus the entries of the table. `benchmarks/bench_magic_analysis.py --model` times it on the repetition memory with a T layer and circuit-level noise. At 4.5 million instructions (2.05 million noise gates, L = 641) the call takes 18.6 s and 3.2 GB at d = 3 and 20.0 s and 3.3 GB at d = 2147483629, of which 9.0 s and 8.8 s are `Program._build_ir`, 1.3 s the sweep, 2.5 s reading the noise gates and 3.0 s and 4.3 s building the table. The fitted exponents against the instruction count are 1.03 for the whole call, 1.04 to 1.05 for the new code and 0.95 for the memory
- Move the loop of `sdim.dem` that reads the noise gates, and the layout of their unit-fault probes, into two private helpers that `sdim.magic` shares. `DetectorErrorModel.from_circuit` and `compile_unit_responses` return what they returned, raise what they raised and take the same time
- shepherd: add `coefficient_layout` to the `ler` experiment (`LogicalErrorRate`, `z_memory_circuit`). `"repeat"`, the default, builds the circuit it built before, operation for operation: |s| SUM or SUM_INV gates for a check coefficient with representative s in (-q/2, q/2]. It now refuses a code with |s| above `shepherd.benchmarking.ler.MAX_REPEAT_GATES` (256) with a `ValueError` that names `coefficient_layout="multiply"`, before it allocates the gate arrays, which for a coefficient near q/2 at q = 2147483629 would have taken about 8 GB. Every q below 512 builds as before. `"multiply"` emits SUM or SUM_INV for 1 and -1 and `MUL c`, SUM, `MUL c^-1` on the data qudit for any other coefficient c, so its gate count does not depend on q and its build costs O(rounds x nnz + n + m) operations plus one modular inverse per distinct coefficient. The two layouts give the same circuit for the built-in families, which have only 1 and -1 in H_Z, and different circuits under circuit-level noise for other codes. Task metadata gains `coefficient_layout` only for `"multiply"`, so task ids of the default layout are unchanged
- shepherd: the `"multiply"` layout charges each `MUL` as a single-qudit Clifford. `Experiment.noise_model` (identity by default) lets an experiment adjust the model before it is applied, and `Study.points` calls it. `LogicalErrorRate.noise_model` returns `NoiseModel.with_mul_noise()` under `"multiply"`, which stores `NoiseModel.mul_rule()` as the `MUL` entry: the model's own `MUL` entry, else the first of `H`, `P`, `X` and `Z` it lists, else `I` when the model puts noise on `CNOT` or `CNOT_INV`. So `circuit_level` and `standard` put depolarizing noise after each `MUL`, and models with perfect gates leave it noiseless. Built-in models, their fingerprints and the ids of `"repeat"` tasks are unchanged. The refusal of `"repeat"` now says "SUM or SUM_INV gates"
- Add `sdim.magic` with `analyze(circuit)`, the analysis of circuits with the qudit `T` and `T_INV` gates at an odd prime d. It accepts a circuit when the axes of its T gates commute pairwise and every detector and observable is deterministic without noise, tested on the circuit with its T gates (`sdim/tableau/MAGIC.md`, sections 7 and 8). It returns a `MagicAnalysis` with the sparse model that fault laws are built from: the axes, `img`, the gauge rows `kappa` and `zeta` restricted to a column basis, the phases `b` and `c`, and the noiseless value of every detector and observable in `reference`. A refused circuit raises `MagicCircuitError`, a `ValueError` whose message starts with `UNSUPPORTED_DIMENSION`, `NONCOMMUTING_T_GATES` (naming the two gates by instruction index and qudit) or `NONDETERMINISTIC_DETECTOR` (naming the detectors and observables). A circuit without T gates is accepted exactly when `sdim.dem` accepts it. Noise gates are ignored, and sampling faults is not part of this module yet. The analysis is one backward sweep with per-qudit maps, as in `sdim.dem`. It has no cost in d and no dense array with two circuit-sized dimensions. `benchmarks/bench_magic_analysis.py` sweeps a repetition memory with a layer of T gadgets and detectors that compare consecutive rounds. At 2.5 million gates the call takes 16 s and 1.3 GB at d = 3 and at d = 2147483629, of which 13 s is `Program._build_ir` and 2.7 s to 3.1 s the new code (the sweep 0.5 s). The fitted exponents against the gate count are 1.0 for the whole call, 0.95 for the new code and 1.0 for the memory. With detectors that read a single round, the sweep costs the (detector, gate) pairs that meet, about L**3 for a memory, as the DEM build of `sdim.dem` does
- Add `benchmarks/bench_sampling.py`, which measures the time and peak memory of the DEM build, the DEM sampler, the tableau and frame simulators, `dem.to_lines()` and shepherd's union-find and pymatching decoders on surface-code memory circuits. It runs a distance sweep (q = 3, L = 5 to 31) and a dimension sweep (L = 5, q = 3 to 2147483629) and prints the fitted exponent of each row. Each point runs in its own process with an address-space cap and a time limit per stage, and a stage that times out, runs out of memory or refuses shows that in its cell. `benchmarks/README.md` says what each row measures, how to add a row, and the measured baselines
- Add `dtype=` to `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler` (with a read-only `CompiledDemSampler.dtype`). The default stays int64. Any integer dtype that holds d - 1 gives, for a fixed seed, the values that int64 gives, and `dtype="auto"` picks the narrowest of uint8, uint16 and uint32 that does (uint8 up to d = 256, uint16 up to 65536). A narrow dtype samples faster. On surface-code models at q = 3 and 5 from L = 7 to L = 15, uint8 takes 2.1x to 3.2x less time per shot than int64 on 4 cores, and uint32 about 1.5x less. A dtype that is not "auto" or an integer dtype in native byte order, or that cannot hold d - 1, raises ValueError
- shepherd's worker samples with `dtype="auto"` for a decoder that deduplicates syndromes or takes narrow detections, and in int64 for any other (`shepherd.worker.sampler_dtype`). It counts errors in int64. Decoders still get int64 detections, unless their compiled decoder sets the new `takes_narrow_detections`, as the `none` decoder does
- shepherd: `CompiledUnionFind.decode_shots_sparse(shot_ptr, detectors, values)` decodes syndromes given as the non-zero detectors of each shot, so the work per shot follows the number of defects
- shepherd: `benchmarks/bench_union_find.py` times the kernel against the reference and fits its time per shot against the code distance and against q
- Add `Circuit.add_gates`, the bulk form of `add_gate` for many gates of one kind. It appends the same operations and raises the same errors, checking the gate and its parameters once per call
- shepherd: add `shepherd.gf_q_sparse` (sparse matrices over F_q, pivot columns, kernel bases, a commutation test) and `gf_q.matmul`, an exact matrix product for every q below 2**31
- shepherd: add `CSSCode.H_X_sparse`, `CSSCode.H_Z_sparse` and `CSSCode.logical_z_matrix`, which gives L_Z without the cost of L_X. `CSSCode` also accepts its check matrices in sparse form
- Add `DetectorErrorModel.to_generator_lines()`: one line per basis vector of each mechanism, with the mechanism's probability, as decoder input whose size does not depend on the dimension. The basis has as many vectors on at most two detectors as the subgroup allows. The result is a `GeneratorLineModel` whose `approximate` attribute is True when a mechanism has rank 2 or more (each line has the exact law of its coordinate, the joint law of a mechanism's lines is not kept), and whose `line_mechanism` gives the source mechanism of each line
- shepherd: add the `edges` setting ("auto", "lines", "generators") to the `union_find` and `pymatching` decoders. "generators" builds edges from `to_generator_lines()`, so both decoders compile at any prime dimension below 2**31. For `union_find`, "auto", the default, is "generators" at every q: on eight seeds of 40,000 shots at p = 0.006, the same shots for both (L = 7 and 9, q = 3, 5, 7), it made 2.1 to 5.3 times fewer errors than "lines" and decoded 2.3 to 5.1 times faster. "lines" stays available when set explicitly. For `pymatching`, "auto" keeps the exact lines of `to_lines()` when no mechanism makes more than 8 lines (rank 2 up to q = 7) and uses generators otherwise. The compiled decoder holds the resolved choice in `edges`
- shepherd: add `Decoder.resolved_params(dem)`, and write its result into every results row as `decoder_settings`. Rows of decoders without settings are unchanged, and older results files still load
- shepherd: a task id holds no decoder setting. Rows of one task whose recorded settings differ in a setting that changes predictions, `edges` among them, raise a `ValueError` when they are summed or resumed
- Add fault-count sampling for detector error models. `DetectorErrorModel.fault_count_distribution(kmax)` or `(kmin, kmax)` (also on `CompiledDemSampler`) returns the exact P(K = k) on the window with both tails P(K < kmin) and P(K > kmax), where K is the number of mechanisms with 0 < pi < 1 that fire in a shot. `CompiledDemSampler.sample_with_fault_count(k, shots)` draws shots in which exactly k of them fire, from the exact conditional law, on a random stream of its own that leaves the values of `sample` unchanged. `sdim.fault_count.stratified_logical_error_rate` decodes shots for each k of a window and returns the estimate sum_k P(K = k) f_k with its standard error, the per-k statistics, and the mass of K outside the window as a bound on the strata it left out. Mechanisms of equal probability are treated as one binomial group, so the cost follows the number of distinct probabilities and the fault count, not the number of mechanisms or the dimension. `benchmarks/bench_fault_count.py` sweeps the code distance and the dimension. `sample_with_fault_count` returns the sampler's `dtype`, and the estimator takes `dtype=` for a model
- `CompiledDemSampler.sample(shots, return_fired=True)` and `sample_with_fault_count(k, shots, return_fired=True)` also return the mechanisms that fired in each shot and what each drew, as a `sdim.dem.FiredMechanisms`: four int64 arrays in CSR form, `offsets` (one entry per shot and one more), `mechanism_index` (indices into `dem.mechanisms`, increasing within a shot), `coefficient_offsets` and `coefficients`. A subgroup mechanism lists the coefficient of each of its generators, zeros included, and a table mechanism lists the row of its table that it drew. A mechanism with probability 1 or more and at least one generator entry is in every list, and a mechanism without any generator entry is in none. The new `DetectorErrorModel.apply_fired(fired, dtype=)` computes the detector and observable values from such lists in plain integer arithmetic mod d, and for a sampler's lists it returns the sampler's rows exactly. It also takes lists written by hand, with any mechanism of the model in any order, and raises a ValueError for lists that do not fit the model. It reads the whole model on every call. `CompiledDemSampler.apply_fired(fired, dtype=)` gives the same result for repeated calls on a few shots: it reads the sampler's packed model on its first call and keeps the generator entries (about 16 bytes per entry, only in samplers that replay), so a later call costs only the entries of the listed mechanisms and the result rows. A one-shot replay of the q = 3, L = 31 surface-code model takes about 0.15 ms that way and 130 ms with `DetectorErrorModel.apply_fired`. The sampler replays the model as it was when it was compiled, and refuses a mechanism with probability 0 or less and a generator entry, since it never fires one. Both forms read an empty list of any dtype as an empty int64 array. The default calls are unchanged: without `return_fired` they return the same two arrays with the same values for a fixed seed, read the same random stream and run the same kernel as before. Calls with and without the lists continue one stream, and the lists of several calls are the lists of one call for all the shots, whatever the split and the number of threads. The four arrays take 8 bytes per shot, 16 per fired mechanism and 8 per drawn coefficient, plus two final 8-byte offsets per batch: 6.7 kB per shot on the q = 3, L = 21 surface-code model (245 fired mechanisms per shot) next to 74 kB for its int64 row, and 22 kB at L = 31 next to 238 kB. Recording and sorting them adds about 50 to 100 ns per fired mechanism on one core. `benchmarks/bench_sampling.py` has the rows `dem_sampler_fired`, `fired_per_shot`, `fired_bytes` and `fired_replay`
- Add the non-Clifford qudit gates `T` and `T_INV` (alias `T_DAG`) for every odd prime dimension, d = 3 included: T = diag(w^(k^3/6)) for d >= 5 and T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9) at d = 3. `sdim.gatedata.t_phase_exponent` and `t_phase_order` give the phases as exact integers, with the relation to the qudit T gates of Howard and Vala, Campbell, Anwar and Browne, and Watson et al. in the docstring. `Circuit.add_gate` refuses them at d = 2 and at composite d with a `ValueError`. `circuit_io` reads and writes them, and `circuit_to_cirq_circuit` exports them through `sdim.circuit_io.GeneralizedTGate` and `GeneralizedTGateInverse`, whose matrices are `sdim.unitary.generate_t_matrix` and `generate_t_inv_matrix` (dense, small d only)
- Add `tests/_statevector.py`, an exact statevector oracle for small circuits (test support, not part of the package), which returns the exact law of the measurement record and of the detectors and observables, with forced Pauli faults and N1 / N2 noise enumerated exactly
- shepherd: `benchmarks/union_find_edges_table.py` reproduces the table of `union_find` errors with lines against generators in the `QuditUnionFindDecoder` docstring: the error counts on the same DEM-sampled shots per seed, their mean and range over the seeds, and with --time the decode time per shot
- shepherd: `benchmarks/pymatching_long_path_hang.py` reproduces, with PyMatching alone, a graph on which PyMatching 2.4.0's `decode` does not return: a chain with one boundary edge, equal non-integer weights and a lone defect 100 or more edges away. The `pymatching_keppens` graph of a chain DEM can take this shape
- `benchmarks/bench_sampling.py` has decoder rows in both sweeps: the compile time of the `union_find` and `pymatching` decoders (`compile_decoder_for_dem`), `union_find` with `edges="lines"` at every q, and `pymatching_keppens`, whose caps show as `refused` at large q. With `--above-threshold [P]` it also decodes the circuit at p = 0.05 (or P) with `union_find` and reports the live bytes of its largest sparse elimination. The script and `benchmarks/README.md` say that union-find is the decoder for large q and that the binarized `pymatching` decoder is worse than not decoding at large q from distance 7

- Add `Program.sample_detectors(shots)`, which returns the frame simulator's detector and observable values as two arrays of shape (shots, n), the layout of `DetectorErrorModel.sample`, and `Program.sample_measurements(shots)`, which returns the M, M_X and RESET outcomes as one array of shape (shots, records) in circuit order. `shots` counts the noisy shots, without the noiseless reference shot. Both return the values of `simulate(shots=shots + 1)` under the same seeds of `random` and `np.random`, without building a `MeasurementResult` per outcome. They take `dtype=` (int64 by default, `'auto'` for the narrowest of uint8, uint16 and uint32 that holds d - 1, and any integer dtype that holds d - 1) and `chunk_size=`, the most shots simulated at a time
- Add `Program.iter_detectors` and `Program.iter_measurements`, which yield the same values one chunk of shots at a time, so their memory follows `chunk_size` and not the number of shots. The chunks put together equal the one-call output for any `chunk_size`
- Evaluate detector and observable expressions that are linear in their records in a compiled loop in these methods, with one pass over each expression's terms per shot and no Python call per detector. Other expressions are evaluated as in `simulate`
- Add `benchmarks/compare`, a harness that runs the same repetition and surface code memories (rotated and unrotated, depolarizing and biased Pauli noise, d = 2 to 2147483629) through sdim, stim, xtim and QuickQudits, each tool in its own environment, checks that they agree (two-proportion z-tests of detector, observable and measurement statistics, with joint values at d > 2; DEMs mechanism by mechanism; logical error rates with the same decoder) and times every step under the same rules. `python benchmarks/compare/run.py` (`--quick` for a smoke run) reproduces every number. The write-up is `benchmarks/COMPARISON.md`, with timings measured on an otherwise idle machine
- Add `python -m sdim.precompile` (and `sdim.precompile.precompile(dimensions, processes)`), which compiles every numba kernel of the frame sampler, the tableau gate loop, the detector error model and its sampler, and of shepherd's decoders when shepherd is installed, into numba's on-disk cache, one process per tableau width (int8, int16 and int32). After it, the first call of each step loads its kernels instead of compiling them for 20 to 30 seconds. A read-only install keeps the cache in numba's user-wide cache directory, which a new test checks. With numba's JIT switched off, or with no writable cache directory (a read-only install with a read-only home directory and NUMBA_CACHE_DIR unset), it stops at once with an error that says so, since the kernels it compiled would be lost.
- Add `benchmarks/bench_first_call.py`, which runs the speed jobs of the stim, xtim and QuickQudits suites of `benchmarks/compare` through each tool's adapter, one fresh process per run, and reports each tool's import, the first call of every step (the comparison's first-call cells, timed the same way) and the time from process start to the last step. numba's cache is warm (filled by one untimed run, as in the comparison) or cold (empty, as after installing). `--sdim-root` measures the sdim of another checkout, so two commits can be compared in one session
- Add `benchmarks/bench_decoder_setup.py`, which times, in one fresh process per tool and cell of `benchmarks/compare`, the first decoder build, builds on fresh models against builds on the one model that the comparison's decoder_compile row reuses, and the first two decodes of 16 shots, for shepherd's default `pymatching` decoder and for stim + PyMatching. Measured on one idle core of an AMD EPYC 7763 (median of 5 processes, q = 2, p = 0.001), a build on a fresh model takes 1.13 to 1.32 times the reused-model time for sdim and 0.98 to 1.04 for stim (unrotated L = 17: sdim 41.6 against 31.6 ms, stim 181 ms). The difference is one gen-0 garbage collection of the model's objects, which `DetectorErrorModel.from_circuit` leaves pending because it builds with the collector paused, and which the next Python code that allocates runs; `DECSETUP_GC=trace` reports the collector's time inside each build
- shepherd: the `pymatching` decoder decodes large q = 2 `decode_shots` blocks of integer syndromes through a certified path (`decoders/_certify.py`, `CompiledMatchingDecoder._decode_certified`) once timing says that its tables pay for themselves (`_certifies`, `_worth_building`): `presolve` predicts the shots whose matching of least weight it proves unique, `certify` keeps PyMatching's 64-bit observable masks where it proves them equal to the decoding with 65 fault ids, and the other shots are decoded as before. Predictions are unchanged, and a decoder with an edge heavier than PyMatching's largest weight (2**24 - 1, which PyMatching leaves out of its graph) decodes as before. Importing the module builds a two-detector decoder 10 times when `sdim._native` is loaded, so that the first real build does not pay for the caches made once per process.

### Changed
- `Circuit` now has `__slots__` for its run lock, instance dictionary and weak references. Instances still accept user-defined attributes.
- Calls on a shared `Program`, including reads of lazy results and tableau, take turns. Programs sharing a circuit also take turns, and `add_gate` and `add_gates` can run between simulations. A read sees the last completed state, not necessarily the reader's own shot. Iterators release the lock between chunks. Synchronize direct edits to mutable objects and the order of calls using the process-wide random generators yourself.
- Where `os.register_at_fork` is available, the child reinitializes the circuit and program locks that sdim finds held by other threads, and resets the lock for resolving kernels with the JIT disabled.
- shepherd publishes the matching decoder's lazily built lift arrays together so concurrent calls do not see a partially built lift.
- `sdim.tableau.tableau_runner.TableauRunner` now accepts trailing `program=None` and `has_noise=None` arguments. Its inherited `compile` passes them only to classes that keep the stock constructor. A subclass that defines its own `__init__` gets the same nine arguments as before, with or without the C++ extension, and the stock constructor derives the two from them.
- `DetectorErrorModel.sample` and `CompiledDemSampler.sample` are faster with the C++ extension, and their rows are byte for byte the same for every seed. A C++ walk (`native/src/dem_walk.cpp`) runs each block of 256 shots in two passes. The first pass draws the same random numbers in the same order as the numba kernel and uses the same libm-free geometric skips, and it lists the mechanisms that fire. The second pass adds their generators to the rows, or flips their bits at q = 2. Arrays the walk does not take, and magic models, still go to the numba kernels, and so do processes that run without the extension. Measured with `benchmarks/bench_dem_sampling.py` (q = 2, p = 0.01, one fresh process per cell, µs per shot, before -> after, unpacked / bit-packed rows):
  - rotated surface code: d = 25, 23.5 -> 7.7 / 12.4 -> 5.1; d = 11, 1.68 -> 0.68 / 0.86 -> 0.53
  - unrotated surface code: d = 25, 42.8 -> 15.2 / 25.8 -> 10.0
  - repetition code: d = 3, 0.0116 -> 0.0069 / 0.0112 -> 0.0068; d = 25, 0.59 -> 0.26 / 0.25 -> 0.18

  At q = 3 and 5, rotated d = 25 went from 21.7 to 10.4–10.9. sdim is now faster than stim 1.16.0 in every q = 2 cell. xtim 4.4.0 is still faster in most cells: by 1.1–1.9 times unpacked and 1.2–4 times bit-packed, most of all on small codes with bit-packed rows. sdim is faster than xtim on repetition d = 3 and 5 unpacked, and level with it on unrotated d = 25 unpacked.
- shepherd: the `pymatching` decoder builds its PyMatching graph with one `Matching.load_from_check_matrix` call when it has at least 128 edges, instead of one `add_edge` call per edge, and shepherd's edge extraction checks for table mechanisms in C-level loops. The graph is the same, edge for edge, with the same fault ids, so the predictions are the same. With the stim comparison's adapter (q = 2, dep noise p = 0.001, L rounds) `decoder_compile` went from 20.3 ms to 16.7 ms on the rotated surface code at L = 11 and from 1.96 ms to 1.84 ms at L = 5; small repetition codes keep the edge-by-edge build.
- The frame simulator's set-up is faster at d = 2 and with `pauli_probs` noise, with the same values and draws: the compiled tableau loop of the reference shot runs H as a swap of rows and CNOT as XORs at d = 2, and an IR build checks each distinct `pauli_probs` content once. `Program(circuit).sample_detectors(1)` on the rotated surface code memory circuit at distance 19 takes 170 ms instead of 200 ms with depolarizing noise and 199 ms instead of 230 ms with biased `pauli_probs` noise
- Build with scikit-build-core instead of flit_core. The package metadata is the same (every author, the license expression, the license file), now as metadata version 2.4 instead of 2.5, which drops the `Import-Name: sdim` field. `pip install .` and `pip install -e .` still work without a C++ compiler: the build then skips the extension and sdim runs its numba kernels. `SDIM_NO_NATIVE=1` skips the extension on purpose (a pure-Python wheel), and `SDIM_REQUIRE_NATIVE=1` makes a build without it fail. Use `pip install -v` to see why a source build omitted the extension. An editable install is still a plain path entry, so a copy of sdim earlier on `PYTHONPATH` still takes precedence, and it builds the extension into `sdim/` in the checkout. The wheels on PyPI are built per platform, next to a pure-Python wheel and the sdist, which also holds the C++ sources.
- Faster set-up of the frame sampler and of decoders built from a DEM, with every output unchanged: seeded samples, DEM text, compiled sampler outputs, decoder predictions and shepherd ids have the same sha256 at q = 2, 3, 5, 7, 65537, 1000003 and 2147483629 on the comparison surface and repetition codes at d = 5 and 11. When `Program` builds its frame-sampler program it parses each distinct detector or observable expression once, resolves each probability's mode once, and builds one noise row per params dict that operations share (as `add_gates` does). The parsed expressions and compiled detector functions are kept between builds, at most 2**14 of each. The other caches live for one build. A circuit whose gate ids and qudit indices are Python ints gets its IR rows from arrays built in C, and only its noise, detector and MUL instructions run through the loop (with lazy noise, only the first gate of each params object). The `pymatching` decoder skips reducing lines that are already in canonical form, and `union_find` keeps the observable shifts of its edges sparse while it builds them (its compile went from 229 ms to 77 ms at d = 11 and from 1.66 s to 0.83 s at d = 21, warm, in process). Measured with `benchmarks/compare` (stim suite, one thread, median of 7) on the rotated surface code at q = 2, p = 0.001, at d = 5, 11 and 21: the frame sampler set-up (`Program(c).sample_detectors(1)`) went from 6.9, 72.5 and 753 ms to 3.5, 30.9 and 312 ms, the `pymatching` decoder compile from 11.1 ms, 164 ms and 1.43 s to 1.41, 14.9 and 135 ms (stim with PyMatching: 1.62, 21.9 and 170 ms), and `DetectorErrorModel.from_circuit` from 6.35, 67.7 and 485 ms to 3.95, 37.1 and 311 ms (stim: 3.96, 62.1 and 535 ms). stim's frame sampler set-up stays 180 to 370 times faster: about 115 ms of sdim's 312 ms at d = 21 is the reference tableau shot, whose kernel updates a dense tableau of residues, O(qudits) entries per gate, and most of the rest is Python walking the 146,000 operations
- Lower set-up latency of `Circuit.add_gate`/`add_gates`, `Program.sample_detectors`, `DetectorErrorModel.compile_sampler` and shepherd's `pymatching` decoder build, with every output unchanged (circuit pickles, frame IR, DEM pickles, lines, sampler rows, decoder edges and `benchmarks/fingerprints.py`). The C++ extension makes the instructions of one `add_gate` call (`make_instructions`), groups DEM lines by detector set with a hash table (`line_groups`) and writes the compiled DEM sampler's pack (`fill_sample_pack`); without it the Python code runs as before. `add_gates` runs the checks of `add_gate` once instead of building a probe circuit. The frame sampler's reference shot keeps its records as arrays and reads only the records the detectors use, and on circuits of at least 4096 operations or 256 detectors and observables the reference checks and detector compile run on arrays. Measured with `benchmarks/bench_compile_latency.py` (median of 7 fresh processes, q = 2, p = 0.001), before and after, in ms: rotated surface d = 11 circuit build 12.8 to 10.4, frame sampler set-up 22.6 to 12.4, DEM sampler compile 3.79 to 2.70 (stim 2.79); repetition code d = 11 `pymatching` decoder build 1.15 to 0.79 (stim with PyMatching 0.29), d = 3 0.27 to 0.23 (stim 0.028). The sdim adapter of `benchmarks/compare` counts the observables it has added instead of rescanning the whole circuit at each observable (an O(operations) scan per observable that the stim adapter does not do; a user would not write it either)
- `DetectorErrorModel.to_lines` gives a rank-1 mechanism its own probability p exactly (`sdim.dem.line_probability(p, q, 1)` is p), the same on every platform. It used to evaluate 1 - (1 - p) ** 1 as `-expm1(log1p(-p))`, which gives p back only up to the last bit, and differently with different math libraries: with glibc the last bit changes for some probabilities (1.6% of those between 0.01 and 0.1, 9% of those between 0.1 and 0.25, none below 1e-4), and Windows and macOS x86_64 differed from Linux in some cases where Linux kept p (0.2 among them). On Linux this changes the last bit of the probability of some lines. Merged mechanisms and lines of higher rank no longer call the math library either (next entry).
- Merging independent mechanisms no longer depends on the math library, so merged probabilities are the same on every platform, with the native extension or numba and at every SIMD level. The merge of probabilities a and b is now the double nearest to a + b - a*b (ties to even). Before, it was `-expm1(log1p(-a) + log1p(-b))`, and glibc's `log1p` and `expm1` are not correctly rounded (7 to 9% of random inputs are off in the last bit), and other math libraries round differently. The Python merges (`merge_subgroup_probabilities`, `DetectorErrorModel.merge_lines` and the merge of `to_lines`) round the exact rational value of a + b - a*b once, in integers. The numba merge kernels (the DEM's line merge and shepherd's matching-edge merges) use only +, - and * (TwoSum and a Dekker product, no FMA). They return a merge only when an error bound proves its rounding, and hand any merge they cannot prove to the Python path. That happens only when the result is within about 2**-40 ulp of a rounding midpoint, and the kernels give the same bits as Python on every input tested. A line of rank k >= 2, 1 - (1 - p) ** (1/d**(k-1)), uses the correctly rounded `log1p`, `log` and `1 - exp(-x)` of `sdim._class_math` and the weight 1/d**(k-1) as an exact integer division, so each step rounds once. It is cached per (p, d, k), and on Linux it gives the same bits as before for every fingerprinted line. Other rank >= 2 line probabilities can move by one or two ulp, because glibc's `log1p` and `expm1` are not correctly rounded: of the 3,018 inputs of `benchmarks/compat/line_probability_sweep.py` (p in [0, 0.5), d in {2, 3, 5, 7, 65537, 1000003}, k in {2, 3}), 242 (8%) differ from glibc's `-expm1(d ** (1 - k) * log1p(-p))`, 222 by one ulp and 20 by two. The new value equals the stepwise correctly rounded one computed with mpmath on all 3,018 inputs, so it is the same on every platform, and it is within 3.5 ulp of the exact 1 - (1 - p) ** (d ** (1 - k)): at most 2.34 ulp in the sweep, the same worst case as glibc's formula. It is not always the closer of the two (farther in 102 of the 242). `depolarizing_subgroup_probability` divides by d**(2n) in integers. On Linux this is a one-time change in the last bit of some merged probabilities: 721 of the 1,726 keys of `benchmarks/fingerprints.json` change (DEM text, `to_lines` and `to_generator_lines`, DEM and frame samples, decoder predictions and the shepherd task ids that hash the DEM). With the merges reverted to the old formula, the other changes move 0 keys. The keys are listed in `benchmarks/fingerprints-changes-exact-merge.txt`. With a preloaded math library that moves `log`, `log1p`, `expm1`, `exp` and `pow` by one ulp, on half of inputs or all of them, every fingerprint is unchanged. The DEM build at distance 21 takes the same time as before (0.58 s first, 0.35 s warm)
- `sdim.magic` keeps the axes of the T gates in chain form (section 15 of `sdim/tableau/MAGIC.md`), so its cost is linear in the rounds of T gates on one qudit. The `T` and `T_INV` gates of a qudit, cut at its `RESET`s, form a chain, and the fault table (`tau_ptr`, `tau_axis`, `tau_value`), the gauge rows of the axes (`kappa_ptr`, `kappa_column`, `kappa_value`) and the phases are stored as differences between consecutive gates of a chain. `MagicAnalysis.axis_parent` and `MagicDetectorErrorModel.axis_parent` name the previous gate of each chain. `MagicAnalysis.kappa(g)`, `MagicModel.tau(r)`, `totals` and `fault` still return the per-axis rows, as prefix sums. The law of a fault set reads only the runs of equal axes that the fired faults cut, and runs whose signs add up to 0 mod d (a `T` and the `T_INV` that undoes it) only when a fault falls between their gates. The gauge rows are read in coordinates that make them short (section 15.4), and the determinism test reads only the runs with a net sign. Merging gates before the commutation test is not done: a fault between a `T` and a `T_INV` after an `H` has a law that is not uniform on a coset, so `T; H; T; T_INV` stays refused. On the verification circuit of `examples/magic_state_verification.ipynb` at p = 0.001 and 512 rounds, the stored entries fall from 526,852 to 1,027, `sdim.magic.model` from 16.2 s to 0.025 s, the sampling time per attempted shot from 219 us to 1.8 us and the build of an `ExactCorrector` from 48.8 s to 0.044 s (d = 3). Fitted exponents in the rounds, from 128 to 1024 rounds at d = 3 and 2147483629: entries 1.00, model 0.88 to 0.89, sampling 0.59 to 0.61, corrector build 1.03, correction 0.72 to 0.81, where they were 1.98, 3.0, 2.5, 2.9 before (`benchmarks/bench_magic_rounds.py`). Every law is unchanged: on 20 circuits at d = 3, 5, 7, 65537, 1000003 and 2147483629 the law of every mechanism, of random fault sets, the first-order lines, their reading and the exact corrections are identical to before. What changes: the export text of a model with chains is format qxdem v2 (`AXIS A<g> T b parent=A<h> ...`, with the rows of `kappa` and `tau` as differences), so the shepherd `strong_id` of every task whose circuit has two T gates on one qudit changes, and the seeded stream of `MagicSampler` changes on shots that rotate an axis, since it draws coins for the terms of the chain form. A model without chains writes the v1 text unchanged, and v1 text reads as before. A two-qudit circuit whose consecutive axes differ by a Pauli on a long-lived qudit keeps a fault table that grows quadratically in the rounds (section 15.5), exact and no larger than before.
- A process whose kernels are in numba's on-disk cache loads them without numba's typing and lowering registries, which numba otherwise loads before its first cache load (about 0.2 s, half of it importing scipy.linalg to look for BLAS). The first call that runs a kernel in such a process is that much faster, for example `DetectorErrorModel.from_circuit` on a q = 2, d = 5 surface code. A kernel missing from the cache compiles as before. Like the lazy bitcode below, this relies on numba internals and is on only for numba 0.57 to 0.68
- A kernel whose cache index or data file does not unpickle, or whose index entry names the data of other argument types, compiles again and rewrites the entry. numba raised on such files at every call until the cache was deleted, or ran the machine code of the other argument types. Two processes that add entries to one kernel's index at the same moment, as the processes of `python -m sdim.precompile` do, can leave such an entry. On for numba 0.57 to 0.68
- A kernel loaded from numba's on-disk cache no longer parses the LLVM bitcode that the cache keeps for linking it into other kernels; the bitcode is parsed only when a kernel compiled later in the process calls it. That was about half of each kernel's load time: with a warm cache, the first `Program.sample_detectors` on a d = 5 surface code takes about 70 ms instead of 100 ms, and the first union-find `decode_shots` about 3.5 ms instead of 24 ms. This relies on numba internals, so it is on only for numba 0.57 to 0.68, which were tested; other releases load kernels as before
- `import sdim` no longer imports numba. `Program`, `ExtendedTableau`, the gate functions of `sdim.tableau` and the submodules that `import sdim` bound before load on first access, and so does `sdim.dem`, which needed `import sdim.dem` before (it stays out of `from sdim import *`), so building, reading and writing circuits need not import numba. `from sdim import Program`, `sdim.program` and `from sdim import *` work as before. `sdim` and `sdim.tableau` fix their star-import names at package import. Reading `__all__` returns a fresh list; loading additional submodules later does not extend it. `sdim.tableau` imports none of its submodules when it loads (`WeylTableau`, `MeasurementResult` and `Tableau` load on first access too), so threads that use different parts of sdim for the first time at the same moment cannot fail with a `_DeadlockError` from Python's import locks. shepherd reads its `__version__` on first access, so `import shepherd` no longer imports `importlib.metadata`
- `import sdim` no longer imports Cirq, SymPy or matplotlib, about 1 second of the 1.5 seconds it took. `sdim.circuit_io` imports Cirq inside `circuit_to_cirq_circuit` and `cirq_statevector_from_circuit`, and loads its Cirq gate classes and the names of `sdim.unitary` on first access, so `from sdim.circuit_io import *`, `sdim.unitary` and pickles of the gates are unchanged. The primality checks use an exact Miller-Rabin test below 3.2e23 and SymPy's `isprime` above it
- With the C++ extension, common sampling and decoding paths can defer importing numba and creating its dispatchers. Fallback kernels and configuration checks, for example when a local `.numba_config.yaml` is present, can still load numba. For this the frame sampler's q = 2 event analysis and jump polynomials and `ExtendedTableau.modulo` run in C++. Without the extension, or with `SDIM_NO_NATIVE=1`, kernels compile and load from numba's cache as before. Samples, random draws, pickles, errors and decoder predictions are unchanged (`benchmarks/fingerprints.py` in every mode). In fresh processes on one core (Perlmutter, Python 3.12, median of 9), `import sdim` takes 0.35 ms instead of 73 ms, and with NumPy, `Circuit` and `Program` 95 ms instead of 265 ms (stim: 7.0 and 72 ms). The first 16-shot detector sample takes 5.2 ms instead of 61 ms on a rotated d = 5 surface code and 56 ms instead of 82 ms on an unrotated d = 17 one (stim: 0.49 and 1.7 ms). Reading a circuit, sampling it, building its DEM, creating a `pymatching` decoder and decoding 16 shots in a new process, imports included, takes 459 ms instead of 636 ms at rotated d = 5 and 1.85 s instead of 2.19 s at unrotated d = 17. Three steps take longer by themselves: creating the first `pymatching` decoder of a process imports the parts of SciPy that importing numba used to load (a median of 15 to 35 ms over 24 measured cases in each of several runs, from 50 ms less to 90 ms more; the step varies by 100 ms or more between runs), the first `read_circuit` imports `sdim.circuit_io` (about 0.7 ms), and the first DEM build or sample of a small circuit gets memory that glibc's malloc now maps fresh, because numba's import no longer raises malloc's dynamic mmap threshold (about 0.04 ms for a 16-shot sample at repetition d = 3, about 0.12 ms for a build at rotated d = 5; with `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=131072` the build is equal and the sample 0.015 ms slower). For the same reason a `DemSampler`'s draws of 256-shot blocks can take a few percent more or less than before, depending on what the process allocated earlier (rotated and unrotated d = 17, 16-shot calls, in several builds: from 7% less to 6.2% more for a block, unpacked or bit-packed; importing numba first often gives back the earlier times). A first call that does run a kernel without a native twin now imports numba itself, 120 to 145 ms that `import sdim` used to take. Two such calls: `Program.sample_measurements` at q = 3, 5 and 7 (its frame kernels have no C++ twin there, while `sample_detectors` runs in C++ at every q, and both do at q = 2), and `simulate(show_gate=True)`, which runs the Python gate loop. Counting the import they are still faster (two qutrits, `sample_measurements(4)`: 306 ms instead of 353 ms; `simulate(show_gate=True)`: 310 ms instead of 336 ms), but the call alone takes 211 ms instead of 88 ms and 214 ms instead of 70 ms. The next `sample_measurements` call also takes longer once, 0.55 ms instead of 0.43 ms at q = 3, mostly waiting for instruction fetches; later calls take as long as before.
- On Linux with glibc older than 2.39, sdim touches the thread-local storage of NumPy's extension and of its own right after loading them. Such a glibc (bug 19924) otherwise takes a slow path for every thread-local access of CPython until the thread touches the storage of the library loaded last, which slowed the first `read_circuit` of a process (it loads the extension) and, without numba, all Python code after NumPy loads. Reading a circuit file in a new process is 8-12% faster at d = 11 to 17
- Document non-Clifford simulation in the README, in a section "Non-Clifford circuits: qudit T gates" that replaces "Clifford+T circuits": the T gate convention and how it relates to other qudit T gates, the class of circuits `sdim.magic` accepts, a table of every refusal for circuits with T gates in sdim and in shepherd (where, what and which error), what is not covered (d = 2, CS, CCZ, measurement-controlled Paulis, Clifford corrections), and exact correction after decoding with its measured result: on every circuit measured so far it never changed a first-order prediction, so it has not lowered a logical error rate. The project overview no longer says that sdim supports only Clifford operations. The `sdim` module list and shepherd's README point to it.
- shepherd: the `union_find` decoder decodes a batch in a numba kernel over flat arrays (`CompiledUnionFind.decode_shots`). Predictions are unchanged, ties included. The Python decoder stays as the reference (`decode_correction`, and `decode_shots_reference` for a batch), and a test holds the kernel to it on 3,000 syndromes each by default (100,000 with `SHEPHERD_UF_EQUIVALENCE_SHOTS=100000`) for a repetition, a surface and a LaCross code at q = 2, 3 and 5, and on hand-built models at q = 257, 65537, 1000003 and 2147483629. On a q = 3, L = 7 surface code with circuit-level noise at p = 0.003 the kernel decodes about 43,000 shots/s against about 740 for the reference. The decoder version is now 3, so cached compiled decoders are built again
- shepherd: the greedy descent of `min_weight_solution` tries only the multiples of a kernel row that zero an entry of the solution, not every a in 1..q-1. It returns the same vector, and its cost no longer grows with q
- shepherd: `CompiledUnionFind.decode_shots` raises ValueError for a batch that is not 2-D with `num_detectors` columns
- shepherd: the `union_find` decoder has a setting `max_cluster_cells` (default 2**14 cells of 4 bytes, 64 KiB). A cluster whose matrix, detectors * (grown edges + 1), has at most that many cells is eliminated in a dense buffer as before. A larger cluster, such as one that spans the model above threshold, is eliminated in sparse form, for its validity tests and for its solve. The sparse elimination keeps the column order of the dense one, and the reduced row echelon form is unique, so it returns the same solution: the setting changes no prediction and nothing is refused. Tests hold the sparse path to the dense path and to the Python reference on every cluster. Memory follows the non-zeros and their fill-in (28 bytes per entry of the row-operation matrix, 8 per entry of the reduced form), and a cluster whose fill passes the bytes of its dense matrix, such as one long chain of detectors, is redone densely while that matrix has at most 2**28 cells, so one elimination holds at most the smaller of the two. Results rows that differ only in `max_cluster_cells` are summed, and a run resumes a results file written with another value: a decoder names the settings that change no prediction in `Decoder.settings_without_effect_on_predictions`, and the settings guard leaves those out. `edges` still must match. On a q = 3 surface code with circuit-level noise the distance 21 decode takes 88 ms per shot at p = 0.02 and 212 ms at p = 0.05 in 8 and 16 MB, where the dense elimination took 4.2 s and 28 s and up to 0.8 GB. At distance 15 and p = 0.05 it is 47 ms against 1.76 s. The time per shot above threshold grows as the detector count to the power 1.4 to 1.5 and does not grow with q. `decode_shots` leaves in `last_sparse_rows` which rows had a cluster above the setting, and `collect` writes the count of such shots into each results row as `sparse_path_shots` (absent when zero). `benchmarks/bench_union_find.py clusters` measures all of this
- `read_circuit` reads long quoted parameter values, such as a `prob_dist`, in one step per run of plain characters instead of one per character
- shepherd: `CSSCode` computes its commutation test, `k` and `logical_matrices` by sparse elimination. The matrices are the same, entry for entry. `H_X` and `H_Z` are now properties that build the dense array on first use and return it read-only, because the code computes from the sparse form: an in-place edit raises instead of being ignored
- shepherd: `hgp` builds the hypergraph product in sparse form, and `LogicalErrorRate.build` and `NoiseModel.apply` add their gates through `Circuit.add_gates`. The circuits are the same, operation for operation. The distance 51 surface code memory circuit with circuit-level noise (2.2 million operations) builds in 3 s where it took over 270 s, and the time is linear in the number of operations
- `Program`, the Pauli frame simulator, `sdim.dem` and `sdim.dem_legacy` refuse a circuit with `T` or `T_INV` with a `ValueError` that names the gate and points to `sdim.magic`, before any other work. The check reads each gate id once and does not depend on d. `Program(circuit)` and `append_circuit` refuse such circuits as well as `simulate`
- **Breaking:** shepherd's `pymatching_keppens` decoder refuses a DEM whose graph would have more than 2**20 matching nodes (num_detectors * (q - 1)) or more than 2**21 (line, power) pairs (the sum over mechanisms of q**rank - 1) with a ValueError that points to `pymatching` and `union_find`, before it splits the DEM into lines. Its graph grows linearly with q, and compiling costs about 5 us per pair and up to 0.8 kB per edge, so a graph at the pair cap takes about 10 s and at most 1.7 GB. On the surface code memory circuit the caps admit q = 3 up to about distance 38
- shepherd's `pymatching` decoder peels its matchings in a numba kernel instead of in Python, with the same predictions bit for bit. PyMatching is still called once per shot and pass, and one kernel call lifts all shots of a block for each pass. The kernel reads one inverse per edge coefficient, computed by extended Euclid, so no part of the lift grows with q. On the q = 3, distance 7 surface code memory circuit with circuit-level noise p = 0.003 it decodes 3.0x faster (13,300 to 39,700 shots/s), and PyMatching's call now takes 83% of the time
- shepherd's `pymatching_keppens` decoder sums the observable shifts of the matched edges in a numba kernel instead of an int64 matrix product, and matches the shots in blocks, with the same predictions. It decodes 1.4x to 1.7x faster, and the peak memory for 20,000 shots drops from 579 MB to 10 MB at q = 3 and from 1.3 GB to 9 MB at q = 5. A batch with an unmatchable shot falls back to one shot at a time only in that shot's block
- shepherd's `pymatching` and `pymatching_keppens` decoders raise ValueError for detections that are not (shots, num_detectors); the lift kernels index without bounds checks
- shepherd's `pymatching` decoder takes the sampler's narrow detections (uint8, uint16 or uint32) without the worker's int64 copy, and reduces them mod d only when a value lies outside [0, d), with the same predictions for every integer dtype. The conversion of a batch is 4x to 15x cheaper; on surface code memory circuits (q = 3, 7 and 65537, distance 5 to 9) a whole batch decodes 1% to 6% faster
- shepherd: a results row whose decoder has settings that change no prediction names them, as `"settings_without_effect": ["max_cluster_cells"]` next to `decoder_settings`, and summing and resuming read the names from the rows. Rows of other decoders have no such key
- shepherd: `benchmarks/bench_union_find.py clusters` runs the above-threshold rows of `benchmarks/bench_sampling.py` instead of its own loop
- Run the tableau shots of `Program.simulate` (the reference shot of the Pauli frame sampler, `shots=1`, and `force_tableau=True`) in one compiled loop over the gates for prime d. It gives the same measurement record, value for value, the same final tableau, and the same draws from `random` and `np.random` for a fixed seed as the gate-by-gate loop. The gate-by-gate loop reduced the whole tableau every 64 gates, which cost about gates times qudits squared. The compiled loop costs about gates times qudits, and its time does not depend on d. Without noise to apply it works on an int8, int16 or int32 copy of the tableau, the narrowest that holds the residues. The reference shot of the distance 21 surface code memory circuit (1261 qudits, 150468 operations, d = 3) is about 30x faster, and the gap grows with the distance. The first call with a fresh numba cache compiles the loop, which takes about 9 to 11 s instead of about 2 to 3 s for the gate-by-gate loop. It happens once per cache directory, and once more for each width of the copy and for the int64 loop of noisy tableau shots. Composite d, `verbose`, `show_gate`, `record_tableau`, circuits below 64 operations times shots (512 with noise on) and shots of fewer than 16 operations keep the gate-by-gate loop

- shepherd: the `union_find` decoder is at version 4, because its default edge model is now "generators". The `pymatching` decoder is at version 2 with the same predictions, because without the edge model in the task id its results on generators would otherwise share an id with results from before the `edges` setting, which record no settings. The new versions give new task ids, so results files written before them start over
- shepherd: summing and resuming results take the settings without effect on predictions from the decoder when the process knows it (registered, or passed to `collect`), and use the names a row carries only for a decoder it does not know. A row can no longer excuse `edges` by naming it
- `benchmarks/bench_sampling.py`: a run with the `union_find_lines` row also runs the `to_lines` row before it, so that row reads `blocked` where `dem.to_lines()` fails, whichever rows `--rows` names
- The samplers of `sdim.dem` (`sample`, `compile_sampler`, `return_fired` and `sample_sparse`) and `sdim.magic.MagicSampler` share one walk over the mechanisms. It is written once in `sdim.dem`, and each sampler's kernel is that source compiled with its own features switched on, so a change to the walk reaches every sampler. Before, `sdim.magic` and each sampler of `sdim.dem` had a copy of it. For a fixed seed every sampler returns the same values as before, and sampling is as fast
- shepherd: the `pymatching` docstring and the README say that for d > 2 it sees only which detectors fired, so some pairs of faults fail at any distance and its logical error rate rises with the distance and with d; use `union_find` for qudit circuits
- `Circuit.add_gate` with a list of qudits checks the gate and its parameters once per call and creates the instructions in one loop. The instructions, their pickles, the circuit text and the errors are unchanged
- `Circuit.add_gate` looks the gate id and name up once per call instead of once per instruction (with `GateData` itself; a subclass's `get_gate_id` and `get_gate_name` are still asked for every instruction), converts a list of qudits in one pass and reads a one-dimensional NumPy integer array (a plain `numpy.ndarray`, not a subclass such as a masked array) in one step. A new `GateData` copies the default gate table instead of building it gate by gate. The instructions, their pickles, the circuit text and the errors are unchanged
- `Circuit.add_gate` and `add_gates` are faster on calls the circuit has seen before. A call whose gate, keywords and parameter values passed the checks before is made in C++ from what those checks gave, also on a new `Circuit`: new `GateData` copies of the default gate table share one cache, which dict watchers (Python 3.12+) drop when the default table, a gate, a gate's defaults or the copy's tables change. A `pauli_probs` channel written out again for every gate, or a stored table passed back, is answered from `sdim.pauli_channel`'s registries in C++, which it reads and changes as `_reuse_or_canonical` does. A new `GateData` copies the default table in C++. The cache is also checked against what no watched dict sees: a gate's `__dict__` replaced, its class changed, or `GateData.get_gate_name` replaced on the class or on one table (Python then answers the call). The instructions, their pickles, the circuit text, the errors and the registries are unchanged; without the C++ extension the Python code runs as before, and on Python before 3.12 (no dict watchers) the C++ path looks the gate up again on every call. With `benchmarks/compare`, q = 2, p = 0.001 (one thread, fresh processes), circuit build in ms before / after / stim / xtim: repetition d = 3 0.091 / 0.054 / 0.059 / 0.079, rotated d = 3 0.167 / 0.105 / 0.139 / 0.194, rotated d = 17 13.8 / 10.4 / 17.7 / 23.5, unrotated d = 17 26.9 / 20.1 / 33.1 / 41.2; with the biased (`PAULI1`) noise, repetition d = 3 0.167 / 0.070 / 0.080 / 0.102 and rotated d = 3 0.317 / 0.125 / 0.263 / 0.231
- `Program.simulate(shots=1)` on the tableau runs its one shot in C++ from end to end. At q = 2 the shot starts from the initial tableau's bit-packed rows (no deep copy and no reduction) and keeps its final tableau packed until `stabilizer_tableau` is read, copied or pickled. That read gives the arrays, attributes and attribute order of the tableau the gate-by-gate loop leaves. At every q the result objects are made in C++ from the records, as the unchanged `MeasurementResult` dataclass makes them; a replaced or subclassed class is called. If a draw raises, the results before it are kept and the tableau is where the shot stopped, as before. The collapse of a random measurement runs in one pass over the rows, and the destabilizer phase is summed bit-sliced mod 4. A store's compiled tableau program is kept with the store until its next append. The results, the draws from `random`, the final tableau and the pickles are unchanged; without the C++ extension the Python code runs as before. With `benchmarks/compare` (step `tableau_run`, q = 2, one thread, fresh processes), in ms before / after / stim `TableauSimulator`: repetition d = 3 0.196 / 0.202 / 0.004, rotated d = 3 0.181 / 0.100 / 0.020, rotated d = 9 1.65 / 0.885 / 0.255, rotated d = 17 25.3 / 9.99 / 2.12, unrotated d = 17 28.8 / 24.1 / 5.73. Stim stays faster on every cell. Making about 9,800 `MeasurementResult` objects (Python objects with a `__dict__`) costs about 2.9 ms at rotated d = 17, more than stim's whole shot. `Program` itself costs more: building it with its `np.eye` identity tableaux, and packing them, take about 2.4 ms. The small cells stay on the Python floor of `Program` and `simulate`, about 0.1 ms
- `Program.sample_detectors`, `iter_detectors`, `sample_measurements` and `iter_measurements` keep what a call builds (the IR, the noise model, the frame plan and the compiled detectors) on the program when the call has the same circuits as the call before it, and later calls reuse it while nothing it was built from has changed: the circuits, every field and params dict of their instructions, the initial tableau and the size of the current tableau are compared on each call. A reused call does not run the noiseless reference shot. It replays the shot's draws from Python's `random` module, so the module ends in the same state, and the shot runs when `measurement_results` or `stabilizer_tableau` is read, from the state of `random` before the call, so both hold what they held before. Detector and observable values never depend on the reference outcomes, so every output is the same, bit for bit. `measurement_results` and `stabilizer_tableau` are now properties. With `benchmarks/compare` on the rotated surface code at q = 2, p = 0.001, `frame_sample` went from 294 to 111 us per shot at d = 21 (stim: 29.4), from 12.7 to 11.3 at d = 11 (stim: 11.1) and from 1.01 to 1.02 at d = 5 (stim: 1.36). The check costs about 18 ms per call at d = 21. The cache holds a tuple per operation, the IR, the frame plan, the detectors and a copy of the initial tableau: about 62 MB at d = 21 (146,414 operations, 881 qudits), 24 MB of it the tableau. A reused call frees the results and tableau of the shot before it until they are read, so a program with the cache holds about 34 MB more than without it at d = 21 (86 against 52 MB) and about 5 MB more at d = 11
- `DetectorErrorModel.to_generator_lines` computes the basis of each mechanism in a numba kernel that follows the Python algorithm step for step, for models whose entries are Python ints of int64 size. The lines, their order and the approximate flag are the same. The Python path still runs for other models. 68 ms against 507 ms for the q = 2, distance 21 rotated surface code
- shepherd's `pymatching` decoder builds its matching edges from arrays of lines in numba (`decoders/_matching_edges.py`): merging the lines of one key, splitting hyperedges into edges, and one edge per pair of detectors, with the same edges, coefficients and weights bit for bit. The Python walk still runs for models with table mechanisms, probabilities that are not Python floats, and hyperedges that `hyperedges="raise"` refuses
- `DetectorErrorModel.compile_sampler` and `sample` pack the generators of a model of Python int entries in C, a few passes over the entries in all. With `benchmarks/compare` on the rotated surface code at q = 2, `dem_compile` went from 909 us to 780 us at d = 5 and from 11.0 ms to 7.07 ms at d = 11, and a later run of `benchmarks/compare` measured 135 ms before and 88.4 ms after at d = 21. stim stays 3 to 5 times faster
- shepherd: the `pymatching` decoder decodes a qubit (q = 2) block with one PyMatching `decode_batch` call instead of one call per shot. Its graph carries each edge's observables as fault ids, padded to 65 so that PyMatching reads them off the shortest paths that `decode_to_edges_array` returns. With 64 or fewer, `decode_batch` reads 64-bit masks, which may follow another path of equal weight and changed the prediction of some shots. At q = 2 peeling gives every matched edge power 1, so the predictions are those of the per-shot path. The block is binarized from the sampler's array with `x & 1`, without an int64 copy. The path is taken only where no edge weight rounds to zero in PyMatching, and a block with a shot PyMatching cannot match goes through the per-shot path. The per-shot path, used at q > 2 and for such blocks, finds the detection events of every shot in one numba pass, decodes each distinct set of events once and reuses its matched edges for every shot that has it, and hands the events to PyMatching's compiled graph, which skips the checks of `Matching.decode_to_edges_array`. Predictions are unchanged at q = 2, 3, 5, 7, 65537, 1000003 and 2147483629. On the stim comparison circuits at p = 0.001 (one thread, median of 5), decoding the DEM sampler's shots went from 0.74 to 0.079 us per shot on the rotated memory at distance 3 and from 183 to 89 us at distance 21, against 0.067 and 54 us for stim. PyMatching's `decode_batch` with 65 fault ids, the price of equal predictions, takes about 1.8 times as long as with one, which is most of the remaining gap. At q = 3 decoding went from 0.83 to 0.19 us per shot at distance 3 and from 130 to 117 us at distance 11, where matching dominates
- shepherd: the `pymatching` decoder's exact solver at q = 2 (`_certify.presolve`, which predicts without PyMatching the shots whose matching of least weight it proves unique) runs in sdim's C++ extension, `sdim._native.decode_presolve`, when the installed sdim has it. It predicts the same shots with the same predictions, leaves the same shots to PyMatching in the same order and keeps the same bucket counts as the numba kernel, which stays the fallback (no extension, an older one, or `SDIM_NO_NATIVE=1`); `shepherd/tests/test_pymatching_batch.py` compares the two bit for bit. With `benchmarks/compare` (dep noise at p = 0.001, `decode` on up to 2**20 shots, one idle core of an AMD EPYC 7763, median of 7 interleaved rounds of fresh processes), `decode` went from 38.9 to 32.2 us a shot at unrotated L = 17, from 16.2 to 12.7 us at rotated L = 17 and from 7.11 to 5.34 us at unrotated L = 11; stim + PyMatching 2.4.0 took 42.7, 20.7 and 10.3 us.
- shepherd: the `pymatching` decoder's certified tables at q = 2 (`_certify.tables` and `coboundary`), its certificates (`certify`), the inverses of its lift (`_inverses`) and the arrays of the lift (`_build_lift`) are built in sdim's C++ extension, `sdim._native.decode_tables`, `decode_coboundary`, `decode_certify`, `decode_inverses` and `decode_lift`, when the installed sdim has them. Every array, scalar and type they return is the same as the numba kernels', which stay the fallback (no extension, an older one, or `SDIM_NO_NATIVE=1`) and still handle the inputs the native kernels do not take (adjacency arrays that are not 1-D int64, a negative node count, weights that are not 1-D, edge fields that are not contiguous int64 arrays, an edge end out of range), so invalid input raises what it raised before. The native kernels hold the GIL, as `decode_presolve` does. `shepherd/tests/test_pymatching_batch.py` compares them on degenerate and random graphs and on the comparison's decoders, and `benchmarks/compat/decode_tables_native.py` on more seeds and shapes, the end-to-end predictions and 342,000 `presolve` shots fed the native tables. With these kernels the graph the certified decoding reads PyMatching's observable masks from is built from `sdim._native.graph_columns`, as the decoder's own graph already was, so making the tables loads no numba kernel (numba's `_check_columns` took some 60 ms of a process's first build for graphs of 36 edges or more), and `_worth_building` weighs them with their own estimates, `_NATIVE_BUILD_SECONDS` per decoder and `_NATIVE_BUILD_SECONDS_PER_EDGE`, measured on a Perlmutter node, instead of numba's per-process 60 ms. The graph and the predictions are the same either way. Many small calls make the tables only once `_decode_batch` has taken `_SHORT_RUN_SECONDS` (50 ms) in all, as well as `_AMORTIZE` times their estimate, so that a short run, which could end before the tables pay for themselves, is not made slower (40 calls of 1,000 shots of the repetition code at L = 3 took 22% longer with the tables than without them on the node). With the native kernels, a fresh decoder's call of a whole block or more starts with blocks 16 times smaller (`_block_shots`, `_PROBE_SHIFT`), so that it learns `_decode_batch`'s time per shot early enough to make the tables in that call when its remaining shots pay for them (a single call of 200,000 shots at repetition L = 3, two whole blocks, never made them); the first probe holds PyMatching's preparation of its graph and is not timed, and the second is taken only when the tables could pay even at the first one's time per shot. The short last block of a call of several blocks no longer sets the decoder's time per shot (`_timed`): it is mostly the fixed cost of a call (16 shots at the end of a call of 2^20 at repetition L = 5 took some 100 times as long a shot as the whole blocks), and it made every other such call fall back to the slower `_decode_batch` until `_RETRY_BLOCKS` blocks later (repetition L = 5 and 7, surface L = 3). `decode_lift` sorts the edges by detector with a counting sort, in the order of NumPy's stable argsort, and remembers the inverse of each residue of a small dimension: `_build_lift` took 0.72 ms at surface L = 11 under dep1 noise (6,856 edges) and 0.15 ms with it on a login node. `_worth_building` makes these arrays to ask whether the observables are a coboundary; that graph's are not, and its run of 40 calls of 200 shots was 1% slower than without the tables, which it never made: on the node the question took 0.7 ms of that 96 ms run before `decode_lift` and 0.3 ms with it (1.9 and 0.7 ms of 376 ms at surface L = 17).
- Require numba 0.59 or newer (was 0.57). Compiling the frame sampler's event kernels into an empty numba cache takes about ten minutes and 1.8 GB on numba 0.57 and 0.58, whose inliner copies the nested `inline="always"` helpers again and again, and about a minute on 0.59 and later; loading them from the cache is as fast on each.
- shepherd: the error for a qudit dimension that is not prime says `got q = ...`, not `got d = ...`, since q is the qudit dimension and d the code distance.

### Fixed
- `cirq_statevector_from_circuit` simulates in complex128 and rounds the final state to complex64 once, so it still returns a complex64 state vector, as before. cirq-core 1.8 no longer renormalizes the final state, so in complex64 the total probability of a qutrit circuit of a thousand gates drifted by up to 1.1e-5, and `tests/test_tomography.py` failed in about one run in seven; now it is within 2e-7 (the rounding of complex64; 1.8e-7 at most over 1500 such circuits).
- Draw random Pauli exponents with an explicit int64 dtype (`sdim._random.randint`). NumPy's legacy `np.random.randint` draws a C long without a dtype: 64 bits on Linux and macOS, 32 bits on Windows. So on Windows the frame sampler and `Program` raised "high is out of bounds for int32" for every dimension from 46341 on, and at smaller dimensions drew another stream than Linux and macOS. The draws on Linux and macOS do not change. Seeded results on Windows change once and now equal those of Linux and macOS.
- `Circuit.add_gates` and `Circuit.building()` no longer switch the process-wide garbage collector. An interrupt during pause entry or exit could leave collection disabled after the build. Large builds can now take longer when automatic collection is enabled; caller changes to GC policy are never undone by the builder
- Circuit and detector-model files, shepherd noise-model JSON, results JSONL and decoder-cache metadata use UTF-8 and LF on every OS. Readers still accept CRLF. CSV tables use UTF-8 and retain their standard CRLF record separators (including on Linux).
- Compact and magic DEM readers consistently require ASCII digits in numeric fields, not in labels or comments. Legacy `.sdem` target/shift pairs are formatted without overflowing narrow NumPy integers.
- `sdim.dem_legacy.DetectorErrorModel.add_error_mechanism` uses `operator.index` for integer targets and flips before packing them and for targets when updating counts, so NumPy integers of any width pack without error (`np.uint8(200)`, or `np.int32(2147483647)` with the flip `np.uint32(4000000000)`, raised OverflowError). The packed pairs and updated `num_detectors` and `num_logicals` are Python `int` values even for NumPy int64 input such as that of `from_circuit`, where they were NumPy int64: the text of a legacy model is unchanged, its pickle bytes change, and pickles load both ways. A float target or flip raises TypeError "'float' object cannot be interpreted as an integer" ("'numpy.float64' object ..." for a NumPy float) instead of "unsupported operand type(s) for &: 'float' and 'int'" (NumPy's ufunc 'bitwise_and' message for a NumPy float). `None` also raises `TypeError` with the new message "'NoneType' object cannot be interpreted as an integer". NumPy booleans are converted separately to 0 and 1, as before.
- On NumPy before 1.24, ragged `PauliTable` coefficients now raise `ValueError` ("the coefficients of a PauliTable must be a rectangular array of integers") without a `VisibleDeprecationWarning`.
- A signal handler that raises (Ctrl-C, or a SIGALRM handler) while `DetectorErrorModel.to_lines`, `DetectorErrorModel.from_circuit` or `PauliTable.alias_table` runs a numba kernel now raises its exception in the caller. The process used to crash with a segmentation fault, for example in `to_lines` at d = 65537 on a distance 5 surface code: numba boxes a returned tuple of arrays without checking for errors, and the handler ran inside that boxing. These kernels now write into arrays the caller allocates or return a single array. Outputs and seeded samples are unchanged.
- shepherd: fix int64 overflow in `gf_q.quotient_basis` and `CSSCode.logical_matrices` for q near 2**31, where a sum of products of residues wrapped and could give wrong logical operators or a spurious failure
- shepherd: a results file written for a custom decoder name at two values of `max_cluster_cells` can be read back by `read_stats_file` in a process that has not run `collect` with that decoder. It raised "cannot add stats ... decoded with different decoder settings"
- shepherd: the sparse elimination of the `union_find` decoder compares its fill with the dense size after every column, not only after a pivot column, so the entries of R that free columns add after the last pivot also trigger the dense fallback. Predictions do not change. The memory bound in the docstrings now says that it counts live entries, and that the arrays holding them take up to about twice that, three times while one is copied into its doubled replacement
- shepherd: the `union_find` decoder (`QuditUnionFindDecoder.compile_decoder_for_dem`) refuses a negative generator target, which a `DetectorErrorModel` accepts (it checks its targets only when it samples), with the sampler's ValueError ("a generator refers to target -1, but the model has 2 detectors and 1 observables (targets 0 to 2)"). Decoding such a model used to read out of bounds: a segmentation fault, or with `NUMBA_DISABLE_JIT=1` an IndexError for -1 and a wrong prediction for -2. The `pymatching` decoder already refused it.
- On NumPy before 2.3 the cost estimate of a DEM sampler with more than 8192 live mechanisms could differ in its last bits between the C++ set-up and the Python steps, because those NumPy releases sum a long array buffer by buffer. Both now sum it as one pairwise sum on every NumPy. The cost only chooses how many threads draw the blocks, which does not change the samples.
- `python -m sdim.precompile` also compiles the tableau loop that runs on the tableau's own int64 arrays, and the branch of both tableau loops for a random M_X. Noisy shots use the int64 loop (one shot of 512 operations or more, or `force_tableau=True` shots), with or without the extension, and so do noiseless shots of fewer than 2 n operations that the extension does not run. Before, precompile reached only the noiseless loop on the narrow (int8, int16, int32) copy, and only deterministic M_X measurements. So the first such shot after precompiling still compiled 25 specializations of 18 numba functions, and a random M_X up to four more.
- shepherd: `Task` refuses a postselection entry that is not an integer with a TypeError. Before, `int()` turned `[1.7]` into detector 1, the string `"12"` into detectors 1 and 2, and a bool mask into detectors 0 and 1, without a word. Python ints and NumPy integers are read as before.
- shepherd: the decoder cache records the SHA-256 of each entry's payload in its meta.json and removes an entry only when the entry is damaged: meta.json unreadable or not matching its key, schema and versions, a payload that is missing or does not match the hash, or no hash at all (entries written by earlier versions, which are compiled again once). The hash is checked before anything is unpickled. When a process fails to load an entry whose hash matches, for example because it cannot import a class, it warns, leaves the entry for the processes that can load it and compiles the decoder in memory. Before, any failure removed the entry, so one misconfigured worker could delete an entry the others were using.

[2.0.0]: https://pypi.org/project/sdim/2.0.0/
