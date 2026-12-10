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

## Unreleased

### Added
- Add `sdim.magic.compile_sampler(circuit or model, seed=..., dtype=...)`, an exact sampler of the detectors and observables of a noisy Clifford+T circuit at an odd prime d, and `MagicModel.compile_sampler` and `MagicModel.sample`. It returns a `MagicSampler` whose `sample(shots)` gives detector and observable values as shifts from their noiseless values, in the dtype of `sdim.dem` (`dtype="auto"` included). The faults of a shot come from the walk of `sdim.dem.CompiledDemSampler` (the same probability bins, geometric skips, coefficient draws and table rows), with its seeding by blocks of 256 shots from SplitMix64 and its threads, so a fixed seed gives the same rows on any number of threads and however the shots are split between calls. A shot adds the rows `f` and `tau` of its faults without sorting them. If every summed `tau` is zero the shot is the plain shift; otherwise it draws a uniform coin for each gauge column of the rotated axes and adds the rotation term of equation (6.4) of `sdim/tableau/MAGIC.md`. An axis whose row `img` is empty is dropped when the sampler is compiled. On a model in which no fault rotates an axis (a circuit without T gates, say) the rows equal those of `CompiledDemSampler` for the same seed. Every value is a residue below d < 2**31 and every product is reduced before the next, so nothing depends on d. A shot costs the walk, the entries of its fired generators, and the rows `kappa` and `img` of the axes it rotates. `sdim.dem` is unchanged. Tested against the statevector at d = 3, 5, 7 (the law of the per-shot code for every unit fault and for sets of faults of every channel, and a chi-square test on samples of whole noisy circuits), against `CompiledDemSampler` and `MagicModel.law` at d = 65537, 1000003 and 2147483629, and on samples at those d that must lie in the coset of the law with uniform coins. `benchmarks/bench_magic_sampler.py` sweeps a repetition memory and a surface code memory with a T layer at p = 0.001. With one thread and `dtype="auto"`, the time per shot follows the dense output rows, as for `CompiledDemSampler`: fitted exponents against the detector count of 1.09 to 1.16 for the magic sampler and 1.10 to 1.15 for `CompiledDemSampler` on the circuit without its T layer, at d = 3 and d = 2147483629. On the repetition memory at L = 641 (4.5 million instructions, 410240 detectors) a shot takes 699 us at d = 3 and 780 us at d = 2147483629, and `CompiledDemSampler` 558 us and 977 us. Interleaved runs of the two samplers on the same T-free circuit differ by 2% or less. On the surface code memory at L = 21 (9240 detectors, 1682 T gates, 8 to 9 fired faults per shot that rotate an axis) a shot takes 10.2 us at d = 3 and 16.0 us at d = 2147483629, and `CompiledDemSampler` 7.2 us and 12.5 us, measured with one thread on an idle machine. The T circuit costs 20 to 60 percent more per shot than the T-free model because the T layer keeps rows with equal f and different tau apart (7051 against 6051 mechanisms at L = 11, and a packed model 1.7 times larger), so a shot reads about 20 percent more entries at the same fault rate, and the rotation term adds 5 to 15 percent. At the largest point measured, the surface code memory at L = 71 and p = 0.01 at d = 3 (7.5 million instructions, 3859 fired faults per shot that rotate an axis), a shot takes 8.7 ms against 6.5 ms for `CompiledDemSampler`. Packing the model costs 1.1 s at L = 641, with an exponent of 0.77 to 0.96 against the detector count
- Add `sdim.magic.model(circuit)`, the extended detector error model of a noisy Clifford+T circuit at an odd prime d, as a `MagicModel` of flat arrays: the analysis of `analyze`, a sparse fault table and the mechanisms of the noise gates. A row of the table is a unit fault (or a merged line of unit faults) with its shift `f` of the detectors and observables and its shift `tau` of the axes of the later T gates, both in CSR form, so a fault lists only the axes it rotates. The quadratic Pauli term of `sdim/tableau/MAGIC.md` is a function of the summed `tau` of a shot and is computed from it, not stored. `N1` and `N2` are read by the parser of `sdim.dem`, with every channel it supports (`'d'`, `'f'`, `'p'`, two-qudit depolarizing noise, `pauli_probs` and `prob_dist`) and the same errors. On a circuit without T gates the model holds exactly the mechanisms of `DetectorErrorModel.from_circuit`: the same mechanisms in the same order with the same generators, probabilities and names, with or without `merge`. A unit fault whose row is a multiple of the column of one gauge event (a Z right before an `M`, an X right before an `M_X`, a Z on a freshly prepared qudit) changes no outcome and is left out of the table. `MagicAnalysis.law(F, T)` and `MagicModel.law(faults)` return the exact law of a set of fired faults as a `CosetLaw`, an offset and a basis of the coin space over F_d in canonical form, by elimination with modular inverses. The unit faults are read in the sweep of the analysis, so `Program._build_ir` runs once. Nothing depends on d, and time and memory are linear in the gates plus the entries of the table. `benchmarks/bench_magic_analysis.py --model` times it on the repetition memory with a T layer and circuit-level noise. At 4.5 million instructions (2.05 million noise gates, L = 641) the call takes 18.6 s and 3.2 GB at d = 3 and 20.0 s and 3.3 GB at d = 2147483629, of which 9.0 s and 8.8 s are `Program._build_ir`, 1.3 s the sweep, 2.5 s reading the noise gates and 3.0 s and 4.3 s building the table. The fitted exponents against the instruction count are 1.03 for the whole call, 1.04 to 1.05 for the new code and 0.95 for the memory
- Move the loop of `sdim.dem` that reads the noise gates, and the layout of their unit-fault probes, into two private helpers that `sdim.magic` shares. `DetectorErrorModel.from_circuit` and `compile_unit_responses` return what they returned, raise what they raised and take the same time
- shepherd: add `coefficient_layout` to the `ler` experiment (`LogicalErrorRate`, `z_memory_circuit`). `"repeat"`, the default, builds the circuit it built before, operation for operation: |s| SUM or SUM_INV gates for a check coefficient with representative s in (-q/2, q/2]. It now refuses a code with |s| above `shepherd.benchmarking.ler.MAX_REPEAT_GATES` (256) with a `ValueError` that names `coefficient_layout="multiply"`, before it allocates the gate arrays, which for a coefficient near q/2 at q = 2147483629 would have taken about 8 GB. Every q below 512 builds as before. `"multiply"` emits SUM or SUM_INV for 1 and -1 and `MUL c`, SUM, `MUL c^-1` on the data qudit for any other coefficient c, so its gate count does not depend on q and its build costs O(rounds x nnz + n + m) operations plus one modular inverse per distinct coefficient. The two layouts give the same circuit for the built-in families, which have only 1 and -1 in H_Z, and different circuits under circuit-level noise for other codes. Task metadata gains `coefficient_layout` only for `"multiply"`, so task ids of the default layout are unchanged
- Add `sdim.magic` with `analyze(circuit)`, the analysis of circuits with the qudit `T` and `T_INV` gates at an odd prime d. It accepts a circuit when the axes of its T gates commute pairwise and every detector and observable is deterministic without noise, tested on the circuit with its T gates (`sdim/tableau/MAGIC.md`, sections 7 and 8). It returns a `MagicAnalysis` with the sparse model that fault laws are built from: the axes, `img`, the gauge rows `kappa` and `zeta` restricted to a column basis, the phases `b` and `c`, and the noiseless value of every detector and observable in `reference`. A refused circuit raises `MagicCircuitError`, a `ValueError` whose message starts with `UNSUPPORTED_DIMENSION`, `NONCOMMUTING_T_GATES` (naming the two gates by instruction index and qudit) or `NONDETERMINISTIC_DETECTOR` (naming the detectors and observables). A circuit without T gates is accepted exactly when `sdim.dem` accepts it. Noise gates are ignored, and sampling faults is not part of this module yet. The analysis is one backward sweep with per-qudit maps, as in `sdim.dem`. It has no cost in d and no dense array with two circuit-sized dimensions. `benchmarks/bench_magic_analysis.py` sweeps a repetition memory with a layer of T gadgets and detectors that compare consecutive rounds. At 2.5 million gates the call takes 16 s and 1.3 GB at d = 3 and at d = 2147483629, of which 13 s is `Program._build_ir` and 2.7 s to 3.1 s the new code (the sweep 0.5 s). The fitted exponents against the gate count are 1.0 for the whole call, 0.95 for the new code and 1.0 for the memory. With detectors that read a single round, the sweep costs the (detector, gate) pairs that meet, about L**3 for a memory, as the DEM build of `sdim.dem` does
- Add `benchmarks/bench_sampling.py`, which measures the time and peak memory of the DEM build, the DEM sampler, the tableau and frame simulators, `dem.to_lines()` and shepherd's union-find and pymatching decoders on surface-code memory circuits. It runs a distance sweep (q = 3, L = 5 to 31) and a dimension sweep (L = 5, q = 3 to 2147483629) and prints the fitted exponent of each row. Each point runs in its own process with an address-space cap and a time limit per stage, and a stage that times out, runs out of memory or refuses shows that in its cell. `benchmarks/README.md` says what each row measures, how to add a row, and the measured baselines
- Add `dtype=` to `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler` (with a read-only `CompiledDemSampler.dtype`). The default stays int64. Any integer dtype that holds d - 1 gives, for a fixed seed, the values that int64 gives, and `dtype="auto"` picks the narrowest of uint8, uint16 and uint32 that does (uint8 up to d = 256, uint16 up to 65536). A narrow dtype samples faster. On surface-code models at q = 3 and 5 from L = 7 to L = 15, uint8 takes 2.1x to 3.2x less time per shot than int64 on 4 cores, and uint32 about 1.5x less. A dtype that is not "auto" or an integer dtype in native byte order, or that cannot hold d - 1, raises ValueError
- shepherd's worker samples with `dtype="auto"` for a decoder that deduplicates syndromes or takes narrow detections, and in int64 for any other (`shepherd.worker.sampler_dtype`). It counts errors in int64. Decoders still get int64 detections, unless their compiled decoder sets the new `takes_narrow_detections`, as the `none` decoder does
- shepherd: `CompiledUnionFind.decode_shots_sparse(shot_ptr, detectors, values)` decodes syndromes given as the non-zero detectors of each shot, so the work per shot follows the number of defects
- shepherd: `benchmarks/bench_union_find.py` times the kernel against the reference and fits its time per shot against the code distance and against q
- Add general Pauli noise channels to `N1` and `N2` with `pauli_probs`, which gives one probability per non-identity Pauli, such as `add_gate("N1", 0, pauli_probs={"X": 1e-3, "X2": 1e-3, "Z": 1e-2, "X2Z": 5e-4})` or `add_gate("N2", 0, 1, pauli_probs={"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4})`. A key is a word `X^a Z^b` (`X`, `Z3`, `XZ4`, `X^2Z`), two words joined by a comma on `N2` with `I` for the identity on one qudit, or a tuple of exponents `(a, b)` or `(a1, b1, a2, b2)`. The entries are disjoint outcomes, and their sum, the probability that the gate applies a non-identity Pauli, must not exceed 1. `pauli_probs` replaces the other parameters of the channel and cannot be combined with them. `add_gate` stores the channel as a dict from exponent tuples to floats in sorted order, and `write_circuit` and `read_circuit` keep it exactly, written as `pauli_probs="Z:0.01 X:0.001 X2:0.001 X2Z:0.0005"`. A table costs time and memory in the number of listed entries, whatever d is. Gates given a table that is already in the stored form, and the gates of a file whose `pauli_probs` text is the same, share one dict, and `read_circuit` parses each distinct text once. `sdim.dem_legacy` does not support these channels and raises a ValueError for them
- Add `sdim.pauli_channel` with `parse_pauli_key`, which reads one Pauli key into its exponents and refuses a key it would have to guess at (an exponent of 0 or at least d, the identity, Z before X, whitespace, the wrong number of words or exponents), `format_pauli_key`, which writes exponents as the shortest key, and `canonical_pauli_probs`, which checks a whole mapping
- `sdim.dem.DetectorErrorModel.from_circuit` compiles `N1` and `N2` gates with `pauli_probs` into table mechanisms, the exact form of a general Pauli channel. `ErrorMechanism` has a new `table` field that holds a `PauliTable` (`num_coords`, `coefficients`, `probabilities`): with the probability of a row the mechanism adds the row's combination of its generators, one generator per coordinate (X then Z on each qudit), and with 1 minus the total it adds nothing. Gates whose tables have the same rows share one `PauliTable`, and a table costs its listed rows whatever d is. `NoiseLocation` has the same `table` field
- `from_circuit` accepts `N2` with `prob_dist` and keeps its non-zero entries as a table mechanism. It used to refuse the gate. A `prob_dist` of more than 10**7 entries is refused with a message that points to `pauli_probs`
- DEM files write each table once as a `TABLE Tk n p:c_1,...,c_n ...` line before the first `ERROR` line and a table mechanism as `ERROR[Tk] g_1 | ... | g_n`, with an empty generator written `0`. `read_from_file` reads them back exactly. Models without tables are written as before
- `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler.sample_with_fault_count` draw table mechanisms from the exact law of the channel. They used to refuse a model that has one. A table mechanism fires with the total of its table, in the same probability bins as the other mechanisms, and then draws one row from an alias table and adds that row's combination of its generators. The new `PauliTable.alias_table()` builds the alias table by Vose's method, once per table and in time linear in its rows. A firing costs two random draws and the entries of the generators, whatever the number of rows and whatever d. Equal tables are packed once. A model without a table mechanism returns the same samples for a fixed seed as before, in every dtype
- `DetectorErrorModel.to_lines` and `to_generator_lines` raise a ValueError for a model with a table mechanism, whose message points to `approximate=True`, and `merge_lines` leaves table mechanisms as they are
- Add `approximate=` (keyword only, default False) to `DetectorErrorModel.to_lines` and `to_generator_lines`. With True each table mechanism becomes first-order lines: the rows are grouped by the line their shift spans, rows that shift nothing are dropped, and a group of total probability q becomes one line with pi = min(1, q d / (d - 1)). That is at most one line per row, whatever d is, in time linear in the rows times the entries of the generators. The lines keep the probability that each line of detector space is hit, and so that each detector changes, to first order. The values within a line become uniform, which agrees with the table to first order only at d = 2 or for rows uniform on the line. A model without tables gives the same result as without the argument
- Add `DetectorErrorModel.approximate` (default False), True on a model that approximates another: a result of `to_lines` or `to_generator_lines` that replaced a table mechanism, or a mechanism of rank 2 or more in `to_generator_lines`. `merge_lines` keeps it, both methods pass it on, and `str`, `write_to_file` and `read_from_file` keep it as an `APPROXIMATE` line after the counts. A model that is not approximate is written as before. `sample` and `compile_sampler` raise a ValueError on an approximate model, as they did on an approximate `GeneratorLineModel`, whose `approximate` is now this attribute. `GeneratorLineModel.sample` now takes `dtype=` as the base method does
- shepherd: the `union_find`, `pymatching` and `pymatching_keppens` decoders read a model with table mechanisms through `to_lines(approximate=True)` or `to_generator_lines(approximate=True)`. They used to refuse it. The compiled decoder has `approximate_tables` (True for such a model, False otherwise), and `resolved_params`, so every results row, adds `"approximate_tables": true` for it. A model without tables gives the same edges, predictions and results rows as before. Table mechanisms do not count for `edges="auto"`, since they make the same lines under both settings, and `pymatching_keppens` counts rows * (q - 1) (line, power) pairs for a table toward its cap
- Add `Circuit.add_gates`, the bulk form of `add_gate` for many gates of one kind. It appends the same operations and raises the same errors, checks the gate and its parameters once per call, and costs about 0.3 microseconds per gate
- shepherd: add `shepherd.gf_q_sparse` (sparse matrices over F_q, pivot columns, kernel bases, a commutation test) and `gf_q.matmul`, an exact matrix product for every q below 2**31
- shepherd: add `CSSCode.H_X_sparse`, `CSSCode.H_Z_sparse` and `CSSCode.logical_z_matrix`, which gives L_Z without the cost of L_X. `CSSCode` also accepts its check matrices in sparse form
- Add `DetectorErrorModel.to_generator_lines()`: one line per basis vector of each mechanism, with the mechanism's probability, as decoder input whose size does not depend on the dimension. The basis has as many vectors on at most two detectors as the subgroup allows. The result is a `GeneratorLineModel` whose `approximate` attribute is True when a mechanism has rank 2 or more (each line has the exact law of its coordinate, the joint law of a mechanism's lines is not kept), and whose `line_mechanism` gives the source mechanism of each line
- shepherd: add the `edges` setting ("auto", "lines", "generators") to the `union_find` and `pymatching` decoders. "generators" builds edges from `to_generator_lines()`, so both decoders compile at any prime dimension below 2**31. For `union_find`, "auto", the default, is "generators" at every q: on the same 40,000 shots at p = 0.006 (L = 7 and 9, q = 3, 5, 7) it made 2.5 to 6.6 times fewer errors than "lines" and decoded 2.3 to 6.3 times faster. "lines" stays available when set explicitly. For `pymatching`, "auto" keeps the exact lines of `to_lines()` when no mechanism makes more than 8 lines (rank 2 up to q = 7) and uses generators otherwise. The compiled decoder holds the resolved choice in `edges`
- shepherd: add `Decoder.resolved_params(dem)`, and write its result into every results row as `decoder_settings`. Rows of decoders without settings are unchanged, and older results files still load
- shepherd: a task id holds no decoder setting. Rows of one task whose recorded settings differ in a setting that changes predictions, `edges` among them, raise a `ValueError` when they are summed or resumed
- Add fault-count sampling for detector error models. `DetectorErrorModel.fault_count_distribution(kmax)` or `(kmin, kmax)` (also on `CompiledDemSampler`) returns the exact P(K = k) on the window with both tails P(K < kmin) and P(K > kmax), where K is the number of mechanisms with 0 < pi < 1 that fire in a shot. `CompiledDemSampler.sample_with_fault_count(k, shots)` draws shots in which exactly k of them fire, from the exact conditional law, on a random stream of its own that leaves the values of `sample` unchanged. `sdim.fault_count.stratified_logical_error_rate` decodes shots for each k of a window and returns the estimate sum_k P(K = k) f_k with its standard error, the per-k statistics, and the mass of K outside the window as a bound on the strata it left out. Mechanisms of equal probability are treated as one binomial group, so the cost follows the number of distinct probabilities and the fault count, not the number of mechanisms or the dimension. `benchmarks/bench_fault_count.py` sweeps the code distance and the dimension. `sample_with_fault_count` returns the sampler's `dtype`, and the estimator takes `dtype=` for a model
- `CompiledDemSampler.sample(shots, return_fired=True)` and `sample_with_fault_count(k, shots, return_fired=True)` also return the mechanisms that fired in each shot and what each drew, as a `sdim.dem.FiredMechanisms`: four int64 arrays in CSR form, `offsets` (one entry per shot and one more), `mechanism_index` (indices into `dem.mechanisms`, increasing within a shot), `coefficient_offsets` and `coefficients`. A subgroup mechanism lists the coefficient of each of its generators, zeros included, and a table mechanism lists the row of its table that it drew. A mechanism with probability 1 or more and at least one generator entry is in every list, and a mechanism without any generator entry is in none. The new `DetectorErrorModel.apply_fired(fired, dtype=)` computes the detector and observable values from such lists in plain integer arithmetic mod d, and for a sampler's lists it returns the sampler's rows exactly. It also takes lists written by hand, with any mechanism of the model in any order, and raises a ValueError for lists that do not fit the model. It reads the whole model on every call. `CompiledDemSampler.apply_fired(fired, dtype=)` gives the same result for repeated calls on a few shots: it reads the sampler's packed model on its first call and keeps the generator entries (about 16 bytes per entry, only in samplers that replay), so a later call costs only the entries of the listed mechanisms and the result rows. A one-shot replay of the q = 3, L = 31 surface-code model takes about 0.15 ms that way and 130 ms with `DetectorErrorModel.apply_fired`. The sampler replays the model as it was when it was compiled, and refuses a mechanism with probability 0 or less and a generator entry, since it never fires one. Both forms read an empty list of any dtype as an empty int64 array. The default calls are unchanged: without `return_fired` they return the same two arrays with the same values for a fixed seed, read the same random stream and run the same kernel as before. Calls with and without the lists continue one stream, and the lists of several calls are the lists of one call for all the shots, whatever the split and the number of threads. The lists take 8 bytes per shot, 16 per fired mechanism and 8 per coefficient, whatever d and the number of detectors: 6.7 kB per shot on the q = 3, L = 21 surface-code model (245 fired mechanisms per shot) next to 74 kB for its int64 row, and 22 kB at L = 31 next to 238 kB. Recording and sorting them adds about 50 to 100 ns per fired mechanism on one core. `benchmarks/bench_sampling.py` has the rows `dem_sampler_fired`, `fired_per_shot`, `fired_bytes` and `fired_replay`
- Add the non-Clifford qudit gates `T` and `T_INV` (alias `T_DAG`) for every odd prime dimension, d = 3 included: T = diag(w^(k^3/6)) for d >= 5 and T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9) at d = 3. `sdim.gatedata.t_phase_exponent` and `t_phase_order` give the phases as exact integers, with the relation to the qudit T gates of Howard and Vala, Campbell, Anwar and Browne, and Watson et al. in the docstring. `Circuit.add_gate` refuses them at d = 2 and at composite d with a `ValueError`. `circuit_io` reads and writes them, and `circuit_to_cirq_circuit` exports them through `sdim.circuit_io.GeneralizedTGate` and `GeneralizedTGateInverse`, whose matrices are `sdim.unitary.generate_t_matrix` and `generate_t_inv_matrix` (dense, small d only)
- Add `tests/_statevector.py`, an exact statevector oracle for small circuits (test support, not part of the package), which returns the exact law of the measurement record and of the detectors and observables, with forced Pauli faults and N1 / N2 noise enumerated exactly
- shepherd: `benchmarks/pymatching_long_path_hang.py` reproduces, with PyMatching alone, a graph on which PyMatching 2.4.0's `decode` does not return: a chain with one boundary edge, equal non-integer weights and a lone defect 100 or more edges away. The `pymatching_keppens` graph of a chain DEM can take this shape
- `Program.simulate` runs `N1` and `N2` gates with `pauli_probs` on every path: the frame simulator, `raw_detector_output`, the tableau (one shot, `force_tableau`, `record_tableau` and an initial state that is not a basis state), and `building_error_mechanism`, which lists one shot per listed entry. In the frame simulator the gate fires with the sum of its entries through the geometric skipping that the other noise gates use, and one draw with a binary search over the table then picks the entry, so a gate that fires costs a logarithm of the number of entries and nothing in d. Each distinct table content is prepared once, and gates whose tables have equal content draw the same samples as gates that share one table. A table changed after `add_gate` is checked again each time a simulation reads it and refused with a ValueError if its sum now exceeds 1. The other noise forms give the same samples as before for a fixed seed
- Add `sdim.pauli_channel.pauli_table_sampler`, which checks a `pauli_probs` table again and returns its `PauliTableSampler`: the entries as exponent arrays with their cumulative probabilities, and `pick(u)`, which turns one uniform draw into an entry or the identity
- `benchmarks/bench_sampling.py` has decoder rows in both sweeps: the compile time of the `union_find` and `pymatching` decoders (`compile_decoder_for_dem`), `union_find` with `edges="lines"` at every q, and `pymatching_keppens`, whose caps show as `refused` at large q. With `--above-threshold [P]` it also decodes the circuit at p = 0.05 (or P) with `union_find` and reports the live bytes of its largest sparse elimination. The script and `benchmarks/README.md` say that union-find is the decoder for large q and that the binarized `pymatching` decoder is worse than not decoding at large q from distance 7

- Add `Program.sample_detectors(shots)`, which returns the frame simulator's detector and observable values as two arrays of shape (shots, n), the layout of `DetectorErrorModel.sample`, and `Program.sample_measurements(shots)`, which returns the M, M_X and RESET outcomes as one array of shape (shots, records) in circuit order. `shots` counts the noisy shots, without the noiseless reference shot. Both return the values of `simulate(shots=shots + 1)` under the same seeds of `random` and `np.random`, without building a `MeasurementResult` per outcome. They take `dtype=` (int64 by default, `'auto'` for the narrowest of uint8, uint16 and uint32 that holds d - 1, and any integer dtype that holds d - 1) and `chunk_size=`, the most shots simulated at a time
- Add `Program.iter_detectors` and `Program.iter_measurements`, which yield the same values one chunk of shots at a time, so their memory follows `chunk_size` and not the number of shots. The chunks put together equal the one-call output for any `chunk_size`
- Evaluate detector and observable expressions that are linear in their records in a compiled loop in these methods, with one pass over each expression's terms per shot and no Python call per detector. Other expressions are evaluated as in `simulate`

### Changed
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
- shepherd: a results row whose decoder has settings that change no prediction names them, as `"settings_without_effect": ["max_cluster_cells"]` next to `decoder_settings`, and summing and resuming read the names from the rows. Rows of other decoders have no such key
- shepherd: `benchmarks/bench_union_find.py clusters` runs the above-threshold rows of `benchmarks/bench_sampling.py` instead of its own loop
- Run the tableau shots of `Program.simulate` (the reference shot of the Pauli frame sampler, `shots=1`, and `force_tableau=True`) in one compiled loop over the gates for prime d. It gives the same measurement record, value for value, the same final tableau, and the same draws from `random` and `np.random` for a fixed seed as the gate-by-gate loop. The gate-by-gate loop reduced the whole tableau every 64 gates, which cost about gates times qudits squared. The compiled loop costs about gates times qudits, and its time does not depend on d. Without noise to apply it works on an int8, int16 or int32 copy of the tableau, the narrowest that holds the residues. The reference shot of the distance 21 surface code memory circuit (1261 qudits, 150468 operations, d = 3) is about 30x faster, and the gap grows with the distance. The first call with a fresh numba cache compiles the loop, which takes about 9 to 11 s instead of about 2 to 3 s for the gate-by-gate loop. It happens once per cache directory, and once more for each width of the copy and for the int64 loop of noisy tableau shots. Composite d, `verbose`, `show_gate`, `record_tableau`, circuits below 64 operations times shots (512 with noise on) and shots of fewer than 16 operations keep the gate-by-gate loop

- shepherd: the `union_find` decoder is at version 4, because its default edge model is now "generators". The `pymatching` decoder is at version 2 with the same predictions, because without the edge model in the task id its results on generators would otherwise share an id with results from before the `edges` setting, which record no settings. The new versions give new task ids, so results files written before them start over
- shepherd: summing and resuming results take the settings without effect on predictions from the decoder when the process knows it (registered, or passed to `collect`), and use the names a row carries only for a decoder it does not know. A row can no longer excuse `edges` by naming it
- `benchmarks/bench_sampling.py`: a run with the `union_find_lines` row also runs the `to_lines` row before it, so that row reads `blocked` where `dem.to_lines()` fails, whichever rows `--rows` names

### Fixed
- A signal handler that raises (Ctrl-C, or a SIGALRM handler) while `DetectorErrorModel.to_lines`, `DetectorErrorModel.from_circuit` or `PauliTable.alias_table` runs a numba kernel now raises its exception in the caller. The process used to crash with a segmentation fault, for example in `to_lines` at d = 65537 on a distance 5 surface code: numba boxes a returned tuple of arrays without checking for errors, and the handler ran inside that boxing. These kernels now write into arrays the caller allocates or return a single array. Outputs and seeded samples are unchanged.
- shepherd: fix int64 overflow in `gf_q.quotient_basis` and `CSSCode.logical_matrices` for q near 2**31, where a sum of products of residues wrapped and could give wrong logical operators or a spurious failure
- shepherd: a results file written for a custom decoder name at two values of `max_cluster_cells` can be read back by `read_stats_file` in a process that has not run `collect` with that decoder. It raised "cannot add stats ... decoded with different decoder settings"
- shepherd: the sparse elimination of the `union_find` decoder compares its fill with the dense size after every column, not only after a pivot column, so the entries of R that free columns add after the last pivot also trigger the dense fallback. Predictions do not change. The memory bound in the docstrings now says that it counts live entries, and that the arrays holding them take up to about twice that, three times while one is copied into its doubled replacement

[1.4.0]: https://pypi.org/project/sdim/1.4.0/
