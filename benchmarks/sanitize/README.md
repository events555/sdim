# Sanitizer audit of the native extension

Scripts that build `sdim._native` with sanitizers into their own venv and run the test suites under them.
These scripts are not part of the wheel or the sdist. They were used for the WP7 sanitizer audit, on Linux with GCC 14 and CPython 3.12.

| script | what it does |
| --- | --- |
| `build.sh <variant>` | Builds the wheel with `uv build` and installs it, together with shepherd, into `$SAN_DIR/<variant>`. The variants are: `asan` (address+undefined, `-fno-sanitize-recover=undefined -D_GLIBCXX_ASSERTIONS`, RelWithDebInfo), `tsan` (thread), `fortify` (`-D_FORTIFY_SOURCE=3 -D_GLIBCXX_ASSERTIONS`, Release) and `warn` (`-Wall -Wextra`, Release). |
| `run.sh <variant> <cmd...>` | Runs a command with that venv first on PATH and the matching runtime in `LD_PRELOAD`. ASan/UBSan halt on the first error. Leak detection is off, because CPython is uninstrumented. The command runs single-threaded; `SAN_NUMBA_THREADS=4` sets numba's thread count, which is also the thread count of sdim's samplers (`dem._thread_count`). A caller's `NUMBA_NUM_THREADS` is ignored. |
| `suite.sh <variant> [P]` | Runs every test file of sdim and shepherd, one pytest process per file and P files in parallel. Writes `logs/<variant>/summary.tsv`. `FILES="tests/a.py ..."` runs only those sdim files, and `LOG_TAG=name` writes to `logs/<name>` instead. |
| `tsan_jobs.sh` | The TSan workload. It runs the test files that start threads, at numba thread counts 1 and 4, then `stress_cache.py` (one Program shared between threads, and one Program per thread), then shepherd `-k thread`. `ONLY=regex` runs only the matching jobs, and `LOG_TAG=name` writes to `logs/<name>`. |
| `tsan_control.py` | Positive control. It runs a deliberate race in `scatter_rows` (GIL released) that TSan must report. |
| `fuzz_native.py <cases> <seed>` | Randomized differential fuzz of the public sampling API: random q, width and shot counts around word boundaries. It prints one digest per call. Diff a native run under a sanitizer against `SDIM_NO_NATIVE=1`; the outputs must be identical. |
| `fuzz_b11.py <mode> <cases> <seed>` | The same kind of differential fuzz for the surface added in b11 (see its docstring). The modes are `cases` (`bit_packed=True` for frame, tableau and DEM sampling at every dimension, `sample_measurements(method="tableau")` with and without exposed operations), `mutate` (add_gate, in-place instruction edits, list edits, pickled and copied Programs and circuits between calls, each checked against a fresh Program), `boundary` (empty circuits, 1/64/65/127/128 qudits, op and noise counts around the native chunk limits, 0/1/63/64/65 shots, detectors that reach back several rounds), `invalid` (bad shots, chunk sizes, dtypes, arrays and targets: the exception type and message must match), `threads` (4 threads share one Program, then a serial seeded check) and `all`. Each line also carries a digest of both global generators. |
| `fuzz_b11.sh [config...]` | Runs `fuzz_b11.py` under the configurations `pure asan asan-sse2 asan-scalar fortify tsan` (`JOBS="mode:cases:seed ..."`, `P` in parallel) and diffs each output against `pure`. |
| `protect_stack_build.sh <ref> <out>` | Builds the two wheels of the stack-protector A/B from `git archive <ref>`: `base` is the tree as it is; `ps` adds nanobind's `PROTECT_STACK` keyword (in the scratch copy only) and `CXXFLAGS=-fstack-protector-strong`. It prints each wheel's sha256, `.so` size and `__stack_chk_fail` call count. |
| `protect_stack_ab.sh <base.whl> <ps.whl> [rounds] [reps] [core]` | Runs the A/B on the benchmark node: node-local venvs, one `flock /tmp/sdim-bench.lock` hold around interleaved rounds, `taskset`, single-threaded. It prints the median time per workload and the ps/base ratio. `protect_stack_ab.py` holds the workloads. |
| `stress_cache.py <rounds> <seed>` | Threads hammer one shared Program (`STRESS_SHARED=1`) or one Program per thread, then check every seeded serial result against a fresh Program. |
| `canary/canary.cpp` | Harness check. It shows that a heap overflow, a signed overflow and a race in a library loaded with ctypes are each reported under the uninstrumented python. |
| `tsan.supp` | TSan suppressions. It is empty, because no suppression was needed. |

The scripts need `SAN_REQ`, a pinned requirements file with numpy, numba, scipy, pytest and the rest. You can also set `SAN_DIR` (default `/tmp/sdim-sanitize`), `SAN_PYTHON` and `UV`. For example:

```
SAN_REQ=requirements.txt JOBS=8 benchmarks/sanitize/build.sh asan
benchmarks/sanitize/suite.sh asan 8
SDIM_NATIVE_ISA=avx2 benchmarks/sanitize/run.sh asan python -P benchmarks/fingerprints.py --check --quiet --q 2 3 5 65537
grep -lE "ERROR: AddressSanitizer|runtime error:" /tmp/sdim-sanitize/logs/asan/*.log
SDIM_NO_NATIVE=1 python -P benchmarks/sanitize/fuzz_native.py 1500 5 > pure.txt
benchmarks/sanitize/run.sh asan python -P benchmarks/sanitize/fuzz_native.py 1500 5 > native.txt && diff native.txt pure.txt
```

Some failures under the sanitizers are expected:

- `test_dem_postselect.py::test_peak_memory_stays_at_one_call_of_rows` fails because it measures resident memory, and ASan's redzones and quarantine (and TSan's shadow memory) inflate it.
- shepherd `test_benchmarks.py` fails because `bench_sampling.py` sets `RLIMIT_AS`, which ASan's shadow memory cannot fit in.
- `test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count` can fail under ASan on a loaded node, because it asserts a wall-clock time under 1 s.

These tests pass on the uninstrumented `fortify` build.

The build always passes `-fno-stack-protector`, because nanobind's `nanobind_add_module` adds it in optimized builds. ASan covers stack overflows instead. `PROTECT_STACK` alone would not change that with this GCC, whose stack protector is off by default; it needs `-fstack-protector-strong` as well. The cost of both, measured on b11 with `protect_stack_*`, is within ±1% (`RESULTS-b11.md`). The product build is unchanged.
