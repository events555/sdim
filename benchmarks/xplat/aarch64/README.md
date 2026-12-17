# Linux aarch64 validation by emulation (no GitHub Actions)

These scripts rerun the cibuildwheel `ubuntu-24.04-arm` job of `.github/workflows/wheels.yml` on an x86_64
Linux host without root, binfmt_misc or containers. They were written on NERSC Perlmutter (SLES 15) for WP7.

- Static `qemu-aarch64` (Debian `qemu-user` 1:11.1.4+ds-1, static-pie) with `-cpu neoverse-n2`, the
  Azure Cobalt 100 core of GitHub's arm runners (ASIMD, SVE, SVE2, no SME).
- Static `proot` v5.5.0. `proot -q qemu` also runs aarch64 child processes under qemu, because proot
  intercepts execve.
- The rootfs is `quay.io/pypa/manylinux_2_28_aarch64@sha256:dfe4867a...cada460`, the image
  cibuildwheel v4.4.0 pins for aarch64. Its layers were fetched with the registry HTTP API.

Large files live under `$XPLAT` (default `/pscratch/sd/s/sohan100/sdim-xplat`):

- `dl/arm64/{layers.txt,blobs/,bin/}`: the image layers and the qemu and proot binaries.
- `wheels-aarch64-cp3XX/`: aarch64 wheels of the pinned dependencies.
- `sdists/`: sdists of stim and pymatching.

Each node gets its own copy under `/tmp/sdim-arm64`.

Results per candidate: [RESULTS-b11.md](RESULTS-b11.md), [RESULTS-b12a.md](RESULTS-b12a.md), [RESULTS-b12.md](RESULTS-b12.md),
[RESULTS-b13.md](RESULTS-b13.md), [RESULTS-b16.md](RESULTS-b16.md), [RESULTS-b18.md](RESULTS-b18.md) (b17-b19),
[RESULTS-t26.md](RESULTS-t26.md) (t26 = b21), [RESULTS-t27.md](RESULTS-t27.md) (t27 = b22's wheels),
[RESULTS-t31.md](RESULTS-t31.md) (t31 = the final native head, b23 if clean).

| script | runs on | does |
| --- | --- | --- |
| `setup_rootfs.sh` | host | Unpacks the image layers into `/tmp/sdim-arm64/rootfs` (OCI whiteouts applied) and copies qemu and proot. Takes 30-50 s. |
| `arun.sh cmd...` | host | Runs a command in the emulated rootfs. `AWD` sets the working directory and `AENV` adds environment variables (e.g. `SDIM_NO_NATIVE=1`). `QCPU` picks the CPU model. Thread variables default to 1. |
| `brun.sh <venv> <python args...>` | host | Runs the venv's Python under bare `qemu-aarch64 -L <rootfs>`, without proot (the rootfs interpreter with the venv's site-packages on `PYTHONPATH`; `AWD`, `AENV`, `QCPU` as for `arun.sh`). Only for jobs that start no child processes; for thread-heavy ones it avoids proot's GIL cliff (below). |
| `build_sdim.sh <cp313-cp313> <src> <out> [native\|pure\|both]` | guest | Builds with `SDIM_REQUIRE_NATIVE=1 pip wheel` using the pinned build deps, then runs `auditwheel repair` and builds the `SDIM_NO_NATIVE=1` pure wheel. |
| `build_dep.sh <tag> <pymatching\|stim>` | guest | Builds stim 1.16.0 or pymatching 2.4.0 from sdist; neither has an aarch64 wheel on PyPI. |
| `mkvenv.sh <tag> <wheel> <venv> <src>` | guest | Creates a fresh venv with the pinned dependencies (`$REQ`), installs the wheel and shepherd with `--no-deps`, and asserts both import from site-packages. |
| `run_fp.sh <venv> <src> <out> <n> <modes...>` | host | Runs `fingerprints.py --check` in parallel, one process per (mode, q). The modes match `--all-modes`: `neon` (native best), `numba`, and `scalar` at the `--isa-q` values. `QS` overrides the q list and `XENV` adds environment variables. |
| `run_tests.sh <venv> <src> <out> <n> "<env>" files...` | host | Runs one `pytest -p no:cacheprovider --import-mode=append` process per file, `n` at a time, all with `python -P`. |
| `xpy.sh <cp311-cp311\|cp312-cp312\|cp314-cp314> <work>` | host | The CI job of another CPython: builds the native wheel, installs it with its dependencies from PyPI plus pytest in a fresh venv, then runs the backend report and one pytest process over the five test files of the `test-command`; `XTESTS="tests/a.py ..."` adds a second pytest process over more files (CPython-version-dependent code). |
| `status.sh` | host | Shows the summaries of all runs on the compute node (`JOBID`) and the login nodes (`HOSTS`). |
| `setup_cand.sh <cand> <checkout> <native wheel> <pure wheel> [base venvs]` | host | Test venvs for a new candidate from those of an earlier one (same pinned deps): copies them, swaps in the candidate's wheels and its shepherd (`--no-deps`), byte-compiles `benchmarks/`, builds the aarch64 `libperturb.so` (XLIBM shim, from the WP7 sweep's `perturb.c`: `XLIBM_C`), fills numba's cache with `python -m sdim.precompile`, and packs it all for the other nodes. |
| `wheel_overlay.py <site-packages> <wheel>` | host | A newer wheel of the same version in a copied venv without reinstalling: rewrites only the members whose bytes differ (new file + rename, never in place), removes files the wheel no longer has and checks every member's sha256 afterwards. Unchanged files keep their mtime, so numba's cache stays valid (t31's venvs from t27's: precompile 134 s / 170 s instead of 755 s / 1511 s). |
| `qworker.sh <queue> <n> [src] [native venv] [pure venv]` | host | Claim-and-run worker over a `jobs.txt` shared by several nodes, with the job syntax and result lines of the x86_64 sweep's worker (`t:<native\|numba>:<file>`, `stress`, `sstress`, `race`), so the results compare file by file. `touch <queue>/STOP` stops it. The stress jobs run the WP7 sweep's `stress_cache.py` (`STRESS`). With `CAP=<k>` (or `CAPF=<file holding k>`, reread every time, so a shared node's allowance can change during a run) one spawner starts single-job workers, at most `n` at once and only while the user's emulated processes on the host number fewer than k. `SKIP=<bash regex>` leaves matching jobs to the other hosts (e.g. `SKIP='^(stress\|race):'` on shared login nodes, see below). The check counts the emulated processes before a job starts, and test files that start child interpreters (test_jit_modes, test_native_first_call, ...) add more afterwards, so on login nodes limited to 16 processes the WP7 runs used `CAPF` with 13. `BARE=1` runs the stress, sstress and race jobs with `brun.sh` (result lines say `host=<host>-bare`); `ONLY="<job> ..."` reruns the named jobs in parallel, claimed or not, overwriting their result files. |
| `compare_tests.py <summary or results> <x86 results> tests_\|shepherd_tests_ [--mode]` | host | Per-file pytest counts of an aarch64 run against the x86_64 results of the same files. |
| `stim11.sh` | host | Extra coverage CI does not have: copies the b11 native and pure test venvs, adds the stim 1.16.0 aarch64 wheel (`build_dep.sh`) and runs the five stim-using test files in both modes. |
| `stim_extra.sh` | host | `stim11.sh` for any candidate: `stim_extra.sh <cand> [native] [numba]` uses the `setup_cand.sh` venvs `v<cand>n` / `v<cand>p`; summary in `work/stim<cand>/summary.txt`. |
| `isa_digest.py <out.json> [--quick]` | guest | sha256 digests of 4872 seeded cases (axpy, wide frames, detectors, bit-packed, iter, dem, random circuits frame and tableau, 65601-shot big arrays) at sizes that cross every 64-bit word and 128/256/512-bit block tail. Records what LLVM (numba) and NumPy detected on the CPU. |
| `run_digests.sh <native venv> <pure venv> <out> <ref.json>` | host | `isa_digest.py` under several qemu CPU models (`CPUS`: SVE2-128, no SVE (neoverse-n1, `max,sve=off,sme=off`), ARMv8.0, SVE-256, SVE-512) x {neon, scalar, numba} (`MODES` picks a subset, e.g. `MODES="neon scalar"` when only the native module changed), then `compare_digests.py` against a reference (e.g. x86_64 scalar). With `CAPF` (as for `qworker.sh`) each run starts only while the user's emulated processes on the node are fewer than the number in the file; the venv copies (`vd-<venv>-<cpu>`) are named after the venvs, so two candidates can run at once. |
| `run_dtn.sh <native venv> <checkout> <out>` | host | `benchmarks/compat/decode_tables_native.py` (the C++ decode_tables kernels against the numba/NumPy code they port) with `SDIM_REQUIRE_NATIVE=1`, one process per stage so the stages run in parallel. `STAGES="random lift ..."` picks stages (default: every stage in the checkout's `STAGES` dict, `random` first, as it is the slowest); `CAPF` as for `qworker.sh`. Each stage's last line (`ALL EQUAL` or the first difference) goes to `<out>/summary.txt`. |
| `xlibm_after.sh <venv> <src> <clean out> <mode> <q...>` | host | XLIBM fingerprints (libm nudged by one ulp, `LD_PRELOAD` of `libperturb.so`, modes 1 and 2) per q as soon as the clean `run_fp.sh` run of that q has finished, in a copy of the venv whose numba cache that run warmed (nothing compiles under the shim; it counts cache files before and after to show it). At most `MAXP` (60), or the number in the file `CAPF`, emulated processes on the node. The venv copies are named after the clean output dir, so two candidates' runs can overlap. |
| `compare_digests.py <ref.json> <other.json>...` | host | How many cases differ per file and the first that differs; exit 1 on any difference. |
| `scan_wheel.sh <cand> <build out> [x86 pure wheel dir]` | host | Archives the candidate's wheels in `$XPLAT/<cand>-aarch64` with `SHA256SUMS`, disassembles the native module with the rootfs `objdump` and counts contracted FP instructions (`fmadd`/`fmsub`/`fnmadd`/`fnmsub`/`fmla`/`fmls`; there must be none), lists its libm imports, and compares the pure wheel file by file with the x86_64 one. |
| `fp_seq.py <a dis.txt> <b dis.txt>` | host | Compares the floating-point instructions (arithmetic, conversions, compares, with their registers) of two candidates' `scan_wheel.sh` disassemblies: counts, opcode and (opcode + registers) multisets, and the blocks that differ in address order. Equal multisets with only moved blocks mean the new native code neither adds nor changes an FP instruction. |
| `fn_diff.py <a dis.txt> <b dis.txt> [name] [lines]` | host | Every other instruction: splits two disassemblies at their dynamic symbols and compares each region's mnemonic sequence, then mnemonics + operands with addresses normalized, printing each differing region's common prefix/suffix and (for `name`) the differing middle. t26 -> t27: 289 of 290 regions identical; the other is decode_tables' new reserve bound (RESULTS-t27.md). |
| `probe/run_probe.sh <out>` | host | Timing reproducer. Runs `FILES` (from `SUB`) with `probe/perfprobe.py` on x86_64 natively, on the same x86_64 venv under `qemu-x86_64` (twice, so numba's cache is warm for the second run), and on aarch64 under `qemu-aarch64`. It records every `perf_counter`/`process_time` interval the tests measure. A `python-qemu` wrapper set as argv[0] keeps subprocesses emulated too. |
| `probe/probe8.py [loaded]` | guest | Minimal reproducer of shepherd's `test_small_first_calls_do_not_make_the_certified_tables` as it runs inside its file (`_LOADED` set): prints `_decode_batch`'s cumulative time against `_AMORTIZE` times the table-build estimate after each call. |
| `probe/probe9.py <checkout> [limit]` | guest | Measured version of shepherd's `test_parent_stops_a_slow_stage`: runs its two `bench_sampling.py` commands and the stage again with `--time-limit 300`, printing every cell and wall time; `limit` replaces the test's 2 s. |
| `probe/probe10.py <checkout>` | guest | `test_jit_modes`' read-only-install test with `subprocess.run`'s 600 s timeout removed, timing each step (`sdim.precompile` into an empty cache, then the load check). |
| `probe/probe11.py <checkout>` | guest | Splits the `to_generator_lines` stage of `probe9.py` in one process (import, circuit, DEM build, three calls) and shows whether numba's CPU target was initialized and the kernel came from the cache. |
| `probe/probe12.py <checkout>` | both | Per-platform float -> int64 conversion in shepherd's `certify` (numba) and sdim's native `decode_certify` (`decode_tables.cpp` `to_int64`): shots whose `weight * scale` is NaN, out of int64 range or exactly 2^63, with and without events, on a seeded graph whose certificate is decided by the weight. Prints both backends' flags and numba's `np.int64(np.round(x))`; run it on x86_64 and aarch64 and compare the lines. |
| `probe/gil_switch.py [iterations] [threads:interval...]` | both | The same pure-Python work on 1 or more threads at a given `sys.setswitchinterval`; the reproducer of the slow stress/race jobs (below). |

`tests-ordered.txt` and `shepherd-tests-ordered.txt` list the test files from the slowest to the fastest
(by x86_64 durations), so the longest ones start first. `tests-pure-subset.txt` is the subset run for the
pure wheel.

Example (cp313, as in CI):

```sh
T=benchmarks/xplat/aarch64; ./$T/setup_rootfs.sh
$T/arun.sh /bin/bash $PWD/$T/build_sdim.sh cp313-cp313 $PWD /tmp/sdim-arm64/work/out-cp313
$T/arun.sh /bin/bash $PWD/$T/mkvenv.sh cp313-cp313 /tmp/sdim-arm64/work/out-cp313/wheelhouse/*.whl /tmp/sdim-arm64/v313n $PWD
AWD=$PWD AENV=SDIM_REQUIRE_NATIVE=1 $T/arun.sh /tmp/sdim-arm64/v313n/bin/python -P -c "import sdim._backend as b; print(b.report())"
QS=2 $T/run_fp.sh /tmp/sdim-arm64/v313n $PWD /tmp/fp 1 numba   # warm numba's cache first
XENV=NUMBA_NUM_THREADS=4 $T/run_fp.sh /tmp/sdim-arm64/v313n $PWD /tmp/fp 18 neon numba scalar
```

proot exits with the status of the last process to end, not of the command it started (a child that outlives a
failed main process makes it exit 0). So the runners take a run's status from what it printed (`results.sh`):
pytest's summary line, where failed tests, errors and "no tests ran" are failures (except for a single file that
holds no tests, such as tests/test_dem_sampler.py, which passes), and the "check against" line of
`fingerprints.py`, where changed, missing or new keys are. A run without that line is a failure too.

`$HOME` must be passed by the path that proot binds (no `readlink -f` when it is a symlink, as on Perlmutter).

Emulation is roughly 20-36x slower than native (pytest files, fingerprints; numba's first compile more). The native
extension takes about 9 minutes to build with 16-24 jobs, so the runs are parallelized across processes.

Code that runs several Python threads at a tiny GIL switch interval is the exception: `stress_cache.py`, the race
job's shepherd tests and a few sdim tests call `sys.setswitchinterval(1e-6)` with 8 threads. Under proot every GIL
handoff's futex and timed wait becomes ptrace round trips (with or without proot's seccomp mode; `arun.sh` passes an
empty `PROOT_NO_SECCOMP`, which proot treats as set), and the handoffs thrash: `probe/gil_switch.py 20000 8:1e-6`
takes 2 ms on x86_64, 0.097 s under bare `qemu-aarch64 -L <rootfs>` and more than 300 s under `arun.sh`; at 1e-4 s or
with 2 threads it is ~20-50x like everything else. Such jobs finish, slowly (b11 `stress:native`: 3-4 s on x86_64,
328 s to more than 80 min under proot), so run them with `BARE=1` (`brun.sh`): 17-18 s for the same jobs, and a race
job's pytest run 47-49 s instead of 987-2285 s.

On a shared Slurm allocation, every `srun --overlap -c N` step gets a cpuset starting at CPU 0 (`-c 12` gives
`0-5,128-133`), so steps started this way pile onto the same cores and each emulated process gets a fraction of
one. Start the step with `-c 256` and pin the work to cores nobody else uses, e.g.
`srun --jobid=<job> --overlap -n1 -c 256 taskset -c 64-127 benchmarks/xplat/aarch64/run_fp.sh ...`.
