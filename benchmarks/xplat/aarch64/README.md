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

| script | runs on | does |
| --- | --- | --- |
| `setup_rootfs.sh` | host | Unpacks the image layers into `/tmp/sdim-arm64/rootfs` (OCI whiteouts applied) and copies qemu and proot. Takes 30-50 s. |
| `arun.sh cmd...` | host | Runs a command in the emulated rootfs. `AWD` sets the working directory and `AENV` adds environment variables (e.g. `SDIM_NO_NATIVE=1`). `QCPU` picks the CPU model. Thread variables default to 1. |
| `build_sdim.sh <cp313-cp313> <src> <out> [native\|pure\|both]` | guest | Builds with `SDIM_REQUIRE_NATIVE=1 pip wheel` using the pinned build deps, then runs `auditwheel repair` and builds the `SDIM_NO_NATIVE=1` pure wheel. |
| `build_dep.sh <tag> <pymatching\|stim>` | guest | Builds stim 1.16.0 or pymatching 2.4.0 from sdist; neither has an aarch64 wheel on PyPI. |
| `mkvenv.sh <tag> <wheel> <venv> <src>` | guest | Creates a fresh venv with the pinned dependencies (`$REQ`), installs the wheel and shepherd with `--no-deps`, and asserts both import from site-packages. |
| `run_fp.sh <venv> <src> <out> <n> <modes...>` | host | Runs `fingerprints.py --check` in parallel, one process per (mode, q). The modes match `--all-modes`: `neon` (native best), `numba`, and `scalar` at the `--isa-q` values. `QS` overrides the q list and `XENV` adds environment variables. |
| `run_tests.sh <venv> <src> <out> <n> "<env>" files...` | host | Runs one `pytest -p no:cacheprovider --import-mode=append` process per file, `n` at a time, all with `python -P`. |
| `xpy.sh <cp311-cp311\|cp312-cp312\|cp314-cp314> <work>` | host | The CI job of another CPython: builds the native wheel, installs it with its dependencies from PyPI plus pytest in a fresh venv, then runs the backend report and one pytest process over the five test files of the `test-command`. |
| `status.sh` | host | Shows the summaries of all runs on the compute node (`JOBID`) and the login nodes (`HOSTS`). |
| `setup_cand.sh <cand> <checkout> <native wheel> <pure wheel> [base venvs]` | host | Test venvs for a new candidate from those of an earlier one (same pinned deps): copies them, swaps in the candidate's wheels and its shepherd (`--no-deps`), byte-compiles `benchmarks/`, builds the aarch64 `libperturb.so` (XLIBM shim, from the WP7 sweep's `perturb.c`: `XLIBM_C`), fills numba's cache with `python -m sdim.precompile`, and packs it all for the other nodes. |
| `qworker.sh <queue> <n> [src] [native venv] [pure venv]` | host | Claim-and-run worker over a `jobs.txt` shared by several nodes, with the job syntax and result lines of the x86_64 sweep's worker (`t:<native\|numba>:<file>`, `stress`, `sstress`, `race`), so the results compare file by file. `touch <queue>/STOP` stops it. The stress jobs run the WP7 sweep's `stress_cache.py` (`STRESS`). |
| `compare_tests.py <summary or results> <x86 results> tests_\|shepherd_tests_ [--mode]` | host | Per-file pytest counts of an aarch64 run against the x86_64 results of the same files. |
| `isa_digest.py <out.json> [--quick]` | guest | sha256 digests of 4872 seeded cases (axpy, wide frames, detectors, bit-packed, iter, dem, random circuits frame and tableau, 65601-shot big arrays) at sizes that cross every 64-bit word and 128/256/512-bit block tail. Records what LLVM (numba) and NumPy detected on the CPU. |
| `run_digests.sh <native venv> <pure venv> <out> <ref.json>` | host | `isa_digest.py` under several qemu CPU models (`CPUS`: SVE2-128, no SVE (neoverse-n1, `max,sve=off,sme=off`), ARMv8.0, SVE-256, SVE-512) x {neon, scalar, numba}, then `compare_digests.py` against a reference (e.g. x86_64 scalar). |
| `xlibm_after.sh <venv> <src> <clean out> <mode> <q...>` | host | XLIBM fingerprints (libm nudged by one ulp, `LD_PRELOAD` of `libperturb.so`, modes 1 and 2) per q as soon as the clean `run_fp.sh` run of that q has finished, in a copy of the venv whose numba cache that run warmed (nothing compiles under the shim; it counts cache files before and after to show it). At most `MAXP` (60) emulated processes on the node. |
| `compare_digests.py <ref.json> <other.json>...` | host | How many cases differ per file and the first that differs; exit 1 on any difference. |
| `probe/run_probe.sh <out>` | host | Timing reproducer. Runs `FILES` (from `SUB`) with `probe/perfprobe.py` on x86_64 natively, on the same x86_64 venv under `qemu-x86_64` (twice, so numba's cache is warm for the second run), and on aarch64 under `qemu-aarch64`. It records every `perf_counter`/`process_time` interval the tests measure. A `python-qemu` wrapper set as argv[0] keeps subprocesses emulated too. |
| `probe/probe8.py [loaded]` | guest | Minimal reproducer of shepherd's `test_small_first_calls_do_not_make_the_certified_tables` as it runs inside its file (`_LOADED` set): prints `_decode_batch`'s cumulative time against `_AMORTIZE` times the table-build estimate after each call. |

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
failed main process makes it exit 0), so `run_fp.sh` and `run_tests.sh` also require the result line.

`$HOME` must be passed by the path that proot binds (no `readlink -f` when it is a symlink, as on Perlmutter).

Emulation is roughly 10-20x slower than native. The native extension takes about 9 minutes to build
with 16 jobs, so the runs are parallelized across processes.

On a shared Slurm allocation, every `srun --overlap -c N` step gets a cpuset starting at CPU 0 (`-c 12` gives
`0-5,128-133`), so steps started this way pile onto the same cores and each emulated process gets a fraction of
one. Start the step with `-c 256` and pin the work to cores nobody else uses, e.g.
`srun --jobid=<job> --overlap -n1 -c 256 taskset -c 64-127 benchmarks/xplat/aarch64/run_fp.sh ...`.
