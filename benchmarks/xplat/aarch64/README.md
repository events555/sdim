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
| `probe/run_probe.sh <out>` | host | Timing reproducer. Runs `FILES` (from `SUB`) with `probe/perfprobe.py` on x86_64 natively, on the same x86_64 venv under `qemu-x86_64` (twice, so numba's cache is warm for the second run), and on aarch64 under `qemu-aarch64`. It records every `perf_counter`/`process_time` interval the tests measure. A `python-qemu` wrapper set as argv[0] keeps subprocesses emulated too. |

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
