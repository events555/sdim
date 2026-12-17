# Linux x86_64 wheels as the GitHub pipeline builds them (no GitHub Actions)

These scripts rerun, on a Linux x86_64 host without root, docker or emulation, every job of
`.github/workflows/wheels.yml` that runs on Linux x86_64:

- `binary` on `ubuntu-latest`: cibuildwheel v4.4.0 builds cp311-cp314 in the image it pins,
  `quay.io/pypa/manylinux_2_28_x86_64@sha256:0f9ea13290d1f6b5c77cffbade29e127b0b1905a240afa4d79a18f5276c1a08d`,
  repairs them with auditwheel and runs `[tool.cibuildwheel]`'s test-command (with the cp313 override:
  fingerprints in every mode and the test suite);
- `pure`, `source` (its `ubuntu-latest` entry) and `no-compiler` (container `python:3.13-slim`), with
  their `run:` steps taken unchanged from the workflow.

They were written on NERSC Perlmutter login nodes (SLES 15, AMD EPYC 7713) for WP7. The containers are
image rootfs trees fetched with the registry HTTP API and entered with a static `proot` (v5.5.0), natively.
Downloads go to `$XDL` (default `/pscratch/sd/s/sohan100/sdim-xplat-linux/dl`, about 700 MB); everything
else to node-local `$XBASE` (default `/tmp/sdim-xlinux`, about 2 GB per container). `proot` is
`$XDL/bin/proot` (sha256 `db185300…ec0`, the static v5.5.0 build also used by `../aarch64`).

| script | does |
| --- | --- |
| `fetch_image.py <image[:tag\|@digest]> <dir>` | Fetches an image's linux/amd64 manifest, config and layers from its registry (quay.io, Docker Hub), checks every sha256, writes `layers.txt`. |
| `setup_rootfs.sh <image dir> [dest]` | Applies the layers (OCI whiteouts) into `$XBASE/img/<image>/rootfs` and writes the image's ENV to `rootfs.env`. 55 s for manylinux (1.7 GB), 4 s for python:3.13-slim. |
| `setup_runner.sh` | Makes the stand-in for `ubuntu-latest` (= ubuntu-26.04) from `ubuntu:26.04`: build-essential, CMake 4.5.1 and Ninja 1.13.2 in /usr/local/bin, CPython 3.13.18 of actions/python-versions in /opt/hostedtoolcache and setup-python's variables. |
| `xrun.sh <rootfs> cmd...` | Runs a command in a rootfs: `env -i`, the image's ENV, `HOME=/root`, thread variables 1, host /dev /proc /sys and DNS files bound. `XENV` adds variables, `XBIND` proot options, `XWD` the working directory. |
| `mkcontainer.sh <name> <repo.tar.gz\|dir>` | Copies the manylinux rootfs to `$XBASE/c/<name>/rootfs`, the project to `/project`, cibuildwheel's constraints files and `test_fail.py` to `/cibw`. |
| `cibw_config.py <pyproject> <identifier> <option>` | Resolves one `[tool.cibuildwheel]` option for an identifier (linux table, overrides, inherit), as cibuildwheel's options.py. |
| `cibw_options_check.py <checkout>` | Checks `cibw_config.py` against cibuildwheel 4.4.0's own `compute_options` (needs cibuildwheel installed; builds nothing): test-command, test-requires, environment and test-environment per identifier; prints the selected identifiers, the pinned image, the repair command and whether the audit step applies. Exit 1 on any difference. |
| `cibw_inner.sh` (in the container, via `cibw.sh <name> <step> <identifier> ...`) | The steps of cibuildwheel's `platforms/linux.py`: `build` (python -m build + auditwheel repair -> `/output`), `testvenv` (virtualenv from the constraints, the wheel with its dependencies, test-requires), `test <id> [items]` (the test-command joined by ` && `, in `test_cwd`), `chunk <id> <item> <i/n>` (one pytest item split with `plug/chunkplug.py`), `pinnedvenv`, `run`. |
| `build_all.sh <name> <repo.tar.gz>` | `mkcontainer.sh` then `build` for the four identifiers; `summary.txt` with times, sha256 and sizes. `SOURCE_DATE_EPOCH` is passed in when set (wheels.yml does not set it). `JOBS` (default 16) caps the C++ jobs. |
| `test_wheels.sh <name>` | The test step for each wheel: test venv, a check that sdim and sdim._native come from site-packages, the default test-command (cp311, cp312, cp314), the cp313 override (items 1-2, then items 3 and 4 joined by ` && ` in one process as CI runs them (`FULL=1`, default; `FULL=0`: item 3 alone), and item 4 split in `CHUNKS`, which reorders the tests), and (`EXTRA=1`) the cp313 fingerprint command in the other venvs too. `P` jobs at a time (`jobs.sh`). |
| `host_ref.sh <dist dir> <tag>` | The reference dump: the snapshot's validated host wheel in a venv made as the sweep's `tools/worker.sh` makes it (uv, `requirements-val.txt`, wheel and shepherd `--no-deps`), then the cp313 fingerprint command with `--dump`, from the snapshot's checkout. |
| `run_all.sh <tag> <dist dir>` | All of the above for one snapshot, in the order and process counts used on login15 (see its header); archives each finished container to `$EVID` (mode 700) and deletes it, to keep `/tmp` (tmpfs) small. |
| `inspect_wheels.sh <wheel>...` | Per wheel: size, sha256; per .so: NEEDED, highest GLIBC/GLIBCXX/CXXABI/GCC versions, undefined symbols, build-id; `auditwheel show`. |
| `check_installed.py <checkout> <wheel>` | Inside a native test venv: require the native backend, check the package and extension paths and byte-compare the installed extension to the wheel. Compare the CMake source list and the public module bindings declared by those sources (nanobind and `PyMethodDef`) with the installed module. Use the same Python ABI for both, including when comparing an sdist install against a wheel. |
| `gha_steps.py <workflow> <job> <dir>` | Writes the `run:` steps of a job unchanged, with the shell GitHub uses for each. |
| `run_job.sh <pure\|source\|no-compiler> <repo.tar.gz> <name>` | Runs those steps in a copy of the right rootfs (workspace `/home/runner/work/sdim/sdim`, or `/__w/sdim/sdim` with `HOME=/github/home` for the container job), stopping at the first failing step. |
| `compare_dumps.sh <reference dir> <dir>...` | Compares `fingerprints.py --dump` directories (one readable file per hashed value, floats as `float.hex`) file by file. |
| `pinned_sweep.sh <name> <id>` | The validation sweep's pytest jobs for one wheel: a venv with the sweep's pins (`requirements-val.txt`, stim included), one process per file of `tests/` and `shepherd/tests/`, run as the sweep's `tools/worker.sh` runs them (`MODE` native or numba, `P` jobs at once). |
| `compare_sweep.py <log dir> <sweep results dir> [mode]` | Compares those per-file results with the sweep's: files whose counts differ, totals. |
| `zipdiff.py <a.whl> <b.whl>` | Compares two wheels member by member (contents, timestamps, modes, order). |
| `cc_peak_rss.sh <out> [seconds] [interval]` | Samples the peak RSS (VmHWM) of every `cc1plus` of the user, per compiler and source file, and per compiler the largest sum at one time; run it next to a build with `CMAKE_BUILD_PARALLEL_LEVEL=6` (ninja's default on the 4-vCPU runner) to compare with the runner's 16 GB. Stops when `<out>.stop` exists. |
| `ovf_probe.py`, `ovf_probe2.py` | Reproduce the order dependence of `test_shot_counts_beyond_int64_raise_as_without_the_extension` (report, defect D1; b12a only: b12 replaced that test with fresh-process tests). |

## Running it

```sh
S=benchmarks/xplat/linux
python3 $S/fetch_image.py quay.io/pypa/manylinux_2_28_x86_64@sha256:0f9ea13290d1f6b5c77cffbade29e127b0b1905a240afa4d79a18f5276c1a08d $XDL/manylinux_2_28_x86_64
python3 $S/fetch_image.py python:3.13-slim $XDL/python-3.13-slim
python3 $S/fetch_image.py ubuntu:26.04 $XDL/ubuntu-26.04
# setup-python's CPython: python-3.13.18-linux-26.04-x64.tar.gz from actions/python-versions -> $XDL/setup-python/
$S/setup_rootfs.sh manylinux_2_28_x86_64; $S/setup_rootfs.sh python-3.13-slim; $S/setup_runner.sh
# cibuildwheel's resources (constraints, test_fail.py) and --print-build-identifiers:
python3 -m venv $XBASE/hostvenv-cibw && $XBASE/hostvenv-cibw/bin/pip install cibuildwheel==4.4.0
$S/build_all.sh b12a-ci repo.tar.gz             # the four wheels, as on GitHub (no SOURCE_DATE_EPOCH)
P=15 $S/test_wheels.sh b12a-ci                  # their tests
$S/cibw.sh b12a-ci run cp313-manylinux_x86_64 ci sh -c 'python -P /xs/check_installed.py /project /output/*cp313-cp313-*.whl'
$S/run_job.sh pure repo.tar.gz b12a-pure
$S/run_job.sh source repo.tar.gz b12a-source
$S/run_job.sh no-compiler repo.tar.gz b12a-nocc
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) JOBS=5 $S/build_all.sh b12a-r1 repo.tar.gz   # reproducibility:
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) JOBS=5 $S/build_all.sh b12a-r2 repo.tar.gz   # two fresh containers
for v in 311 312 313 314; do python3 $S/zipdiff.py $XBASE/c/b12a-r1/rootfs/output/*cp$v-*.whl $XBASE/c/b12a-r2/rootfs/output/*cp$v-*.whl; done
$XBASE/hostvenv-cibw/bin/python $S/cibw_options_check.py <checkout>   # the options against cibuildwheel's own
$S/compare_dumps.sh $HOST_DUMP $XBASE/c/b12a-ci/rootfs/project/fingerprint-dump*
P=12 $S/pinned_sweep.sh b12a-ci cp312-manylinux_x86_64
python3 $S/compare_sweep.py $XBASE/c/b12a-ci/log/pinned-cp312-native ~/sdim-wp7-val/val/b12a/results native
# or all of it for one snapshot (b12: 23:00-, about 2 h on login15):
$S/run_all.sh b12 ~/sdim-wp7-val/dist/b12
# a later cut that changes nothing a Linux build compiles (b12m = b12 + an MSVC/GNU-asm guard): build it,
# then compare member by member; the same contents and a byte-identical .so carry the earlier results over
$S/build_all.sh b12m-ci ~/sdim-wp7-val/dist/b12m/repo.tar.gz
for v in 311 312 313 314; do python3 $S/zipdiff.py $EVID/b12/b12-ci/output/*cp$v-*.whl $XBASE/c/b12m-ci/rootfs/output/*cp$v-*.whl; done
```

On a compute node the same commands work: set `XBASE` to node-local storage (`/tmp`), keep `XDL` on
pscratch, and run `setup_rootfs.sh`/`setup_runner.sh` once per node. The login-node rules of WP7
(nice 19, at most 16 processes, one thread per process) are built in: `JOBS`, `P` and `CHUNKS` set the
process counts.

Memory: on Perlmutter `/tmp` is a tmpfs, and its pages count (as shmem) against the user's cgroup
(`memory.max` 30 GiB on a login node, `/sys/fs/cgroup/user.slice/user-$(id -u).slice`). A container
is 1.1-2 GB fresh and up to 11 GB with test venvs and sweep results; with about 25 GB of containers in
`/tmp`, `cc1plus` was OOM-killed (`g++: fatal error: Killed signal terminated program cc1plus`, rc 1 in
`summary.txt`). Keep at most a few containers, copy `log/` and `rootfs/output` of finished ones to
pscratch and delete them, and check `memory.current` and `oom_kill` in `memory.events` of that cgroup
before a build. A killed build is an environment failure; re-run that identifier with
`cibw.sh <name> build <id>` in the same container.

Differences from GitHub's runner, all listed in the report: proot instead of docker (no network
sandbox, the real user instead of root), the host's kernel and CPU, ninja capped by
`CMAKE_BUILD_PARALLEL_LEVEL`, `NUMBA_NUM_THREADS=1`, and builds and tests scheduled in parallel
instead of one identifier after the other.

File modes matter for the wheel's bytes (zip entries carry them): every command runs with umask 022
(docker's and the runner's), the image layers are applied with their own modes (`tar -p`), and the
project gets the modes of a git checkout (`chmod -R go-w`: 644 and 755; `git archive` writes 664/775).
