# Release-candidate validation

Scripts that build a candidate commit into wheels and validate the **installed wheel** (not the source
checkout) on Linux x86-64, plus the release checklist they feed ([RELEASE-READINESS.md](RELEASE-READINESS.md)).
They were written for the WP7 integration and run on a shared cluster, so every path is an environment
variable. They need bash, `flock`, GNU coreutils, `uv`, CMake, Ninja and a C++20 compiler (GCC 10 or newer;
an older compiler silently gives a pure-Python wheel unless `SDIM_REQUIRE_NATIVE=1` is set).

| Variable | Default | Meaning |
|---|---|---|
| `SDIM_VAL_ROOT` | `~/sdim-wp7-val` | artifacts: `dist/NAME/` (candidates) and `val/NAME/` (sweeps); put it on storage every worker node can see |
| `SDIM_VAL_SCRATCH` | `/tmp/sdim-val-$USER` | node-local virtual environments and the unpacked sources |
| `SDIM_VAL_PYTHON` | `python3` | interpreter for the environments and the build; it must match the wheel's tag |
| `UV` | `uv` | the uv executable |
| `SDIM_VAL_WORK`, `SDIM_VAL_REPO` | `/tmp/sdim-wp7`, `$SDIM_VAL_WORK/repo` | `mkcand.sh` only: a clone with an `origin` remote |
| `SDIM_VAL_TRAILER` | none | `mkcand.sh` only: a `Co-authored-by:` line for merge commits |
| `SDE_TAR` | required by `worker-sde.sh` | Intel SDE archive (testing tool only, never redistributed) |

## Steps

1. `tools/mkcand.sh merge NAME BASE BRANCH...` creates `wp7-merge-NAME` from `origin/BASE` and merges each
   `origin/BRANCH` with `--no-ff` (`[skip ci]` in the subject), stopping at the first conflict.
   `tools/mkcand.sh build NAME` then builds the native and pure wheels from a clean `git archive` with
   `SOURCE_DATE_EPOCH` set and the build tools pinned in `build-constraints.txt`, and writes
   `dist/NAME/{COMMIT,repo.tar.gz,wheels/native,wheels/pure,SHA256SUMS}`. Rebuilding a commit gives the same SHA256.
2. `tools/mkjobs.py NAME PREV` writes `val/NAME/jobs.txt` from the previous batch: one pytest job per test file of
   the candidate in native and numba mode (`t:native:tests/test_x.py`, `t:numba:shepherd/tests/test_y.py`), the
   fingerprint, stress and race jobs of `PREV`, longest first. A `barrier` line makes the workers wait for every job
   above it. The first batch needs a hand-written list in the same format.
3. `tools/worker.sh NAME NWORKERS 1` on each node (all nodes share `SDIM_VAL_ROOT`). It builds node-local
   environments from `requirements-val.txt` and the wheels, asserts that `sdim` and `shepherd` import from them and
   that the backend is native or pure as intended, then claims jobs with an atomic `mkdir`. Each job runs on one thread.
   Results are one line each in `val/NAME/results/`, full output in `val/NAME/logs/`.
4. `tools/cmp.py NAME PREV` lists failed jobs, pytest counts that differ from `PREV`, fingerprint and stress lines
   that differ, and durations.

| Job | What it runs |
|---|---|
| `t:{native,numba}:FILE` | pytest of one SDIM or Shepherd file with the native extension, or with `SDIM_NO_NATIVE=1` |
| `big:fp:{native,numba}:ISA\|XL\|QS` | `benchmarks/fingerprints.py --check benchmarks/fingerprints.json --q QS`. `ISA` is `avx2`, `sse2`, `scalar` or `none` (`SDIM_NATIVE_ISA`); `XL` is `none`, `1` or `2`: `XLIBM_MODE` with `tools/xlibm/perturb.c` preloaded, which moves libm results by one ulp to show the output does not depend on the libm |
| `stress:*`, `sstress:*` | `tools/stress_cache.py`: threads hammer shared Programs (first calls, cached calls, reads, in-place circuit edits); every seeded result must equal a fresh Program's (`sstress` shares Programs) |
| `race:*` | the decoder thread tests of Shepherd, five times |

`tools/mkjobs-sde.py` and `tools/worker-sde.sh` run the native tests and fingerprints under Intel SDE (`-skx`) so the
AVX-512 paths execute on a CPU without AVX-512. It is 10-15 times slower, so assertions on wall-clock time, memory
limits and timing ratios fail there for that reason alone (7 of them in the b11 sweep); `tools/plug/slowclock.py`
(`SDIM_CLOCK_SCALE`) compresses the clocks for a rerun of such a test.

## What this does not cover

Windows, macOS and Linux aarch64 (see section C of the checklist for what was done by emulation and
cross-compilation), the cibuildwheel matrix in `.github/workflows/wheels.yml`, MSVC, free-threaded Python and musl.
Under load, a few tests that bound wall-clock time can fail; read the log before treating a failure as a regression.
