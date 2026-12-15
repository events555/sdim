# Python x dependency matrix (Linux x86_64)

One command runs a candidate snapshot over every supported CPython, with the newest and the oldest
installable dependencies, in every backend mode, and writes a report that classifies every failure.

```
benchmarks/xplat/pymatrix/matrix.sh CAND_DIR -n NAME -H "login13:20 login27:20 login28:20" -t 180 -o report.md
```

`CAND_DIR` is a candidate snapshot: `COMMIT`, `repo.tar.gz` (`git archive` of COMMIT), `SHA256SUMS`, and
`wheels/native/*.whl` (the native wheel of at least one Python) plus `wheels/pure/*.whl`.

| option | default | meaning |
|---|---|---|
| `-n NAME` | basename of CAND_DIR | run directory `$MATRIX_ROOT/NAME` |
| `-H "host:workers[:big] ..."` | - | hosts reached by `ssh -o BatchMode=yes`, sharing `$HOME`; `big` workers (default a third) also take the fingerprint jobs (several GiB each) |
| `-p "3.11 3.12 3.13 3.14"` | all four | CPython versions (uv-managed interpreters in `$MATRIX_PYTHONS`) |
| `-d "new old"` | both | dependency sets: `new` = newest wheels today, `old` = uv `lowest-direct` (the oldest release of every direct dependency that has a wheel for that Python) |
| `-f "3.13t 3.14t"` | both | free-threaded interpreters for the informational import smoke |
| `-t MIN` | 240 | deadline; then no new claims, running jobs get 30 more minutes, missing jobs are reported as not run |
| `-R CELL` | py312-new | reference cell for the differences section |
| `-o FILE` | - | copy of the report |
| `-w "CELL ..."` | - | cells whose hosts first fill numba's cache with `python -m sdim.precompile` (2 processes per venv) before running their jobs; for a numba with slow cold compiles (F2: numba < 0.59, where every test process would otherwise compile cold, about 10 min and up to 3.8 GB) |
| `-x` / `-r` | - | prepare only (checksums, interpreters, wheels, locks, job lists) / report only |

Every step skips the outputs that already exist, so the same command resumes a run.

## What runs

1. `sha256sum -c SHA256SUMS`; the archive's commit must equal `COMMIT`.
2. Interpreters: `uv python install` into `$MATRIX_PYTHONS`.
3. Native wheels for the Pythons the candidate has none for. They are built from the archive like the
   candidate (`uv build`, `SDIM_REQUIRE_NATIVE=1`, `SOURCE_DATE_EPOCH` = commit time, read from the
   archive's mtimes, `build-constraints.txt`), with GCC 14 from `/opt/cray/pe/gcc-native/14` when present. The sdist is built too. `builds.txt` counts
   compiler warnings.
4. One lock per cell `pyXY-new` / `pyXY-old` (`uv pip compile --only-binary :all:`, the candidate's
   dependencies and `test-deps.in`; for `old`, the direct dependencies are pinned to their lowest-direct
   versions first).
5. About 294 jobs per cell (`mjobs.py`; the test files are read from the candidate, so new files are
   covered):
   - `t:native:FILE` and `t:numba:FILE` for every `tests/` and `shepherd/tests/` file;
   - `cibw:pure` and `cibw:nonative`: the cibuildwheel test command, pure wheel without any variable,
     and native wheel with `SDIM_NO_NATIVE=1`;
   - one fingerprint run in each of those two modes;
   - `stress` and `sstress` (shared Programs, circuits mutated in place), each with seeds 1234, 7, 99;
   - `race`: 5 rounds of the shepherd thread tests;
   - `pc`: `python -m sdim.precompile` on a cold cache;
   - fingerprints `--check` at q = 2, 3, 5, 7, 65537, 1000003, 2147483629:
     - native avx2 and numba at every q, sse2 and scalar at 2, 3, 65537, 2147483629;
     - then, after a barrier, XLIBM modes 1 and 2 (`LD_PRELOAD` libm perturbation) for native avx2 and numba.
   - The packaging cell `pkg`:
     - `pip install` of the sdist on every Python (compiles through scikit-build-core and nanobind), then the
       cibuildwheel tests;
     - `twine check` of the sdist and of all wheels;
     - free-threaded smoke.
6. `mworker.sh` on every host:
   - claims jobs with atomic `mkdir`, in cell order (packaging, reference, other `new`, `old`), longest
     first (`timings-b10.txt`);
   - sets up each cell's two venvs lazily in `/tmp/sdim-matrix-$USER/NAME/CELL`, compiles the bytecode
     before any XLIBM job, and removes the venvs once the cell is done;
   - claims nothing while the user's memory cgroup is above `MEMCAP_GB` (default 24; login nodes give
     each user one 30 GiB cgroup for all processes and `/tmp` files).
7. `mreport.py` writes the report:
   - versions per cell;
   - pytest counts per mode;
   - fingerprint, stress and race summaries;
   - differences from the reference cell, file by file, with skip reasons;
   - packaging;
   - jobs not run;
   - log hygiene (Traceback, FAILED or NumbaWarning in a passing job).

## Modes

| mode | venv | variable | what it exercises |
|---|---|---|---|
| native | native wheel | `SDIM_REQUIRE_NATIVE=1` | the C++ extension (import fails loudly without it) |
| numba | pure wheel | `SDIM_NO_NATIVE=1` | the numba kernels |
| pure | pure wheel | none | the documented fallback when no extension exists |
| nonative | native wheel | `SDIM_NO_NATIVE=1` | the switch-off of an installed extension |

## Failure classification

Every job with rc != 0, and every failed test, is classified with `mreport.py`'s registry:

- `KNOWN`: test-id pattern, version condition, optional log pattern;
- `SKIP_KNOWN`: expected skip reasons.

Classes are *product bug*, *test bug*, *dependency version*, *environment* (OOM kill, SIGTERM, timeout),
*expected* (`tests/test_dem_sampler.py` has no tests, rc=5), and *UNCLASSIFIED*. Every UNCLASSIFIED entry
needs a root cause and, once one is known, a registry entry.

Findings in the registry (see reports/b10-pymatrix.md, b11-pymatrix.md, b12a-pymatrix.md and b12m-pymatrix.md):

| id | condition | class | fix |
|---|---|---|---|
| F1 | numpy < 2 | test bug | 011c16e |
| F2 | numba < 0.59 | dependency version: about 10x slower cold compile and 1.8 GB; tests/test_jit_modes.py child processes exceed timeout=600 | e04e573 (`numba>=0.59`) |
| F3 | numpy < 2.3 | product bug, last bit of the thread-count cost only | 45c841e |
| F5 | numpy < 1.24 | test bug | d03a1bc |
| T1 | Python >= 3.14 | flaky test: `test_bytecode_scan_is_a_small_part_of_the_symbolic_call` asserts a CPU-time ratio < 0.4 that is 0.33-0.36 on 3.14 (0.24 on 3.12); one unreproduced outlier in b11 and one in b12m, both SDIM_NO_NATIVE=1 (reports/b11-pymatrix.md, b12m-pymatrix.md) | none yet |
| C | Python < 3.12 | test bug: `tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds` timed the compile with the cyclic collector running, which `from_circuit` pauses (`sdim.dem._gc_paused`); on 3.11 the collections add a step between 600 and 1200 rounds, so the 600/2400 ratio is 7.4-11 against the bound 9 (reports/b12m-pymatrix.md) | 252b6ff |
| A | cirq-core >= 1.8 | dependency version + thin test tolerance: cirq-core 1.8 no longer renormalizes the final state, so the complex64 reference of `tests/test_tomography.py` drifts past its 1.1e-5 bound in about 15% of runs (reports/b12a-pymatrix.md) | 15afa36 (complex128 reference) |
| B | any (cold numba cache) | test bug: `test_matches_gate_loop_at_large_dimension[narrow-*]` timed numba's first compile of the int32 narrow-copy kernels inside its 20 s bound (reports/b12a-pymatrix.md) | 803da9b |

The cell versions are in the report's table, so a condition such as `numpy < 2.3` is checked against what
each cell actually installed.

## Harness notes

- uv's standalone CPython reports `CXX=c++` from its build machine; on the login nodes that is GCC 7.5,
  which cannot compile the extension. `matrix.sh` therefore builds with `/opt/cray/pe/gcc-native/14/bin/g++`
  and `gcc` when they exist; `$BUILD_CXX`/`$BUILD_CC` override them.
- The memory cgroup is shared by every process of the user on a login node, including `/tmp` (tmpfs).
  Venvs hard-link uv's per-host cache to keep that small.
- uv, pip and matplotlib caches go to the host's `/tmp`, not `$HOME`. `$HOME` has a small quota, shared by
  every session; a full quota makes result writes fail.
- `/usr/bin/python3` on the login nodes is 3.6; `mjobs.py` and `mreport.py` run on the matrix's 3.12.
- numba has no free-threaded wheels; the free-threaded smoke reports that and tries the sdist with
  `--no-deps`.

## Re-running part of a run

- A job runs again when its result file and its claim directory are removed
  (`cells/CELL/results/JOB` and `cells/CELL/claims/JOB`, with `/` and `:` in the job replaced by `_` and `__`).
  Then start `mworker.sh MDIR WORKERS BIG` on some hosts (`ssh HOST "cd /tmp && nice -n 19 bash .../mworker.sh MDIR 8 3"`),
  or rerun the `matrix.sh` command.
- A host sets up a cell once: the node-local flag `/tmp/sdim-matrix-$USER/NAME/CELL/ready` gates it, not the
  `cells/CELL/setup/HOST.txt` record. To set a cell up again on a host (for example to prewarm it after
  adding it to `MDIR/PREWARM`), remove that flag while no worker of the run is running there.
- To hold jobs back (for example a cell whose processes need too much memory beside the others), create
  their claim directory with a `host` file reading `reserved`: workers skip claimed jobs. Remove those
  directories to release the jobs. Note that a cell with a barrier waits for every job before it, reserved
  or not, so workers stay up (sleeping) until the reserved jobs are released or the workers are stopped.
- Jobs killed by the harness (rc 143, 137, 124, -9) are reported as *environment* failures and are not
  compared with the reference cell; remove their results to rerun them.
- Edit `mworker.sh` or `matrix.sh` while they run only by writing a new file and renaming it over the old
  one: bash reads a running script incrementally.
