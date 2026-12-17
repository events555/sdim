# t31 (462ab47) on Linux aarch64 (emulated): results

Candidate: dist/t31 = 462ab47 (snapshot 04:37 PST), loop V's **final native head** ("b23 = t31 if clean; fallback
t30"): b22 838ae30 (= t27's wheels, RESULTS-t27.md) + review-startup 300e528 (t29 730c143) + review-py-core 82731d3,
pyver 112b54b and review-native-core 2a6d3c5 (t30 fc8aef6) + dem-speed 9afd74a (t31). Same setup as the other results
files in this directory: static `qemu-aarch64 -cpu neoverse-n2` + static proot + the
`quay.io/pypa/manylinux_2_28_aarch64` rootfs, one Perlmutter compute node pinned to CPUs 64-127. Times are PST on
2026-12-15. Nothing here ran on GitHub Actions.

t27 -> t31 changes 15 files: `native/src/frame_events.cpp` (2a6d3c5: column offsets as uint64 differences, the bound
checked as `e3 > n_cols - start`; integer), `native/src/dem_sampler.cpp`, `dem_walk.cpp`, `dem_walk.hpp` (dem-speed:
nanobind views replaced by plain `Span`/`Rows`/`Pack` structs, `SDIM_WALK_ALIGN` (64-byte alignment) on the lane
walks, the q=2 one-block walk flips the output bytes in place, pmax classes compared by class index instead of a
`memcmp` of doubles, the cost sum calls `pairwise_sum` directly (the old `numpy_sum` wrapped it), a 32-byte
`kCopySpill` copy into padded buffers, a growable `fill_flips` buffer), `sdim/_lazy_jit.py`, `sdim/circuit.py` and
`sdim/program.py` (fork-safe locks), four test files (test_native, test_circuit_bulk, test_dem_robustness,
test_lazy_imports), `pyproject.toml` (b22's `sdist.exclude` of `/PKG-INFO` and `/sdim/_native.*`; the
`[tool.cibuildwheel]` table is unchanged), `.github/scripts/bump_version.sh`, README and CHANGELOG.
`native/CMakeLists.txt` is unchanged: all three changed sources (`dem_walk.cpp`, `dem_sampler.cpp`,
`frame_events.cpp`) stay on its `-ffp-contract=off` list (line 146), with no `-march` (baseline armv8-a).

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `b25e458f5420` | build 563 s (native 543, auditwheel 5, pure 8), 04:41-04:51; `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `0a00503080e8` | every file identical to x86_64's t31 pure wheel |

`objdump -d` of the t31 `_native`: 453,292 instructions (t27 464,116; dem-speed's spans replace nanobind view
templates); fmadd/fmsub/fnmadd/fnmsub/fmla/fmls **0**; fmul 1300, fadd 1970, fsub 2672, fdiv 1146 (t27: 1299, 1959,
2656, 1146); the only libm import is `log` (2 call sites, as in t27); no `__*tf3` soft-float call (128-bit
`long double`) in t27 or t31. `fp_seq.py` t27 -> t31: 14,012 -> 14,062 floating-point instructions, 39 blocks differ in
address order (2,039 -> 2,089 instructions): the rewritten walk and sampler. Unlike t26 -> t27 these are real code
changes, so the instruction comparison cannot show equal results; the result comparisons below do.

Test venvs: copies of t27's (same pinned dependencies, same numba cache) with the t31 wheels' differing members
rewritten (`wheel_overlay.py`: native wheel 45 members, 6 rewritten: `_lazy_jit.py`, `_native...so`, `circuit.py`,
`program.py`, METADATA, RECORD; pure wheel 44 members, 5 rewritten; every member's sha256 equal to the wheel's
afterwards), then `python -m sdim.precompile`. shepherd is identical in t27 and t31.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

x86_64 t31 (.so 72a139468bda = the wheel's): scalar = sse2 = avx2 = numba = b12 x86 scalar (0 of 4872 differ), so
dem-speed leaves every digest case (including the 60 `dem` cases, q in 2, 3, 5, 7, 65537, 2147483629) unchanged on
x86_64.

| emulated CPU | native neon | native scalar | numba |
| --- | --- | --- | --- |
| neoverse-n2 (SVE2-128) | 0 of 4872 differ (84 s) | 0 of 4872 differ (73 s) | 0 of 4872 differ (133 s) |
| neoverse-n1 (no SVE) | 0 of 4872 differ (374 s) | - | - |
| a64fx (SVE-512) | 0 of 4872 differ (529 s) | - | - |

n1 and a64fx ran neon only (`run_digests.sh` with `CPUS="neoverse-n1 a64fx" MODES=neon`, 04:57-05:06). The native
code picks NEON at run time and has no SVE path, but NumPy and numba/LLVM dispatch on the CPU's features, so these
check that a CPU without SVE, or with 512-bit SVE, changes nothing. For t26, scalar on both and numba on n1 were also
clean, and numba on a64fx was clean for b18 (RESULTS-t26.md, RESULTS-b18.md).

The warm-cache precompiles took 133.6 s (native venv) and 170.2 s (pure venv), against 755 s and 1511 s from an
empty cache for t27; the native stage started at 04:54:23, the numba stage at 04:55:08.

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

Native neon q=2, 3, 5 and scalar q=2 from 04:54:43, numba q=2 from 04:55:28, the rest from 04:59:36 (queue
`t31-fpq-x`), XLIBM neon and numba after each clean run. `benchmarks/fingerprints.json` is the same file in t27 and
t31. Every finished run: `0 changed, 0 missing, 0 new` (262 keys equal at q=2, 244 at every other q).

| mode | q=2 | q=3 | q=5 | q=7 | q=65537 | q=1000003 | q=2147483629 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native neon | 134 s | 105 s | 258 s | running | running | 101 s | 114 s |
| native scalar | 134 s | 104 s | - | - | - | - | 114 s |
| numba | 491 s | 302 s | 263 s | running | running | 250 s | 260 s |

q=7 and q=65537 (neon and numba) started at 04:59:36-05:00:36; at t26's 2747-3038 s they end at about 05:50, after this
file was committed, so their result is in `reports/xplat-arm64.md`. t26's q=7 and q=65537 are clean in every mode
(RESULTS-t26.md).

XLIBM (libm results moved by one ulp, `LD_PRELOAD=libperturb.so`, modes 1 and 2, each run in a copy of the venv made
after its clean run): neon and numba at q=2, 3, 5, 1000003, 2147483629, both modes: **20 of 20 runs `0 changed`**
(101-267 s each); the numba cache file count is the same before and after the runs of every mode and q (503-598
files), so nothing was compiled under the shim.

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Queues q-t31n (29 native jobs: stress, race, the six files t29-t31 change or that test the fork locks, and the 21 DEM
files on the walk/sampler paths) and q-t31p (10 numba jobs: stress, race, lazy_imports, jit_modes, circuit_bulk,
dem_robustness, frame_cache_threads, fork_resolution, dem_fired, dem_sampler_compiled) from 04:54, compared file by
file with the x86_64 t31 sweep (val/t31, `compare_tests.py`) after both queues finished (T31-DONE 05:19:54, wall
1675 s; all 29 native and 10 numba jobs):

| run | files | aarch64 passed / failed / skipped | x86_64, same files |
| --- | --- | --- | --- |
| native tests/ | 21 | 2067 / 1 / 42 | 2074 / 0 / 36 |
| native shepherd/tests | 6 | 227 / 1 / 2 | 228 / 0 / 2 |
| numba tests/ | 8 | 678 / 2 / 1 | 680 / 0 / 1 |
| stress, race | 2 + 2 | all rc=0; stress 320 checks, 0 mismatches, 0 errors; race 6 passed per mode | - |

Every difference is a known one: `test_dem_fired` replay_of_one_shot (native and numba), shepherd `test_edges`
[lines-65537] and numba `test_jit_modes` read_only_install (its `python -m sdim.precompile --dimensions 5
--processes 1` subprocess hits the test's 600 s `subprocess.TimeoutExpired` under emulation) from the timing list (as
on t26 and t27), and the 6 stim-only skips of `test_dem_table_sampler`. `test_lazy_imports.py` passes in the pinned
venvs (12 passed, PyMatching installed).

## t32 (76749b0): pure-Python delta, tested as an overlay

t32 = t31 + wp7-audit 404a68e + wp7-startup f1af817 + wp7-docs-check 386ac44 (loop V's 13:00Z entry). `git diff
462ab47 76749b0` changes no native, CMake or `.github` file. The only installed module that differs is
`sdim/dem_legacy.py` (+14/-5: the new `_as_index` accepts `np.bool_` targets and uses `operator.index` otherwise; no
numba); the rest is `tests/test_audit_restored.py` (+18, one new test) and docs. So t32 ran on copies of the t31 venvs
with `dem_legacy.py` replaced by t32's (`.t32ov.sh` in this directory: written as a new file and moved over the old
one; every other `sdim/*.py` file compared equal to t32's), from the t32 checkout, queue q-t32 from 05:04:

| file | native (aarch64 / x86_64 val/t32) | numba (aarch64 / x86_64 val/t32) |
| --- | --- | --- |
| test_api_hygiene | 137 passed, 4 skipped / the same | 137 passed, 4 skipped / the same |
| test_dem_compact | 80 passed, 1 skipped / 81 passed | 80 passed, 1 skipped / 81 passed |
| test_audit_restored | 36 passed (731 s) / 36 passed | 36 passed (988 s) / 36 passed |

The `test_dem_compact` skip is its `importorskip("stim")` (no stim cp313 aarch64 wheel). All six jobs rc=0 (T32-DONE at
05:20); the new `test_legacy_dem_takes_numpy_bool_targets_as_at_daa2041` passes in both modes.

## Proven / not proven

Proven for t31 462ab47 (loop V's final native head) on emulated aarch64 (qemu neoverse-n2, manylinux_2_28 rootfs, GCC
14 toolset): the wheel builds with `SDIM_REQUIRE_NATIVE=1` and passes auditwheel; its code has no fused multiply-add
instruction; native neon, native scalar and numba give the x86_64 bits on all 4872 ISA digest cases (5 of 5 runs;
neon on neoverse-n2, neoverse-n1 and a64fx) and on every fingerprint key finished (13 of 17 clean runs at 05:16, plus
20 of 20 XLIBM runs, all 0 changed); the test files run pass as on x86_64 apart from the stim-only skips and the known
wall-clock bounds; stress and race are clean. For t32, `test_api_hygiene`, `test_dem_compact` and
`test_audit_restored` (with the new test) pass with t32's `dem_legacy.py` in both modes as on x86_64 (apart from the
stim skip). Not proven here: q=7 and q=65537 on t31 (running; see the report), the files outside the
t31 queues on t31 itself (they ran clean on t26, and the t27 queue on t27; t27 and t31 share every pure module except
`_lazy_jit.py`, `circuit.py` and `program.py`), and real-silicon behaviour. For that, loop C's hosted quick probe on t31
(run 49543237743, read from COORDINATION.md, not re-run here) reports Linux aarch64 (GCC 13.3.0, neon) PASS:
fingerprints 0 of 1274 keys changed in 3 modes, 1915 passed / 0 failed.
