# t31 (82edc39) on Linux aarch64 (emulated): results

Candidate: dist/t31 = 82edc39 (snapshot 04:37 PST), loop V's **final native head** ("b23 = t31 if clean; fallback
t30"): b22 4b5a339 (= t27's wheels, RESULTS-t27.md) + review-startup df830a5 (t29 76836bf) + review-py-core 193837f,
pyver db5e31b and review-native-core e2133ce (t30 9779911) + dem-speed 3d4f0fa (t31). Same setup as the other results
files in this directory: static `qemu-aarch64 -cpu neoverse-n2` + static proot + the
`quay.io/pypa/manylinux_2_28_aarch64` rootfs, one Perlmutter compute node pinned to CPUs 64-127. Times are PST on
2026-12-15. Nothing here ran on GitHub Actions.

t27 -> t31 changes 15 files: `native/src/frame_events.cpp` (e2133ce: column offsets as uint64 differences, the bound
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
| neoverse-n2 (SVE2-128) | 0 of 4872 differ (84 s) | 0 of 4872 differ (73 s) | running |

The warm-cache precompiles took 133.6 s (native venv) and 170.2 s (pure venv), against 755 s and 1511 s from an
empty cache for t27; the native stage started at 04:54:23, the numba stage at 04:55:08.

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

Running: neon q=2, 3, 5; scalar q=2; numba q=2.

## Tests (`python -P -m pytest --import-mode=append`, one process per file)

Running: q-t31n (native: stress, race, the six files t29-t31 touch or that test the fork locks, and the 21 DEM files on
the walk/sampler paths) and q-t31p (numba: stress, race, lazy_imports, jit_modes, circuit_bulk, dem_robustness,
frame_cache_threads, fork_resolution, dem_fired, dem_sampler_compiled).

## Proven / not proven

Running.
