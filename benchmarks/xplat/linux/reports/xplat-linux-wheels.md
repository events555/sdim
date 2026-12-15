FINAL-HEAD t32 linux-wheels: newest and slim fail only the optional PyMatching import; 194afcf rechecks and floors pass 833185b

# Final head t32

Linux x86_64, source `833185b25b4eae6433a874210be48f93bd2dcfd2`.
Verified the commit and all three trial SHA256SUMS before extraction. These are local
replays, not hosted jobs. Counts are passed / failed / skipped. Minutes include the
job's package installs but not preparing the base image.

| Workflow / job | Result | Counts | Minutes |
|---|---|---:|---:|
| wheels / pure | PASS | 2 strict distribution checks | 0.27 |
| tests / wheel, build and metadata steps | PASS | 2 strict distribution checks | 2.10 |
| tests / test, 3.13 newest, original | FAIL | 6201 / 1 / 40 | 27.10 |
| 3.13 newest, 194afcf, affected file only | PASS | 12 / 0 / 0 | 3.82 |
| 3.13 newest, separate editable shepherd + fingerprint continuation | PASS | 1726 AVX2, 1726 numba, 994 scalar, 994 SSE2 equal; zero changed, missing or new | 15.58 (18.72 with reinstall) |
| tests / test, 3.11 floors, 194afcf | PASS | 6237 / 0 / 5 | 35.28 |
| wheels / source, 3.13 native then numba | PASS | 216 / 0 / 38; 174 / 0 / 80 | 3.30 |
| wheels / no-compiler, original | FAIL | 5710 / 1 / 531 | 26.25 |
| no-compiler, 194afcf affected file then editable steps | PASS | 12 / 0 / 0; 162 / 0 / 80 | 3.42 |

## Test-only failure

`tests/test_lazy_imports.py:253`, `test_native_pymatching_decoding_does_not_initialize_numba`:
the child interpreter imports the PyMatching decoders before checking for the optional
dependency. `pip install -e . pytest stim` does not install it. The exception was
`ModuleNotFoundError: No module named 'pymatching'`, then the decoder's `ImportError`.
This is a test-tree issue. `194afcf` guards just those imports with
`importlib.util.find_spec('pymatching')`. No need to add the extra to the test matrix.

Replaced only that file in the temporary checkout for the recheck and floors.
The 3.13 recheck was not a second full suite. The original failing job stopped before
the shepherd install and fingerprints. The floors job pins numpy 1.23.2, sympy 1.9,
cirq-core 1.0 and numba 0.59 from `pyproject.toml`, then installs the editable project
without dependencies; the workflow does not request fingerprints on floors.

`python:3.13-slim` had none of cc, c++, gcc, g++, clang or clang++. The regular
install took 56 seconds and selected numba. The installed suite had the same single
failure as 3.13 newest. After the file-only recheck in the same environment, the
remaining editable install (11 seconds), checkout-path and numba assertions, and
editable tests passed. Neither original failure is counted as a pass.

The two jobs used the push-event command excluding tomography, each collecting
6,242 tests. The separate `tests.yml` shepherd matrix and installed-wheel pytest
step were not run in the remaining time. The wheel build and metadata results above
do not stand in for those tests.

## Distribution contents

Both builds gave the same sdist. It contains the 80 release inputs from `sdim/`,
`native/` (26 C++ units), README, LICENSE and pyproject, byte for byte, plus generated
PKG-INFO. The exclusion rules intentionally leave tests, fixtures, benchmarks and
shepherd in the checkout. The installed-wheel tests need that checkout; an sdist is
not a standalone test kit. The package's COMPOSITE.md, README, native sources,
CMakeLists and pyproject read by tests are present. Only the native wheel has a
compiled extension. Both long descriptions match the 87,879-byte Markdown README
apart from any terminal whitespace. `readme_renderer.markdown` produced 167,525 HTML
characters including the heading, in addition to the strict Twine checks.

| Artifact | SHA256 |
|---|---|
| trial repo.tar.gz | `07b2e16b47254b9ce1494f74c17a9ebdeb5a0191db29e27bd643034c7be6ec14` |
| sdim-1.4.0.tar.gz | `d72adaf828687d9b6312c60fc4ffcd20530d0d7ac40636f600b10593698a3b88` |
| sdim-1.4.0-py3-none-any.whl | `bf8252dfec007f082f74be9dc2f4e35909c13500c6b6bc2de47c3ea55680fcd2` |
| sdim-1.4.0-cp313-cp313-linux_x86_64.whl | `d11f8017a328675a9ee1bbd0ba4316956ecd105afba45be29f8bf0f1132c69c7` |

## Reproduction scope

Ran the selected `run:` bodies from the snapshot's workflows in proot on AMD EPYC
7713. Ubuntu 26.04.1, GCC 15.2, CPython 3.13.18 from the setup-python distribution,
3.11.17 from uv's standalone distribution for floors. Fresh sources and environment
per replay, six compiler jobs, one thread each for numba, OpenBLAS and OpenMP.
`SDIM_REQUIRE_NATIVE=1` where required. Push-event selection: no dispatch-only
tomography. The Ubuntu `linux_x86_64` wheel tests the local compiler and sdist,
not the manylinux release build. No uploads or Actions runs.

FINAL-HEAD t32 linux-wheels: newest and slim fail only the optional import; 194afcf rechecks, floors, source, pure and all fingerprint modes pass 833185b
