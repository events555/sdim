"""
Measured version of tests/test_jit_modes.py::test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory:
runs the test itself with subprocess.run's 600 s timeout removed, printing each step's wall time and return code.

    python -P probe10.py <checkout>        (SDIM_NO_NATIVE=1 for the numba job's setting)
"""
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "tests"))
import test_jit_modes as t  # noqa: E402

_run = subprocess.run


def run(command, **kwargs):
    kwargs.pop("timeout", None)
    start = time.perf_counter()
    result = _run(command, **kwargs)
    print(f"{' '.join(map(str, command[1:]))[:90]!r}: rc={result.returncode} "
          f"{time.perf_counter() - start:.1f} s", flush=True)
    if result.returncode:
        print(result.stdout[-2000:], result.stderr[-2000:], flush=True)
    return result


subprocess.run = run
with tempfile.TemporaryDirectory() as d:
    start = time.perf_counter()
    t.test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory(pathlib.Path(d))
    print(f"test body passed without the timeout, {time.perf_counter() - start:.1f} s", flush=True)
