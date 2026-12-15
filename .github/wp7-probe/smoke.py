"""SMOKE step of .github/workflows/wp7-probe.yml: the installed sdim wheel imports, from
site-packages, with its C++ extension, and every instruction set the extension offers on this CPU
gives the same bytes as numba in one small kernel (sdim._backend.axpy_mod).

Run it with `python -P` from a directory that is not the checkout. Every line it prints starts
with "SMOKE "; the last one is "SMOKE ok" or the reason it failed (exit status 1).
"""
import os
import platform
import subprocess
import sys
import sysconfig
import time


def say(key, value):
    print(f"SMOKE {key}: {value}", flush=True)


def fail(reason):
    print(f"SMOKE FAILED: {reason}", flush=True)
    sys.exit(1)


def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith(("model name", "Model")):
                        return line.split(":", 1)[1].strip()
        return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor()
    except Exception as error:  # informational only
        return f"? ({error})"


def installed(path):
    roots = {os.path.normcase(os.path.realpath(sysconfig.get_paths()[k])) for k in ("purelib", "platlib")}
    path = os.path.normcase(os.path.realpath(path))
    return any(path.startswith(root + os.sep) for root in roots)


say("python", f"{platform.python_version()} {sys.executable} (built by {platform.python_compiler()})")
say("platform", f"{platform.platform()}, machine {platform.machine()}")
say("cpu", cpu_name())
say("runner image", f"{os.environ.get('ImageOS', '?')} {os.environ.get('ImageVersion', '?')}")

start = time.perf_counter()
import numpy as np  # noqa: E402
import sdim  # noqa: E402
import sdim._backend as backend  # noqa: E402
from importlib.metadata import version  # noqa: E402

say("sdim", f"{version('sdim')} from {os.path.dirname(sdim.__file__)}")
if not installed(sdim.__file__):
    fail(f"sdim was imported from {sdim.__file__}, not from site-packages")
native = backend._native()
if native is None:
    fail(f"sdim._backend._native() is None: {backend._native_error}")
say("extension", os.path.basename(native.__file__))
if os.path.dirname(os.path.realpath(native.__file__)) != os.path.dirname(os.path.realpath(sdim.__file__)):
    fail(f"the extension {native.__file__} is not inside the installed package")
say("import seconds", f"{time.perf_counter() - start:.2f}")
say("dispatch", f"best {native.best_isa()}, in use {backend.native_isa()}, "
                f"supported {', '.join(backend.native_supported_isas())}")
say("report", backend.report())

# Every instruction set against numba: residues mod a prime near 2**31, so that c * x needs the
# full 62 bits, and a length that is not a multiple of any vector width.
q, c, n = 2147483629, 1234567891, 1003
rng = np.random.default_rng(7)
x = rng.integers(0, q, n, dtype=np.int64)
y0 = rng.integers(0, q, n, dtype=np.int64)
expected = y0.copy()
backend.axpy_mod(expected, x, c, q, backend="numba")
if not np.array_equal(expected, (y0 + (c % q) * x.astype(object)) % q):
    fail("numba's axpy_mod differs from Python's integers")
for isa in backend.native_supported_isas():
    y = y0.copy()
    backend.axpy_mod(y, x, c, q, backend="native", isa=isa)
    if not np.array_equal(y, expected):
        fail(f"axpy_mod differs from numba with isa {isa}")
say("axpy_mod", f"native = numba for {', '.join(backend.native_supported_isas())}")
print("SMOKE ok", flush=True)
