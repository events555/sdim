"""Import and smoke test of the installed sdim, for comparing a Windows run with Linux line by line.

Prints the platform facts that differ between LP64 Linux and LLP64 Windows (C long, NumPy's default
integer, the preferred encoding), the backend report, and digests of a DEM built from the README's
repetition-code example: its text, a seeded sample, and a written-and-reread file. Everything after
the "platform" lines must match Linux exactly. Usage: python -P smoke_sdim.py <scratch dir>
"""
import ctypes
import hashlib
import locale
import os
import sys

import numpy as np

import sdim._backend as backend
from sdim import Circuit
from sdim.dem import DetectorErrorModel


def digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


print("platform", sys.platform, os.name, "C long", ctypes.sizeof(ctypes.c_long) * 8,
      "encoding", locale.getpreferredencoding(False))
print("platform numpy", np.__version__, "int_", np.dtype(np.int_), "long", np.dtype("long"),
      "intp", np.dtype(np.intp), "array([1])", np.array([1]).dtype, "longdouble",
      np.finfo(np.longdouble).bits)
print(backend.report())

circuit = Circuit(3, 1000003)
circuit.add_gate("RESET", [0, 1, 2])
circuit.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
circuit.add_gate("CNOT", 0, 2)
circuit.add_gate("CNOT_INV", 1, 2)
circuit.add_gate("N2", 1, 2, prob=0.001)
circuit.add_gate("M", [2, 0, 1])
circuit.add_gate("DETECTOR", expr="rec[-3]")
circuit.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")

dem = DetectorErrorModel.from_circuit(circuit)
print("dem text", digest(str(dem).encode()), len(dem.mechanisms), "mechanisms")
detectors, observables = dem.sample(100_000, seed=7)
print("dem.sample", detectors.dtype, detectors.shape, digest(detectors.tobytes()), digest(observables.tobytes()))
sampler = dem.compile_sampler(seed=7)
detectors, observables = sampler.sample(256)
print("sampler.sample", digest(detectors.tobytes()), digest(observables.tobytes()))
detectors, observables = dem.sample(100_000, seed=7, dtype="auto")
print("dtype=auto", detectors.dtype, digest(detectors.astype(np.int64).tobytes()))

path = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "smoke.qdem")
dem.write_to_file(path)
with open(path, "rb") as f:
    raw = f.read()
print("qdem file", digest(raw), "CRLF" if b"\r\n" in raw else "LF only")
print("reread equal", str(DetectorErrorModel.read_from_file(path)) == str(dem))
os.remove(path)
