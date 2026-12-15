import random, traceback, numpy as np, numba, sys
from sdim import Circuit, Program
import sdim._backend as b
print(sys.version.split()[0], "numpy", np.__version__, "numba", numba.__version__, b.report())
c = Circuit(2, 2)
c.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
c.add_gates("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
for native in (True, False):
    if not native:
        b._native_module = False
    for shots in (2**63, 2**64):
        for name in ("sample_detectors", "sample_measurements"):
            random.seed(3); np.random.seed(3)
            try:
                getattr(Program(c), name)(shots)
            except Exception as e:
                tb = traceback.extract_tb(e.__traceback__)
                print(native, shots, name, type(e).__name__, str(e)[:100], "|", " <- ".join(f"{f.name}:{f.lineno}" for f in tb[-3:]))
