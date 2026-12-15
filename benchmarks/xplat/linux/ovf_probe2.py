# Does the error type for 2**63 shots depend on whether a normal-sized sample ran first in the process?
import random, sys, numpy as np
from sdim import Circuit, Program
import sdim.program as P
warm = sys.argv[1] == "warm"
c = Circuit(2, 2)
c.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
c.add_gates("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
if warm:
    # the numba seeding kernel compiled for int64 shots first, as an earlier test does
    import sdim._backend as B
    saved = B._native_module
    B._native_module = False
    Program(c).sample_detectors(100)
    B._native_module = saved
print("signatures before:", getattr(P._init_sampled_noise, "signatures", None))
random.seed(3); np.random.seed(3)
try:
    Program(c).sample_detectors(2**63)
except Exception as e:
    print(sys.argv[1], type(e).__name__, str(e).splitlines()[0][:120])
print("signatures after:", getattr(P._init_sampled_noise, "signatures", None))
