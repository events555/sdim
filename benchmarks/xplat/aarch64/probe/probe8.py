"""probe8: test_pymatching_batch::test_small_first_calls_do_not_make_the_certified_tables as it runs after the
earlier tests of its file, which made certified tables in the same process and so set `_LOADED` (the build-cost
estimate then drops the one-off `_BUILD_SECONDS`). Prints the quantities `_worth_building` compares:
`_decode_batch`'s cumulative seconds (costs[5]) against `_AMORTIZE` times the estimate, after each of the three calls.
Run from shepherd/:  python -P probe8.py [loaded=1|0]"""
import sys
import time

sys.path.insert(0, "tests")
import numpy as np  # noqa: E402

import test_pymatching_batch as t  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as d  # noqa: E402

d._BUILD_SCALE = 1.0
d._LOADED = (sys.argv[1:] or ["1"])[0] == "1"
compiled, dem = t.compare_decoder("surface", True, 5, 2, "dep", 0.003)
sampled, _ = dem.sample(64, seed=4)
det = np.asarray(sampled, dtype=np.uint8)
expected = t.per_shot(compiled).decode_shots(det)
edges = len(compiled.edge_u)
est = [(0 if d._LOADED else d._BUILD_SECONDS) + edges * x for x in d._BUILD_SECONDS_PER_EDGE]
print(f"loaded={d._LOADED} edges={edges} estimate(cob=False,True)={est[0]:.6f},{est[1]:.6f} s "
      f"threshold=_AMORTIZE*est={d._AMORTIZE * est[0]:.6f},{d._AMORTIZE * est[1]:.6f} s")
for i in range(3):
    s = time.perf_counter()
    ok = compiled.decode_shots(det).tobytes() == expected.tobytes()
    c = compiled._costs
    print(f"call {i + 1}: {time.perf_counter() - s:.6f} s equal={ok} costs[5]={c[5]:.6f} per_shot={c[1]} "
          f"certified={'made' if compiled._certified else compiled._certified}")
print("RESULT", "pass" if compiled._certified is None else "FAIL (tables made by the small first calls)")
