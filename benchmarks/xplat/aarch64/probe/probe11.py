"""
Where the time of bench_sampling's to_generator_lines row goes (shepherd's test_parent_stops_a_slow_stage needs
the row to finish within --time-limit 2 in a fresh process): builds the dimension-sweep circuit (q=65537, d=3) and
its DEM as the row does, then times dem.to_generator_lines() three times in the same process and reports whether
numba's CPU target was already initialized and whether `_generator_line_kernel` came from the cache.

    python -P probe11.py <checkout>
"""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "benchmarks"))
t = time.perf_counter()
import bench_sampling as bs  # noqa: E402
import sdim._backend as backend  # noqa: E402
import sdim.dem as D  # noqa: E402
from numba.core.registry import cpu_target  # noqa: E402

print(f"import {time.perf_counter() - t:.3f} s; {backend.report()}", flush=True)


def numba_ready():
    return "target_context" in cpu_target.__dict__ or "_toplevel_target_context" in cpu_target.__dict__


t = time.perf_counter()
circuit = bs.build_circuit(65537, 3)
print(f"circuit {time.perf_counter() - t:.3f} s; numba target initialized: {numba_ready()}", flush=True)
t = time.perf_counter()
dem = D.DetectorErrorModel.from_circuit(circuit)
print(f"DEM build {time.perf_counter() - t:.3f} s; {len(dem.mechanisms)} mechanisms; "
      f"numba target initialized: {numba_ready()}", flush=True)
k = D._generator_line_kernel
print(f"kernel signatures before: {len(k.signatures)}", flush=True)
for i in range(3):
    gc.collect()
    t = time.perf_counter()
    lines = dem.to_generator_lines()
    print(f"to_generator_lines call {i + 1}: {time.perf_counter() - t:.4f} s ({len(lines.mechanisms)} lines)",
          flush=True)
stats = getattr(k, "stats", None)
print(f"kernel signatures after: {len(k.signatures)}; cache hits {dict(stats.cache_hits) if stats else '?'}; "
      f"misses {dict(stats.cache_misses) if stats else '?'}", flush=True)
