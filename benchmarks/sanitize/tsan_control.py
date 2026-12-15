"""Positive control: a deliberate race inside sdim._native that TSan must report.
Two threads run scatter_rows (GIL released) into the same output array."""
import threading
import numpy as np
from sdim import _backend

n = _backend._native()
rows, width = 2000, 64
offsets = np.arange(rows + 1, dtype=np.int64) * width
cols = np.tile(np.arange(width, dtype=np.int64), rows)
vals = np.ones(rows * width, dtype=np.uint8)
out = np.zeros((rows, width), dtype=np.uint8)
ts = [threading.Thread(target=lambda: [n.scatter_rows(offsets, cols, vals, out) for _ in range(20)]) for _ in range(2)]
for t in ts: t.start()
for t in ts: t.join()
print("done", int(out.sum()))
