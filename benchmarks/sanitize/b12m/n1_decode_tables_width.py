# decode_tables(head_width/wide_width) is checked >= 3 but not bounded: heads() sizes its buffer as
# n * width (int64, wraps) and then writes row[0..2] of every node. n = 4, width = 2**62: 4 * 2**62
# wraps to 0, so the vector is empty and the first row write is out of bounds. Private API only:
# shepherd passes its constants _HEAD / _WIDE. PASS = an exception (MemoryError/ValueError), no crash.
import numpy as np
from sdim import _native as N
n = 4
u = np.array([0, 1, 2, 3], dtype=np.int64); v = np.array([1, 2, 3, -1], dtype=np.int64)
w = np.ones(4, dtype=np.int64); masks = np.zeros(4, dtype=np.uint64)
# adjacency: node x lists its edges
start = np.array([0, 1, 3, 5, 7], dtype=np.int64)
other = np.array([1, 0, 2, 1, 3, 2, -1], dtype=np.int64)
edge = np.array([0, 0, 1, 1, 2, 2, 3], dtype=np.int64)
print("control", type(N.decode_tables(n, u, v, w, masks, start, other, edge, 4, 8, 16, 4)).__name__)
try:
    N.decode_tables(n, u, v, w, masks, start, other, edge, 4, 1 << 62, 16, 4)
    print("returned")
except Exception as e:
    print("raised", type(e).__name__, e)
print("survived")
