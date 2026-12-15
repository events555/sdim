"""P1: public shepherd CompiledMatchingDecoder with num_observables inconsistent with edge_obs.
_native_columns admits no < 2**62; graph_columns checks obs.size() == m*no with a wrapping int64
product (m=8, no=2**61+1 -> 8), then reads po[k*no+o] far past the (8,1) array.
Fallback (SDIM_NO_NATIVE=1): builds without error.  Native: out-of-bounds read."""
import numpy as np
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder
m = 8
a = lambda x: np.asarray(x, dtype=np.int64)
dec = CompiledMatchingDecoder(dimension=2, num_detectors=m, num_observables=2 ** 61 + 1,
                              edge_u=a(range(m)), edge_cu=a([1] * m), edge_v=a([-1] * m), edge_cv=a([1] * m),
                              edge_obs=np.zeros((m, 1), np.int64), edge_weight=np.ones(m))
print("built")
