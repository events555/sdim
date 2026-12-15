"""pytest plugin: count calls into sdim._native decode_* / graph_columns kernels (coverage evidence)."""
import collections, sdim._native as N
C = collections.Counter()
for name in [n for n in dir(N) if n.startswith(("decode_", "graph_columns"))]:
    f = getattr(N, name)
    def w(*a, _f=f, _n=name, **k):
        C[_n] += 1
        return _f(*a, **k)
    setattr(N, name, w)
def pytest_sessionfinish(session, exitstatus):
    print("\nNATIVE_CALLS", dict(sorted(C.items())))
