"""Smoke test of an installed sdim wheel (run from outside the checkout, with python -I)."""
import sys

import numpy as np

import sdim
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

assert "site-packages" in sdim.__file__, sdim.__file__
native = True
try:
    import sdim._native  # noqa: F401
except ImportError:
    native = False
print("sdim", getattr(sdim, "__version__", "?"), sdim.__file__, "native" if native else "pure")


def memory(q):
    c = Circuit(3, q)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.05)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, prob=0.01)
    c.add_gate("M", [2, 0, 1])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] + rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


for q in (2, 3, 65537):
    c = memory(q)
    p = Program(c)
    m = p.sample_measurements(2000)
    det, obs = p.sample_detectors(2000) if hasattr(p, "sample_detectors") else (None, None)
    dem = DetectorErrorModel.from_circuit(c)
    d1, o1 = dem.sample(20000, seed=7)
    s = dem.compile_sampler(seed=7)
    d2, o2 = s.sample(256)
    assert d1.shape == (20000, 2) and o1.shape == (20000, 1)
    assert np.asarray(m).max() < q and d1.max() < q
    rate = float((d1[:, 0] != 0).mean())
    assert 0.0 < rate < 0.2, rate
    print(f"q = {q}: measurements {np.asarray(m).shape}, detector 0 rate {rate:.4f}, {len(dem.mechanisms)} mechanisms")

# sdim.wide above 2**31.
from sdim.wide import compile_sampler as wide_sampler  # noqa: E402

for q in (2**31 + 11, 2**61 - 1, 2**127 - 1):
    w = wide_sampler(memory(3), dimension=q, seed=3)  # the circuit is a template
    det, obs = w.sample(2000)
    vals = [int(v) for v in det.ravel()]
    assert all(0 <= v < q for v in vals)
    assert any(vals), "no detector fired in 2000 shots"
    assert max(vals) > q // 2, "values never in the upper half of Z_q"
    print(f"wide q = {q}: {sum(v != 0 for v in vals)} nonzero detector values, max {max(vals)}")

# The T-gate example of docs/t-gates.md.
from sdim.magic import compile_sampler  # noqa: E402

noisy = Circuit(1, 3)
noisy.add_gate("H", 0)
noisy.add_gate("T", 0)
noisy.add_gate("N1", 0, prob=0.01)
noisy.add_gate("T_INV", 0)
noisy.add_gate("M_X", 0)
noisy.add_gate("DETECTOR", expr="rec[0]")
sampler = compile_sampler(noisy, seed=5, dtype="auto")
detectors, observables = sampler.sample(100_000)
detectors, observables, discarded = sampler.sample(100_000, postselect=range(sampler.num_detectors))
print("T gates: kept", detectors.shape[0], "discarded", discarded)
assert detectors.shape[0] + discarded == 100_000 and 0 < discarded < 10_000

# shepherd decoding with and without the fast option.
from shepherd.collect import collect  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder  # noqa: E402
from shepherd.task import Task  # noqa: E402

rep = Circuit(5, 2)
for _ in range(3):
    rep.add_gate("N1", [0, 2, 4], noise_channel="f", prob=0.03)
    rep.add_gate("CNOT", 0, 1)
    rep.add_gate("CNOT", 2, 1)
    rep.add_gate("CNOT", 2, 3)
    rep.add_gate("CNOT", 4, 3)
    rep.add_gate("M", [1, 3])
    rep.add_gate("RESET", [1, 3])
rep.add_gate("M", [0, 2, 4])
for r in range(3):
    for a in range(2):
        cur = 2 * r + a
        if r == 0:
            rep.add_gate("DETECTOR", expr=f"rec[{cur}]")
        else:
            rep.add_gate("DETECTOR", expr=f"rec[{cur}] - rec[{cur - 2}]")
rep.add_gate("DETECTOR", expr="rec[4] - rec[6] - rec[7]")
rep.add_gate("DETECTOR", expr="rec[5] - rec[7] - rec[8]")
rep.add_gate("LOGICAL_OBSERVABLE", expr="rec[6]")
stats = collect(tasks=[Task(rep, "pymatching"), Task(rep, "pymatching_fast")], num_workers=0, max_shots=20_000,
                custom_decoders={"pymatching_fast": MatchingDecoder(fast=True)})
for s in stats:
    print("shepherd", s.decoder, "shots", s.shots, "errors", s.errors)
    assert s.shots == 20_000 and s.errors < 2000
print("SMOKE OK", sys.version.split()[0])
