"""
Tests of sdim.port: declared outputs only, the record route against the exact law (MAGIC.md section
25.5), and group keys that name the totals and so the law.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdim.examples import load_example
from sdim.magic import model
from sdim.port import Consume, Result, Segment, compile_segment

from . import _law
from .test_attempts import _small_law

LARGE = (65537, 1000003, 2147483629)


def _decode(key: bytes) -> tuple:
    a = np.frombuffer(key, dtype="<i8")
    n = int(a[0])
    F = dict(zip(a[1:1 + 2 * n:2].tolist(), a[2:2 + 2 * n:2].tolist()))
    m = int(a[1 + 2 * n])
    rest = a[2 + 2 * n:]
    T = dict(zip(rest[0:2 * m:2].tolist(), rest[1:2 * m:2].tolist()))
    return F, T


@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_record_route_follows_the_exact_law(d):
    for clifford in ((True,) if d == 2 else (True, False)):
        c, law = _small_law(d, clifford)
        both = Consume(detectors=True, observables=True, groups=True)
        r = compile_segment(c, both).run(40_000, seed=[d, clifford])
        res = _law.chi_square_test(r.detectors, r.observables, law)
        assert res.passed, (d, clifford, res)
        bare = compile_segment(c, Consume(detectors=True, observables=True)).run(40_000, seed=[d, clifford])
        assert _law.chi_square_test(bare.detectors, bare.observables, law).passed


@pytest.mark.parametrize("d", [3, 5, 7, *LARGE])
def test_equal_keys_give_equal_laws(d):
    """Every group's law is the per-axis law of section 6 at the totals its key names, and its shots lie on it."""
    from sdim._magic_tools import scale_noise
    c = scale_noise(load_example("encoded_magic_state", d), 0.05)
    seg = compile_segment(c, Consume(detectors=True, observables=True, groups=True, model=True))
    r = seg.run(3000, seed=1)
    an = seg.analysis
    assert r.counters["groups"] == r.num_groups and r.counters["rotating_shots"] > 0
    x = np.concatenate((r.detectors, r.observables), axis=1)
    for g in range(r.num_groups):
        F, chain = _decode(r.group_keys[g])
        F2, T = r.group_totals(g)
        assert F == F2
        law = r.group_law(g)
        assert law == an.law(F, T)
        # Every shot of the group minus the offset lies in the span of the basis.
        rows = x[r.group_id == g]
        for row in rows[:5]:
            v = {t: int(val) for t, val in enumerate(row) if val}
            for t, val in law.offset.items():
                v[t] = (v.get(t, 0) - val) % d
            for b in law.basis:
                p = min(b)
                coef = v.get(p, 0) * pow(b[p], -1, d) % d
                for t, val in b.items():
                    v[t] = (v.get(t, 0) - coef * val) % d
            assert not any(v.values())
    assert r.group_first_shot.tolist() == [int(np.flatnonzero(r.group_id == g)[0]) for g in range(r.num_groups)]


@pytest.mark.parametrize("d", [2, 3])
def test_declared_outputs_only(d):
    name = "magic_state_verification_clifford" if d == 2 else "magic_state_verification"
    c = load_example(name, d)
    with pytest.raises(ValueError, match="declares nothing"):
        compile_segment(c, Consume())
    with pytest.raises(TypeError):
        compile_segment(c, {"detectors": True})
    seg = compile_segment(c, Consume(observables=True))
    r = seg.run(100, seed=3)
    assert isinstance(r, Result) and isinstance(seg, Segment)
    assert r.observables.shape == (100, 1)
    for name in ("detectors", "group_id", "num_groups", "group_keys", "counters"):
        with pytest.raises(AttributeError, match="declare Consume"):
            getattr(r, name)
    with pytest.raises(AttributeError, match="declare Consume"):
        seg.model
    assert seg._walker is None and seg._rows is None        # the record route is not built
    with pytest.raises(AttributeError):
        seg.x = 1
    with pytest.raises(AttributeError):
        r.x = 1
    with pytest.raises(ValueError):
        seg.run(10, seed=None)
    assert np.array_equal(seg.run(100, seed=3).observables, r.observables)
    g = compile_segment(c, Consume(groups=True)).run(50, seed=1)
    with pytest.raises(AttributeError, match="detectors"):
        g.group_detectors
    full = compile_segment(c, Consume(detectors=True, model=True, groups=True))
    assert full.model is not None
    assert (full.analysis is None) == (d == 2)
    r0 = full.run(0, seed=1)
    assert r0.detectors.shape == (0, 3) and r0.num_groups == 0


def test_model_source_and_dem():
    c = load_example("surface_memory_t_layer", 5)
    m = model(c)
    seg = compile_segment(m, Consume(detectors=True, groups=True))
    r = seg.run(500, seed=2)
    assert r.detectors.shape == (500, 24) and r.num_groups >= 1
    from sdim.dem import DetectorErrorModel
    dem = DetectorErrorModel.from_circuit(load_example("surface_memory_t_layer_clifford", 2))
    r = compile_segment(dem, Consume(detectors=True, observables=True, groups=True)).run(500, seed=2)
    for g in range(r.num_groups):
        assert r.group_law(g).basis == []
        F, T = r.group_totals(g)
        assert T == {} and F == r.group_law(g).offset
        x = np.concatenate((r.detectors, r.observables), axis=1)[r.group_first_shot[g]]
        assert {t: int(v) for t, v in enumerate(x) if v} == F
