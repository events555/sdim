"""
Tests for `sdim._geometric`: the geometric skips of the samplers do not depend on the platform's
math library.  A skip is floor(fl(ln u) / lk) with the correctly rounded ln(u) and lk = ln(1 - p),
the value glibc's log gives on Linux for almost every u, so the seeded output is unchanged there.
"""

import json
import math
import os
import random
import subprocess
import sys
from decimal import Decimal, localcontext

import numba
import numpy as np
import pytest

import sdim
from sdim import _geometric as g
from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.program import Program
from sdim.tableau.tableau_optimized import JIT_ENABLED
from tests._streams import DEM_CHAIN, dem_chain_only, dem_default_only

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SDIM_DIR = os.path.dirname(os.path.abspath(sdim.__file__))

# The constructed example of the bug: with this p and seed the first u of the DEM sampler's walk has
# fl(ln u) / fl(ln(1 - p)) = 2 exactly.  glibc's default log gives the correctly rounded ln(u)
# (first firing in row 2); its non-FMA variant and NumPy's SIMD log are one unit lower in
# magnitude, which gave 1.9999999999999996 and a first firing in row 1.
_P = 0.12948431274539846
_SEED = 19100
_U = float.fromhex("0x1.83fe0ac176d1cp-1")
# The same on the chain stream: at q = 2 a mechanism of one generator fires with p' = p / 2, and the
# first draw of the skip stream of block 3 of seed 1 (sdim.dem_chain; the block of shots 4 to 7)
# gives u = _CHAIN_U, for which fl(ln u) / fl(ln(1 - p')) = 2 exactly, so the first of the
# block's rows that the mechanism flips is row 6. With the next double above _CHAIN_P the
# quotient is just below 2, and the first is row 5.
_CHAIN_P = 0.6453984837119091
_CHAIN_U = float.fromhex("0x1.d5bef91bb593dp-2")
_CHAIN_SEED = 1

# (u, p, skip), skip = floor(fl(ln u) / fl(ln(1 - p))) with both logarithms correctly rounded.
_GOLDEN = [
    (_U, _P, 2.0),
    (0.5, 0.5, 1.0),
    (0.25, 0.5, 2.0),
    (0.5, 0.75, 0.0),
    (2.0 ** -54, 0.5, 54.0),
    (2.0 ** -54, 1e-3, 37411.0),
    (1.0 - 2.0 ** -53, 1e-3, 0.0),
    (1.0 - 2.0 ** -53, 1e-300, 1.1102230246251564e+284),
    (1.0 - 2.0 ** -53, 2.0 ** -60, 128.0),
    (1.0 - 2.0 ** -52, 2.0 ** -60, 256.0),
    (1.0 - 2.0 ** -53, 1.0 - 2.0 ** -53, 0.0),
    (2.0 ** -54, 1.0 - 2.0 ** -53, 1.0),
    (2.0 ** -54, 1.0, 0.0),
    (1.0, 0.3, 0.0),
    (0.9, 0.1, 0.0),
    (0.3, 0.01, 119.0),
    (_CHAIN_U, _CHAIN_P / 2, 2.0),
]


def _decimal_ln(x):
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(x).ln()


def _decimal_ln1m(p):
    """ln(1 - p) to 80 digits (1 - p is exact at 1200 digits)."""
    with localcontext() as ctx:
        ctx.prec = 1200
        one_minus = 1 - Decimal(p)
    return _decimal_ln(one_minus)


def _oracle_skip(u, p):
    """floor(fl(ln u) / fl(ln(1 - p))) from 80-digit `decimal` logarithms, rounded to binary64."""
    lu = float(_decimal_ln(u)) if u < 1.0 else 0.0
    lk = -math.inf if p == 1.0 else float(_decimal_ln1m(p))
    return math.floor(lu / lk)


@numba.njit
def _skips(us, lks, limit):
    out = np.empty(us.shape[0])
    for i in range(us.shape[0]):
        out[i] = g._skip_unit(us[i], lks[i], limit)
    return out


def _golden_skips(limit=2.0 ** 62):
    us = np.array([u for u, _, _ in _GOLDEN])
    lks = np.array([g.log_keep(p) for _, p, _ in _GOLDEN])
    return _skips(us, lks, limit)


def test_golden_skips():
    assert _GOLDEN[0][0] == _U
    for u, p, skip in _GOLDEN:
        assert _oracle_skip(u, p) == skip, (u, p)
    np.testing.assert_array_equal(_golden_skips(), [skip for _, _, skip in _GOLDEN])


def test_log_keep_and_log_unit_are_correctly_rounded():
    """Including subnormal arguments, p near 0 and 1, and u near 1."""
    rng = random.Random(3)
    xs = [5e-324, 2.0 ** -1074 * 3, 2.0 ** -1022, 2.0 ** -1022 * (1 - 2.0 ** -52), 1e-300, 2.0 ** -54,
          0.5, 0.5 + 2.0 ** -53, 1.0 - 2.0 ** -53, 1.0 - 2.0 ** -52, _U, _P]
    xs += [rng.random() for _ in range(200)] + [rng.random() * 2.0 ** -rng.randrange(1, 1070) for _ in range(200)]
    for x in xs:
        assert g.log_unit(x) == float(_decimal_ln(x)), x
        if x < 1.0:
            assert g.log_keep(x) == float(_decimal_ln1m(x)), x
    assert g.log_unit(1.0) == 0.0 and g.log_unit(0.0) == -math.inf
    assert g.log_keep(1.0) == -math.inf and g.log_keep(0.0) == 0.0
    assert g.log_keep(5e-324) == -5e-324
    with pytest.raises(ValueError):
        g.log_keep(1.5)
    with pytest.raises(ValueError):
        g.log_unit(-0.5)


@pytest.mark.parametrize("seed", range(3))
def test_skips_near_integer_boundaries_match_the_correctly_rounded_quotient(seed):
    """
    u drawn on the samplers' grid (multiples of 2**-54) next to exp(k lk), where fl(ln u) / lk is
    within a few units of an integer and the fast logarithm cannot decide, and at random.
    """
    rng = random.Random(seed)
    us, ps = [], []
    for _ in range(300):
        p = rng.choice([rng.random(), 10.0 ** -rng.uniform(0, 12), 1.0 - 10.0 ** -rng.uniform(1, 15)])
        lk = g.log_keep(p)
        k = rng.randrange(0, 40) if p > 0.01 else rng.randrange(0, 1 << 20)
        with localcontext() as ctx:
            ctx.prec = 60
            centre = int((Decimal(k) * Decimal(lk)).exp() * (1 << 54))
        for n in range(centre - 3, centre + 4):
            if 1 <= n <= 1 << 54 and (n < 1 << 53 or n % 2 == 0):
                us.append(n / 2.0 ** 54)
                ps.append(p)
        us.append(rng.randrange(1, 1 << 53) / 2.0 ** 53)
        ps.append(p)
    lks = np.array([g.log_keep(p) for p in ps])
    got = _skips(np.array(us), lks, 2.0 ** 62)
    expected = [math.floor(g.log_unit(u) / lk) for u, lk in zip(us, lks.tolist())]
    assert got.tolist() == [float(e) for e in expected]


def test_skips_past_the_limit_only_need_to_be_past_it():
    us = np.array([2.0 ** -54, 0.5, 1.0 - 2.0 ** -53] * 2)
    lks = np.array([g.log_keep(1e-15)] * 3 + [g.log_keep(0.5)] * 3)
    exact = np.array([math.floor(g.log_unit(u) / lk) for u, lk in zip(us.tolist(), lks.tolist())], dtype=float)
    for limit in (0, 1, 2, 10 ** 6, 2 ** 62):
        got = _skips(us, lks, limit)
        below = exact < limit
        np.testing.assert_array_equal(got[below], exact[below])
        assert (got[~below] >= limit).all()


def _single_mechanism_rows(p, seed, shots=16):
    sampler = DetectorErrorModel(3, 1, 0, [ErrorMechanism(p, [{0: 1}])]).compile_sampler(seed=seed)
    _, _, fired = sampler.sample(shots, return_fired=True)
    return np.diff(fired.offsets)


@dem_default_only
def test_constructed_example_fires_first_in_row_2():
    assert np.flatnonzero(_single_mechanism_rows(_P, _SEED))[0] == 2


def _chain_example_rows(p):
    """The rows of block 3 (shots 4 to 7) of the chain stream's example."""
    dem = DetectorErrorModel(2, 1, 0, [ErrorMechanism(p, [{0: 1}])])
    return dem.compile_sampler(seed=_CHAIN_SEED).sample(16)[0][4:8, 0].tolist()


@dem_chain_only
def test_constructed_example_of_the_chain_fires_first_in_row_6():
    assert _chain_example_rows(_CHAIN_P) == [0, 0, 1, 0]
    assert _chain_example_rows(np.nextafter(_CHAIN_P, 1.0)) == [0, 1, 0, 0]


def _seeded_draws():
    """Seeded output of every sampler with geometric skips, and the golden skips, for the subprocess test."""
    out = {"golden": _golden_skips().tolist()}
    if DEM_CHAIN:
        out["chain_example_rows"] = _chain_example_rows(_CHAIN_P)
    else:
        out["example_first_row"] = int(np.flatnonzero(_single_mechanism_rows(_P, _SEED))[0])
    mechanisms = [ErrorMechanism(p, [{i % 5: 1 + i % 2}]) for i, p in
                  enumerate([_P, 0.01, 0.3, 1e-4, 0.9, 1.0, 0.5, 2e-3, 2e-3 * (1 + 2.0 ** -40)])]
    dem = DetectorErrorModel(3, 5, 0, mechanisms)
    det, _ = dem.sample(300, seed=_SEED)
    out["dem"] = det.tolist()
    sampler = dem.compile_sampler(seed=_SEED)
    det, _ = sampler.sample_with_fault_count(3, 40)[:2]
    out["fault_count"] = det.tolist()
    circuit = Circuit(3, 3)
    circuit.add_gate("N1", [0, 1, 2], noise_channel="d", prob=_P)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.01)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1, 2])
    for j in range(3):
        circuit.add_gate("DETECTOR", expr=f"rec[{j - 3}]")
    random.seed(_SEED)
    np.random.seed(_SEED)
    det, _ = Program(circuit).sample_detectors(300)
    out["frame"] = np.asarray(det).tolist()
    return out


def _perturb_logs():
    """Moves NumPy's and math's log and log1p by one unit in the last place, apart from each other."""
    up = lambda f: lambda *a, **k: np.nextafter(f(*a, **k), np.inf)
    down = lambda f: lambda *a, **k: np.nextafter(f(*a, **k), -np.inf)
    np.log, np.log1p = up(np.log), down(np.log1p)
    math.log, math.log1p = up(math.log), down(math.log1p)


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_skips_do_not_depend_on_the_jit_or_the_platform_log(tmp_path):
    """
    Without the JIT the kernels run on NumPy scalars, where np.log used to be NumPy's SIMD
    logarithm.  The skips must be those of the compiled kernels, also with every log and log1p
    of NumPy and math moved by one unit (which moved the constructed example's first firing).
    """
    out = tmp_path / "draws.json"
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [_TESTS_DIR, os.path.dirname(_SDIM_DIR)] + [p for p in [env.get("PYTHONPATH")] if p])
    # The checkout goes last on the path, for tests/_streams.py, so that an installed sdim is the one tested.
    script = ("import json, sys\n"
              f"sys.path.append({os.path.dirname(_TESTS_DIR)!r})\n"
              "import test_geometric_skip as t\n"
              f"assert t._SDIM_DIR == {_SDIM_DIR!r}, t._SDIM_DIR\n"
              "plain = t._seeded_draws()\n"
              "t._perturb_logs()\n"
              "json.dump([plain, t._seeded_draws()], open(sys.argv[1], 'w'))\n")
    result = subprocess.run([sys.executable, "-c", script, str(out)], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    plain, perturbed = json.loads(out.read_text())
    expected = _seeded_draws()
    if DEM_CHAIN:
        assert expected["chain_example_rows"] == [0, 0, 1, 0]
    else:
        assert expected["example_first_row"] == 2
    for key, value in expected.items():
        assert plain[key] == value, key
        assert perturbed[key] == value, key


def test_written_out_tables_are_their_exact_values():
    """The tables written out as literals, so that importing sdim reads no fractions or decimal, are exact."""
    from fractions import Fraction

    from sdim import dem_fast
    assert g._INV_K_HI.tolist() == [float(Fraction(1, k)) for k in range(1, 13)]
    assert g._INV_K_LO.tolist() == [float(Fraction(1, k) - Fraction(float(Fraction(1, k)))) for k in range(1, 13)]
    assert dem_fast._INV_C.tolist() == [float(Fraction(1, (513 + 2 * i) << 54)) for i in range(256)]


def test_importing_the_dem_sampler_reads_no_fractions_or_decimal():
    """
    sdim.dem and the walk's modules import without fractions or decimal, and with the extension a
    first compiled sampler draws without them too (numba, when it compiles, reads them itself).
    """
    script = ("import sys, sdim.dem, sdim.dem_chain\n"
              "from sdim import _backend\n"
              "from sdim.dem import DetectorErrorModel, ErrorMechanism\n"
              "seen = [m for m in ('fractions', 'decimal') if m in sys.modules]\n"
              "if _backend._native() is not None:\n"
              "    s = DetectorErrorModel(2, 2, 0, [ErrorMechanism(0.1, [{0: 1}])]).compile_sampler(1)\n"
              "    s.sample(10)\n"
              "    seen += [m for m in ('fractions', 'decimal') if m in sys.modules]\n"
              "print(sorted(set(seen)))\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(_SDIM_DIR)] + [p for p in [env.get("PYTHONPATH")] if p])
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
