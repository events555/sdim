"""Package hygiene: every module imports, every registry entry resolves, placeholders fail loudly."""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys

import numpy as np
import pytest

import shepherd
from shepherd.decoder import Decoder
from shepherd.experiment import Experiment
from shepherd.qecc import QECC, PauliString

PLACEHOLDER_DECODERS = {"perfect", "trellis"}
PLACEHOLDER_EXPERIMENTS = {"lrb", "msd"}
PLACEHOLDER_CODES = {"qrm_self_dual"}


# Packages behind pyproject.toml's extras (mwpm, plot). A module may fail to import without them;
# anything else failing to import is a bug.
OPTIONAL_DEPENDENCIES = {"pymatching", "matplotlib"}


def _missing_optional(exc: BaseException) -> str | None:
    """The optional dependency whose absence caused `exc` (anywhere in its chain), or None."""
    while exc is not None:
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            root = exc.name.split(".")[0]
            return root if root in OPTIONAL_DEPENDENCIES else None
        exc = exc.__cause__ or exc.__context__
    return None


def _import_or_note_optional(load, missing: set[str]):
    """Runs load(); an ImportError caused by a missing optional dependency is noted, not raised."""
    try:
        return load()
    except ImportError as e:
        dep = _missing_optional(e)
        if dep is None:
            raise
        missing.add(dep)
        return None


def test_every_module_imports():
    missing: set[str] = set()
    for m in pkgutil.walk_packages(shepherd.__path__, "shepherd."):
        if m.name != "shepherd.__main__":
            _import_or_note_optional(lambda: importlib.import_module(m.name), missing)
    assert missing <= OPTIONAL_DEPENDENCIES


@pytest.mark.parametrize("registry", [QECC, Decoder, Experiment])
def test_every_registry_entry_resolves(registry):
    missing: set[str] = set()
    for name in registry.available():
        cls = _import_or_note_optional(lambda: registry.lookup(name), missing)
        if cls is not None:
            assert cls is registry.registry[name]


def test_a_missing_required_dependency_still_fails(monkeypatch):
    # The tolerance above covers only OPTIONAL_DEPENDENCIES: any other missing module raises.
    def boom():
        raise ImportError("wrapper") from ModuleNotFoundError("no numpy", name="numpy")
    with pytest.raises(ImportError):
        _import_or_note_optional(boom, set())
    def optional():
        raise ImportError("wrapper") from ModuleNotFoundError("no pymatching", name="pymatching")
    noted: set[str] = set()
    assert _import_or_note_optional(optional, noted) is None and noted == {"pymatching"}


def test_top_level_api():
    for name in shepherd.__all__:
        assert getattr(shepherd, name) is not None
    with pytest.raises(AttributeError):
        shepherd.no_such_name


def test_placeholders_raise_not_implemented():
    from shepherd.codes.css import surface_code
    for name in PLACEHOLDER_DECODERS:
        with pytest.raises(NotImplementedError):
            Decoder.create(name).compile_decoder_for_dem(None)
    for name in PLACEHOLDER_EXPERIMENTS:
        with pytest.raises(NotImplementedError):
            Experiment.create(name, 3).build(surface_code(3, 3))
    for name in PLACEHOLDER_CODES:
        code = QECC.create(name, 3)
        for method in (code.stabilizers, code.logical_operators):
            with pytest.raises(NotImplementedError):
                method()
    rotated = QECC.create("rotated_memory_z", 3, distance=3)
    assert rotated.encoding().num_qudits == 17          # 9 data + 8 ancillas
    with pytest.raises(NotImplementedError):
        rotated.stabilizers()


@pytest.mark.parametrize("q", (2, 3, 5, 7, 11))
def test_default_logicals_of_the_five_qudit_code(q):
    code = QECC.create("five_qudit", q)
    xs, zs = code.logical_operators()
    _assert_logical_basis(xs, zs, code.stabilizers(), 1, q)
    assert code.num_logical_qudits == 1


@pytest.mark.parametrize("q", (2, 3, 5))
def test_default_logicals_agree_with_css(q):
    from shepherd import gf_q
    from shepherd.codes.css import lacross_code
    code = lacross_code(10, 4, q)
    xs, zs = QECC.logical_operators(code)                 # the generic default
    ip = PauliString.symplectic_inner_product
    assert len(xs) == code.k
    assert all(ip(x, z) == (i == j) for i, x in enumerate(xs) for j, z in enumerate(zs))
    assert all(ip(a, b) == 0 for a in xs for b in xs) and all(ip(a, b) == 0 for a in zs for b in zs)
    # Same logical space as CSSCode's: every default logical is a CSS logical times stabilizers.
    lx, lz = code.logical_matrices()
    stab = np.vstack([np.hstack([code.H_X, np.zeros_like(code.H_X)]),
                      np.hstack([np.zeros_like(code.H_Z), code.H_Z])])
    css = np.vstack([np.hstack([lx, np.zeros_like(lx)]), np.hstack([np.zeros_like(lz), lz])])
    span = np.vstack([stab, css]) % q
    for L in xs + zs:
        assert gf_q.row_space_contains(span, np.array(L.x_powers + L.z_powers), q)


def _assert_logical_basis(xs, zs, stabs, k, q):
    """xs, zs are k symplectic pairs of logicals: commute with the stabilizers, pair as
    <X_i, Z_j> = delta_ij, commute among themselves, and are independent of the stabilizers."""
    from shepherd import gf_q
    ip = PauliString.symplectic_inner_product
    assert len(xs) == len(zs) == k
    assert all(ip(L, s) == 0 for L in xs + zs for s in stabs)
    assert all(ip(x, z) == (i == j) for i, x in enumerate(xs) for j, z in enumerate(zs))
    assert all(ip(a, b) == 0 for a in xs for b in xs)
    assert all(ip(a, b) == 0 for a in zs for b in zs)
    vec = lambda p: p.x_powers + p.z_powers
    s = np.array([vec(p) for p in stabs])
    full = np.array([vec(p) for p in stabs + xs + zs])
    assert gf_q.rank(full, q) == gf_q.rank(s, q) + 2 * k


class _FiveQuditCopies(QECC):
    """`copies` independent five-qudit codes; with `interleave`, their qudits are shuffled by a
    fixed permutation, so no copy sits on contiguous qudits. Non-CSS, k = copies."""

    def __init__(self, dimension, copies, interleave=False):
        super().__init__(dimension, copies=copies, interleave=interleave)
        n = 5 * copies
        self.order = (np.random.default_rng(7).permutation(n) if interleave else np.arange(n))
        self.copies = copies

    def stabilizers(self):
        q, n = self.dimension, 5 * self.copies
        one = QECC.create("five_qudit", q).stabilizers()
        out = []
        for c in range(self.copies):
            where = self.order[5 * c: 5 * c + 5]
            for s in one:
                x, z = [0] * n, [0] * n
                for local, qd in enumerate(where):
                    x[qd], z[qd] = s.x_powers[local], s.z_powers[local]
                out.append(PauliString(q, 0, x, z))
        return out


@pytest.mark.parametrize("q", (2, 3, 5, 7))
@pytest.mark.parametrize("copies", (2, 3))
@pytest.mark.parametrize("interleave", (False, True))
def test_default_logicals_of_five_qudit_copies(q, copies, interleave):
    # Non-CSS with k > 1: the pairing step has to separate the copies' logicals.
    code = _FiveQuditCopies(q, copies, interleave)
    xs, zs = code.logical_operators()
    _assert_logical_basis(xs, zs, code.stabilizers(), copies, q)
    assert code.num_logical_qudits == copies


def test_default_logicals_check_their_input():
    five = QECC.lookup("five_qudit")

    class Redundant(five):              # an extra generator that is a product of two others
        def stabilizers(self):
            s = super().stabilizers()
            return s + [s[0] * s[1]]

    class NonCommuting(five):           # Z_0 fails to commute with the first generator (X on 0)
        def stabilizers(self):
            return super().stabilizers()[:3] + [PauliString(3, 0, [0] * 5, [1, 0, 0, 0, 0])]

    assert Redundant(3).num_logical_qudits == 1
    with pytest.raises(ValueError, match="do not commute"):
        NonCommuting(3).logical_operators()


@pytest.mark.parametrize("first", ["", "from shepherd import run_study", "import shepherd.collect",
                                   "from shepherd.collect import FaultCountSampling", "from shepherd import collect",
                                   "import shepherd.study, shepherd.worker"])
def test_collect_is_the_function_after_any_import(first):
    code = f"""
import sys
sys.path[:0] = {sys.path!r}
{first}
import pickle, types
from shepherd import collect
import shepherd, shepherd.collect
import shepherd.collect as again
from shepherd.collect import FaultCountSampling, collect as function
assert type(collect) is types.FunctionType and collect is function is shepherd.collect is again
assert pickle.loads(pickle.dumps(collect)) is collect
assert shepherd.collect.collect is collect and again.FaultCountSampling is FaultCountSampling
assert isinstance(sys.modules["shepherd.collect"], types.ModuleType)
"""
    run = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr


def test_every_public_name_of_the_package_is_its_own():
    """No other public name is also the name of a submodule, which would replace it when imported."""
    modules = {m.name for m in pkgutil.iter_modules(shepherd.__path__)}
    assert modules & set(shepherd.__all__) == {"collect"}
    for name, module in shepherd._EXPORTS.items():
        assert getattr(shepherd, name) is getattr(sys.modules[module], name)
