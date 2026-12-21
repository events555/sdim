"""
Regression tests for how the numba kernels are built (`sdim._jit._kernel`): the package must
import and run when numba has nowhere to write its cache, and with the JIT switched off
(NUMBA_DISABLE_JIT=1) it must run without NumPy overflow warnings and sample exactly what the
compiled kernels sample.
"""

import importlib
import importlib.util
import json
import os
import pkgutil
import random
import shutil
import site
import subprocess
import sys
import warnings

import numba
import numba.misc.appdirs
import numpy as np
import pytest
from numba.core.registry import CPUDispatcher

import sdim
from sdim._jit import _kernel
from sdim._lazy_jit import _Kernel
from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel
from sdim.program import Program
from sdim.tableau.tableau_optimized import JIT_ENABLED

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SDIM_DIR = os.path.dirname(os.path.abspath(sdim.__file__))


def _installed_shepherd_dir():
    """
    The directory of the shepherd package if it is installed, else None. The shepherd/ directory of
    a checkout has no __init__.py, so it is importable as a namespace package, which has no origin
    and is not the package.
    """
    spec = importlib.util.find_spec("shepherd")
    return None if spec is None or spec.origin is None else os.path.dirname(spec.origin)


_SHEPHERD_DIR = _installed_shepherd_dir()


def _package_kernels():
    """(name, dispatcher) for every numba kernel of the package, after importing all of its modules."""
    for info in pkgutil.walk_packages(sdim.__path__, "sdim."):
        importlib.import_module(info.name)
    kernels = []
    for module_name, module in sorted(sys.modules.items()):
        if module is None or (module_name != "sdim" and not module_name.startswith("sdim.")):
            continue
        for name, obj in vars(module).items():
            if isinstance(obj, _Kernel):
                obj = obj.resolve()
            if isinstance(obj, CPUDispatcher) and obj.py_func.__module__ == module_name:
                kernels.append((f"{module_name}.{name}", obj))
    return kernels


def _blocked_path(tmp_path):
    """A regular file: no directory can be created under it, even by root."""
    blocked = tmp_path / "blocked"
    blocked.write_text("")
    return blocked


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_rotating_draw_does_not_compile_literal_zero_solvers(tmp_path):
    """A warm cache can hide duplicate specializations created while typing the first draw."""
    script = """
import json
import sys
from numba import types
from sdim import dem, magic
from sdim.stim_io import from_stim

with open(sys.argv[1], encoding="utf-8") as f:
    case = next(c for c in json.load(f)["circuits"] if c["name"] == "magic_protocol")
sampler = magic.compile_sampler(from_stim(case["text"]), seed=1, dtype="auto")
assert sampler.num_rotating
sampler.sample(1, threads=1)
for solve in (dem._odd_term_flips_small, dem._odd_term_flips):
    assert solve.signatures and not any(isinstance(s[1], types.Literal) for s in solve.signatures), solve.signatures
"""
    fixture = os.path.join(_TESTS_DIR, "testdata", "xtim", "qubit_laws.json")
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"), PYTHONPATH=os.path.dirname(_SDIM_DIR))
    result = subprocess.run([sys.executable, "-c", script, fixture], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------
# No writable cache directory


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_every_kernel_keeps_the_on_disk_cache():
    """Kernels compiled once are loaded from numba's cache in later processes, except the inlined helpers."""
    kernels = _package_kernels()
    assert kernels
    uncached = [name for name, kernel in kernels
                if kernel.stats.cache_path is None and kernel.targetoptions.get("inline") != "always"]
    assert not uncached, f"kernels without the on-disk cache: {uncached}"
    assert sdim.dem._sample_chunks.targetoptions.get("nogil")


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_kernel_compiles_without_the_cache_when_no_cache_directory_is_writable(tmp_path, monkeypatch):
    """numba finds no cache directory: the kernel is built without one, keeps its options and still compiles lazily."""
    blocked = _blocked_path(tmp_path)
    module_dir = tmp_path / "kernels"
    module_dir.mkdir()
    (module_dir / "__pycache__").write_text("")
    module_file = module_dir / "jit_modes_kernels.py"
    module_file.write_text("from sdim._jit import _kernel\n"
                           "\n"
                           "def plain(a, b):\n"
                           "    return a + b\n"
                           "\n"
                           "@_kernel(nogil=True)\n"
                           "def add(a, b):\n"
                           "    return a + b\n")
    monkeypatch.setattr(numba.core.config, "CACHE_DIR", "")
    # numba's user-wide cache directory, which does not follow HOME on Windows.
    monkeypatch.setattr(numba.misc.appdirs, "user_cache_dir", lambda *args, **kwargs: str(blocked / "cache"))
    spec = importlib.util.spec_from_file_location("jit_modes_kernels", module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(RuntimeError, match="no locator available"):
        numba.njit(cache=True)(module.plain)
    assert isinstance(module.add, CPUDispatcher)
    assert module.add.stats.cache_path is None
    assert module.add.targetoptions.get("nogil")
    assert module.add.signatures == []
    assert module.add(2, 3) == 5
    assert len(module.add.signatures) == 1


@pytest.mark.skipif(not hasattr(numba.core.config, "CACHE_LOCATOR_CLASSES"),
                    reason="this numba has no NUMBA_CACHE_LOCATOR_CLASSES")
def test_kernel_raises_cache_errors_other_than_a_missing_cache_directory(monkeypatch):
    """Only numba's "no locator available" error falls back; a misconfigured cache still raises."""
    # numba only sets up the cache with the JIT on.
    monkeypatch.setattr(numba.core.config, "DISABLE_JIT", False)
    monkeypatch.setattr(numba.core.config, "CACHE_LOCATOR_CLASSES", "NoSuchLocator")

    def add(a, b):
        return a + b

    with pytest.raises(RuntimeError, match="NoSuchLocator"):
        _kernel(add)


def _check_kernels_without_cache(root):
    """Runs in the child process of the next test."""
    assert os.path.abspath(sdim.__file__).startswith(root), sdim.__file__
    kernels = _package_kernels()
    assert kernels
    cached = [name for name, kernel in kernels if kernel.stats.cache_path is not None]
    assert not cached, f"kernels with an on-disk cache: {cached}"
    assert sdim.dem._sample_chunks.targetoptions.get("nogil")
    out = np.empty(3, dtype=np.int64)
    sdim.program._floor_mod_int64(np.array([-7, 0, 12], dtype=np.int64), 5, out)
    assert out.tolist() == [3, 0, 2]


def _install_without_a_writable_cache_directory(tmp_path):
    """
    (root, env): a copy of sdim under root, with a regular file in place of each __pycache__
    directory, and an environment whose HOME and XDG_CACHE_HOME point below a regular file and
    which leaves NUMBA_CACHE_DIR unset, so numba finds no cache directory even when the tests
    run as root.
    """
    root = tmp_path / "site"
    shutil.copytree(_SDIM_DIR, root / "sdim", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for directory, _, _ in os.walk(root / "sdim"):
        open(os.path.join(directory, "__pycache__"), "w").close()
    blocked = _blocked_path(tmp_path)
    env = dict(os.environ)
    env.pop("NUMBA_CACHE_DIR", None)
    env.pop("NUMBA_DISABLE_JIT", None)
    env.update({
        "HOME": str(blocked),
        "XDG_CACHE_HOME": str(blocked / "cache"),
        # Packages installed with --user stay importable without HOME.
        "PYTHONUSERBASE": site.getuserbase(),
        "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(root), _TESTS_DIR] + [p for p in [env.get("PYTHONPATH")] if p]),
    })
    return root, env


@pytest.mark.skipif(sys.platform == "win32", reason="numba's user-wide cache directory on Windows does not follow HOME")
def test_package_imports_and_runs_without_a_writable_cache_directory(tmp_path):
    """
    A read-only install with a read-only home directory and NUMBA_CACHE_DIR unset: `import sdim`
    used to raise "RuntimeError: cannot cache function '_rng_seed': no locator available".
    """
    root, env = _install_without_a_writable_cache_directory(tmp_path)
    script = f"import test_jit_modes as t\nt._check_kernels_without_cache({str(root)!r})\n"
    result = subprocess.run([sys.executable, "-c", script], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
@pytest.mark.skipif(sys.platform == "win32", reason="numba's user-wide cache directory on Windows does not follow HOME")
def test_precompile_refuses_when_numba_has_no_writable_cache_directory(tmp_path):
    """
    With no cache directory the compiled kernels would be lost when the process ends, so
    `python -m sdim.precompile` says so and fails at once instead of compiling and reporting success.
    """
    root, env = _install_without_a_writable_cache_directory(tmp_path)
    command = [sys.executable, "-m", "sdim.precompile", "--dimensions", "3", "--processes", "1"]
    result = subprocess.run(command, env=env, cwd=str(root), capture_output=True, text=True, timeout=600)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "numba has no writable cache directory" in result.stderr and "NUMBA_CACHE_DIR" in result.stderr
    assert "sdim kernels compiled" not in result.stdout


def _check_kernels_load_from_the_user_cache(root, cache):
    """Runs in the second child process of the next test."""
    assert os.path.abspath(sdim.__file__).startswith(root), sdim.__file__
    c = _dem_circuit(7)
    Program(c).sample_detectors(5, dtype="auto")
    Program(c).sample_measurements(5, dtype="auto")
    # One noisy shot of 601 operations, which runs the compiled tableau loop on int64 arrays, ending
    # with a random M_X.
    long = Circuit(5, 7)
    for _ in range(100):
        long.add_gate("H", 0)
        long.add_gate("CNOT", 0, 1)
        long.add_gate("N1", [0, 1], noise_channel="d", prob=0.01)
        long.add_gate("M", [1, 2])
    long.add_gate("M_X", 2)
    Program(long).simulate()
    dem = DetectorErrorModel.from_circuit(c)
    dem.compile_sampler(0, dtype="auto").sample(5)
    used = [(name, kernel) for name, kernel in _package_kernels() if kernel.signatures]
    assert used
    # realpath: on macOS the temporary directory /var/... is /private/var/... to numba.
    cache = os.path.realpath(cache)
    for name, kernel in used:
        assert os.path.realpath(kernel.stats.cache_path).startswith(cache), (name, kernel.stats.cache_path)
    compiled = [name for name, kernel in used if kernel.stats.cache_misses]
    assert not compiled, f"kernels compiled again after sdim.precompile: {compiled}"
    try:
        from shepherd.decoder import Decoder
    except ImportError:
        return
    assert os.path.abspath(sys.modules["shepherd"].__file__).startswith(root), sys.modules["shepherd"].__file__
    from sdim.dem import ErrorMechanism
    from sdim.precompile import _DECODERS
    # A model with a line on four detectors and the observable, which the matching decoder splits
    # into two edges, decoded with every edge setting.
    hyperedge = DetectorErrorModel(7, 4, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}]),
                                             ErrorMechanism(0.01, [{2: 1, 3: 1}]),
                                             ErrorMechanism(0.01, [{0: 1, 1: 1, 2: 1, 3: 1, 4: 1}])])
    for model in (dem, hyperedge):
        detectors, _ = model.compile_sampler(0, dtype="auto").sample(5)
        for name in _DECODERS:
            for edges in ("auto", "lines", "generators"):
                try:
                    decoder = Decoder.create(name, edges=edges)
                except ImportError:
                    break
                decoder.compile_decoder_for_dem(model).decode_shots(detectors)
    used = [(f"{module_name}.{name}", kernel) for module_name, module in list(sys.modules.items())
            if module_name.split(".")[0] in ("sdim", "shepherd") and module is not None
            for name, kernel in vars(module).items()
            if isinstance(kernel, CPUDispatcher) and kernel.signatures]
    assert any(name.startswith("shepherd.") for name, _ in used)
    # realpath: on macOS the temporary directory /var/... is /private/var/... to numba.
    cache = os.path.realpath(cache)
    for name, kernel in used:
        assert os.path.realpath(kernel.stats.cache_path).startswith(cache), (name, kernel.stats.cache_path)
    compiled = [name for name, kernel in used if kernel.stats.cache_misses]
    assert not compiled, f"kernels compiled again after sdim.precompile: {compiled}"


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
@pytest.mark.skipif(sys.platform == "win32", reason="numba's user-wide cache directory on Windows does not follow HOME")
def test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory(tmp_path):
    """
    A read-only install with a writable home directory: numba keeps the cache in the user-wide cache
    directory, `python -m sdim.precompile` fills it, and a later process loads every kernel it
    uses from it, at another dimension of the same tableau width, without compiling any.
    """
    root = tmp_path / "site"
    # shepherd too, if it is installed: sdim.precompile compiles its decoders, whose cache must not
    # land in a writable checkout.
    packages = {"sdim": _SDIM_DIR}
    if _SHEPHERD_DIR is not None:
        packages["shepherd"] = _SHEPHERD_DIR
    for name, source in packages.items():
        shutil.copytree(source, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for directory, _, _ in os.walk(root / name):
            open(os.path.join(directory, "__pycache__"), "w").close()
    # numba's user-wide cache directory: XDG_CACHE_HOME on Linux, ~/Library/Caches on macOS.
    if sys.platform == "darwin":
        cache = tmp_path / "home" / "Library" / "Caches"
    else:
        cache = tmp_path / "cache"
    env = dict(os.environ)
    for name in ("NUMBA_CACHE_DIR", "NUMBA_DISABLE_JIT"):
        env.pop(name, None)
    env.update({
        "HOME": str(tmp_path / "home"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PYTHONUSERBASE": site.getuserbase(),
        "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(root), _TESTS_DIR] + [p for p in [env.get("PYTHONPATH")] if p]),
    })
    steps = [[sys.executable, "-m", "sdim.precompile", "--dimensions", "5", "--processes", "1"],
             [sys.executable, "-c", "import test_jit_modes as t\n"
                                    f"t._check_kernels_load_from_the_user_cache({str(root)!r}, {str(cache)!r})\n"]]
    for command in steps:
        result = subprocess.run(command, env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    assert any(cache.rglob("*.nbi"))


@pytest.mark.skipif(_SHEPHERD_DIR is None, reason="shepherd is not installed")
def test_precompile_skips_a_decoder_whose_optional_dependency_is_missing(tmp_path):
    """shepherd without pymatching (an optional extra): sdim.precompile compiles the other decoders and succeeds."""
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "pymatching.py").write_text("raise ImportError('pymatching is not installed')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(blocker), os.path.dirname(_SDIM_DIR)]
                                        + [p for p in [env.get("PYTHONPATH")] if p])
    code = ("import sys\n"
            "from sdim.precompile import main\n"
            "main(['--dimensions', '2', '3', '--processes', '1'])\n"
            "import shepherd.decoders.union_find\n"
            "assert sys.modules.get('pymatching') is None\n")
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sdim kernels compiled" in result.stdout


def _probe_which_sdim(seen):
    """
    A stand-in for `subprocess.run` that starts the same interpreter in the same working directory
    and environment, asks it which sdim it imports, records the answer in `seen` and reports success.
    """
    real_run = subprocess.run

    def run(command, **kwargs):
        probe = [command[0], "-c", "import sdim; print(sdim.__file__)"]
        result = real_run(probe, **{**kwargs, "capture_output": True, "text": True})
        seen.append(os.path.abspath(result.stdout.strip()))
        return subprocess.CompletedProcess(command, 0, "", "")

    return run


def _decoy_sdim(directory):
    """A directory holding an empty package named sdim."""
    (directory / "sdim").mkdir(parents=True)
    (directory / "sdim" / "__init__.py").write_text("")
    return directory


def test_precompile_processes_compile_the_sdim_that_started_them(tmp_path, monkeypatch):
    """
    The processes that sdim.precompile starts import the sdim it was imported from, also when the
    working directory holds another package named sdim, which `python -m` puts first on the path.
    """
    import sdim.precompile as precompile
    monkeypatch.chdir(_decoy_sdim(tmp_path / "decoy"))
    seen = []
    monkeypatch.setattr(subprocess, "run", _probe_which_sdim(seen))
    precompile._compile_in_subprocess([3])
    assert seen == [os.path.join(_SDIM_DIR, "__init__.py")]


def test_first_call_benchmark_precompiles_the_sdim_it_measures(tmp_path, monkeypatch):
    """`bench_first_call.py --sdim-root R --modes precompiled` runs sdim.precompile on the sdim of R."""
    benchmarks = os.path.join(os.path.dirname(_TESTS_DIR), "benchmarks")
    monkeypatch.syspath_prepend(os.path.join(benchmarks, "compare"))
    monkeypatch.syspath_prepend(benchmarks)
    import bench_first_call
    other = _decoy_sdim(tmp_path / "other")
    seen = []
    monkeypatch.setattr(subprocess, "run", _probe_which_sdim(seen))
    bench_first_call._precompiled_cache(str(tmp_path), sys.executable, str(other))
    assert seen == [str(other / "sdim" / "__init__.py")]


def _unparsed_kernels(used):
    return sorted(name for name, kernel in used
                  if all(getattr(cres.library, "_linking_bitcode", None) is not None
                         for cres in kernel.overloads.values()))


def _sample_dem_and_report(path):
    """Runs in each child process of the next test: samples DEMs and writes what it saw to `path`."""
    from sdim._jit import _QuickLoadCache
    samples = {}
    for d in (5, 65537, 1000003, 2147483629):
        dem = DetectorErrorModel.from_circuit(_dem_circuit(d))
        detectors, observables = dem.compile_sampler(11, dtype="auto").sample(50)
        samples[d] = [str(dem), detectors.tolist(), observables.tolist(), str(detectors.dtype),
                      str(observables.dtype)]
    used = [(name, kernel) for name, kernel in _package_kernels() if kernel.signatures]
    report = {
        "samples": samples,
        "quick": all(isinstance(kernel._cache, _QuickLoadCache) for _, kernel in used),
        "compiled": sorted(name for name, kernel in used if kernel.stats.cache_misses),
        "loaded": sorted(name for name, kernel in used if kernel.stats.cache_hits),
        # numba imports numba.np.linalg when it loads its registries (BaseContext.refresh).
        "registries_loaded": "numba.np.linalg" in sys.modules,
        # Whether this numba is one that sdim's loads were checked against, and which of them it uses.
        "flags": [getattr(sdim._jit, name, None) for name in ("_TESTED", "_QUICK_LOAD", "_CHECKED_FILES", "_LAZY_LINK")],
        # Loaded kernels whose LLVM bitcode is not parsed: every one, until something links it.
        "unparsed": _unparsed_kernels(used),
    }
    # A kernel compiled now, after the quick loads, calls one of the loaded kernels.
    out = np.empty(3, dtype=np.int64)

    @numba.njit
    def call_loaded(values, d, out):
        sdim.program._floor_mod_int64(values, d, out)
        return out.sum()

    report["new_kernel"] = int(call_loaded(np.array([-7, 0, 12], dtype=np.int64), 5, out))
    report["new_kernel_again"] = int(call_loaded(np.array([3, -1, 9], dtype=np.int64), 7, out))
    report["registries_loaded_after_compile"] = "numba.np.linalg" in sys.modules
    report["unparsed_after_compile"] = _unparsed_kernels(used)
    # The loaded kernel that the new one links: loaded from the cache, then its bitcode parsed.
    linked = sdim.program._floor_mod_int64
    report["linked"] = [linked.stats.cache_hits != {}, sorted(
        (type(cres.library).__name__, getattr(cres.library, "_linking_bitcode", None) is None)
        for cres in linked.overloads.values())]
    with open(path, "w") as f:
        json.dump(report, f)


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_cached_kernels_load_without_numba_registries_and_sample_the_same(tmp_path):
    """
    A process whose kernels are all in numba's cache loads them without numba's typing and lowering
    registries (no numba.np.linalg, hence no scipy.linalg) and samples exactly what the process that
    compiled them sampled, at q = 5, 65537, 1000003 and 2147483629. The loads leave the kernels'
    LLVM bitcode unparsed. A kernel compiled after the loads still works and calls a loaded one,
    whose bitcode it then parses to link it. With the lazy bitcode switched off, the kernels load
    without the registries and parse their bitcode, and sample the same. Under a numba release that
    sdim was not checked against (here a faked version number), the kernels load numba's own way:
    numba loads its registries before the first load and parses the bitcode, and they sample the same.
    """
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    env.pop("NUMBA_DISABLE_JIT", None)
    # The DEM is built and sampled by sdim._native when it is in use, which compiles no kernel: the
    # child runs the numba kernels, whose cache this checks.
    env["SDIM_NO_NATIVE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([_TESTS_DIR] + [p for p in [env.get("PYTHONPATH")] if p])
    reports = []
    stock_setup = "import sdim._jit\nsdim._jit._LAZY_LINK = False\n"
    # The version is faked only while sdim._jit reads it: numba's cache files record the real one.
    untested_setup = ("import numba\nversion = numba.__version__\nnumba.__version__ = '0.999.0'\n"
                      "import sdim._jit\nnumba.__version__ = version\n")
    for run, setup in (("compile", ""), ("load", ""), ("stock", stock_setup), ("untested", untested_setup)):
        path = tmp_path / f"{run}.json"
        script = f"{setup}import test_jit_modes as t\nt._sample_dem_and_report({str(path)!r})\n"
        result = subprocess.run([sys.executable, "-c", script], env=env, cwd=str(tmp_path),
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        with open(path) as f:
            reports.append(json.load(f))
    compiled, loaded, stock, untested = reports
    assert compiled["compiled"] and compiled["quick"]
    for run in (loaded, stock):
        assert run["quick"] and run["compiled"] == [] and run["loaded"] == compiled["compiled"]
        assert not run["registries_loaded"]
        assert run["registries_loaded_after_compile"]
        assert run["new_kernel"] == compiled["new_kernel"] == 5
        assert run["new_kernel_again"] == compiled["new_kernel_again"] == 11
        assert list(run["samples"]) == ["5", "65537", "1000003", "2147483629"]
        assert run["samples"] == compiled["samples"]
    # The loads leave each kernel's LLVM bitcode unparsed, and linking a loaded kernel into a new
    # one parses that kernel's bitcode only.  Without the lazy bitcode numba parses it on load.
    assert compiled["unparsed"] == [] and stock["unparsed"] == []
    assert compiled["linked"] == [False, [["JITCodeLibrary", True]]]
    assert stock["linked"] == [True, [["JITCodeLibrary", True]]]
    if sdim._jit._LAZY_LINK:
        assert loaded["unparsed"] == loaded["loaded"]
        assert loaded["unparsed_after_compile"] == loaded["unparsed"]
        assert loaded["linked"] == [True, [["_LazyLinkLibrary", True]]]
    else:
        assert loaded["unparsed"] == [] and loaded["linked"] == stock["linked"]
    assert untested["registries_loaded"] and untested["unparsed"] == []
    assert untested["flags"] == [False, False, False, False]
    assert untested["compiled"] == [] and untested["loaded"] == compiled["compiled"]
    assert untested["samples"] == compiled["samples"]
    assert untested["new_kernel"] == 5 and untested["new_kernel_again"] == 11


def _link_while_looking_up_and_report(path):
    """
    Runs in the child of the next test. For every kernel loaded from the cache, one thread looks up
    the kernel's entry point over and over while this thread links the kernel (parses its bitcode),
    and the report counts lookups that found nothing.
    """
    import threading
    sys.setswitchinterval(1e-6)
    for d in (5, 65537):
        DetectorErrorModel.from_circuit(_dem_circuit(d)).compile_sampler(11, dtype="auto").sample(50)
    libraries = [(cres.library, cres.fndesc.llvm_cpython_wrapper_name)
                 for _, kernel in _package_kernels() for cres in kernel.overloads.values()
                 if getattr(cres.library, "_linking_bitcode", None) is not None]
    misses, lookups = 0, 0
    for library, wrapper in libraries:
        started, done = threading.Event(), threading.Event()
        found = []

        def look_up(library=library, wrapper=wrapper):
            started.set()
            while not done.is_set():
                found.append(library.get_pointer_to_function(wrapper))

        thread = threading.Thread(target=look_up)
        thread.start()
        started.wait()
        library._get_module_for_linking()
        done.set()
        thread.join()
        found.append(library.get_pointer_to_function(wrapper))
        misses += sum(1 for address in found if not address)
        lookups += len(found)
    with open(path, "w") as f:
        json.dump({"libraries": len(libraries), "lookups": lookups, "misses": misses}, f)


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_loaded_kernel_entry_points_resolve_while_another_thread_links_them(tmp_path):
    """
    A loaded kernel's entry point resolves at every moment while another thread parses the
    kernel's bitcode to link it.
    """
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    env.pop("NUMBA_DISABLE_JIT", None)
    # The DEM is built and sampled by sdim._native when it is in use, which compiles no kernel: the
    # child runs the numba kernels, whose cache this checks.
    env["SDIM_NO_NATIVE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([_TESTS_DIR] + [p for p in [env.get("PYTHONPATH")] if p])
    reports = []
    for run in ("compile", "load"):
        path = tmp_path / f"{run}.json"
        script = f"import test_jit_modes as t\nt._link_while_looking_up_and_report({str(path)!r})\n"
        result = subprocess.run([sys.executable, "-c", script], env=env, cwd=str(tmp_path),
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        with open(path) as f:
            reports.append(json.load(f))
    compiled, loaded = reports
    assert compiled["libraries"] == 0
    if sdim._jit._LAZY_LINK:
        assert loaded["libraries"] > 0 and loaded["lookups"] > loaded["libraries"]
    assert loaded["misses"] == 0


_SUM_KERNEL = ("import numpy as np\n"
               "from sdim._jit import _kernel\n"
               "\n"
               "@_kernel\n"
               "def total(values):\n"
               "    out = 0\n"
               "    for value in values:\n"
               "        out += value\n"
               "    return out\n")

# Child processes of the next test.  Each calls `total` on int16 then int8 values and prints the
# sums and the signatures that compiled; the index rewrite points the int16 entry at the int8 data.
_SUM_CALLS = ("import numpy as np, sum_kernel\n"
              "a = np.array([300, 400, -500], dtype=np.int16)\n"
              "b = np.array([1, 2, 3], dtype=np.int8)\n"
              "print(int(sum_kernel.total(a)), int(sum_kernel.total(b)),\n"
              "      sorted(str(s[0].dtype) for s in sum_kernel.total.stats.cache_misses))\n")
_POINT_INT16_AT_INT8 = ("from numba import types\n"
                        "import sum_kernel\n"
                        "files = sum_kernel.total._cache._cache_file\n"
                        "(key, name), = files._load_index().items()\n"
                        "assert str(key[0][0].dtype) == 'int8', key\n"
                        "files._save_index({((types.Array(types.int16, 1, 'C'),),) + key[1:]: name})\n")


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
@pytest.mark.skipif(not sdim._jit._CHECKED_FILES, reason="numba's own cache files: a numba release sdim was not checked against")
@pytest.mark.parametrize("damage", ["empty index", "garbage index", "cut data", "data of another signature"])
def test_kernel_compiles_again_in_place_of_a_cache_entry_it_cannot_use(tmp_path, damage):
    """
    A cache index or data file that does not unpickle, and an index entry that names the data of
    other argument types (what two processes saving entries of one kernel at once can leave), read
    as missing: the kernel compiles, returns the right values, and a later process loads it again.
    numba itself raises on such files, or runs the other signature's machine code.
    """
    (tmp_path / "sum_kernel.py").write_text(_SUM_KERNEL)
    cache = tmp_path / "cache"
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache))
    env.pop("NUMBA_DISABLE_JIT", None)
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path)] + [p for p in [env.get("PYTHONPATH")] if p])

    def run(code):
        result = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(tmp_path),
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout.strip()

    if damage == "data of another signature":
        run("import numpy as np, sum_kernel\nsum_kernel.total(np.array([1], dtype=np.int8))\n")
        run(_POINT_INT16_AT_INT8)
        repaired = "['int16', 'int8']"
    else:
        assert run(_SUM_CALLS) == "200 6 ['int16', 'int8']"
        index, = cache.rglob("*.nbi")
        data = sorted(cache.rglob("*.nbc"))
        if damage == "empty index":
            index.write_bytes(b"")
        elif damage == "garbage index":
            index.write_bytes(b"not a pickle")
        else:
            data[0].write_bytes(data[0].read_bytes()[:100])
        repaired = "['int16', 'int8']" if "index" in damage else "['int16']"
    assert run(_SUM_CALLS) == f"200 6 {repaired}"
    assert run(_SUM_CALLS) == "200 6 []"


# --------------------------------------------------------------------------
# JIT switched off


def test_kernel_without_jit_ignores_uint64_overflow(monkeypatch):
    """The plain Python kernels wrap uint64 arithmetic around like compiled code, without a warning."""
    monkeypatch.setattr(numba.core.config, "DISABLE_JIT", True)

    def mix(x):
        return (x + np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)

    x = np.uint64(0xFFFFFFFFFFFFFFF0)
    expected = np.uint64(((int(x) + 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9) % 2 ** 64)
    with pytest.warns(RuntimeWarning, match="overflow"):
        assert mix(x) == expected
    inner = _kernel(nogil=True)(mix)

    @_kernel
    def outer(x, fail):
        if fail:
            raise ValueError("kernel failed")
        return inner(x)

    assert not isinstance(inner, CPUDispatcher)
    errors = np.geterr()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert inner(x) == expected
        assert outer(x, False) == expected
        with pytest.raises(ValueError, match="kernel failed"):
            outer(x, True)
        assert inner(x) == expected
    assert np.geterr() == errors


def _frame_cases():
    """(name, circuit, shots) for the frame sampler: every frame gate and noise kind, q = 2 and 2**31 - 1 included."""
    dist = np.random.default_rng(0).random(5 ** 4)
    full = Circuit(4, 5)
    full.add_gate("RESET", [0, 1, 2, 3])
    full.add_gate("H", 0)
    full.add_gate("N1", [0, 1], noise_channel="d", prob=0.2)
    full.add_gate("CNOT", 0, 1)
    full.add_gate("P", 1)
    full.add_gate("N1", 2, noise_channel="f", prob=0.3)
    full.add_gate("CZ", 1, 2)
    full.add_gate("N1", 3, noise_channel="p", prob=0.3)
    full.add_gate("MUL", 2, a=2)
    full.add_gate("SWAP", 2, 3)
    full.add_gate("N2", 0, 3, prob=0.25)
    full.add_gate("N2", 1, 2, prob_dist=(dist / dist.sum()).tolist())
    full.add_gate("H_INV", 3)
    full.add_gate("CNOT_INV", 3, 0)
    full.add_gate("P_INV", 0)
    full.add_gate("CZ_INV", 0, 2)
    full.add_gate("M_X", 3)
    full.add_gate("M", [0, 1, 2])
    full.add_gate("N1", 1, noise_channel="d", prob=1.0)
    full.add_gate("H", 1)
    full.add_gate("M", 1)
    full.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    full.add_gate("LOGICAL_OBSERVABLE", expr="rec[-5] + rec[-2]")
    cases = [("frame_5", full, 200)]
    for d in (2, 2147483647):
        c = Circuit(3, d)
        c.add_gate("H", 0)
        c.add_gate("N1", 0, noise_channel="d", prob=0.4)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("N2", 1, 2, prob=0.3)
        c.add_gate("M", [0, 1])
        c.add_gate("H", 0)
        c.add_gate("M_X", 2)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-4]")
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
        cases.append((f"frame_{d}", c, 150))
    return cases


def _dem_circuit(d):
    """Flip, depolarizing, phase and two-qudit noise, and one fully mixing flip channel (a mechanism that always fires)."""
    c = Circuit(5, d)
    c.add_gate("RESET", [0, 1, 2, 3, 4])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.05)
    c.add_gate("N1", 2, noise_channel="d", prob=0.1)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, prob=0.02)
    c.add_gate("N1", 3, noise_channel="f", prob=1 - 1 / d)
    c.add_gate("CNOT", 0, 3)
    c.add_gate("H", 4)
    c.add_gate("N1", 4, noise_channel="p", prob=0.2)
    c.add_gate("M", [2, 0, 1, 3])
    c.add_gate("M_X", 4)
    c.add_gate("DETECTOR", expr="rec[-5]")
    c.add_gate("DETECTOR", expr="rec[-5] - rec[-4] + rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


def _seeded_samples():
    """Seeded frame and DEM samples (and the models) of circuits that reach every random number path."""
    samples = {}
    for name, circuit, shots in _frame_cases():
        random.seed(5)
        np.random.seed(5)
        measurements, (detectors, observables) = Program(circuit).simulate(shots=shots, raw_detector_output=True)
        samples[f"{name}_measurements"] = np.array([m.measurement_value for q in measurements for r in q for m in r])
        samples[f"{name}_detectors"] = np.asarray(detectors)
        samples[f"{name}_observables"] = np.asarray(observables)
    for d in (2, 5, 1000003):
        dem = DetectorErrorModel.from_circuit(_dem_circuit(d))
        samples[f"dem_{d}_model"] = np.array(str(dem))
        if d < 10:
            samples[f"dem_{d}_lines"] = np.array(str(dem.to_lines()))
        samples[f"dem_{d}_detectors"], samples[f"dem_{d}_observables"] = dem.sample(3 * 256 + 17, seed=11)
    return samples


@pytest.mark.skipif(not JIT_ENABLED, reason="numba's JIT is switched off")
def test_jit_disabled_runs_without_warnings_and_matches_the_compiled_kernels(tmp_path):
    """
    With NUMBA_DISABLE_JIT=1 the xoshiro256** and splitmix64 generators of the frame sampler and
    the DEM sampler run on NumPy uint64 scalars, which used to warn "overflow encountered in
    scalar add" (an error under python -W error).  The samples must be the compiled kernels' samples.
    """
    out = tmp_path / "samples.npz"
    env = dict(os.environ)
    env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [_TESTS_DIR, os.path.dirname(_SDIM_DIR)] + [p for p in [env.get("PYTHONPATH")] if p])
    script = ("import sys, warnings\n"
              "import numpy as np\n"
              "import test_jit_modes as t\n"
              f"assert t._SDIM_DIR == {_SDIM_DIR!r}, t._SDIM_DIR\n"
              "assert not t._package_kernels(), 'the JIT is on'\n"
              "warnings.simplefilter('error')\n"
              "np.savez(sys.argv[1], **t._seeded_samples())\n")
    result = subprocess.run([sys.executable, "-c", script, str(out)], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr

    expected = _seeded_samples()
    with np.load(out) as uncompiled:
        assert sorted(uncompiled.files) == sorted(expected)
        for key, value in expected.items():
            np.testing.assert_array_equal(uncompiled[key], value, err_msg=key)
