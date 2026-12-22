"""
Kernels saved by one process and loaded by another keep their own helpers (`sdim._jit._RandomIds`).

numba names the helpers of `np.sort` and `np.argsort` alike, up to an id that it counts from 1 in
every process. With counted ids, a kernel that sorts returned wrong values in a process whose own
`np.argsort` had the same id.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import sdim

numba = pytest.importorskip("numba")

pytestmark = pytest.mark.skipif(bool(numba.config.DISABLE_JIT), reason="no kernel compiles without the JIT")

KERNEL = """
import re
import numpy as np
from numba.core.bytecode import FunctionIdentity
from sdim.dem import _hypothesis_terms
n = 80
ids = np.arange(n, dtype=np.int64)
rows = np.random.default_rng(3).permutation(n).astype(np.int64)
one = np.ones(n, dtype=np.int64)
# One shot that rotates n axes, each a chain and a run of its own, listed out of order.
out = _hypothesis_terms(np.array([0, 1]), np.array([0]), np.array([1]), np.array([0, n]), rows, one, 0, 3,
                        ids + 1, ids, ids, ids + 1, np.arange(n + 1, dtype=np.int64), ids, one)
print("runs", out[1].tolist() == ids.tolist(), out[0].tolist())
"""

ARGSORT = """
import re
import numpy as np
from numba import njit
from numba.core.bytecode import FunctionIdentity
for _ in range({skip}):
    next(FunctionIdentity._unique_ids)
@njit
def order(a):
    return np.argsort(a)
assert order(np.arange(40)[::-1].copy()).tolist() == list(range(40))[::-1]
code = str(list(order.overloads.values())[0].library.get_llvm_str())
print("partition", min(int(i) for i in re.findall(r"9partitionB\\d+v(\\d+)", code)))
"""


def _run(cache, *parts) -> dict:
    # The child runs in the empty cache directory, so it imports the package under test and not a
    # checkout that happens to be the current directory.
    package = Path(sdim.__file__).resolve().parent
    path = os.pathsep.join([str(package.parent), *filter(None, [os.environ.get("PYTHONPATH")])])
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache), NUMBA_NUM_THREADS="1", PYTHONPATH=path)
    where = "import sys\nprint('package', getattr(sys.modules.get('sdim'), '__file__', ''))"
    code = "\n".join([*parts, where])
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=cache, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    got = dict(line.split(" ", 1) for line in done.stdout.splitlines())
    assert not got["package"] or Path(got["package"]).resolve().parent == package
    return got


def _saved_ids(cache, name="partition") -> set:
    """The ids of the helpers `name` in the kernels saved in `cache`."""
    pattern = re.compile(rb"%d%sB\d+v(\d+)" % (len(name), name.encode()))
    return {int(i) for path in cache.rglob("*.nbc") for i in pattern.findall(path.read_bytes())}


def test_a_loaded_kernel_keeps_its_own_sort(tmp_path):
    """A user's argsort whose helper has the id of the saved kernel's helper does not replace it."""
    right = "True [0, 80]"
    assert _run(tmp_path, KERNEL)["runs"] == right
    saved = _saved_ids(tmp_path)
    assert saved, "the kernel was not saved"
    first = int(_run(tmp_path, ARGSORT.format(skip=0))["partition"])
    for i in saved:
        if first <= i < 100_000:    # only counted ids can be reached
            clash = _run(tmp_path, ARGSORT.format(skip=i - first), KERNEL)
            assert int(clash["partition"]) == i
            assert clash["runs"] == right
    assert _run(tmp_path, KERNEL)["runs"] == right


def test_saved_kernels_have_random_ids(tmp_path):
    """Two processes save the same kernel under ids that share nothing, all of them random."""
    ids = []
    for cache in (tmp_path / "a", tmp_path / "b"):
        cache.mkdir()
        _run(cache, KERNEL)
        ids.append(_saved_ids(cache))
    assert ids[0] and ids[1] and not ids[0] & ids[1]
    assert min(ids[0] | ids[1]) >= 1 << 62


def test_a_kernel_with_a_counted_helper_is_not_saved(tmp_path):
    """A kernel that links a helper numba compiled before sdim is right, and is not saved."""
    sort = ARGSORT.format(skip=0).replace("np.argsort(a)", "np.sort(a)").replace("list(range(40))[::-1]",
                                                                                  "list(range(40))")
    got = _run(tmp_path, sort, KERNEL)
    assert got["runs"] == "True [0, 80]"
    assert int(got["partition"]) < 1 << 62
    assert not [i for i in _saved_ids(tmp_path) if i < 1 << 62]
    assert _run(tmp_path, KERNEL)["runs"] == "True [0, 80]"
