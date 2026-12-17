"""
Test support: run xtim (github.com/ikim-quantum/xtim) as the q = 2 reference. Not part of the sdim package.

xtim lives in its own virtual environment, so it runs in a subprocess: set `SDIM_XTIM_PYTHON` to that
environment's python (for example `/root/venv-xtim/bin/python`). Stim and pymatching, which xtim's DEM and
decoder calls need, can sit in separate directories named by `SDIM_XTIM_PATH` (put at the front of
the subprocess's sys.path). Without `SDIM_XTIM_PYTHON` every helper skips the calling test, so the live comparisons run
only where xtim is installed. CI has no xtim: tests store what these helpers returned under
`tests/testdata/xtim/` together with the script that made it.

The helpers take circuits as Stim text (`sdim.stim_io.to_stim` writes an sdim circuit at q = 2) and return
plain Python data (lists, dicts, strings), passed back as JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
import textwrap

import pytest

_PRELUDE = """
import json, os, sys, math
sys.path[:0] = [p for p in os.environ.get("SDIM_XTIM_PATH", "").split(os.pathsep) if p]
import numpy as np
import xtim
_args = json.loads(sys.stdin.read())
def _out(value):
    sys.stdout.write(json.dumps(value))
"""


def xtim_python() -> str | None:
    """The python of xtim's environment, or None when SDIM_XTIM_PYTHON is not set."""
    return os.environ.get("SDIM_XTIM_PYTHON") or None


def require_xtim() -> str:
    """The python of xtim's environment, or skip the calling test."""
    python = xtim_python()
    if python is None:
        pytest.skip("set SDIM_XTIM_PYTHON to xtim's python to compare with xtim")
    return python


def run_xtim(code: str, **args):
    """
    Runs `code` in xtim's environment and returns what it passes to `_out(value)`.

    The code sees `xtim`, `np`, `math` and the keyword arguments as the dict `_args`. Raises RuntimeError
    with xtim's stderr when the code fails.
    """
    python = require_xtim()
    # -I keeps the caller's PYTHONPATH and working directory out of xtim's environment, so the
    # prelude puts SDIM_XTIM_PATH on sys.path itself.
    result = subprocess.run([python, "-I", "-c", _PRELUDE + textwrap.dedent(code)], input=json.dumps(args),
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"xtim failed:\n{result.stderr}")
    return json.loads(result.stdout) if result.stdout else None


def xtim_version() -> str:
    """xtim's version and engine, for the provenance of stored data."""
    return run_xtim("_out(f'{xtim.__version__} {xtim.ENGINE_VERSION}')")


def xtim_dem_text(text: str, **options) -> str:
    """`xtim.Circuit(text).detector_error_model_text(**options)`. `clifford_cutoff=None` means exact."""
    return run_xtim("""
        opts = dict(_args['options'])
        if 'clifford_cutoff' in opts and opts['clifford_cutoff'] is None:
            opts['clifford_cutoff'] = math.inf
        _out(xtim.Circuit(_args['text']).detector_error_model_text(**opts))
    """, text=text, options=options)


def xtim_xdem(text: str) -> str:
    """The xdem text xtim writes for a circuit (`format="xdem"`)."""
    return xtim_dem_text(text, format="xdem")


def xtim_law(xdem_text: str, lines, postselect=None) -> dict:
    """
    `XdemSampler(xdem_text).law(lines, postselect=...)` as a dict: `offset` and `coins` (lists of 0/1
    over the detectors then the observables), `acceptance`, `observable_marginals`,
    `p_observables_all_zero`.
    """
    return run_xtim("""
        s = xtim.XdemSampler(_args['xdem'])
        law = s.law(list(_args['lines']), postselect=_args['postselect'])
        f = lambda v: v if isinstance(v, (int, float)) else None
        _out({'offset': np.asarray(law.offset, dtype=int).tolist(),
              'coins': np.asarray(law.coins, dtype=int).reshape(-1, len(law.offset)).tolist(),
              'acceptance': float(law.acceptance),
              'observable_marginals': [None if math.isnan(x) else float(x) for x in law.observable_marginals],
              'p_observables_all_zero': None if math.isnan(law.p_observables_all_zero)
                                        else float(law.p_observables_all_zero)})
    """, xdem=xdem_text, lines=list(lines), postselect=postselect)


def xtim_sample(text: str, shots: int, seed: int, sampler: str = "twirl") -> dict:
    """
    Detector and observable samples from xtim, unpacked to 0/1 lists: `sampler="twirl"` uses
    `compile_twirl_sampler(text).sample`, `"xdem"` uses `XdemSampler` on xtim's xdem export.
    """
    return run_xtim("""
        text, shots, seed = _args['text'], _args['shots'], _args['seed']
        if _args['sampler'] == 'twirl':
            s = xtim.compile_twirl_sampler(text, selfcheck=0)
            dets, obs = s.sample(shots, seed=seed)[:2]
            nd, no = s.num_detectors, s.num_observables
        else:
            s = xtim.XdemSampler(xtim.Circuit(text).detector_error_model_text(format='xdem'))
            dets, obs = s.sample(shots, seed=seed, status=False)[:2]
            nd, no = s.num_detectors, s.num_observables
        un = lambda a, n: np.unpackbits(np.asarray(a, dtype=np.uint8), axis=1, bitorder='little')[:, :n].tolist()
        _out({'dets': un(dets, nd), 'obs': un(obs, no)})
    """, text=text, shots=int(shots), seed=int(seed), sampler=sampler)
