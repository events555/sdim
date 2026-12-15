"""pytest plugin of .github/workflows/wp7-probe.yml (`-p wp7_probe_where`, found through PYTHONPATH).

After collection it prints where the tests imported sdim from, writes that path to
sdim-imported-from.txt in the working directory, and stops the run (exit status 4) unless it is
the installed wheel in site-packages: --import-mode=append is meant to keep the checkout's sdim/
behind site-packages, and this checks that it did.
"""
import os
import sys
import sysconfig

import pytest


def _installed(path):
    roots = {os.path.normcase(os.path.realpath(sysconfig.get_paths()[k])) for k in ("purelib", "platlib")}
    path = os.path.normcase(os.path.realpath(path))
    return any(path.startswith(root + os.sep) for root in roots)


def pytest_collection_finish(session):
    path = getattr(sys.modules.get("sdim"), "__file__", None)
    with open("sdim-imported-from.txt", "w") as f:
        f.write(f"{path}\n")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"SDIM_IMPORTED_FROM {path}")
    if path is None or not _installed(path):
        pytest.exit(f"the tests imported sdim from {path}, not from the installed wheel", returncode=4)
