"""Audit the pinned Python packages of the repository for known vulnerabilities.

    python .github/scripts/audit_pins.py          # audit, exit 1 on a vulnerable live pin
    python .github/scripts/audit_pins.py --list   # print the pins, without the network

Live pins are those that something installs: every package of poetry.lock (the development
environment that Dependabot reads), every `name==version` a workflow installs, the test
requirements of the wheels in pyproject.toml's [tool.cibuildwheel], and the dependency floors of
pyproject.toml, which the floors job of tests.yml installs exactly. Each is checked with pip-audit
(`--no-deps --disable-pip`, so nothing is resolved or installed) against both PyPI's advisories
and OSV, and any finding fails, except one listed in ACCEPTED below. An accepted finding has no
fixed release to move to and does not reach sdim's code. It is reported as a warning, and it fails
again once the advisory names a fixed version, the pin changes or its date passes.

Frozen records (RECORDS below) document the environment of a past validation or benchmark run and
are installed by no workflow, build or documented instruction. They are audited too, but a finding
there is only reported, with a ::notice::, since changing them would rewrite what was measured.
Every lock, requirements, constraints or freeze file of the repository must be one or the other:
tests/test_packaging.py fails on a new one that is in neither list.
"""

from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Files whose pins are audited, with what installs them.
LIVE = {
    "poetry.lock": "the development environment (poetry install), read by Dependabot",
    ".github/workflows/*.yml": "the pip install commands of the workflows",
    "pyproject.toml": "the test requirements of the wheels and the dependency floors (tests.yml)",
}

# Frozen records: audited and reported, never failing.
RECORDS = {
    "benchmarks/sanitize/b12m/requirements-b12m.txt": "environment of the b12m sanitizer run",
    "benchmarks/validation/requirements-val.txt": "environment of the validation runs (tools/worker.sh)",
    "benchmarks/validation/build-constraints.txt": "build tools of the reproducible validation builds",
    "benchmarks/xplat/pymatrix/build-constraints.txt": "build tools of the pymatrix builds",
    "benchmarks/xplat/pymatrix/reports/b17-pymatrix.d/installed.txt": "pip freeze of a pymatrix run",
    "benchmarks/xplat/pymatrix/reports/b17-pymatrix.d/t31/cinew-3.14-installed.txt": "pip freeze of a pymatrix run",
    "benchmarks/xplat/pymatrix/reports/b17-pymatrix.d/t31/floors-installed.txt": "pip freeze of a pymatrix run",
}

# Findings on live pins that do not fail: the exact line `audit` returns, the last day it is
# accepted (UTC) and why. The line holds the version and "no fix", so it stops matching when either changes.
ACCEPTED = {
    "pillow 13.0.0 CVE-2026-137940 (fixed in no fix)": (
        "2027-01-31",
        "a crash in ImageMath's integer divide and modulo. sdim does not use ImageMath. pillow comes with "
        "matplotlib, which cirq-core requires, and 13.0.0 is the newest release"),
}

PIN = re.compile(r"([A-Za-z0-9][\w.-]*)==([\w.+!-]+)")


def _read(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def live_pins() -> dict[str, list[str]]:
    """Source -> its `name==version` pins, in order, without duplicates."""
    out: dict[str, list[str]] = {}
    with open(os.path.join(ROOT, "poetry.lock"), "rb") as f:
        out["poetry.lock"] = [f"{p['name']}=={p['version']}" for p in tomllib.load(f)["package"]]
    workflows = os.path.join(ROOT, ".github", "workflows")
    for name in sorted(os.listdir(workflows)):
        if name.endswith((".yml", ".yaml")):
            code = re.sub(r"^\s*#.*$", "", _read(f".github/workflows/{name}"), flags=re.M)
            pins = [f"{n}=={v}" for line in re.findall(r"pip install ([^\n&;|]*)", code)
                    for n, v in PIN.findall(line)]
            if pins:
                out[f".github/workflows/{name}"] = pins
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        meta = tomllib.load(f)
    cibw = meta["tool"]["cibuildwheel"]
    tables = [cibw] + [cibw[p] for p in ("linux", "macos", "windows") if p in cibw] + cibw.get("overrides", [])
    out["pyproject.toml"] = ([r for t in tables for r in t.get("test-requires", [])]
                             + [d.replace(">=", "==") for d in meta["project"]["dependencies"]])
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def record_pins() -> dict[str, list[str]]:
    return {rel: [f"{n}=={v}" for n, v in PIN.findall(_read(rel))] for rel in RECORDS}


def _groups(pins: list[str]) -> list[list[str]]:
    """Split the pins so no group names a package twice (poetry.lock pins some per Python version)."""
    groups: list[list[str]] = []
    for pin in pins:
        name = pin.split("==")[0].lower().replace("_", "-")
        for g in groups:
            if all(p.split("==")[0].lower().replace("_", "-") != name for p in g):
                g.append(pin)
                break
        else:
            groups.append([pin])
    return groups


def audit(pins: list[str]) -> list[str]:
    """`name version advisory (fixed in ...)` for every advisory of the pins, from PyPI and OSV."""
    import json
    found = set()
    with tempfile.TemporaryDirectory() as tmp:
        for i, group in enumerate(_groups(pins)):
            req = os.path.join(tmp, f"req{i}.txt")
            with open(req, "w", encoding="utf-8") as f:
                f.write("\n".join(group) + "\n")
            for service in ("pypi", "osv"):
                report = os.path.join(tmp, f"report{i}-{service}.json")
                result = subprocess.run([sys.executable, "-m", "pip_audit", "--no-deps", "--disable-pip",
                                         "--progress-spinner", "off", "-s", service, "-f", "json",
                                         "-o", report, "-r", req], capture_output=True, text=True)
                if not os.path.exists(report):
                    raise RuntimeError(f"pip-audit ({service}) failed: {result.stderr.strip()[-2000:]}")
                with open(report, encoding="utf-8") as f:
                    for dep in json.load(f)["dependencies"]:
                        for v in dep.get("vulns", []):
                            fixed = ", ".join(v.get("fix_versions") or []) or "no fix"
                            found.add(f"{dep['name']} {dep['version']} {v['id']} (fixed in {fixed})")
    return sorted(found)


def split_accepted(findings: list[str], today: str) -> tuple[list[str], list[str]]:
    """The findings that fail and those that ACCEPTED lists and whose date has not passed."""
    accepted = [f for f in findings if f in ACCEPTED and today <= ACCEPTED[f][0]]
    return [f for f in findings if f not in accepted], accepted


def main(argv: list[str]) -> int:
    live, records = live_pins(), record_pins()
    if "--list" in argv:
        for source, pins in {**live, **records}.items():
            print(f"{source}: {' '.join(pins)}")
        return 0
    failed = False
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    for source, pins in live.items():
        findings, accepted = split_accepted(audit(pins), today)
        print(f"{source}: {len(pins)} pins, {len(findings)} advisories, {len(accepted)} accepted")
        for line in findings:
            print(f"::error::{source}: {line}")
        for line in accepted:
            print(f"::warning::{source}: {line}, accepted until {ACCEPTED[line][0]}: {ACCEPTED[line][1]}")
        failed |= bool(findings)
    for source, pins in records.items():
        findings = audit(pins)
        print(f"{source} (frozen record): {len(pins)} pins, {len(findings)} advisories")
        for line in findings:
            print(f"::notice::{source} (frozen record, left as it was measured): {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
