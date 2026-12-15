"""Check cibw_config.py against cibuildwheel's own option resolution (run with cibuildwheel 4.4.0
installed, e.g. `pip install cibuildwheel==4.4.0` in a scratch venv; nothing is built).

    python cibw_options_check.py <checkout>

For each Linux x86_64 identifier: the test-command items, test-requires, environment and
test-environment that cibuildwheel computes for --platform linux must equal what cibw_config.py
prints. Also prints the identifiers the build selector keeps, the pinned manylinux image, the repair
command and whether the audit step applies. Exit status 1 if anything differs.
"""
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

from cibuildwheel.audit import needs_audit
from cibuildwheel.options import CommandLineArguments, compute_options

checkout = Path(sys.argv[1])
args = dataclasses.replace(CommandLineArguments.defaults(), platform="linux", package_dir=checkout)
options = compute_options("linux", args, {k: v for k, v in os.environ.items() if not k.startswith("CIBW_")})
config = Path(__file__).with_name("cibw_config.py")


def mine(ident, option):
    out = subprocess.run([sys.executable, str(config), str(checkout / "pyproject.toml"), ident, option],
                         capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


candidates = [f"cp3{m}-{p}_{a}" for m in range(8, 16) for p in ("manylinux", "musllinux") for a in ("x86_64", "i686")]
selected = [i for i in candidates if options.globals.build_selector(i)]
print("selected:", " ".join(selected))
bad = 0
for ident in selected:
    b = options.build_options(ident)
    pairs = {
        "test-command": (b.test_command.split(" && ") if b.test_command else [], mine(ident, "test-command")),
        "test-requires": (list(b.test_requires), mine(ident, "test-requires")),
        "environment": ([f"{k}={v}" for k, v in b.environment.as_dictionary({}).items()], mine(ident, "environment")),
        "test-environment": ([f"{k}={v}" for k, v in b.test_environment.as_dictionary({}).items()],
                             mine(ident, "test-environment")),
    }
    for name, (theirs, ours) in pairs.items():
        same = theirs == ours
        bad += not same
        print(f"{ident} {name}: {'same' if same else 'DIFFERENT'}")
        if not same:
            print(f"  cibuildwheel: {theirs}\n  cibw_config:  {ours}")
    wheel = f"sdim-0-{ident.split('-')[0]}-{ident.split('-')[0]}-linux_x86_64.whl"
    print(f"{ident} image {(b.manylinux_images or {}).get('x86_64')}; repair {b.repair_command!r}; "
          f"audit {b.audit_command} applies: {needs_audit(b.audit_command, wheel)}; "
          f"frontend {b.build_frontend.name}; before-all {b.before_all!r}; before-build {b.before_build!r}; "
          f"before-test {b.before_test!r}; test-sources {b.test_sources}")
sys.exit(1 if bad else 0)
