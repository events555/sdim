#!/usr/bin/env bash
# Set the sdim release version everywhere it is written, then check that nothing was missed.
#
#   .github/scripts/bump_version.sh 1.5.0                 # or 1.4.1, 1.5.0rc1, ...
#   .github/scripts/bump_version.sh 1.5.0 --date 2026-12-20
#   .github/scripts/bump_version.sh --check [--pypi]      # only check the checkout as it is
#
# The version is written in four files:
#   pyproject.toml           [project] version
#   CITATION.cff             version and date-released (the file has CRLF line ends; kept)
#   CHANGELOG.md             "## Unreleased" becomes "## [X] - DATE"; the link "[X]: https://pypi.org/project/sdim/X/"
#                            goes at the end, and the previous release's link moves to the end of its own section.
#                            From a pre-release to its release (1.5.0rc1 -> 1.5.0) with no "## Unreleased" added
#                            since, the pre-release's heading and link are renamed instead
#   shepherd/pyproject.toml  the sdim pin, ">=X.Y,<X.(Y+1)" (">=X,<X.(Y+1)" for a pre-release such as 1.5.0rc1,
#                            which ">=X.Y" would exclude), and the comment above it
# Bumping requires a clean Git checkout. --check can also inspect a pending version patch.
# The installed sdim version comes from distribution metadata; never rewrite executable code.
#
# --check exits 1 when: the four files disagree; CHANGELOG has more than one "## Unreleased" section,
# or one anywhere but after the newest release (where the next bump releases it from); the shepherd
# pin excludes the version; or the previous release's version string appears anywhere outside the
# historical records listed in ALLOW below. An "## Unreleased" section after the newest release is
# work for the next version and passes: CHANGELOG.md lists releases oldest first, so that section is
# the last one, and the checkout is still the release it names.  --pypi also asks https://pypi.org/pypi/sdim/json (anonymous GET) whether the version is
# already there: PyPI never accepts a file name twice, and publish.yml's "twine upload --skip-existing"
# would then upload only the new file names next to the old ones.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${PYTHON:-python3}
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null || {
  echo "bump_version.sh needs Python >= 3.8: set PYTHON=/path/to/python3" >&2; exit 2; }
exec "$PY" - "$ROOT" "$@" <<'PYEOF'
import datetime, json, os, re, subprocess, sys, urllib.request

try:
    from packaging.version import Version, InvalidVersion
    from packaging.specifiers import SpecifierSet
except ImportError:
    from pip._vendor.packaging.version import Version, InvalidVersion
    from pip._vendor.packaging.specifiers import SpecifierSet

ROOT = sys.argv[1]
args = sys.argv[2:]

# Files that record what an older sdim did or which sdim a measurement used.  They keep the old
# version string on purpose.
ALLOW = [
    (r"^benchmarks/", "measurement records name the sdim they measured"),
    (r"^poetry\.lock$", "versions of other packages"),
    (r"^CHANGELOG\.md$", "released sections and their links"),
    (r"^tests/test_pauli_channel\.py$", "documents the file format an older sdim wrote"),
    (r"^\.github/scripts/bump_version\.sh$", "this script's examples"),
    (r"^sdim/tableau/MAGIC\.md$|^tests/_magic_reference\.py$", "section numbers"),
    (r"^shepherd/src/shepherd/decoders/", "timings and exponents"),
    (r"^docs/xtim-features\.md$", "the release that a feature had to be in"),
    (r"^tests/test_frame_values\.py$", "a version of NumPy"),
    (r"^tests/test_xplat_scripts\.py$", "made-up wheel names"),
    (r"^docs/(shepherd|t-gates)\.md$|^shepherd/src/shepherd/task\.py$", "how an older sdim read a decoder's lines"),
]

def path(rel):
    return os.path.join(ROOT, rel)

def read(rel):
    with open(path(rel), "rb") as f:
        return f.read().decode("utf-8")

def write(rel, text):
    with open(path(rel), "wb") as f:
        f.write(text.encode("utf-8"))

def sub1(pattern, repl, text, what, flags=re.M):
    new, n = re.subn(pattern, repl, text, count=1, flags=flags)
    if n != 1:
        sys.exit("bump_version: did not find %s" % what)
    return new

def project_version():
    return re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M).group(1)

def pin_for(v):
    lower = "%d.%d" % v.release[:2] if not v.is_prerelease else str(v)
    return ">=%s,<%d.%d" % (lower, v.release[0], v.release[1] + 1)

def releases():
    """CHANGELOG release headings in file order (oldest first in this file)."""
    return re.findall(r"^## \[([^\]]+)\] - (\d{4}-\d{2}-\d{2})", read("CHANGELOG.md"), re.M)

def bump(new, date):
    """Compute all four files first and write them only if every edit applies (no partial bump)."""
    old = project_version()
    if Version(new) <= Version(old):
        sys.exit("bump_version: %s is not newer than the current %s" % (new, old))
    out = {}
    out["pyproject.toml"] = sub1(r'^version = "[^"]+"', 'version = "%s"' % new, read("pyproject.toml"),
                                 "[project] version in pyproject.toml")
    cff = read("CITATION.cff")
    cff = sub1(r'^version: "[^"]+"', 'version: "%s"' % new, cff, "version in CITATION.cff")
    out["CITATION.cff"] = sub1(r'^date-released: "[^"]+"', 'date-released: "%s"' % date, cff,
                               "date-released in CITATION.cff")
    log = read("CHANGELOG.md")
    nl = "\r\n" if "\r\n" in log else "\n"
    m = re.search(r"^## Unreleased[ \t]*\r?$", log, re.M)
    if m:
        link_old = re.search(r"^\[%s\]: \S+\r?\n?" % re.escape(old), log, re.M)
        if link_old and link_old.start() > m.start():
            # the previous release's link sits after the Unreleased section: move it to the end of its own section
            text = link_old.group(0).rstrip("\r\n")
            log = log[:link_old.start()] + log[link_old.end():]
            m = re.search(r"^## Unreleased[ \t]*\r?$", log, re.M)
            log = log[:m.start()] + text + nl + nl + log[m.start():]
            m = re.search(r"^## Unreleased[ \t]*\r?$", log, re.M)
        log = log[:m.start()] + "## [%s] - %s" % (new, date) + log[m.end():].lstrip(" \t")
        log = log.rstrip("\r\n") + nl + nl + "[%s]: https://pypi.org/project/sdim/%s/" % (new, new) + nl
    elif Version(old).is_prerelease and Version(new).base_version == Version(old).base_version:
        # promoting a pre-release with nothing added since (1.5.0rc1 -> 1.5.0): its section becomes the release's
        log = sub1(r"^## \[%s\] - \d{4}-\d{2}-\d{2}" % re.escape(old), "## [%s] - %s" % (new, date), log,
                   "the CHANGELOG heading of %s" % old)
        log = sub1(r"^\[%s\]: \S+" % re.escape(old), "[%s]: https://pypi.org/project/sdim/%s/" % (new, new), log,
                   "the CHANGELOG link of %s" % old)
    else:
        sys.exit("bump_version: CHANGELOG.md has no '## Unreleased' heading to release (nothing changed)")
    out["CHANGELOG.md"] = log
    v = Version(new)
    sp = read("shepherd/pyproject.toml")
    sp = sub1(r"^(# sdim is pinned to )\S+?(:)", r"\g<1>%d.%d.x\2" % v.release[:2], sp, "the pin comment in shepherd/pyproject.toml")
    out["shepherd/pyproject.toml"] = sub1(r'"sdim>=[^"]*"', '"sdim%s"' % pin_for(v), sp, "the sdim pin in shepherd/pyproject.toml")
    for rel, text in out.items():
        write(rel, text)
    print("bump_version: %s -> %s (date %s)" % (old, new, date))

def check(pypi):
    bad = []
    v = project_version()
    try:
        ver = Version(v)
    except InvalidVersion:
        sys.exit("bump_version: pyproject.toml version %r is not a PEP 440 version" % v)
    cff = read("CITATION.cff")
    cv = re.search(r'^version: "([^"]+)"', cff, re.M).group(1)
    cd = re.search(r'^date-released: "([^"]+)"', cff, re.M).group(1)
    if cv != v:
        bad.append("CITATION.cff version %s, pyproject.toml %s" % (cv, v))
    rel = releases()
    log = read("CHANGELOG.md")
    heading = dict(rel).get(v)
    if heading is None:
        bad.append("CHANGELOG.md has no '## [%s] - DATE' heading" % v)
    else:
        if heading != cd:
            bad.append("CHANGELOG.md dates %s %s, CITATION.cff date-released %s" % (v, heading, cd))
        if not re.search(r"^\[%s\]: https?://\S+" % re.escape(v), log, re.M):
            bad.append("CHANGELOG.md has no link '[%s]: ...'" % v)
        unreleased = [m.start() for m in re.finditer(r"^## Unreleased[ \t]*\r?$", log, re.M)]
        newest = max((m.start() for m in re.finditer(r"^## \[[^\]]+\] - ", log, re.M)), default=-1)
        if len(unreleased) > 1:
            bad.append("CHANGELOG.md has %d '## Unreleased' sections" % len(unreleased))
        elif unreleased and unreleased[0] < newest:
            bad.append("CHANGELOG.md has its '## Unreleased' section before a release heading: it belongs "
                       "after the newest release, [%s]" % max((r for r, _ in rel), key=Version))
    pin = re.search(r'"sdim(>=[^"]*)"', read("shepherd/pyproject.toml")).group(1)
    if not SpecifierSet(pin).contains(ver, prereleases=True):
        bad.append("shepherd/pyproject.toml pin sdim%s excludes %s (tests.yml's shepherd job fails)" % (pin, v))
    for dirpath, _, files in os.walk(path("sdim")):
        for name in files:
            if name.endswith(".py"):
                with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                    m = re.search(r'^__version__ = ["\']([^"\']+)', f.read(), re.M)
                if m and m.group(1) != v:
                    bad.append("%s: a literal __version__ %s" % (os.path.join(dirpath, name), m.group(1)))
    older = [r for r, _ in rel if Version(r) < ver]
    prev = max(older, key=Version) if older else None
    hits = []
    if prev:
        out = subprocess.run(["git", "-C", ROOT, "grep", "-n", "-I", "-w", "-F", prev, "--", "."],
                             stdout=subprocess.PIPE, universal_newlines=True).stdout
        for line in out.splitlines():
            rel_path = line.split(":", 1)[0]
            why = next((w for p, w in ALLOW if re.search(p, rel_path)), None)
            if why is None:
                bad.append("%s still names %s: %s" % (rel_path, prev, line.split(":", 2)[2].strip()[:120]))
            else:
                hits.append(rel_path)
    if pypi:
        try:
            with urllib.request.urlopen("https://pypi.org/pypi/sdim/json", timeout=30) as r:
                on_pypi = json.load(r)["releases"]
            files = on_pypi.get(v) or on_pypi.get(str(ver)) or []
            if files:
                bad.append("sdim %s is already on PyPI (%s): twine --skip-existing would only add new file names"
                           % (v, ", ".join(sorted(f["filename"] for f in files))))
            print("PyPI has: %s" % ", ".join(sorted(on_pypi, key=Version)))
        except OSError as e:
            bad.append("could not ask PyPI: %s" % e)
    print("version %s; CITATION %s %s; CHANGELOG [%s] %s; shepherd pin sdim%s; previous release %s "
          "(still named, on purpose, in %d lines of: %s)"
          % (v, cv, cd, v, heading, pin, prev, len(hits), ", ".join(sorted(set(hits))) or "-"))
    for b in bad:
        print("FAIL " + b)
    print("bump_version check: %s" % ("FAIL" if bad else "ok"))
    return 1 if bad else 0

if not args or args[0] in ("-h", "--help"):
    print("usage: bump_version.sh X.Y.Z [--date YYYY-MM-DD] [--pypi] | --check [--pypi]")
    sys.exit(0 if args else 2)
if args[0] == "--check":
    sys.exit(check("--pypi" in args))
status = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=normal"],
                        stdout=subprocess.PIPE)
if status.returncode:
    sys.exit("bump_version: could not verify a clean Git checkout")
if status.stdout:
    sys.exit("bump_version: dirty working tree; commit or stash your changes before bumping")
new = args[0]
try:
    Version(new)
except InvalidVersion:
    sys.exit("bump_version: %r is not a PEP 440 version" % new)
if str(Version(new)) != new:
    sys.exit("bump_version: write the version in its normal form, %s" % Version(new))
date = args[args.index("--date") + 1] if "--date" in args else datetime.date.today().isoformat()
bump(new, date)
sys.exit(check("--pypi" in args))
PYEOF
