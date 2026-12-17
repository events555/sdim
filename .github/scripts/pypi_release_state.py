"""Compare the distributions built for a release with what PyPI already has for their version.

    python .github/scripts/pypi_release_state.py --mode push dist/
    python .github/scripts/pypi_release_state.py --mode pr dist/

The version is the [project] version of pyproject.toml. PyPI's JSON API
(https://pypi.org/pypi/sdim/<version>/json) gives the file names and sha256 digests it has for
that version, and a 404 means it has none. The state is one of:

    new        PyPI has no file of this version: upload every built file.
    published  every built file is on PyPI with the same sha256: there is nothing to upload.
    partial    some built files are on PyPI, each with the same sha256, and the others are not:
               an earlier upload of this same build stopped partway. Upload the rest
               (twine upload --skip-existing). Re-running the failed job in the same workflow
               run gets the same files from its artifacts, so it finishes the release.
    conflict   a built file is on PyPI with another sha256: this is another build of a version
               that is already published, and the version must be bumped.

Those rules hold on a push to main that changes the version, the release itself. A push that
keeps the version (a documentation fix after a release, say) builds other files with other
hashes from the same version, so --mode push compares file names instead. --before names the
commit before the push (github.event.before): the script fetches only that commit
(`git fetch --depth=1 origin <sha>`, no token needed for a public repository) and reads its
pyproject.toml. With the version unchanged:

    published  PyPI has every file name of this build: nothing to upload.
    new        PyPI has none of them: upload every built file.
    incomplete PyPI has only some of them: a release was left half done. This build is not the
               one that started it, so it does not top it up: re-run the original release run,
               which resumes it, or bump the version.

An empty --before, one of zeros (a new branch or a force push), or a commit that cannot be
fetched or read counts as a changed version, and the log says why.

With --mode push the script exits 1 on a conflict, an incomplete release or when PyPI cannot be
read, and writes `state=<state>`, `upload=true|false` and `version_changed=true|false` to
$GITHUB_OUTPUT. With --mode pr (the dry run on a pull request into main) it never fails: it
reports with a ::notice:: what a merge would do, and `upload` is always false. --json-file reads
PyPI's answer from a file instead (for tests), and --url changes the address.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request

PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"


def project(root: str) -> tuple[str, str]:
    """The [project] name and version of pyproject.toml in `root`."""
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        meta = tomllib.load(f)["project"]
    return meta["name"], meta["version"]


def built_files(dist: str) -> dict[str, str]:
    """File name -> sha256 of every file in `dist`."""
    out = {}
    for name in sorted(os.listdir(dist)):
        path = os.path.join(dist, name)
        if os.path.isfile(path):
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            out[name] = digest.hexdigest()
    return out


def pypi_files(url: str, opener=urllib.request.urlopen) -> dict[str, str]:
    """File name -> sha256 of the files PyPI has at `url`, {} if it answers 404.

    Raises:
        OSError: PyPI could not be read (any other HTTP error, no connection).
        ValueError: the answer is not the JSON API's.
    """
    try:
        with opener(url, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {}
        raise
    return files_of(data)


def files_of(data: dict) -> dict[str, str]:
    """File name -> sha256 in an answer of PyPI's JSON API for one version."""
    try:
        return {u["filename"]: u["digests"]["sha256"] for u in data["urls"]}
    except (KeyError, TypeError) as e:
        raise ValueError(f"not an answer of PyPI's JSON API: missing {e}") from None


def classify(built: dict[str, str], remote: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """The state (see the module docstring), the built files PyPI has, and those it has with
    another sha256."""
    present = [n for n in built if n in remote]
    differ = [n for n in present if remote[n] != built[n]]
    if differ:
        return "conflict", present, differ
    if not present:
        return "new", present, differ
    if len(present) == len(built):
        return "published", present, differ
    return "partial", present, differ


def classify_by_name(built: dict[str, str], remote: dict[str, str]) -> tuple[str, list[str]]:
    """The state for a push that keeps the version: by file names alone, and the names PyPI has."""
    present = [n for n in built if n in remote]
    if not present:
        return "new", present
    return ("published" if len(present) == len(built) else "incomplete"), present


def version_at(commit: str, root: str, run=subprocess.run) -> tuple[str | None, str]:
    """The [project] version of pyproject.toml at `commit`, fetched alone from origin, or None
    with the reason when there is no such commit or it cannot be read."""
    if not commit or re.fullmatch(r"0+", commit):
        return None, "the push has no previous commit (a new branch or a force push)"
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None, f"{commit!r} is not a commit id"
    try:
        run(["git", "fetch", "--quiet", "--no-tags", "--depth=1", "origin", commit],
            cwd=root, check=True, capture_output=True, text=True)
        shown = run(["git", "show", f"{commit}:pyproject.toml"], cwd=root, check=True,
                    capture_output=True, text=True).stdout
        return tomllib.loads(shown)["project"]["version"], ""
    except (OSError, subprocess.CalledProcessError, tomllib.TOMLDecodeError, KeyError) as e:
        detail = getattr(e, "stderr", "") or e
        return None, f"could not read pyproject.toml at {commit} ({str(detail).strip()})"


def main(argv=None, opener=urllib.request.urlopen, run=subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dist", help="directory of the built distributions")
    parser.add_argument("--mode", choices=("push", "pr"), required=True)
    parser.add_argument("--root", default=".", help="directory of pyproject.toml")
    parser.add_argument("--url", help="PyPI JSON API address (default: %s)" % PYPI_JSON)
    parser.add_argument("--json-file", help="read PyPI's answer from this file instead")
    parser.add_argument("--before", default="",
                        help="the commit before the push (github.event.before), for --mode push")
    args = parser.parse_args(argv)

    name, version = project(args.root)
    built = built_files(args.dist)
    if not built:
        print(f"::error::no distributions in {args.dist}")
        return 1
    url = args.url or PYPI_JSON.format(name=name, version=version)
    try:
        if args.json_file:
            with open(args.json_file, encoding="utf-8") as f:
                remote = files_of(json.load(f))
        else:
            remote = pypi_files(url, opener)
    except (OSError, ValueError) as e:
        if args.mode == "pr":
            print(f"::warning::could not read {url} ({e}); a merge would check PyPI again before uploading")
            return 0
        print(f"::error::could not read {url} ({e}), so nothing is uploaded")
        return 1

    changed = True
    if args.mode == "push":
        before, why = version_at(args.before, args.root, run)
        if before is None:
            print(f"Treating the version as changed: {why}")
        else:
            changed = before != version
            print(f"Version before the push: {before}; after: {version}")
    if changed:
        state, present, differ = classify(built, remote)
    else:
        (state, present), differ = classify_by_name(built, remote), []
    upload = args.mode == "push" and state in ("new", "partial")
    for n in built:
        mark = "differs" if n in differ else "on PyPI" if n in present else "new"
        print(f"{n}  {built[n]}  {mark}")
    if args.mode == "pr":
        if state == "new":
            print(f"::notice::{name} {version} is not on PyPI: merging this pull request publishes its "
                  f"{len(built)} files")
        else:
            print(f"::notice::{name} {version} is already on PyPI ({len(remote)} files): merging this pull "
                  f"request will not publish it. Bump the version to release these changes.")
    elif state == "new":
        print(f"::notice::{name} {version} is not on PyPI: uploading {len(built)} files")
    elif state == "published" and not changed:
        print(f"::notice::{name} {version} is already published and this push keeps the version: "
              f"nothing to upload")
    elif state == "published":
        print(f"::notice::{name} {version} is already published with these {len(built)} files: "
              f"nothing to upload")
    elif state == "incomplete":
        missing = [n for n in built if n not in present]
        print(f"::error::PyPI has {len(present)} of the {len(built)} files of {name} {version}, without "
              f"{', '.join(missing)}: a release was left half done, and this push keeps its version")
        print("::error::Re-run the failed jobs of the original release run, which uploads the rest of "
              "its own build, or bump the version (.github/scripts/bump_version.sh). This build does "
              "not top up another one")
    elif state == "partial":
        print(f"::notice::{name} {version}: {len(present)} of {len(built)} files are on PyPI with the same "
              f"sha256, from an upload that stopped partway; uploading the other {len(built) - len(present)}")
    else:
        for n in differ:
            print(f"::error::{n} is on PyPI with sha256 {remote[n]}, but this run built {built[n]}")
        print(f"::error::{name} {version} is already published from another build. Bump the version "
              f"(.github/scripts/bump_version.sh) to release this commit")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"state={state}\nupload={'true' if upload else 'false'}\n"
                    f"version_changed={'true' if changed else 'false'}\n")
    return 1 if args.mode == "push" and state in ("conflict", "incomplete") else 0


if __name__ == "__main__":
    sys.exit(main())
