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

With --mode push the script exits 1 on a conflict or when PyPI cannot be read, and writes
`state=<state>` and `upload=true|false` to $GITHUB_OUTPUT. With --mode pr (the dry run on a pull
request into main) it never fails: it reports with a ::notice:: what a merge would do, and
`upload` is always false. --json-file reads PyPI's answer from a file instead (for tests), and
--url changes the address.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def main(argv=None, opener=urllib.request.urlopen) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dist", help="directory of the built distributions")
    parser.add_argument("--mode", choices=("push", "pr"), required=True)
    parser.add_argument("--root", default=".", help="directory of pyproject.toml")
    parser.add_argument("--url", help="PyPI JSON API address (default: %s)" % PYPI_JSON)
    parser.add_argument("--json-file", help="read PyPI's answer from this file instead")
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

    state, present, differ = classify(built, remote)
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
    elif state == "published":
        print(f"::notice::{name} {version} is already published with these {len(built)} files: "
              f"nothing to upload")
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
            f.write(f"state={state}\nupload={'true' if upload else 'false'}\n")
    return 1 if args.mode == "push" and state == "conflict" else 0


if __name__ == "__main__":
    sys.exit(main())
