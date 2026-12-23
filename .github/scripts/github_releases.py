"""Make the GitHub releases that are missing for published versions.

    python .github/scripts/github_releases.py --repo events555/sdim --current-is-published --state new
    python .github/scripts/github_releases.py --repo events555/sdim --dry-run

A version gets a release if it is 2.0.0 or later, has a section in CHANGELOG.md, has a file on
PyPI and has no release yet. So a run also makes what an earlier one left out. The release and
its tag are called vX.Y.Z. Its text is the version's section of CHANGELOG.md without the heading
and without the link at the end. Releases that exist are never changed. The highest
version is marked as the latest, and a pre-release never is.

--state is what pypi_release_state.py found for the version of pyproject.toml. With "new" or
"partial" this run has uploaded the files, so the tag of that version goes on HEAD. For any other
version it goes on the first commit of the branch (first parents of HEAD) that has the version in
pyproject.toml.

--current-is-published counts the version of pyproject.toml as published without asking PyPI,
which can take a minute to show a new version. publish.yml passes it after its publish job.

Two cases are errors for a version, and the others are still made:

    A tag of that name is on another commit.
    There is no tag, and the commit has other files in .github/workflows than HEAD. GitHub does
    not let the token of a workflow make a tag there. Someone who may push makes the tag once, and
    the next run makes the release. The message has the command.

The script needs the whole history (fetch-depth: 0), git and gh, which reads GH_TOKEN. It exits 1
after an error. With --dry-run it only prints what it would make, reports errors as warnings and
exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.request

PYPI_JSON = "https://pypi.org/pypi/{name}/json"
FIRST = "2.0.0"
# GitHub refuses a release text of more than 125,000 characters.
MAX_TEXT = 120_000


def key(version: str) -> tuple | None:
    """The sort key of X.Y.Z or of a pre-release X.Y.ZaN, bN or rcN, None for any other text."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?", version)
    if m is None:
        return None
    # "z" sorts a release after its pre-releases.
    return int(m[1]), int(m[2]), int(m[3]), m[4] or "z", int(m[5] or 0)


def is_final(version: str) -> bool:
    return key(version) is not None and key(version)[3] == "z"


def sections(changelog: str) -> dict[str, str]:
    """Version -> text of its section, without the heading and the link `[X.Y.Z]: ...`."""
    parts = re.split(r"^## (.*)$", changelog, flags=re.M)
    out = {}
    for heading, text in zip(parts[1::2], parts[2::2]):
        m = re.match(r"\[([^\]]+)\]", heading)
        if m and key(m[1]):
            out[m[1]] = re.sub(r"^\[%s\]: \S+[ \t]*$" % re.escape(m[1]), "", text, flags=re.M).strip() + "\n"
    return out


def shortened(text: str, repo: str, tag: str) -> str:
    """The text, cut before an entry if GitHub would refuse its length, with a link to the rest."""
    if len(text) <= MAX_TEXT:
        return text
    end = max(text.rfind("\n- ", 0, MAX_TEXT), text.rfind("\n#", 0, MAX_TEXT))
    if end <= 0:
        end = MAX_TEXT
    link = f"https://github.com/{repo}/blob/{tag}/CHANGELOG.md"
    return f"{text[:end].rstrip()}\n\nThe section is too long for this page. The rest is in [CHANGELOG.md]({link}).\n"


class Repository:
    def __init__(self, repo: str, root: str, run=subprocess.run):
        self.repo, self.root, self._run = repo, root, run

    def output(self, *command: str, text: str | None = None) -> str:
        return self._run(list(command), cwd=self.root, check=True, capture_output=True, encoding="utf-8",
                         input=text).stdout

    def first_commits(self) -> dict[str, str]:
        """Version -> the first commit on the first parents of HEAD that has it in pyproject.toml."""
        if self.output("git", "rev-parse", "--is-shallow-repository").strip() != "false":
            raise ValueError("the checkout is shallow, and the first commit of a version needs the whole history")
        out = {}
        for commit in self.output("git", "log", "--first-parent", "--reverse", "--format=%H", "HEAD", "--",
                                  "pyproject.toml").split():
            try:
                version = tomllib.loads(self.output("git", "show", f"{commit}:pyproject.toml"))["project"]["version"]
            except (subprocess.CalledProcessError, tomllib.TOMLDecodeError, KeyError):
                continue        # an old commit without the file or without a [project] version
            out.setdefault(version, commit)
        return out

    def tags(self) -> dict[str, str]:
        """Tag -> commit on GitHub. An annotated tag has a second line, `^{}`, with its commit."""
        out = {}
        for line in self.output("git", "ls-remote", "--tags", f"https://github.com/{self.repo}").splitlines():
            commit, ref = line.split("\t")
            name = ref.removeprefix("refs/tags/")
            if name.endswith("^{}"):
                out[name[:-3]] = commit
            else:
                out.setdefault(name, commit)
        return out

    def releases(self) -> set[str]:
        """The tags that have a release."""
        return set(self.output("gh", "api", "--paginate", f"repos/{self.repo}/releases?per_page=100", "--jq",
                               ".[].tag_name").split())

    def same_workflows(self, commit: str) -> bool:
        return not self.output("git", "diff", "--name-only", commit, "HEAD", "--", ".github/workflows").strip()

    def make(self, tag: str, commit: str, text: str, latest: bool, final: bool) -> None:
        self.output("gh", "release", "create", tag, "--repo", self.repo, "--target", commit, "--title", tag,
                    "--notes-file", "-", f"--latest={'true' if latest else 'false'}",
                    *([] if final else ["--prerelease"]), text=text)


def on_pypi(name: str, opener=urllib.request.urlopen) -> set[str]:
    """The versions that have a file on PyPI."""
    with opener(PYPI_JSON.format(name=name), timeout=30) as response:
        return {version for version, files in json.load(response)["releases"].items() if files}


def main(argv=None, opener=urllib.request.urlopen, run=subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name on GitHub")
    parser.add_argument("--root", default=".", help="the checkout")
    parser.add_argument("--current-is-published", action="store_true",
                        help="count the version of pyproject.toml as published")
    parser.add_argument("--state", default="", help="the state that pypi_release_state.py wrote for that version")
    parser.add_argument("--dry-run", action="store_true", help="only print what would be made")
    args = parser.parse_args(argv)
    problem = "::warning::" if args.dry_run else "::error::"
    failed = 0 if args.dry_run else 1

    repository = Repository(args.repo, args.root, run)
    try:
        with open(os.path.join(args.root, "pyproject.toml"), "rb") as f:
            project = tomllib.load(f)["project"]
        with open(os.path.join(args.root, "CHANGELOG.md"), encoding="utf-8") as f:
            texts = sections(f.read())
        published = on_pypi(project["name"], opener)
        if args.current_is_published:
            published.add(project["version"])
        released, tags, commits = repository.releases(), repository.tags(), repository.first_commits()
        if args.state in ("new", "partial"):
            commits[project["version"]] = repository.output("git", "rev-parse", "HEAD").strip()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"{problem}no release is made: {(getattr(e, 'stderr', '') or str(e)).strip()}")
        return failed

    wanted = sorted((v for v in texts if key(v) >= key(FIRST) and v in published and f"v{v}" not in released),
                    key=key)
    finals = [v for v in [*wanted, *(tag[1:] for tag in released if tag.startswith("v"))] if is_final(v)]
    highest = max(finals, key=key, default=None)
    errors = 0
    for version in wanted:
        tag, commit = f"v{version}", commits.get(version)
        if commit is None:
            errors += 1
            print(f"{problem}{tag}: no commit on this branch has version {version} in pyproject.toml")
            continue
        if tags.get(tag, commit) != commit:
            errors += 1
            print(f"{problem}{tag}: the tag is on {tags[tag]}, but {version} was released from {commit}. "
                  f"Move or delete the tag, or make the release by hand")
            continue
        if tag not in tags and not repository.same_workflows(commit):
            errors += 1
            print(f"{problem}{tag}: the workflows have changed since {commit}, so GitHub does not let this job make "
                  f"the tag. Make it once with: git push https://github.com/{args.repo} {commit}:refs/tags/{tag}")
            continue
        text, latest = shortened(texts[version], args.repo, tag), version == highest
        about = (f"{tag} on {commit}, {len(text)} characters{' (shortened)' if text != texts[version] else ''}, "
                 f"{'latest' if latest else 'not latest'}")
        if args.dry_run:
            print(f"::notice::would make {about}")
            print(text)
            continue
        try:
            repository.make(tag, commit, text, latest, is_final(version))
        except subprocess.CalledProcessError as e:
            errors += 1
            print(f"{problem}{tag}: gh could not make the release: {(e.stderr or '').strip()}")
        else:
            print(f"::notice::made {about}")
    if not wanted:
        print("Every published version has its release")
    return failed if errors else 0


if __name__ == "__main__":
    sys.exit(main())
