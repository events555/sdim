"""Checks on .github/scripts/github_releases.py, which makes the GitHub releases for publish.yml.

The history is a small git repository. GitHub and PyPI are fakes, so no test reaches the network.
"""

import importlib.util
import io
import json
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, ".github", "scripts", "github_releases.py")

_spec = importlib.util.spec_from_file_location("github_releases", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def section(version, text=None):
    return f"## [{version}] - 2026-01-01\n\n{text or f'- Change of {version}'}\n\n[{version}]: https://pypi.org/{version}/\n\n"


class World:
    """A git repository, and what GitHub and PyPI have. It stands in for subprocess.run and urlopen."""

    def __init__(self, root):
        self.root, self.tags, self.releases, self.pypi, self.made = root, {}, [], {}, []
        self.refuse = set()
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        config = ["-c", "user.name=a", "-c", "user.email=a@b.c", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *config, *args], cwd=self.root, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, version, workflow="one", changelog=()):
        (self.root / "pyproject.toml").write_text(f'[project]\nname = "sdim"\nversion = "{version}"\n')
        (self.root / "CHANGELOG.md").write_text("# Changelog\n\n" + "".join(changelog))
        folder = self.root / ".github" / "workflows"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "a.yml").write_text(workflow)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", version)
        return self.git("rev-parse", "HEAD")

    def run(self, command, input=None, **options):
        if command[:2] == ["git", "ls-remote"]:
            out = "".join(f"{commit}\trefs/tags/{name}\n" for name, commit in self.tags.items())
        elif command[:2] == ["gh", "api"]:
            out = "\n".join(self.releases)
        elif command[:3] == ["gh", "release", "create"]:
            if command[3] in self.refuse:
                raise subprocess.CalledProcessError(1, command, "", "HTTP 422")
            self.made.append((command[3], command[command.index("--target") + 1], input, command[4:]))
            out = ""
        else:
            assert command[0] == "git", command
            return subprocess.run(command, input=input, **options)
        return subprocess.CompletedProcess(command, 0, out, "")

    def opener(self, url, timeout):
        assert url == "https://pypi.org/pypi/sdim/json"
        return io.BytesIO(json.dumps({"releases": {v: [{}] * n for v, n in self.pypi.items()}}).encode())

    def main(self, *args):
        return script.main(["--repo", "o/r", "--root", str(self.root), *args], opener=self.opener, run=self.run)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@needs_git
def test_every_missing_release_is_made_on_the_first_commit_of_its_version(world):
    world.commit("1.4.0")
    world.commit("9.0.0")
    first = world.commit("9.0.1")
    world.commit("9.0.1", changelog=["later"])
    log = [section(v) for v in ("1.4.0", "9.0.0", "9.0.1", "9.0.2")]
    second = world.commit("9.0.2", changelog=log)
    world.pypi, world.releases = {"1.4.0": 2, "9.0.0": 2, "9.0.1": 2}, ["v9.0.0"]
    assert world.main("--current-is-published") == 0
    assert [(tag, commit, text) for tag, commit, text, _ in world.made] == [
        ("v9.0.1", first, "- Change of 9.0.1\n"), ("v9.0.2", second, "- Change of 9.0.2\n")]
    for (tag, _, _, options), latest in zip(world.made, ("false", "true")):
        assert f"--latest={latest}" in options and "--prerelease" not in options
        assert options[options.index("--title") + 1] == tag and options[options.index("--repo") + 1] == "o/r"


@needs_git
@pytest.mark.parametrize("state", ("new", "partial", "published", ""))
def test_the_tag_of_an_upload_is_on_its_commit(world, state):
    """A fix can follow the commit that set the version before the version is published."""
    old = world.commit("9.0.1")
    first = world.commit("9.0.2")
    fixed = world.commit("9.0.2", changelog=[section("9.0.1"), section("9.0.2")])
    world.pypi = {"9.0.1": 1}
    assert world.main("--current-is-published", "--state", state) == 0
    assert [made[:2] for made in world.made] == [("v9.0.1", old),
                                                 ("v9.0.2", fixed if state in ("new", "partial") else first)]


@needs_git
def test_the_commit_of_an_upload_can_change_the_workflows(world):
    world.commit("9.0.2")
    last = world.commit("9.0.2", workflow="two", changelog=[section("9.0.2")])
    assert world.main("--current-is-published") == 1 and not world.made
    assert world.main("--current-is-published", "--state", "new") == 0 and world.made[0][:2] == ("v9.0.2", last)


@needs_git
def test_the_first_parents_count(world):
    world.commit("9.0.0")
    world.git("checkout", "-q", "-b", "side")
    world.commit("9.0.1")
    side = world.commit("9.0.1", changelog=[section("9.0.1")])
    world.git("checkout", "-q", "main")
    world.git("merge", "-q", "--no-ff", "-m", "merge", side)
    world.pypi = {"9.0.1": 1}
    assert world.main() == 0
    assert [made[1] for made in world.made] == [world.git("rev-parse", "HEAD")]


@needs_git
def test_a_version_needs_a_file_on_pypi_unless_it_was_just_published(world, capsys):
    world.commit("9.0.1", changelog=[section("9.0.1")])
    world.pypi = {"9.0.1": 0}
    assert world.main() == 0 and not world.made
    assert "Every published version has its release" in capsys.readouterr().out
    assert world.main("--current-is-published") == 0 and len(world.made) == 1


@needs_git
def test_a_dry_run_makes_nothing(world, capsys):
    commit = world.commit("9.0.1", changelog=[section("9.0.1")])
    assert world.main("--current-is-published", "--dry-run") == 0 and not world.made
    out = capsys.readouterr().out
    assert f"would make v9.0.1 on {commit}" in out and "- Change of 9.0.1\n" in out


@needs_git
@pytest.mark.parametrize("dry", (False, True))
def test_a_tag_on_another_commit_is_an_error_and_the_others_are_made(world, dry, capsys):
    other = world.commit("9.0.0")
    first = world.commit("9.0.1")
    world.commit("9.0.2", changelog=[section("9.0.1"), section("9.0.2")])
    world.tags, world.pypi = {"v9.0.1": other}, {"9.0.1": 1, "9.0.2": 1}
    assert world.main(*["--dry-run"] * dry) == (0 if dry else 1)
    out = capsys.readouterr().out
    assert f"::{'warning' if dry else 'error'}::v9.0.1: the tag is on {other}, but 9.0.1 was released from {first}" in out
    assert [made[0] for made in world.made] == ([] if dry else ["v9.0.2"])


@needs_git
def test_a_commit_with_other_workflows_needs_its_tag(world, capsys):
    """GitHub refuses a new tag there to the token of a workflow, but not a release for a tag that exists."""
    first = world.commit("9.0.1")
    world.commit("9.0.2", workflow="two", changelog=[section("9.0.1"), section("9.0.2")])
    world.pypi = {"9.0.1": 1, "9.0.2": 1}
    assert world.main() == 1
    assert f"git push https://github.com/o/r {first}:refs/tags/v9.0.1" in capsys.readouterr().out
    assert [made[0] for made in world.made] == ["v9.0.2"]
    world.tags, world.releases = {"v9.0.1": first}, ["v9.0.2"]
    assert world.main() == 0
    assert world.made[1][:2] == ("v9.0.1", first) and "--latest=false" in world.made[1][3]


@needs_git
def test_a_release_that_gh_refuses_does_not_stop_the_others(world, capsys):
    world.commit("9.0.1")
    world.commit("9.0.2", changelog=[section("9.0.1"), section("9.0.2")])
    world.pypi, world.refuse = {"9.0.1": 1, "9.0.2": 1}, {"v9.0.1"}
    assert world.main() == 1 and [made[0] for made in world.made] == ["v9.0.2"]
    assert "::error::v9.0.1: gh could not make the release: HTTP 422" in capsys.readouterr().out


@needs_git
def test_a_pre_release_is_never_the_latest(world):
    world.commit("9.0.2")
    world.commit("9.1.0rc1", changelog=[section("9.0.2"), section("9.1.0rc1")])
    world.pypi = {"9.0.2": 1, "9.1.0rc1": 1}
    assert world.main() == 0
    assert ["--latest=true" in made[3] for made in world.made] == [True, False]
    assert ["--prerelease" in made[3] for made in world.made] == [False, True]


@needs_git
def test_a_shallow_checkout_is_refused(world, tmp_path_factory, capsys):
    world.commit("9.0.0")
    world.commit("9.0.1", changelog=[section("9.0.1")])
    copy = tmp_path_factory.mktemp("shallow")
    subprocess.run(["git", "clone", "-q", "--depth=1", world.root.as_uri(), str(copy)], check=True)
    world.root, world.pypi = copy, {"9.0.1": 1}
    assert world.main() == 1 and not world.made
    assert "the checkout is shallow" in capsys.readouterr().out


def test_versions_sort_with_pre_releases_first():
    versions = ["9.0.0", "9.0.10", "9.0.9", "9.1.0rc1", "9.1.0", "9.1.0a2", "9.1.0b1"]
    assert sorted(versions, key=script.key) == ["9.0.0", "9.0.9", "9.0.10", "9.1.0a2", "9.1.0b1", "9.1.0rc1", "9.1.0"]
    assert script.key("Unreleased") is None and script.key("9.0") is None


def test_the_sections_of_the_changelog():
    with open(os.path.join(REPO, "CHANGELOG.md"), encoding="utf-8") as f:
        whole = f.read()
    found = script.sections(whole + "\n## Unreleased\n\n- Later\n")
    assert list(found) == re.findall(r"^## \[(\d[^\]]*)\]", whole, re.M)
    for version, text in found.items():
        assert text.strip() and f"\n[{version}]: " not in text and "\n## " not in text and "- Later" not in text


def test_a_text_that_github_would_refuse_is_cut_before_an_entry():
    entries = "".join(f"- Entry {i} {'x' * 90}\n" for i in range(3000))
    text = script.shortened(entries, "o/r", "v9.0.0")
    assert len(text) < 125_000 and "https://github.com/o/r/blob/v9.0.0/CHANGELOG.md" in text
    kept = text.split("\n\n")[0]
    assert entries.startswith(kept + "\n- Entry ")
    assert script.shortened("- Short\n", "o/r", "v9.0.0") == "- Short\n"
