"""Checks on .github/scripts/pypi_release_state.py, which decides whether publish.yml uploads.

PyPI's answer comes from a fake opener or a local JSON file: no test reaches the network.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.error

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, ".github", "scripts", "pypi_release_state.py")

_spec = importlib.util.spec_from_file_location("pypi_release_state", SCRIPT)
state = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(state)

FILES = {
    "sdim-9.9.9.tar.gz": b"sdist",
    "sdim-9.9.9-py3-none-any.whl": b"pure",
    "sdim-9.9.9-cp313-cp313-manylinux_2_28_x86_64.whl": b"native",
}


@pytest.fixture
def release(tmp_path):
    """A pyproject.toml of version 9.9.9 and a dist/ with three files."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "sdim"\nversion = "9.9.9"\n')
    dist = tmp_path / "dist"
    dist.mkdir()
    for name, data in FILES.items():
        (dist / name).write_bytes(data)
    return tmp_path


def sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def answer(files):
    """PyPI's JSON API answer for one version with these file names and contents."""
    return {"info": {"version": "9.9.9"},
            "urls": [{"filename": n, "digests": {"sha256": sha(d), "md5": "x"}} for n, d in files.items()]}


class Opener:
    """Stands in for urllib.request.urlopen: returns `data` as JSON, or raises an HTTP error."""

    def __init__(self, data=None, code=None):
        self.data, self.code, self.urls = data, code, []

    def __call__(self, url, timeout):
        self.urls.append(url)
        if self.code is not None:
            raise urllib.error.HTTPError(url, self.code, "error", {}, io.BytesIO(b""))
        return io.BytesIO(json.dumps(self.data).encode())


def run(release, mode, opener, monkeypatch, capsys, before=None, git=subprocess.run):
    out = release / "github_output"
    out.write_text("")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    extra = [] if before is None else ["--before", before]
    code = state.main(["--mode", mode, "--root", str(release), *extra, str(release / "dist")],
                      opener=opener, run=git)
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    return code, outputs, capsys.readouterr().out


SOME = dict(list(FILES.items())[:2])
CASES = {
    # name: (PyPI's files or an HTTP code, state, push exit code, push uploads)
    "unknown version (404)": (404, "new", 0, True),
    "nothing of this version": ({}, "new", 0, True),
    "every file, same sha256": (FILES, "published", 0, False),
    "every file and one more": ({**FILES, "sdim-9.9.9-cp311-cp311-win_amd64.whl": b"w"}, "published", 0, False),
    "some files, same sha256": (SOME, "partial", 0, True),
    "a file with another sha256": ({**SOME, "sdim-9.9.9.tar.gz": b"another build"}, "conflict", 1, False),
}


@pytest.mark.parametrize("case", list(CASES))
def test_push_uploads_only_what_pypi_does_not_have_from_this_build(case, release, monkeypatch, capsys):
    remote, expected, code, uploads = CASES[case]
    opener = Opener(code=remote) if isinstance(remote, int) else Opener(answer(remote))
    got, outputs, text = run(release, "push", opener, monkeypatch, capsys)
    assert opener.urls == ["https://pypi.org/pypi/sdim/9.9.9/json"]
    assert (got, outputs) == (code, {"state": expected, "upload": "true" if uploads else "false",
                                     "version_changed": "true"})
    assert "Treating the version as changed: the push has no previous commit" in text
    if expected == "conflict":
        assert "::error::sdim-9.9.9.tar.gz is on PyPI with sha256" in text
        assert "Bump the version" in text
    elif expected == "published":
        assert "::notice::sdim 9.9.9 is already published" in text and "nothing to upload" in text
    elif expected == "partial":
        assert "::notice::sdim 9.9.9: 2 of 3 files are on PyPI" in text and "uploading the other 1" in text


@pytest.mark.parametrize("case", list(CASES))
def test_pull_request_reports_with_a_notice_and_never_fails(case, release, monkeypatch, capsys):
    remote, expected, _, _ = CASES[case]
    opener = Opener(code=remote) if isinstance(remote, int) else Opener(answer(remote))
    got, outputs, text = run(release, "pr", opener, monkeypatch, capsys)
    assert (got, outputs) == (0, {"state": expected, "upload": "false", "version_changed": "true"})
    assert "::error::" not in text
    if expected == "new":
        assert "::notice::sdim 9.9.9 is not on PyPI: merging this pull request publishes its 3 files" in text
    else:
        assert "::notice::sdim 9.9.9 is already on PyPI" in text
        assert "merging this pull request will not publish it" in text


@pytest.mark.parametrize("mode, code", [("push", 1), ("pr", 0)])
def test_pypi_that_cannot_be_read_stops_a_push_and_warns_a_pull_request(mode, code, release, monkeypatch, capsys):
    got, outputs, text = run(release, mode, Opener(code=503), monkeypatch, capsys)
    assert got == code and outputs == {}
    assert ("::error::could not read" if mode == "push" else "::warning::could not read") in text


def test_an_answer_that_is_not_the_json_api_stops_a_push(release, monkeypatch, capsys):
    got, outputs, text = run(release, "push", Opener({"releases": {}}), monkeypatch, capsys)
    assert got == 1 and outputs == {} and "not an answer of PyPI's JSON API" in text


def test_an_empty_dist_is_an_error(release, monkeypatch, capsys):
    for name in FILES:
        (release / "dist" / name).unlink()
    got, outputs, text = run(release, "push", Opener({}), monkeypatch, capsys)
    assert got == 1 and "::error::no distributions" in text


def test_command_line_with_a_json_file_and_a_url(release, tmp_path):
    """The script as publish.yml runs it, with PyPI's answer read from a file."""
    answer_file = tmp_path / "answer.json"
    answer_file.write_text(json.dumps(answer(SOME)))
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    result = subprocess.run([sys.executable, SCRIPT, "--mode", "push", "--root", str(release),
                             "--json-file", str(answer_file), str(release / "dist")],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 of 3 files are on PyPI" in result.stdout
    opener = Opener(code=404)
    assert state.pypi_files("https://example.invalid/x.json", opener) == {}
    assert opener.urls == ["https://example.invalid/x.json"]


BEFORE = "a" * 40


class Git:
    """Stands in for subprocess.run on the two git commands of `version_at`: the fetch succeeds
    and `git show <commit>:pyproject.toml` gives `version`, unless `fails`."""

    def __init__(self, version=None, fails=False):
        self.version, self.fails, self.commands = version, fails, []

    def __call__(self, command, cwd, check, capture_output, text):
        self.commands.append(command)
        if self.fails:
            raise subprocess.CalledProcessError(128, command, "", "fatal: remote error: upload-pack: not our ref")
        stdout = f'[project]\nname = "sdim"\nversion = "{self.version}"\n' if command[1] == "show" else ""
        return subprocess.CompletedProcess(command, 0, stdout, "")


OTHER_BUILD = {n: d + b" rebuilt" for n, d in FILES.items()}
KEPT = {
    # name: (PyPI's files or an HTTP code, state, exit code, uploads)
    "every file name, other sha256": (OTHER_BUILD, "published", 0, False),
    "every file name, same sha256": (FILES, "published", 0, False),
    "no file of the version (404)": (404, "new", 0, True),
    "no file of the version": ({}, "new", 0, True),
    "some file names, other sha256": (dict(list(OTHER_BUILD.items())[:2]), "incomplete", 1, False),
    "some file names, same sha256": (SOME, "incomplete", 1, False),
}


@pytest.mark.parametrize("case", list(KEPT))
def test_a_push_that_keeps_the_version_decides_by_file_names(case, release, monkeypatch, capsys):
    """A documentation fix after a release rebuilds other files of the same version: it uploads
    nothing when PyPI has every name, everything when it has none, and stops when it has some."""
    remote, expected, code, uploads = KEPT[case]
    opener = Opener(code=remote) if isinstance(remote, int) else Opener(answer(remote))
    git = Git("9.9.9")
    got, outputs, text = run(release, "push", opener, monkeypatch, capsys, BEFORE, git)
    assert git.commands == [["git", "fetch", "--quiet", "--no-tags", "--depth=1", "origin", BEFORE],
                            ["git", "show", f"{BEFORE}:pyproject.toml"]]
    assert (got, outputs) == (code, {"state": expected, "upload": "true" if uploads else "false",
                                     "version_changed": "false"})
    assert "Version before the push: 9.9.9; after: 9.9.9" in text
    if expected == "published":
        assert "::notice::sdim 9.9.9 is already published and this push keeps the version" in text
    elif expected == "incomplete":
        assert "::error::PyPI has 2 of the 3 files of sdim 9.9.9, without " \
               "sdim-9.9.9-cp313-cp313-manylinux_2_28_x86_64.whl" in text
        assert "Re-run the failed jobs of the original release run" in text and "bump the version" in text


@pytest.mark.parametrize("case", ["a file with another sha256", "every file, same sha256",
                                  "some files, same sha256", "nothing of this version"])
def test_a_push_that_changes_the_version_keeps_the_hash_rules(case, release, monkeypatch, capsys):
    remote, expected, code, uploads = CASES[case]
    got, outputs, text = run(release, "push", Opener(answer(remote)), monkeypatch, capsys, BEFORE, Git("9.9.8"))
    assert (got, outputs) == (code, {"state": expected, "upload": "true" if uploads else "false",
                                     "version_changed": "true"})
    assert "Version before the push: 9.9.8; after: 9.9.9" in text


@pytest.mark.parametrize("before, git, why", [
    ("0" * 40, Git("9.9.9"), "the push has no previous commit (a new branch or a force push)"),
    ("", Git("9.9.9"), "the push has no previous commit (a new branch or a force push)"),
    ("not-a-sha", Git("9.9.9"), "'not-a-sha' is not a commit id"),
    (BEFORE, Git(fails=True), f"could not read pyproject.toml at {BEFORE} (fatal: remote error"),
])
def test_a_push_without_a_readable_previous_version_counts_as_a_changed_version(before, git, why, release,
                                                                                monkeypatch, capsys):
    """Then the hash rules apply: here a file of another build is on PyPI, so the push fails
    rather than taking the version as already published."""
    got, outputs, text = run(release, "push", Opener(answer(OTHER_BUILD)), monkeypatch, capsys, before, git)
    assert (got, outputs) == (1, {"state": "conflict", "upload": "false", "version_changed": "true"})
    assert "Treating the version as changed: " + why in text
    if before != BEFORE:
        assert git.commands == []


def test_a_pull_request_reads_no_previous_version(release, monkeypatch, capsys):
    git = Git("9.9.9")
    got, outputs, _ = run(release, "pr", Opener(answer(OTHER_BUILD)), monkeypatch, capsys, BEFORE, git)
    assert got == 0 and outputs["upload"] == "false" and git.commands == []


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
def test_version_at_fetches_the_previous_commit_alone(tmp_path):
    """The real git commands, against a local origin: a clone of the last commit only, as
    actions/checkout makes it, fetches the commit before it and reads its version."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    shas = []
    for version in ("9.9.8", "9.9.9"):
        (origin / "pyproject.toml").write_text(f'[project]\nname = "sdim"\nversion = "{version}"\n')
        if not shas:
            subprocess.run(git + ["init", "-q", str(origin)], check=True)
        subprocess.run(git + ["-C", str(origin), "add", "-A"], check=True)
        subprocess.run(git + ["-C", str(origin), "commit", "-q", "-m", version], check=True)
        shas.append(subprocess.run(["git", "-C", str(origin), "rev-parse", "HEAD"], check=True,
                                   capture_output=True, text=True).stdout.strip())
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--depth=1", origin.as_uri(), str(clone)], check=True)
    assert state.version_at(shas[0], str(clone)) == ("9.9.8", "")
    assert state.version_at(shas[1], str(clone)) == ("9.9.9", "")
    version, why = state.version_at("b" * 40, str(clone))
    assert version is None and why.startswith("could not read pyproject.toml at " + "b" * 40)
