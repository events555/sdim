"""Checks on .github/scripts/pypi_release_state.py, which decides whether publish.yml uploads.

PyPI's answer comes from a fake opener or a local JSON file: no test reaches the network.
"""

import importlib.util
import io
import json
import os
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


def run(release, mode, opener, monkeypatch, capsys):
    out = release / "github_output"
    out.write_text("")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    code = state.main(["--mode", mode, "--root", str(release), str(release / "dist")], opener=opener)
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
    assert (got, outputs) == (code, {"state": expected, "upload": "true" if uploads else "false"})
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
    assert (got, outputs) == (0, {"state": expected, "upload": "false"})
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
