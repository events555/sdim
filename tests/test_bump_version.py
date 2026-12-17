"""Checks on `.github/scripts/bump_version.sh --check`, run on a small copy of the release files."""

import os
import shutil
import subprocess
import sys

import pytest

# bump_version.sh is a bash script that reads the checkout with git. On Windows runners `bash` can be
# WSL's launcher, which has no distribution installed, and the no-compiler container has no git.
pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="bash scripts for Linux and macOS hosts"),
    pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git"),
]

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, ".github", "scripts", "bump_version.sh")

RELEASED = """# Changelog

## [1.0.0] - 2026-01-01

- First release

[1.0.0]: https://pypi.org/project/sdim/1.0.0/

## [1.1.0] - 2026-02-02

- Second release

[1.1.0]: https://pypi.org/project/sdim/1.1.0/
"""

UNRELEASED = "\n## Unreleased\n\n- Next\n"


def checkout(tmp_path, version="1.1.0", changelog=RELEASED):
    """The files bump_version.sh reads, for a checkout at `version` released on 2026-02-02."""
    root = tmp_path / "repo"
    (root / ".github" / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / ".github" / "scripts" / "bump_version.sh")
    (root / "sdim").mkdir()
    (root / "sdim" / "__init__.py").write_text("")
    (root / "shepherd").mkdir()
    (root / "pyproject.toml").write_text(f'[project]\nname = "sdim"\nversion = "{version}"\n')
    (root / "CITATION.cff").write_text(f'version: "{version}"\r\ndate-released: "2026-02-02"\r\n')
    (root / "CHANGELOG.md").write_text(changelog)
    (root / "shepherd" / "pyproject.toml").write_text('# sdim is pinned to 1.1.x: x\ndependencies = ["sdim>=1.1,<1.2"]\n')
    return root


def check(root):
    if shutil.which("git"):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    result = subprocess.run(["bash", str(root / ".github" / "scripts" / "bump_version.sh"), "--check"],
                            capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def test_a_released_checkout_passes(tmp_path):
    code, out = check(checkout(tmp_path))
    assert code == 0, out


def test_an_unreleased_section_after_the_newest_release_passes(tmp_path):
    """Work for the next version, which the next bump releases: a docs or a fix pull request."""
    code, out = check(checkout(tmp_path, changelog=RELEASED + UNRELEASED))
    assert code == 0, out


@pytest.mark.parametrize("version", ["1.2.0", "1.0.0"])
def test_a_wrong_version_fails_with_an_unreleased_section(tmp_path, version):
    root = checkout(tmp_path, changelog=RELEASED + UNRELEASED)
    (root / "pyproject.toml").write_text(f'[project]\nname = "sdim"\nversion = "{version}"\n')
    code, out = check(root)
    assert code == 1 and "FAIL CITATION.cff version 1.1.0, pyproject.toml %s" % version in out, out


def test_an_unreleased_section_before_a_release_fails(tmp_path):
    changelog = RELEASED.replace("## [1.1.0]", UNRELEASED.strip() + "\n\n## [1.1.0]")
    code, out = check(checkout(tmp_path, changelog=changelog))
    assert code == 1 and "before a release heading" in out, out


def test_two_unreleased_sections_fail(tmp_path):
    code, out = check(checkout(tmp_path, changelog=RELEASED + UNRELEASED + UNRELEASED))
    assert code == 1 and "2 '## Unreleased' sections" in out, out
