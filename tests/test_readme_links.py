"""
The READMEs that PyPI shows (README.md for sdim, shepherd/README.md for shepherd) link only with
absolute URLs, since PyPI resolves neither relative links nor links to a heading of the page.
A link into this repository on GitHub names a file that exists, and a heading that it has.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/events555/sdim"
READMES = ["README.md", "shepherd/README.md"]


def _links(text: str) -> list[str]:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    inline = re.findall(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)", text)
    reference = re.findall(r"^\s*\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)", text, flags=re.M)
    html = re.findall(r"(?:href|src)\s*=\s*[\"']([^\"']+)[\"']", text)
    return inline + reference + html


def _anchors(path: Path) -> set[str]:
    """The ids GitHub gives the headings of a Markdown file."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    anchors, seen = set(), {}
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*#*\s*$", text, flags=re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


@pytest.mark.parametrize("readme", READMES)
def test_pypi_readme_links_are_absolute_and_resolve(readme):
    links = _links((ROOT / readme).read_text(encoding="utf-8"))
    assert links
    relative = [link for link in links if not re.match(r"(https?|mailto):", link)]
    assert relative == [], f"{readme} has links that PyPI cannot resolve: {relative}"
    for link in links:
        if not link.startswith(REPO + "/") and not link.startswith(REPO + "#"):
            continue
        target, _, anchor = link[len(REPO):].partition("#")
        match = re.fullmatch(r"/(?:blob|tree)/main/(.+)", target)
        path = ROOT / unquote(match.group(1)) if match else ROOT / "README.md"
        assert target in ("", "/") or match, link
        assert path.exists(), link
        if anchor:
            assert path.suffix == ".md" and unquote(anchor) in _anchors(path), link
