#!/usr/bin/env python3
"""Rewrite the documentation to the new notation: q is the qudit dimension, d the code distance.

The old notation wrote d for the qudit dimension and L for the code distance. This script changes,
deterministically and only in documentation, every standalone d that means the dimension into q and
every standalone L that means the distance into d (one simultaneous substitution, so no symbol is
changed twice). It touches:

- Markdown prose (*.md), outside fenced code, inline code, links, URLs, HTML and the sections that
  a generator rewrites (between ``<!-- BEGIN ...-->`` and ``<!-- END ...-->``);
- Python docstrings (the first-statement string of a module, class or function) and comments,
  outside fenced code and inline code. Skip doctest docstrings and documentation used as
  runtime input in the same file, including argparse descriptions;
- native C++ // comments, using the same restricted lexer as the checker.

It never touches identifiers, other string literals, test data or generated files.
``tools/check_ast_equiv.py`` proves that for the Python files.

How a symbol is classified. Each zone (a Markdown paragraph, table or heading; a docstring; a block
of comment lines) gets one decision from the symbols it contains, outside code:

- no q: d is the dimension and L the distance, so d -> q and L -> d;
- q and L but no d: q is already the dimension, so only L -> d;
- q and d: either d is already the distance or q means something else (a qudit, a probability),
  so the zone is kept as it is and listed.

An identifier in scope is not enough to classify a whole docstring: a method can describe a
formula mod q even though its parameter is named d. Protect parameter labels and reviewed
references to code, and use the file's notation for the remaining prose. Review the diff
against the previous integration head before committing, especially newly introduced formulas.

The reviewed exceptions are the RULES table at the end of this file: per file, a rule selects zones
(by a substring of the zone or by the Markdown section it is in) and fixes their decision, renames
a symbol that means something else (a probability q becomes r or t), or replaces exact text.
EXCLUDE lists the files that are left alone, and CODE_EDITS exact edits of comments in Markdown
code blocks. Rules are matched by content, not line numbers, so the script can be re-applied on a
later head. A rule that matches nothing is reported as stale; a zone with a doubtful automatic
decision that no rule covers is reported as unreviewed; the zones kept because q and d are both
present are listed.

Usage::

    python tools/notation_rewrite.py --check            # what would change; exit 1 if anything would
    python tools/notation_rewrite.py --apply            # rewrite the files in place
    python tools/notation_rewrite.py --dump zones.txt   # every zone with a symbol and its decision
    python tools/notation_rewrite.py --apply --only md  # Markdown (or: --only py, --only cpp)

The CHANGELOG entry records the passes that ran: the Markdown pass adds it, the Python pass adds a
sentence to it. A pass refuses to run on a tree where it already ran (the rewrite is not idempotent:
it would turn the new d, the distance, into q), unless ``--force`` is given; the Python pass needs
the Markdown pass first. So the Markdown commit can be merged early and the Python pass re-run on a
later head (``--apply --only py``), where the docstrings and comments are final.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import os
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass, field

if __package__:
    from .check_ast_equiv import NATIVE_SUFFIXES, docstring_parts, native_comments
else:
    from check_ast_equiv import NATIVE_SUFFIXES, docstring_parts, native_comments

# --------------------------------------------------------------------------------------------
# Symbols

# A standalone d, L or q: not part of a word or identifier, not an attribute (x.d), not quoted
# ('d', "d", `d`), not a LaTeX command or escape (\d), not a command-line option (--d), not a
# call (d(...)).
SYMBOL = re.compile(r"(?<![A-Za-z0-9_.'\"`\\])(?<!--)([dLq])(?![A-Za-z0-9_'\"`(])")
# The dimension as a subscript of a ring or field: Z_d, F_d, \mathbb{Z}_d, \mathbb{F}_d.
SUBSCRIPT = re.compile(r"(?:(?<![A-Za-z0-9_])[ZF]|\\mathbb\{[ZF]\})_(d)(?![A-Za-z0-9_])")
# The X map of qudit q is 2q in the backward kernels.
Q_AFTER_DIGIT = re.compile(r"(?<=[0-9])(q)(?![A-Za-z0-9_'\"`(])")
DIMENSION_FACTOR = re.compile(r"(?:(?<=\b2)|(?<=\.\.))(d)\b")
ARG_LABEL = re.compile(r"(?:^[ \t]*|, )([dLq])(?: \([^\n)]*\))?: ", re.M)

MAP_OLD = {"d": "q", "L": "d"}
# The CHANGELOG entry records which passes ran: the Markdown pass adds the entry (MARKER), the
# Python pass adds PY_MARKER to it. Each pass refuses to run twice (the rewrite is not idempotent).
MARKER = "Documentation notation: q is now the qudit dimension and d the code distance"
PY_MARKER = "Python docstrings and comments use the same notation."

KEEP, OLD, QL, AUTO = "keep", "old", "ql", "auto"


@dataclass
class Rule:
    """A reviewed decision for the zones a rule selects in one file.

    contains: a substring of the zone (whitespace-normalised); section: a regex matched against the
    titles of the enclosing Markdown headings; neither: every zone of the file. action: KEEP (no
    change), OLD (d -> q, L -> d), QL (L -> d only) or AUTO (the automatic decision, reviewed).
    subs: exact (old, new) replacements of zone text, applied before the symbol rewrite, each of
    which must match. optional: the selected passage exists only on some stream heads.
    code: inline code spans (exact text, backticks excluded) whose content is
    mathematics and is rewritten as prose. protect: exact substrings of the zone that are left as
    they are (quoted messages, names). rename: (symbol, letter) pairs; every standalone symbol of
    the prose is renamed to the letter after subs and before the symbol rewrite (a probability q
    becomes r so that the dimension can take q), and the letter must not be in the prose already.
    post: exact (old, new) replacements applied after the symbol rewrite (notes in the new
    notation). many: the rule may select more than one zone.
    """
    why: str
    contains: str | None = None
    section: str | None = None
    action: str = AUTO
    subs: tuple = ()
    code: tuple = ()
    protect: tuple = ()
    rename: tuple = ()
    post: tuple = ()
    many: bool = False
    optional: bool = False
    hits: int = 0


# RULES, EXCLUDE and CODE_EDITS are filled in at the end of this file, after the review.
RULES: dict[str, list[Rule]] = {}
# Files (globs) that are never rewritten, with the reason.
EXCLUDE: dict[str, str] = {}
# Exact edits outside the zones (comments in Markdown code blocks): path -> [(why, old, new)].
# Each old text must occur exactly once in the file.
CODE_EDITS: dict[str, list[tuple[str, str, str]]] = {}


# --------------------------------------------------------------------------------------------
# Zones


@dataclass
class Zone:
    path: str
    kind: str                 # "md", "doc", "comment" or "cpp"
    line: int                 # first line (1-based)
    text: str                 # the zone's text as it is in the file
    start: int                # offset of text in the file
    protected: list           # [(start, end)] offsets inside text that are not prose
    code_spans: list          # [(start, end, content_start, content_end)] inline code inside text
    section: tuple = ()       # Markdown heading titles enclosing the zone
    rule: Rule | None = None
    decision: str = ""
    reasons: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    edits: list = field(default_factory=list)   # [(start, end, new)] offsets inside text
    symbols: dict = field(default_factory=dict)
    final: str = ""           # the zone's text after the rewrite


INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
LINK_TARGET = re.compile(r"\]\([^)\s]*(?:\s+\"[^\"]*\")?\)")
URL = re.compile(r"(?:https?|ftp)://[^\s)>\]]+")
HTML = re.compile(r"<!--.*?-->|</?[A-Za-z][^>\n]*>", re.S)
REF_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)


def protected_spans(text: str) -> tuple[list, list]:
    spans, code = [], []
    for m in INLINE_CODE.finditer(text):
        spans.append((m.start(), m.end()))
        code.append((m.start(), m.end(), m.start(2), m.end(2)))
    for rx in (LINK_TARGET, URL, HTML, REF_DEF):
        spans.extend((m.start(), m.end()) for m in rx.finditer(text))
    return spans, code


def split_lines(text: str) -> list[str]:
    """Lines with their endings, split at newlines only (as the tokenizer does, unlike splitlines)."""
    parts = re.split(r"(?<=\n)", text)
    return parts[:-1] if parts and parts[-1] == "" else parts


def inside(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans)


FENCE = re.compile(r"^\s*(```+|~~~+)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
GEN_BEGIN = re.compile(r"^\s*<!--\s*BEGIN\b")
GEN_END = re.compile(r"^\s*<!--\s*END\b")
INDENTED = re.compile(r"^( {4,}|\t)\S")
LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s")


def markdown_zones(path: str, text: str) -> list[Zone]:
    lines = split_lines(text)
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    zones: list[Zone] = []
    heads: list[tuple[int, str]] = []
    fence = None
    generated = False
    indented = False
    last_text = ""            # the last non-blank line outside code
    prev_blank = True
    cur: list[int] = []

    def flush():
        if cur:
            a, b = offsets[cur[0]], offsets[cur[-1]] + len(lines[cur[-1]])
            z = Zone(path, "md", cur[0] + 1, text[a:b], a, [], [], section=tuple(t for _, t in heads))
            protect(z)
            zones.append(z)
            cur.clear()

    for i, ln in enumerate(lines):
        if generated:
            if GEN_END.match(ln):
                generated = False
            continue
        if fence:
            if ln.strip().startswith(fence) and ln.strip().strip(fence[0]) == "":
                fence = None
                prev_blank, last_text = False, ln
            continue
        if indented:
            if not ln.strip() or INDENTED.match(ln):
                continue
            indented = False
        # An indented code block: after a blank line, indented by 4 or more, and not the
        # continuation of a list item (the last text line is unindented and not a list item).
        if (prev_blank and INDENTED.match(ln) and last_text and not last_text[0].isspace()
                and not LIST_ITEM.match(last_text)):
            flush()
            indented = True
            continue
        prev_blank = not ln.strip()
        if ln.strip():
            last_text = ln
        m = FENCE.match(ln)
        if m:
            flush()
            fence = m.group(1)
            continue
        if GEN_BEGIN.match(ln):
            flush()
            generated = True
            continue
        h = HEADING.match(ln)
        if h:
            flush()
            level = len(h.group(1))
            heads[:] = [x for x in heads if x[0] < level] + [(level, h.group(2))]
            cur.append(i)
            flush()
            continue
        if not ln.strip():
            flush()
            continue
        cur.append(i)
    flush()
    return zones


# ---- Source comments and docstrings


def native_zones(path: str, text: str) -> list[Zone]:
    zones = []
    line, last = 1, 0
    for m in native_comments(text):
        line += text.count("\n", last, m.start())
        last = m.end()
        z = Zone(path, "cpp", line, m.group(), m.start(), [], [])
        protect(z)
        zones.append(z)
    return zones


DOCTEST = re.compile(r"^\s*(>>>|\.\.\.)(\s|$)")


def docstring_protection(text: str) -> list:
    """Fenced code and doctest lines inside a docstring token."""
    spans = []
    pos = 0
    fence = None
    fence_start = 0
    for ln in split_lines(text):
        s = ln.strip()
        if fence:
            if s.startswith(fence):
                spans.append((fence_start, pos + len(ln)))
                fence = None
        else:
            m = re.match(r"^\s*(```+|~~~+)", ln)
            if m:
                fence, fence_start = m.group(1), pos
            elif DOCTEST.match(ln):
                spans.append((pos, pos + len(ln)))
        pos += len(ln)
    if fence:
        spans.append((fence_start, len(text)))
    return spans


def python_zones(path: str, source: str) -> list[Zone]:
    tree = ast.parse(source, filename=path)
    lines = split_lines(source)
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    zones = []
    comment_block: list = []

    def off(rowcol):
        return offsets[rowcol[0] - 1] + rowcol[1]

    def flush_comments():
        if not comment_block:
            return
        a = off(comment_block[0].start)
        b = off(comment_block[-1].end)
        z = Zone(path, "comment", comment_block[0].start[0], source[a:b], a, [], [])
        protect(z)
        zones.append(z)
        comment_block.clear()

    prev_line_code = {}
    toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    docs = docstring_parts(tree, source, toks)
    for t in toks:
        if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                          tokenize.DEDENT, tokenize.ENDMARKER):
            prev_line_code[t.start[0]] = True
    for t in toks:
        if t.type == tokenize.COMMENT:
            full_line = not prev_line_code.get(t.start[0])
            if (comment_block and full_line and t.start[0] == comment_block[-1].start[0] + 1
                    and not prev_line_code.get(comment_block[-1].start[0])
                    and t.start[1] == comment_block[-1].start[1]):
                comment_block.append(t)
            else:
                flush_comments()
                comment_block.append(t)
                if not full_line:
                    flush_comments()
            continue
        if t.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            continue
        flush_comments()
        if t.type == tokenize.STRING and t.start in docs:
            a, b = off(t.start), off(t.end)
            z = Zone(path, "doc", t.start[0], source[a:b], a, [], [])
            protect(z)
            zones.append(z)
    flush_comments()
    return zones


# --------------------------------------------------------------------------------------------
# Decisions

DISTANCE_WORDS = re.compile(r"\b(distance|rounds?|memory|surface|repetition|rotated|unrotated|lattice)\b", re.I)


def normalise(s: str) -> str:
    return " ".join(s.split())


def find_symbols(zone: Zone, extra_code: tuple = ()) -> list[tuple[int, str]]:
    """Offsets (inside zone.text) of standalone symbols in prose, and in the code spans of extra_code."""
    wrapped = {(a, b) for a, b, ca, cb in zone.code_spans if zone.text[ca:cb] in extra_code}
    prot = [p for p in zone.protected if p not in wrapped]
    if zone.rule:
        for s in zone.rule.protect:
            prot.extend((m.start(), m.end()) for m in re.finditer(re.escape(s), zone.text))
    out = set()
    if zone.kind == "doc":
        # Quotes that delimit the docstring itself are not quotes around a symbol.
        start = re.match(r"""(?i:[ru]*)(\"\"\"|'''|"|')""", zone.text)
        if start:
            value = zone.text[start.end():-len(start[1])]
            for m in SYMBOL.finditer(value):
                p = start.end() + m.start(1)
                if not inside(p, prot):
                    out.add((p, m.group(1)))
    for rx in (SYMBOL, SUBSCRIPT, Q_AFTER_DIGIT, DIMENSION_FACTOR):
        for m in rx.finditer(zone.text):
            if not inside(m.start(1), prot):
                out.add((m.start(1), m.group(1)))
        # In a listed code span, a symbol next to the backticks counts too.
        for a, b, ca, cb in zone.code_spans:
            if (a, b) in wrapped:
                out.update((ca + m.start(1), m.group(1)) for m in rx.finditer(zone.text[ca:cb]))
    return sorted(out)


def decide(zone: Zone):
    rule = zone.rule
    extra_code = rule.code if rule else ()
    occ = find_symbols(zone, extra_code)
    counts = {s: sum(1 for _, x in occ if x == s) for s in "dLq"}
    zone.symbols = counts
    has_d, has_L, has_q = counts["d"] > 0, counts["L"] > 0, counts["q"] > 0
    if not (has_d or has_L):
        zone.decision = "none"
        return
    action = rule.action if rule else AUTO
    conv_d = conv_L = False
    if action == KEEP:
        zone.reasons.append("rule: keep")
    elif action == OLD:
        conv_d, conv_L = has_d, has_L
    elif action == QL:
        conv_L = has_L
    else:
        if has_q and has_d:
            zone.reasons.append("q and d both present")
        else:
            conv_d = has_d
            conv_L = has_L
    if conv_d and not has_L and DISTANCE_WORDS.search(zone.text):
        zone.flags.append("d -> q in a zone that talks about codes")
    zone.decision = ("d->q " if conv_d else "") + ("L->d" if conv_L else "")
    zone.decision = zone.decision.strip() or "keep"
    for p, s in occ:
        if s == "d" and conv_d:
            zone.edits.append((p, p + 1, "q"))
        elif s == "L" and conv_L:
            zone.edits.append((p, p + 1, "d"))


def protect(zone: Zone) -> None:
    """(Re)compute the parts of zone.text that are not prose."""
    prot, code = protected_spans(zone.text)
    if zone.kind == "doc":
        prot += docstring_protection(zone.text)
        prot.extend(m.span(1) for m in ARG_LABEL.finditer(zone.text))
    elif zone.kind == "comment":
        # The indentation before each comment line after the first.
        pos = 0
        for i, ln in enumerate(split_lines(zone.text)):
            if i:
                prot.append((pos, pos + ln.index("#")))
            pos += len(ln)
    for s in LITERALS.get(zone.path, ()):
        prot.extend(m.span() for m in re.finditer(re.escape(s), zone.text))
    zone.protected, zone.code_spans = prot, code


def apply_subs(zone: Zone, rule: Rule, problems: list) -> None:
    for old, new in rule.subs:
        if old not in zone.text:
            problems.append(f"{zone.path}:{zone.line}: substitution {old!r} matches nothing")
            continue
        zone.text = zone.text.replace(old, new)
    protect(zone)


def apply_renames(zone: Zone, rule: Rule, problems: list) -> None:
    for sym, letter in rule.rename:
        occ = [p for p, s in find_symbols(zone, rule.code) if s == sym]
        clash = re.compile(r"(?<![A-Za-z0-9_.'\"`\\])" + re.escape(letter) + r"(?![A-Za-z0-9_'\"`(])")
        wrapped = {(a, b) for a, b, ca, cb in zone.code_spans if zone.text[ca:cb] in rule.code}
        prot = [p for p in zone.protected if p not in wrapped]
        if any(not inside(m.start(), prot) for m in clash.finditer(zone.text)):
            problems.append(f"{zone.path}:{zone.line}: cannot rename {sym} to {letter}: "
                            f"{letter} is in the prose already")
            continue
        if not occ:
            problems.append(f"{zone.path}:{zone.line}: rename {sym} -> {letter} matches nothing")
            continue
        for p in sorted(occ, reverse=True):
            zone.text = zone.text[:p] + letter + zone.text[p + 1:]
        protect(zone)


def select_rule(zone: Zone, rules: list[Rule], problems: list):
    chosen = None
    for r in rules:
        ok = True
        if r.contains is not None and normalise(r.contains) not in normalise(zone.text):
            ok = False
        if r.section is not None and not any(re.search(r.section, t) for t in zone.section):
            ok = False
        if ok:
            if chosen is not None and chosen.contains is not None and r.contains is not None:
                problems.append(f"{zone.path}:{zone.line}: two rules select this zone "
                                f"({chosen.contains[:40]!r}, {r.contains[:40]!r})")
            # A contains-rule wins over a section rule, which wins over a file rule.
            rank = lambda x: 2 if x.contains is not None else 1 if x.section is not None else 0
            if chosen is None or rank(r) > rank(chosen):
                chosen = r
    if chosen:
        chosen.hits += 1
    return chosen


# --------------------------------------------------------------------------------------------
# Files


def tracked_files(root: str) -> list[str]:
    out = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True, capture_output=True, text=True)
    return [p for p in out.stdout.split("\0") if p.endswith((".md", ".py", *NATIVE_SUFFIXES))]


def process_file(root: str, path: str, problems: list) -> tuple[str, str, list[Zone]]:
    with open(os.path.join(root, path), encoding="utf-8", newline="") as fh:
        text = fh.read()
    if path.endswith(".md"):
        zones = markdown_zones(path, text)
    elif path.endswith(NATIVE_SUFFIXES):
        zones = native_zones(path, text)
    else:
        zones = python_zones(path, text)
    rules = RULES.get(path, [])
    for s in LITERALS.get(path, ()):
        if s not in text:
            problems.append(f"{path}: stale protected reference {s!r}")
    pieces, last = [], 0
    for z in zones:
        original = z.text
        if path == "sdim/tableau/MAGIC.md":
            # The note uses q both as a qudit index (including subscripts) and, once,
            # as a probability. Disambiguate these before introducing the dimension q.
            if "qd/(d-1)" in z.text:
                z.text = z.text.replace("qd/(d-1)", "t d/(d-1)").replace("$q$", "$t$")
            else:
                z.text = (z.text.replace("$q$", r"$\nu$").replace("q_g", r"\nu_g")
                          .replace(",q}", r",\nu}").replace("(t, q)", r"(t, \nu)"))
                z.text = re.sub(r"_q\b", r"_{\\nu}", z.text)
            protect(z)
        z.rule = select_rule(z, rules, problems) if rules else None
        if z.rule and z.rule.subs:
            apply_subs(z, z.rule, problems)
        if z.rule and z.rule.rename:
            apply_renames(z, z.rule, problems)
        decide(z)
        new = z.text
        for a, b, rep in sorted(z.edits, reverse=True):
            new = new[:a] + rep + new[b:]
        if z.rule:
            for s in z.rule.protect:
                if s not in z.text:
                    problems.append(f"{z.path}:{z.line}: protected text {s!r} matches nothing")
            spans = {z.text[ca:cb] for _, _, ca, cb in z.code_spans}
            for s in z.rule.code:
                if s not in spans:
                    problems.append(f"{z.path}:{z.line}: code span {s!r} matches nothing")
            for old, rep in z.rule.post:
                if old not in new:
                    problems.append(f"{z.path}:{z.line}: post-substitution {old!r} matches nothing")
                new = new.replace(old, rep)
        z.final = new
        pieces.append(text[last:z.start])
        pieces.append(new)
        last = z.start + len(original)
    pieces.append(text[last:])
    result = "".join(pieces)
    for why, old, new in CODE_EDITS.get(path, []):
        if text.count(old) != 1 or result.count(old) != 1:
            problems.append(f"{path}: code edit {old!r} ({why}) does not match exactly once")
            continue
        result = result.replace(old, new)
    return text, result, zones


def changelog_text(root: str) -> str:
    p = os.path.join(root, "CHANGELOG.md")
    if not os.path.isfile(p):
        return ""
    with open(p, encoding="utf-8", newline="") as fh:
        return fh.read()


def slug(title: str) -> str:
    """GitHub's anchor for a heading title."""
    title = re.sub(r"`([^`]*)`", r"\1", title.strip().lower())
    return re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


def heading_changes(zones: list[Zone]) -> list[tuple[str, str, str]]:
    """(path, old anchor, new anchor) of every Markdown heading whose rewrite changes its anchor."""
    out = []
    for z in zones:
        h = HEADING.match(z.text.rstrip("\n")) if z.kind == "md" else None
        if not h or z.final == z.text:
            continue
        new = z.final
        old_slug, new_slug = slug(h.group(2)), slug(HEADING.match(new.rstrip("\n")).group(2))
        if old_slug != new_slug:
            out.append((z.path, old_slug, new_slug))
    return out


def anchor_references(root: str, anchors: list[tuple[str, str, str]]) -> list[str]:
    """Every tracked file that links to one of the old anchors."""
    if not anchors:
        return []
    out = subprocess.run(["git", "-C", root, "ls-files"], check=True, capture_output=True, text=True)
    rx = re.compile("#(" + "|".join(re.escape(a) for _, a, _ in anchors) + r")(?![\w-])")
    found = []
    for p in out.stdout.splitlines():
        try:
            with open(os.path.join(root, p), encoding="utf-8") as fh:
                text = fh.read()
        except (UnicodeDecodeError, OSError):
            continue
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            found.append(f"{p}:{line}: links to #{m.group(1)}, an anchor that the rewrite changes")
    return found


def add_changelog_entry(text: str, md: bool, py: bool) -> str:
    """Add the entry (Markdown pass) and its Python sentence (Python pass) to CHANGELOG.md."""
    if md and MARKER not in text:
        # The entries run oldest first. The entry goes at the top of "Unreleased" or, once a
        # release script has renamed that to "## [x.y.z] - date", of the last release.
        heads = list(re.finditer(r"^## (?:Unreleased|\[\d+\.\d+\.\d+[^\]\n]*\] - \d{4}-\d{2}-\d{2})\n\n",
                                 text, re.M))
        if not heads:
            raise SystemExit("CHANGELOG.md has no '## Unreleased' or '## [x.y.z] - date' section")
        unreleased = [m for m in heads if m.group(0).startswith("## Unreleased")]
        i = (unreleased[0] if unreleased else heads[-1]).end()
        # After the section's introductory paragraphs, before its first entry: an entry put
        # directly above a paragraph would swallow it as a lazy continuation line.
        while i < len(text) and not text.startswith(("- ", "#"), i):
            j = text.find("\n\n", i)
            if j < 0:
                break
            i = j + 2
        entry = CHANGELOG_ENTRY if text.startswith("- ", i) else CHANGELOG_ENTRY + "\n"
        text = text[:i] + entry + text[i:]
    if py and PY_MARKER not in text:
        lines = text.splitlines(keepends=True)
        i = next(k for k, ln in enumerate(lines) if MARKER in ln) + 1
        while i < len(lines) and lines[i].startswith("  "):
            i += 1
        lines.insert(i, CHANGELOG_PY)
        text = "".join(lines)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="report; exit 1 if anything would change")
    mode.add_argument("--apply", action="store_true", help="rewrite the files")
    mode.add_argument("--dump", metavar="FILE", help="write every zone with a symbol and its decision")
    ap.add_argument("--only", choices=["md", "py", "cpp"], help="only Markdown, Python, or native sources")
    ap.add_argument("--force", action="store_true", help="run even if the CHANGELOG entry exists")
    ap.add_argument("paths", nargs="*", help="restrict to these files or globs")
    args = ap.parse_args(argv)
    root = subprocess.run(["git", "-C", args.root, "rev-parse", "--show-toplevel"], check=True,
                          capture_output=True, text=True).stdout.strip()
    log = changelog_text(root)
    run_md, run_py = args.only in (None, "md"), args.only in (None, "py")
    if not args.dump and not args.force:
        if run_md and MARKER in log:
            print("CHANGELOG.md already has the notation entry: the Markdown files were rewritten "
                  "already (use --only py for the Python pass, or --force).", file=sys.stderr)
            return 2
        if run_py and PY_MARKER in log:
            print("CHANGELOG.md says the docstrings and comments were rewritten already "
                  "(use --force to run anyway).", file=sys.stderr)
            return 2
        if run_py and not run_md and MARKER not in log:
            print("Run the Markdown pass first (--only md): it adds the CHANGELOG entry.",
                  file=sys.stderr)
            return 2
    files = []
    for p in tracked_files(root):
        if args.only and not p.endswith(NATIVE_SUFFIXES if args.only == "cpp" else "." + args.only):
            continue
        if args.paths and not any(fnmatch.fnmatch(p, g) for g in args.paths):
            continue
        if any(fnmatch.fnmatch(p, g) for g in EXCLUDE):
            continue
        files.append(p)
    problems: list[str] = []
    changed, all_zones = {}, []
    for p in files:
        old, new, zones = process_file(root, p, problems)
        all_zones.extend(zones)
        if new != old:
            changed[p] = (old, new)
    if not args.paths and log:
        old = changed.get("CHANGELOG.md", (log, log))
        new = add_changelog_entry(old[1], run_md, run_py)
        if new != old[0]:
            changed["CHANGELOG.md"] = (old[0], new)
    for path, rules in RULES.items():
        if path not in files:
            continue
        for r in rules:
            if r.hits == 0 and not r.optional:
                problems.append(f"stale rule in {path}: {r.why!r} selects nothing")
            elif r.hits > 1 and r.contains is not None and not r.many:
                problems.append(f"rule in {path} selects {r.hits} zones: {r.why!r}")
    anchors = heading_changes(all_zones)
    problems.extend(anchor_references(root, anchors))

    stats = {}
    for z in all_zones:
        if z.decision in ("", "none"):
            continue
        key = (z.kind, z.decision)
        stats[key] = stats.get(key, 0) + 1
    unreviewed = [z for z in all_zones if z.flags and z.rule is None]
    mixed = [z for z in all_zones if "q and d both present" in z.reasons and z.rule is None]
    edits = sum(len(z.edits) for z in all_zones)

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as out:
            for z in all_zones:
                if z.decision in ("", "none") and not (z.rule and (z.rule.post or z.rule.subs)):
                    continue
                marked = z.text
                for a, b, rep in sorted(z.edits, reverse=True):
                    marked = marked[:a] + "\u00ab" + marked[a:b] + "\u2192" + rep + "\u00bb" + marked[b:]
                tag = f"{z.path}:{z.line} [{z.kind}] {z.decision}"
                if z.reasons:
                    tag += " (" + "; ".join(z.reasons) + ")"
                if z.flags:
                    tag += " FLAG: " + "; ".join(z.flags)
                if z.rule:
                    tag += f" RULE: {z.rule.why}"
                out.write(f"=== {tag}\n{marked.rstrip()}\n")
                if z.rule and z.rule.post:
                    out.write(f"--- after the post-substitutions:\n{z.final.rstrip()}\n")
    print(f"files scanned: {len(files)}; files that change: {len(changed)}; symbol edits: {edits}")
    for (kind, dec), n in sorted(stats.items()):
        print(f"  {kind:8s} {dec:10s} {n} zones")
    print(f"zones with a doubtful automatic decision and no rule: {len(unreviewed)}")
    for z in unreviewed[:50]:
        print(f"  {z.path}:{z.line} {z.decision}: {'; '.join(z.flags)}")
    if len(unreviewed) > 50:
        print(f"  ... {len(unreviewed) - 50} more (see --dump)")
    print(f"zones left unchanged because q and d are both present and no rule decides: {len(mixed)}")
    for z in mixed:
        print(f"  {z.path}:{z.line}")
    print(f"headings whose anchor changes: {len(anchors)}")
    for path, a, b in anchors:
        print(f"  {path}: #{a} -> #{b}")
    print(f"problems: {len(problems)}")
    for p in problems:
        print(f"  {p}")
    if args.apply:
        if problems or unreviewed:
            print("Review the problems and doubtful zones before applying.", file=sys.stderr)
            return 1
        for path, (old, new) in changed.items():
            with open(os.path.join(root, path), "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
        print(f"rewrote {len(changed)} files")
        return 0
    if args.check:
        for path in sorted(changed):
            print(f"  would change {path}")
        return 1 if changed or problems else 0
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------
# The CHANGELOG entry (added once, at the top of "Unreleased")

CHANGELOG_ENTRY = f"""\
- {MARKER}
  (previously d and L). Parameter names, CLI options, error messages, benchmark and
  fingerprint keys, generated tables and earlier changelog entries are unchanged.
"""
CHANGELOG_PY = f"""\
  {PY_MARKER}
"""


# --------------------------------------------------------------------------------------------
# The review: files left alone, edits in code blocks, and the decisions for single zones.
# Every rule says why. AUTO rules only record that a doubtful automatic decision was checked.

EXCLUDE.update({
    "tools/*": "the notation tools describe both notations",
    "benchmarks/profile_*.py": "already in the new notation (q the dimension, d the distance)",
    "sdim/_class_math.py": "d is a denominator",
    "sdim/diophantine.py": "d is a denominator and L a matrix",
    "shepherd/tests/test_study.py": "d is already distance",
    "shepherd/tests/test_union_find.py": "d is already distance",
    "shepherd/src/shepherd/codes/surface/rotated_memory_z.py": "d is already distance",
    "shepherd/src/shepherd/study.py": "L is a variable in the example",
})

# Literal names, calls, output formats, tuple fields and non-dimensional symbols.
LITERALS = {
    "benchmarks/bench_compile_latency.py": ("(code, L, qudit dimension",),
    "benchmarks/bench_sampling.py": ("surface_code(L, q)",),
    "benchmarks/compare/circuits.py": ("None for L", "`rounds` or L", "family, L and rotated"),
    "benchmarks/compare/suite_quickqudits.py": ("speed-L",),
    "benchmarks/compare/adapters/quickqudits_adapter.py": ("Tableau(n, d)",),
    "sdim/circuit.py": ("pow(a, -1, d)",),
    "sdim/dem.py": ("Returns (d, has_tables", "d is read only once", "int(d)",
                    "line_probability(pi, d, 1)", "channel d, f or p", "with d given"),
    "sdim/_sampling.py": ("an int d",),
    "sdim/gatedata.py": ("t_phase_order(d)", "If d is not an integer", "If k or d is not an integer",
                         "9 if d == 3, else d"),
    "sdim/magic.py": ("DIMENSION d", "N1[d]"),
    "sdim/pauli_channel.py": ("Returns d as a Python int after checking that d", "for a d and num_qudits"),
    "sdim/program.py": ("ExtendedTableau(n, d)", "default_extended_tableau(n, d)", "_default_tableau(n, d)",
                        "pow(a, -1, d)", "(a, b, c, d)"),
    "sdim/tableau/tableau_prime.py": ("(d, order, phase_order", "ExtendedTableau(n, d)", "n >= 0 and d:"),
    "sdim/tableau/tableau_runner.py": ("ExtendedTableau(n, d)", "(d, order, po)"),
    "shepherd/src/shepherd/noise_model.py": ("num_qudits, d",),
    "tests/test_dem_fired.py": ("model_of(d,",),
    "tests/test_dem_sampler_dtype.py": ("str and an int d",),
    "tests/_statevector.py": ("itertools.product(range(d), repeat=4)",),
    "tests/test_frame_cache.py": ("_memory(d)",),
    "tests/test_magic_dem.py": ("magic_protocol(d)",),
    "tests/test_pauli_channel.py": ("(key, d, num_qudits",),
    "tests/test_program_api.py": ("(d, tableau class)", "pow(a, -1, d)", "ExtendedTableau(n, d)"),
    "tests/test_t_gates.py": ("integers for k and d",),
    "tests/test_statevector_oracle.py": ("first seed from 7 d",),
    "tests/test_tableau_runner.py": ("ExtendedTableau(n, d)",),
    "tests/test_unitary_protocols.py": ("a or d", "pow(a, -1, d)"),
    "native/src/circuit_append.cpp": ("_remember(table, d, num_qudits)",),
    "native/src/dem_build.cpp": ("N1 channel d, f or p",),
    "native/src/dem_sampler.cpp": ("pack, d, thresh",),
    "native/src/frame_events_q.cpp": ("L lanes", "raw[j L + i]", "bm[(j / 64) L + i]"),
    "native/src/frame_first.cpp": ("default_extended_tableau(n, d)", "an int d", "a multiple of d"),
    "native/src/frame_packed_out.cpp": ("2-d array",),
    "native/src/tableau_run.cpp": ("draw(d)", "choice(range(d))"),
}

CODE_EDITS.update({
    "README.md": [
        ("a comment, the dimension",
         "# int64 arrays of values mod d, shapes (100_000, 2) and (100_000, 1)",
         "# int64 arrays of values mod q, shapes (100_000, 2) and (100_000, 1)"),
        ("a comment, the dimension",
         "# uint32 at d = 1000003", "# uint32 at q = 1000003"),
    ],
})


def _ack(path: str, *keys: str) -> None:
    """Zones whose automatic decision (d -> q in a text about codes) was read and is right."""
    RULES.setdefault(path, []).extend(Rule("reviewed: d is the dimension", contains=k)
                                      for k in keys)


RULES.update({
    "CHANGELOG.md": [Rule("past entries keep the notation of their time", action=KEEP)],
    "README.md": [
        Rule("define the notation before the examples", contains="The following are relevant details for the project:",
             post=(("The following are relevant details for the project:",
                    "Here q is the qudit dimension and d is the code distance. Parameter names and "
                    "examples follow the API.\n\nThe following are relevant details for the project:"),)),
        Rule("d is the dimension and L the distance; q = 3 is the dimension already",
             contains="`fired` is a `FiredMechanisms`, four", action=OLD),
        Rule("d is the dimension and L the distance; q is the dimension already",
             contains="It reads the same random", action=OLD),
        Rule("`prob <= 1 - 1/d` is a formula in the dimension",
             contains="The dimension has to be", code=("prob <= 1 - 1/d",)),
        Rule("q is a probability there; it becomes r so that the dimension can take q",
             contains="`from_circuit` compiles both into a",
             subs=(("a group of total probability q becomes one line with probability "
                    "`min(1, q d / (d - 1))`",
                    "a group of total probability r becomes one line with probability "
                    "`min(1, r q / (q - 1))`"),),
             action=OLD),
        Rule("`w = exp(2 pi i / d)` is a formula in the dimension",
             contains="`T` and `T_INV` (alias `T_DAG`) are", code=("w = exp(2 pi i / d)",)),
        Rule("this section is in the new notation already (d is the distance)",
             section=r"Fast decoding at q = 2", action=KEEP, many=True),
    ],
    "benchmarks/PROFILE.md": [
        Rule("in the new notation already", action=KEEP),
        Rule("says which parts of COMPARISON.md keep the old notation",
             contains="This profile splits every step", action=KEEP,
             subs=(("(COMPARISON.md writes d for the\ndimension and L for the distance.)",
                    "(The tables and suite titles that\n`compare/run.py` writes into COMPARISON.md "
                    "use d for the dimension and L for the distance.)"),)),
    ],
    "benchmarks/COMPARISON.md": [
        Rule("suite title written by compare/run.py", contains="## stim at d = 2: sdim against stim",
             action=KEEP),
        Rule("suite title written by compare/run.py", contains="## xtim at d = 2: per-Pauli",
             action=KEEP),
        Rule("suite title written by compare/run.py",
             contains="## sdim against QuickQudits at prime d", action=KEEP),
        Rule("says that the generated parts keep the harness's names",
             contains="A full run rewrites the", action=KEEP,
             post=(("environment is installed.",
                    "environment is installed. The generated sections and the suite titles keep "
                    "the harness's names, d\nfor the qudit dimension and L for the code distance; "
                    "the hand-written parts write q and d."),)),
        Rule("d is the dimension and L the distance; q is the dimension already",
             contains="- **stim (d = 2)", action=OLD, optional=True),
        Rule("d is the dimension and L the distance; q is the dimension already",
             contains="- **The QuickQudits circuits differ from the stim and xtim ones.", action=OLD),
        Rule("1..d-1 runs over the non-zero residues",
             contains="The statistics checks are two-proportion",
             subs=(("1..d-1", "1..q-1"),), action=OLD),
    ],
    "benchmarks/README.md": [
        Rule("q is the dimension and d the distance already",
             contains="`bench_compile_latency.py` times the set-up steps", action=KEEP),
        Rule("d is the dimension and L the distance; `surface_code(L, q)` is code",
             contains="| Key | Row |", action=OLD),
        Rule("says which scripts keep the old names",
             contains="Every step of sdim and", action=KEEP,
             post=(("sweeps show where each step stands, and new features add their rows here.",
                    "sweeps show where each step stands, and new features add their rows here. "
                    "Here q is the qudit\ndimension and d the code distance. Some scripts keep "
                    "the old names in their options and\nprinted output: `--d` is the dimension "
                    "in `bench_magic_*.py`, `bench_sampling.py` and\n`bench_fault_count.py` print "
                    "L for the distance, and the tables and suite titles that\n`compare/run.py` "
                    "writes into COMPARISON.md use d for the dimension and L for the distance."),)),
    ],
    "benchmarks/compare/README.md": [
        Rule("d is the dimension and L the distance; q is the dimension already",
             contains="The full suite is `nice", action=OLD),
    ],
    "sdim/tableau/MAGIC.md": [
        Rule("d is the dimension throughout the note", action=OLD),
        Rule("L labels observables, not distance", contains="of the detectors $D$ and the observables $L$",
             protect=("$L$",)),
    ],
    "native/src/dem_walk.cpp": [
        Rule("rotated and repetition d are already distances", contains="At d > 2 the lanes win",
             action=KEEP, subs=(("At d > 2", "At q > 2"),)),
    ],
    "benchmarks/compare/circuits.py": [
        Rule("Spec.d and Spec.L name the dimension and distance fields",
             contains="One description of the memory circuits", action=OLD,
             post=(("at qudit dimension `d`.", "at qudit dimension q and distance d (`Spec.d` and `Spec.L`)."),)),
    ],
    "benchmarks/compare/suite_quickqudits.py": [
        Rule("q already names the dimension in descriptions of the sweep", action=OLD),
    ],
    "benchmarks/compare/suite_stim.py": [
        Rule("second probability in the parity formula", contains="Suite \"stim\": sdim against stim",
             subs=(("p + q - 2pq", "p + r - 2pr"),)),
    ],
    "benchmarks/compare/suite_xtim.py": [
        Rule("second probability in the parity formula", contains="Suite \"xtim\": sdim against xtim",
             subs=(("p + q - 2pq", "p + r - 2pr"),)),
    ],
    "shepherd/benchmarks/pymatching_long_path_hang.py": [
        Rule("q is the probability", contains="A graph on which PyMatching", rename=(("q", "r"),)),
    ],
    "shepherd/benchmarks/bench_union_find.py": [Rule("d is rounds already", action=QL)],
    "shepherd/src/shepherd/decoders/union_find.py": [
        Rule("L is distance, d already means distance or edge size", action=QL),
    ],
    # Python docstrings and comments
    "sdim/frame_packed.py": [
        Rule("unrotated code distances", contains="shots at unrotated d", action=KEEP, optional=True),
        Rule("surface code distances", contains="d = 17 to 25 at p = 0.001", action=KEEP, optional=True),
    ],
    "sdim/tableau/tableau_runner.py": [
        Rule("cache inputs on older heads", contains="n, d and the tables", action=KEEP, optional=True),
    ],
    "sdim/unitary.py": [
        Rule("avoid carrying a trailing space onto the changed line", contains="Generates the phase shift matrix",
             subs=(("An important distinction is \n", "An important distinction is\n"),)),
    ],
    "sdim/circuit_io.py": [
        Rule("q in the Cirq key is an index", contains="Converts a Circuit object to a Cirq Circuit object",
             action=KEEP, subs=(("when d is not an odd prime", "when the dimension is not an odd prime"),)),
    ],
    "sdim/program.py": [
        Rule("q in the measurements example is an index, not the modulus",
             contains="If column r measures qudit q", action=OLD,
             # Same number of lines, so the line numbers of the code below do not move.
             subs=(("If column r measures qudit q, and m earlier columns measure q, then",
                    "If column r measures qudit index q, and m earlier columns measure q, then"),)),
    ],
    "tests/test_circuit_io.py": [
        Rule("`d <dimension>` is the file format's line", contains="Older versions wrote d <dimension>",
             action=KEEP),
        Rule("`d <dimension>` is the file format's line",
             contains="The dimension line still starts", action=KEEP),
    ],
    "sdim/tableau/_draws.py": [
        Rule("d is the argument of draw(d)", contains="The bound `getrandbits` that `draw(d)`",
             action=KEEP),
    ],
    "shepherd/src/shepherd/codes/css.py": [
        Rule("L is the parameter name, d the distance in the code parameters", contains="css.py -- qudit CSS codes",
             protect=("repetition_code(L, q)", "surface_code(L, q)"), action=QL,
             post=(("Constructors:", "Constructors (the parameter `L` gives the distance d):"),)),
    ],
    "shepherd/tests/test_pymatching_batch.py": [
        Rule("d is the distance already", contains="The rotated d = 5", action=KEEP),
        Rule("d is the distance already (the test's parameter L)", contains="At d = 11 and",
             action=KEEP),
    ],
    "tests/_statevector.py": [
        Rule("reviewed: d is the dimension; the quoted message is left as it is",
             contains="An exact statevector oracle for",
             protect=('"the statevector oracle is a small-d test tool"',)),
        Rule("axis i indexes the qudit", contains="axis q is qudit q", rename=(("q", "i"),)),
    ],
    "tests/_magic_reference.py": [
        Rule("q in literal operation tuples is a qudit index", contains="Reference code for sdim/tableau/MAGIC.md",
             action=OLD, post=(("Circuits are lists of ops:", "In the tuples below, `q` is a qudit index. "
                                "Circuits are lists of ops:"),)),
        Rule("q in the fault tuple is a qudit index", contains="Exact joint law of the detectors and observables",
             action=OLD, subs=(("A fault (pos, q, a, b) is", "A fault `(pos, q, a, b)` is"),
                               ("on qudit q just before", "on qudit `q` just before"))),
        Rule("the tensor index is not the dimension", contains="root^phase * tensor_q",
             subs=(("tensor_q X^x_q Z^z_q", "tensor_i X^x_i Z^z_i"),)),
    ],
    "tests/_magic_sparse.py": [
        Rule("q in the RESET tuple is a qudit index", contains="Sparse reference code for sdim/tableau/MAGIC.md",
             action=OLD, subs=(('plus ("RESET", q)', 'plus `("RESET", q)`'),)),
    ],
    "tests/test_pauli_classes.py": [
        Rule("L is a log magnitude", contains="the absolute precision of L", protect=(" L",)),
        Rule("Bell-pair qubit index", contains="Qubit q is in a Bell pair", rename=(("q", "i"),)),
    ],
    "sdim/tableau/tableau_composite.py": [
        Rule("separate the qudit index i and phase r from dimension q",
             contains="in the linearized formalism", action=OLD,
             subs=(("e_q", "e_i"), ("qudit q", "qudit i"), ("Z_q", "Z_i"),
                   ("^{-q}", "^{-r}"), ("b q -", "b r -"))),
        Rule("Z_i acts on qudit i", contains="With S the stabilizer group", subs=(("Z_q", "Z_i"),)),
    ],
    "sdim/tableau/tableau_bits.py": [
        Rule("use u for the measured qudit", contains="The compiled gate loop of `TableauRunner`",
             rename=(("q", "u"),)),
    ],
    "sdim/fault_count.py": [
        Rule("q_i are normalized odds, not the dimension", contains="q_i = w_i / sum(w)",
             subs=(("q_i", "r_i"), ("e_k(q)", "e_k(r)")), action=OLD),
        *[Rule("same normalized odds as the module docstring", contains=phrase,
               subs=(("e_k(q)", "e_k(r)"),)) for phrase in
          ("acceptance (float): Probability that one try", "The acceptance k! e_k(q) is",
           "The probability that k independent draws")],
    ],
    "sdim/dem.py": [
        Rule("qudit u indexes the two maps", contains="Map 2q (2q + 1) is the response",
             rename=(("q", "u"),)),
        Rule("L is a log magnitude, not distance", contains="call it L. A rate",
             protect=(" L",)),
        Rule("q is the group probability", contains="The first-order lines of a table mechanism for a prime",
             rename=(("q", "r"),)),
        Rule("q is a probability; it becomes r; the formulas in code spans and the plaintext "
             "block use the dimension",
             contains="Compact detector error models (DEMs)", rename=(("q", "r"),), action=OLD,
             code=("d**2 - 1", "d**4 - 1", "pi = p / (1 - 1/d)", "pi = p * d**(2n) / (d**(2n) - 1)",
                   "(d**(2n) - 1) / (d - 1)", "pi_line = 1 - (1 - pi) ** (d ** (1 - 2n))", "d**(2n-1)",
                   "1 - 1/d", "1 - 1/d**2", "1 - 1/d**4"),
             post=(("F(U) = sum_S p_S (-1/(d - 1))**|S and U|",
                    "F(U) = sum_S p_S (-1/(q - 1))**|S and U|"),)),
        Rule("q is a probability; it becomes r (d is a local of to_lines)",
             contains="Expands the model into independent", rename=(("q", "r"),), action=OLD),
        Rule("q is a probability; it becomes t, as r is the rank (d is a local of "
             "to_generator_lines)",
             contains="Replaces every mechanism by one", rename=(("q", "t"),), action=OLD),
    ],
    "sdim/magic.py": [
        Rule("qudit u indexes the two maps", contains="Map 2q (2q + 1) is the response",
             rename=(("q", "u"),)),
        Rule("q is the total probability", contains="whose table has a row that rotates a live axis",
             rename=(("q", "t"),)),
        Rule("reviewed: d is the dimension; pow(a, -1, d) is the modular inverse",
             contains="Analysis of qudit Clifford+T circuits:", code=("pow(a, -1, d)",)),
        Rule("q is a probability; it becomes t, as r counts rows (d is a local of "
             "to_generator_lines)",
             contains="The first-order decoder model: one", rename=(("q", "t"),), action=OLD),
    ],
    "tests/test_dem_table_lines.py": [
        Rule("q is a probability; it becomes r", contains="Tests of first-order lines for",
             rename=(("q", "r"),), action=OLD),
        Rule("q is a probability; it becomes r", contains="X 0.01, X**2 0.02 and",
             rename=(("q", "r"),), action=OLD),
        Rule("q is a probability; it becomes r", contains="The line moves the detector",
             rename=(("q", "r"),), action=OLD),
        Rule("q is a probability; it becomes r", contains="X with probability 0.6 at",
             rename=(("q", "r"),), action=OLD),
    ],
    "shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py": [
        Rule("q already names the dimension", contains="on binarized syndromes, lifted back to Z_d", action=OLD),
        Rule("q is a probability; it becomes t, as r is a residual",
             contains='pymatching_binarized_qudit_syndromes.py -- the "pymatching" decoder:',
             rename=(("q", "t"),), action=OLD),
    ],
    "shepherd/src/shepherd/decoders/pymatching_keppens.py": [
        Rule("q = pi / d is a probability and becomes r; the paper's q is the dimension",
             contains='pymatching_keppens.py -- the "pymatching_keppens" decoder:',
             subs=(("weight log((1 - q) / q) with q = pi / d",
                    "weight log((1 - r) / r) with r = pi / d"),), action=OLD),
    ],
    "shepherd/src/shepherd/decoders/edges.py": [
        Rule("q is the dimension already; the probability q becomes r",
             contains="edges.py -- where a decoder's",
             subs=(("pi = min(1, q d / (d - 1)), q being the group's total",
                    "pi = min(1, r q / (q - 1)), r being the group's total"),), action=KEEP),
    ],
    "tests/_law.py": [
        Rule("d is the dimension; the one q is the dimension already",
             contains="Exact joint laws of detectors", action=OLD, code=("(d,) * n",)),
    ],
    "tests/test_dem_sampler_dtype.py": [
        Rule("d is the dimension; the one q is the dimension already",
             contains="Tests for the `dtype` argument", action=OLD),
    ],
    "shepherd/src/shepherd/noise_model.py": [
        Rule("d is a local for the dimension, which Args call q",
             contains="circuit_level with Z-biased gate noise", action=OLD),
    ],
})

_ack("README.md", "`dem.compile_sampler(seed, fast=True)` and `dem.sample(shots, seed,",
     "Mechanisms with equal probability are",
     "`Program(circuit).sample_detectors(shots)` samples detectors with the",
     "Under the same seeds these",
     '`sample_detectors(shots, method="dem")` and `iter_detectors(shots, method="dem")`',
     "At d = 2 and 3", "sdim samples noisy qudit Clifford+T", "The faults of a shot")
_ack("benchmarks/COMPARISON.md", "| Noise | Where it")
_ack("benchmarks/README.md", "Measured on a 4-core machine with", "Where rotating rows are read")
_ack("benchmarks/compare/README.md", "| Status | Meaning |")
_ack("sdim/dem.py", "Probability of each line mechanism")
_ack("sdim/magic.py", "The law of a fault set from its totals (section",
     "Builds the extended detector error", "Draws batches of detector and")
_ack("sdim/pauli_channel.py", "The sampling form of one")
_ack("sdim/program.py", "Per-noise-gate parameters for sampling noise")
_ack("sdim/tableau/tableau_runner.py", "A compiled gate loop for")
_ack("shepherd/src/shepherd/decoders/_certify.py", "Certificates that let the default",
     "Predicts the shots whose matching")
_ack("shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py",
     "Whether `decode_shots` may decode with",
     "The shots of `active` that still have a residual on a matchable detector,")
_ack("shepherd/src/shepherd/worker.py", "Draws and decodes shots of")
_ack("shepherd/tests/test_magic_tasks.py", "Tasks whose circuit has T")
_ack("shepherd/tests/test_pymatching.py", 'Tests of the "pymatching" decoder')
_ack("tests/test_dem_gates.py", "Randomized gate-by-gate cross-checks of the")
_ack("tests/test_magic_chains.py", "Tests of the chain form")
_ack("tests/test_magic_verification.py", "Post-selection in the exact magic")
_ack("tests/test_pauli_classes.py", "The float 2/3 is below")
_ack("tests/test_tableau_bits.py", "Tests of the bit-packed tableau")
_ack("benchmarks/compare/adapters/quickqudits_adapter.py", "The QuickQudits adapter: runs")
_ack("benchmarks/compare/circuits.py", "# The CX orders of a surface-code check")
_ack("sdim/dem.py", "Samples detector and observable values. Mechanisms are grouped",
     "Draws the next `shots` samples of the stream. With `return_fired`",
     "Draws the next `shots` samples of the stream, with the detectors",
     "# int32 pack entries halve", "A polynomial k + s *", "Pushes unit faults through the circuit",
     "Lays out the arrays of `DetectorErrorModel._flatten`", "Samples blocks c_lo .. c_hi")
_ack("sdim/fault_count.py", "Estimates a decoder's logical error rate")
_ack("sdim/magic.py", "The mechanisms of the model and the axes their law needs",
     "Packs a model for `sdim.dem._sample_chunks_magic`")
RULES["sdim/program.py"].append(Rule("record dtype bounds", contains="# Records hold values in [0, d)", many=True))
# Added by the b12 streams (optional: absent on b11 and earlier heads).
RULES.setdefault("benchmarks/compat/pickle_compat.py", []).append(
    Rule("d is the distance already", contains="A distance-d repetition code", action=KEEP))
RULES["sdim/dem.py"].append(
    Rule("1-d is one-dimensional", contains="of a contiguous 1-d float64 array",
         protect=("1-d float64 array",), optional=True))
_ack("benchmarks/sanitize/fuzz_b11.py", "Differential fuzz of the native surface added in b11")
_ack("sdim/program.py", "Runs the list of `Circuit` and applies", "Samples detector and observable values with the Pauli",
     "Samples detector and observable values like `sample_detectors`",
     "Samples measurement outcomes like `sample_measurements`", "Appends the frame shots of `frame_run`",
     "# Per expression: its record template", "# pauli_probs tables. Each table object")
_ack("shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py",
     "The predictions of `_match_and_lift` at d = 2")
_ack("shepherd/tests/test_pymatching_lift.py", "A decoder on the matching graph of a repetition code",
     "The batch path is taken only at d = 2")
_ack("tests/test_dem_table_lines.py", "# The rows of the base model add up", "X with probability t at d = 5")
_ack("tests/test_dem_tables.py", "Tests of table mechanisms in sdim.dem")
_ack("tests/test_magic_analysis.py", "No cost in d: the analysis of a distance")
_ack("tests/test_magic_correction.py", "The repetition memory with a T layer: the coin rows")
_ack("tests/test_magic_dem.py", "No cost in d: export, text, parse and lines")
_ack("tests/test_magic_model.py", "No cost in d: the model of a distance")
_ack("tests/test_magic_sampler.py", "The packed sampler of a noisy memory with a T layer")
_ack("tests/test_t_gates.py", "A circuit of 30,450 gates")


# Added by the b13 to b17 streams (absent on b12a and earlier heads).
# Dated run records and reviews keep the notation of their time, like past CHANGELOG entries:
# they quote benchmark keys, section letters ("(d) correctness cross-checks") and logs.
EXCLUDE.update({
    "benchmarks/compare/review/*": "dated fairness review and its scripts (notation of their time)",
    "benchmarks/sanitize/RESULTS-*.md": "dated sanitizer run records",
    "benchmarks/xplat/*/RESULTS-*.md": "dated platform run records",
    "benchmarks/xplat/pymatrix/reports/*": "dated Python-matrix run records",
    "benchmarks/xplat/macos/TRIAGE.md": "dated macOS triage record",
})
LITERALS["benchmarks/sanitize/b12m/public_probe.py"] = ("draw(d)",)
for _path, _contains, _literal, _why in (
    ("sdim/dem.py", "NumPy integers and 0-d arrays, which lack", "0-d arrays", "0-d is zero-dimensional"),
    ("sdim/dem.py", "a NumPy integer or 0-d array", "0-d array", "0-d is zero-dimensional"),
    ("tests/test_exact_merge.py", "NumPy integers and 0-d arrays merge", "0-d arrays", "0-d is zero-dimensional"),
    ("sdim/program.py", "generator state as draw(d)", "draw(d)", "draw(d) is the literal call"),
    ("tests/test_native_first_call.py", "generator state as with draw(d)", "draw(d)", "draw(d) is the literal call"),
):
    RULES.setdefault(_path, []).append(Rule(_why, contains=_contains, protect=(_literal,), optional=True))


if __name__ == "__main__":
    sys.exit(main())
