#!/usr/bin/env python3
"""Rewrite the documentation to the new notation: q is the qudit dimension, d the code distance.

The old notation wrote d for the qudit dimension and L for the code distance. This script changes,
deterministically and only in documentation, every standalone d that means the dimension into q and
every standalone L that means the distance into d (one simultaneous substitution, so no symbol is
changed twice). It touches:

- Markdown prose (*.md), outside fenced code, inline code, links, URLs, HTML and the sections that
  a generator rewrites (between ``<!-- BEGIN ...-->`` and ``<!-- END ...-->``);
- Python docstrings (the first-statement string of a module, class or function) and comments,
  outside fenced code, doctest lines and inline code.

It never touches identifiers, other string literals, test data or generated files.
``tools/check_ast_equiv.py`` proves that for the Python files.

How a symbol is classified. Each zone (a Markdown paragraph, table or heading; a docstring; a block
of comment lines) gets one decision from the symbols it contains, outside code:

- no q: d is the dimension and L the distance, so d -> q and L -> d;
- q and L but no d: q is already the dimension, so only L -> d;
- q and d: either d is already the distance or q means something else (a qudit, a probability),
  so the zone is kept as it is and listed.

In Python, a zone is also kept for a symbol whose name is an identifier in scope (a parameter,
variable, attribute or keyword of the enclosing functions and classes, or of the function that a
comment block directly precedes): there the text most likely names the variable, and renaming it
in prose only would desynchronise the two. L -> d is likewise skipped where d is an identifier.

The reviewed exceptions are the RULES table below: per file, a rule selects zones (by a substring
of the zone or by the Markdown section it is in) and fixes their decision, or replaces exact text.
Rules are matched by content, not line numbers, so the script can be re-applied on a later head.
A rule that matches nothing is reported as stale; a zone with a doubtful automatic decision that
no rule covers is reported as unreviewed.

Usage::

    python tools/notation_rewrite.py --check            # what would change; exit 1 if anything would
    python tools/notation_rewrite.py --apply            # rewrite the files in place
    python tools/notation_rewrite.py --dump zones.txt   # every zone with a symbol and its decision
    python tools/notation_rewrite.py --apply --only md  # only Markdown (or: --only py)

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

# --------------------------------------------------------------------------------------------
# Symbols

# A standalone d, L or q: not part of a word or identifier, not an attribute (x.d), not quoted
# ('d', "d", `d`), not a LaTeX command or escape (\d), not a command-line option (--d), not a
# call (d(...)).
SYMBOL = re.compile(r"(?<![A-Za-z0-9_.'\"`\\])(?<!--)([dLq])(?![A-Za-z0-9_'\"`(])")
# The dimension as a subscript of a ring or field: Z_d, F_d, \mathbb{Z}_d, \mathbb{F}_d.
SUBSCRIPT = re.compile(r"(?:(?<![A-Za-z0-9_])[ZF]|\\mathbb\{[ZF]\})_(d)(?![A-Za-z0-9_])")
# A q after a digit (2q, the X map of qudit q): only counted, so that the zone counts as using q.
Q_AFTER_DIGIT = re.compile(r"(?<=[0-9])(q)(?![A-Za-z0-9_'\"`(])")

MAP_OLD = {"d": "q", "L": "d"}
# The CHANGELOG entry records which passes ran: the Markdown pass adds the entry (MARKER), the
# Python pass adds PY_MARKER to it. Each pass refuses to run twice (the rewrite is not idempotent).
MARKER = "Documentation notation: q is now the qudit dimension and d the code distance"
PY_MARKER = "The docstrings and comments of the Python sources use it too"

KEEP, OLD, QL, AUTO = "keep", "old", "ql", "auto"


@dataclass
class Rule:
    """A reviewed decision for the zones a rule selects in one file.

    contains: a substring of the zone (whitespace-normalised); section: a regex matched against the
    titles of the enclosing Markdown headings; neither: every zone of the file. action: KEEP (no
    change), OLD (d -> q, L -> d), QL (L -> d only) or AUTO (the automatic decision, reviewed).
    subs: exact (old, new) replacements of zone text, applied before the symbol rewrite, each of
    which must match. code: inline code spans (exact text, backticks excluded) whose content is
    mathematics and is rewritten as prose. protect: exact substrings of the zone that are left as
    they are (quoted messages, names). post: exact (old, new) replacements applied after the
    symbol rewrite (notes in the new notation). many: the rule may select more than one zone.
    """
    why: str
    contains: str | None = None
    section: str | None = None
    action: str = AUTO
    subs: tuple = ()
    code: tuple = ()
    protect: tuple = ()
    post: tuple = ()
    many: bool = False
    hits: int = 0


# RULES is filled in at the end of this file, after the review.
RULES: dict[str, list[Rule]] = {}
# Files (globs) that are never rewritten, with the reason.
EXCLUDE: dict[str, str] = {}


# --------------------------------------------------------------------------------------------
# Zones


@dataclass
class Zone:
    path: str
    kind: str                 # "md", "doc" or "comment"
    line: int                 # first line (1-based)
    text: str                 # the zone's text as it is in the file
    start: int                # offset of text in the file
    protected: list           # [(start, end)] offsets inside text that are not prose
    code_spans: list          # [(start, end, content_start, content_end)] inline code inside text
    section: tuple = ()       # Markdown heading titles enclosing the zone
    idents: frozenset = frozenset()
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


# ---- Python


DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _names(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
    return out


@dataclass
class Scope:
    start: int
    end: int
    names: frozenset


def python_scopes(tree: ast.Module, lines: list[str]) -> tuple[list[Scope], frozenset]:
    scopes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            # A block of comment lines directly above the definition belongs to it.
            j = start - 1
            while j >= 1 and lines[j - 1].lstrip().startswith("#"):
                j -= 1
            scopes.append(Scope(j + 1, node.end_lineno, frozenset(_names(node))))
    top = set()
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top |= _names(stmt)
    return scopes, frozenset(top)


def idents_at(line: int, scopes: list[Scope], top: frozenset) -> frozenset:
    out = set(top)
    for s in scopes:
        if s.start <= line <= s.end:
            out |= s.names
    return frozenset(out)


def docstring_tokens(tree: ast.Module) -> dict:
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, DOC_OWNERS) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                found[(first.value.lineno, first.value.col_offset)] = (
                    (first.value.end_lineno, first.value.end_col_offset), node)
    return found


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
    scopes, top = python_scopes(tree, [ln.rstrip("\n") for ln in lines])
    docs = docstring_tokens(tree)
    zones = []
    comment_block: list = []

    def off(rowcol):
        return offsets[rowcol[0] - 1] + rowcol[1]

    def flush_comments():
        if not comment_block:
            return
        a = off(comment_block[0].start)
        b = off(comment_block[-1].end)
        z = Zone(path, "comment", comment_block[0].start[0], source[a:b], a, [], [],
                 idents=idents_at(comment_block[0].start[0], scopes, top))
        protect(z)
        zones.append(z)
        comment_block.clear()

    prev_line_code = {}
    toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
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
        if t.type == tokenize.STRING and t.start in docs and docs[t.start][0] == t.end:
            a, b = off(t.start), off(t.end)
            owner = docs[t.start][1]
            ids = top if isinstance(owner, ast.Module) else idents_at(t.start[0], scopes, top)
            z = Zone(path, "doc", t.start[0], source[a:b], a, [], [], idents=ids)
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
    for rx in (SYMBOL, SUBSCRIPT, Q_AFTER_DIGIT):
        for m in rx.finditer(zone.text):
            if not inside(m.start(1), prot):
                out.add((m.start(1), m.group(1)))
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
    ids = zone.idents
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
        if conv_d and ("d" in ids or "q" in ids):
            conv_d = False
            zone.reasons.append("identifier " + " and ".join(x for x in "dq" if x in ids) + " in scope")
        if conv_L and ("L" in ids or "d" in ids or (has_d and not conv_d)):
            conv_L = False
            zone.reasons.append("L kept: " + ("identifier L in scope" if "L" in ids else
                                              "identifier d in scope" if "d" in ids else "d kept"))
    if conv_d and not has_L and DISTANCE_WORDS.search(zone.text):
        zone.flags.append("d -> q in a zone that talks about codes")
    if has_q and has_d and not rule:
        zone.flags.append("q and d")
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
    elif zone.kind == "comment":
        # The indentation before each comment line after the first.
        pos = 0
        for i, ln in enumerate(split_lines(zone.text)):
            if i:
                prot.append((pos, pos + ln.index("#")))
            pos += len(ln)
    zone.protected, zone.code_spans = prot, code


def apply_subs(zone: Zone, rule: Rule, problems: list) -> None:
    for old, new in rule.subs:
        if old not in zone.text:
            problems.append(f"{zone.path}:{zone.line}: substitution {old!r} matches nothing")
            continue
        zone.text = zone.text.replace(old, new)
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
    out = subprocess.run(["git", "-C", root, "ls-files"], check=True, capture_output=True, text=True)
    return [p for p in out.stdout.splitlines() if p.endswith((".md", ".py"))]


def process_file(root: str, path: str, problems: list) -> tuple[str, str, list[Zone]]:
    with open(os.path.join(root, path), encoding="utf-8", newline="") as fh:
        text = fh.read()
    zones = markdown_zones(path, text) if path.endswith(".md") else python_zones(path, text)
    rules = RULES.get(path, [])
    pieces, last = [], 0
    for z in zones:
        z.rule = select_rule(z, rules, problems) if rules else None
        original = z.text
        if z.rule and z.rule.subs:
            apply_subs(z, z.rule, problems)
        decide(z)
        new = z.text
        for a, b, rep in sorted(z.edits, reverse=True):
            new = new[:a] + rep + new[b:]
        if z.rule:
            for s in z.rule.protect:
                if s not in z.text:
                    problems.append(f"{z.path}:{z.line}: protected text {s!r} matches nothing")
            for old, rep in z.rule.post:
                if old not in new:
                    problems.append(f"{z.path}:{z.line}: post-substitution {old!r} matches nothing")
                new = new.replace(old, rep)
        z.final = new
        pieces.append(text[last:z.start])
        pieces.append(new)
        last = z.start + len(original)
    pieces.append(text[last:])
    return text, "".join(pieces), zones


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
        head = "## Unreleased\n\n"
        i = text.index(head) + len(head)
        text = text[:i] + CHANGELOG_ENTRY + text[i:]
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
    ap.add_argument("--only", choices=["md", "py"], help="only Markdown or only Python files")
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
        if args.only and not p.endswith("." + args.only):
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
            if r.hits == 0:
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
    print(f"headings whose anchor changes: {len(anchors)}")
    for path, a, b in anchors:
        print(f"  {path}: #{a} -> #{b}")
    print(f"problems: {len(problems)}")
    for p in problems:
        print(f"  {p}")
    if args.apply:
        for path, (old, new) in changed.items():
            with open(os.path.join(root, path), "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
        print(f"rewrote {len(changed)} files")
        return 1 if problems else 0
    if args.check:
        for path in sorted(changed):
            print(f"  would change {path}")
        return 1 if changed or problems else 0
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------
# The CHANGELOG entry (added once, at the top of "Unreleased")

CHANGELOG_ENTRY = f"""\
- {MARKER}
  (before: d and L), in the README and the notes in `benchmarks/`. Unchanged: names in code and on
  the command line (parameters and fields such as `d`, `L` or `dimension`, options such as `--d`),
  error messages and other strings, benchmark and fingerprint keys such as
  `rotated-L3-r3-d65537-...`, the tables and suite titles that `benchmarks/compare/run.py` writes
  into `benchmarks/COMPARISON.md`, the printed output of the benchmark scripts, and
  `sdim/tableau/MAGIC.md`, where q names a qudit (a note at its top says so). Earlier entries of
  this changelog keep the notation of their time.
"""
CHANGELOG_PY = f"""\
  {PY_MARKER}, except where they name a variable,
  parameter or option `d` or `L` of the code, and in the benchmark scripts whose options, printed
  output or keys use the old names.
"""


if __name__ == "__main__":
    sys.exit(main())
