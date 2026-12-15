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
comment block directly precedes, or the argnames of a pytest parametrize for the comments on and
in the module-level table it takes): there the text most likely names the variable, and renaming it
in prose only would desynchronise the two. L -> d is likewise skipped where d is an identifier.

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
    # A module-level table passed to pytest's parametrize: its comments describe the entries, whose
    # fields have the argnames as names.
    tables = {}
    for stmt in tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(
            stmt, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name):
                tables[t.id] = stmt
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "parametrize" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Name) and node.args[1].id in tables):
            continue
        spec = node.args[0]
        if isinstance(spec, ast.Constant) and isinstance(spec.value, str):
            argnames = spec.value.split(",")
        elif isinstance(spec, (ast.Tuple, ast.List)):
            argnames = [e.value for e in spec.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        else:
            continue
        stmt = tables[node.args[1].id]
        j = stmt.lineno - 1
        while j >= 1 and lines[j - 1].lstrip().startswith("#"):
            j -= 1
        scopes.append(Scope(j + 1, stmt.end_lineno, frozenset(a.strip() for a in argnames if a.strip())))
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
  (before: d and L), in the README, `sdim/tableau/COMPOSITE.md` and the notes in `benchmarks/`.
  Unchanged: names in code and on the command line (parameters and fields such as `d`, `L` or
  `dimension`, options such as `--d`), error messages and other strings, benchmark and fingerprint
  keys such as `rotated-L3-r3-d65537-...`, the tables and suite titles that
  `benchmarks/compare/run.py` writes into `benchmarks/COMPARISON.md`, the printed output of the
  benchmark scripts, and `sdim/tableau/MAGIC.md`, where q names a qudit (a note at its top says
  so). Earlier entries of this changelog keep the notation of their time.
"""
CHANGELOG_PY = f"""\
  {PY_MARKER}, except where they name a variable,
  parameter or option `d` or `L` of the code, where q names a qudit or a probability next to the
  dimension d, and in the benchmark scripts whose options, printed output or keys use the old names.
"""


# --------------------------------------------------------------------------------------------
# The review: files left alone, edits in code blocks, and the decisions for single zones.
# Every rule says why. AUTO rules only record that a doubtful automatic decision was checked.

EXCLUDE.update({
    "tools/*": "the notation tools describe both notations",
    "benchmarks/bench_sampling.py": "L and d are its parameters, and it prints L=",
    "benchmarks/bench_fault_count.py": "it prints L= for the distance, as its docstring says",
    "benchmarks/bench_magic_*.py": "--d is the dimension, and the docstring is its --help text",
    "benchmarks/profile_*.py": "already in the new notation (q the dimension, d the distance)",
    "benchmarks/compare/*.py": "its Spec fields and result keys are L and d; it writes the "
                               "tables and suite titles of COMPARISON.md",
    "benchmarks/compare/adapters/*.py": "the adapters' parameters are L and d, and q is a qudit "
                                        "index in the QuickQudits adapter",
})

CODE_EDITS.update({
    "README.md": [
        ("a comment, the dimension",
         "# int64 arrays of values mod d, shape (shots, detectors)",
         "# int64 arrays of values mod q, shape (shots, detectors)"),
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
             contains="- **stim (d = 2)", action=OLD),
        Rule("d is the dimension and L the distance; q is the dimension already",
             contains="- **One run on one", action=OLD),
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
        Rule("q names a qudit throughout, as in the kernels; a note says so", action=KEEP),
        Rule("the notation note", contains="Every formula below is in", action=KEEP,
             post=(("Section 12 maps formulas to tests.",
                    "Section 12 maps formulas to tests. Notation: this note writes $d$ for the "
                    "qudit dimension, which the README and the other notes call $q$, because $q$ "
                    "names a qudit here, as in the code it explains (`sdim.magic` and the backward "
                    "kernel of `sdim.dem`)."),)),
    ],
    "sdim/tableau/COMPOSITE.md": [
        Rule("$2d$ is twice the dimension", contains="`WeylTableau.measure_z`",
             subs=(("$2d$", "$2q$"),), action=OLD),
    ],
    # Python docstrings and comments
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
        Rule("repetition_code(L, q) and surface_code(L, q) are signatures", contains="css.py -- qudit CSS codes",
             action=KEEP),
    ],
    "tests/_magic_circuits.py": [
        Rule("lam(d) is a function of its argument d",
             contains="Test circuits for tests/test_magic_theory.py. Test", action=KEEP),
    ],
    "shepherd/src/shepherd/codes/surface/rotated_memory_z.py": [
        Rule("d is the distance already", contains='rotated_memory_z.py -- the "rotated_memory_z" code:',
             action=KEEP),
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
    ],
    "tests/test_composite_tableau.py": [
        Rule("2d is twice the dimension", contains="2d - 1, not d", subs=(("2d - 1", "2q - 1"),),
             action=OLD),
    ],
    "sdim/tableau/tableau_composite.py": [
        Rule("2d is twice the dimension", contains="Returns (values * k) %", subs=(("mod 2d", "mod 2q"),),
             action=OLD),
    ],
    "sdim/dem.py": [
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


if __name__ == "__main__":
    sys.exit(main())
