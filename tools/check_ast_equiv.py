#!/usr/bin/env python3
"""Check that a documentation-only change left every Python file's executable code unchanged.

Every .py file common to BASE and the compared tree is checked three ways:

1. Executable AST equivalence: ``ast.dump`` of the old and the new version, with the docstrings
   removed (the string constant that is the first statement of a module, class or function), must
   be identical.
2. String literals: every string literal that is not a docstring must be unchanged token for token,
   spelling included (prefix, quotes and escapes), and in the same order. f-string parts count.
   Docstrings consumed by local code (including argparse) or containing doctests are protected too.
3. Tokens: outside comment and docstring tokens the source must be identical, including whitespace.
   A change in the length of a comment or docstring can move later tokens.

Each changed docstring and comment is also tested for being a pure letter substitution (same
length, every changed character a letter changed into a letter); edits that are not are counted and
listed with ``--verbose`` as information, not as failures.

A .py file that was added or deleted fails unless ``--allow-path`` matches it. Changed native
sources must be identical outside // comments. CMake and TOML may only edit full-line # comments.
Other changes are expected when the suffix is given with
``--allow-suffix`` (default: .md) or ``--allow-path`` matches them, and fail otherwise.

Usage::

    python tools/check_ast_equiv.py --base b7c4433                       # against the work tree
    python tools/check_ast_equiv.py --base b7c4433 --head wp7-notation --allow-path 'tools/*'
    python tools/check_ast_equiv.py --base OLD --head NEW --verbose

The exit status is 0 when every check passes and 1 otherwise. Both versions are parsed by the
interpreter that runs this script, so use the project's Python.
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
from itertools import zip_longest

DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
STRING_TYPES = {tokenize.STRING} | {getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE",
                                                                    "FSTRING_END") if hasattr(tokenize, n)}


def git(root: str, *args: str) -> str:
    out = subprocess.run(["git", "-C", root, *args], check=True, capture_output=True)
    return out.stdout.decode("utf-8")


def doc_consumers(tree: ast.AST) -> set[str]:
    """Names whose documentation is data in this file. The empty name denotes the module."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "__doc__":
            names.add("")
        target = None
        if isinstance(node, ast.Attribute) and node.attr == "__doc__":
            target = node.value
        elif isinstance(node, ast.Call) and node.args:
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in ("help", "getdoc", "render_doc") or (
                name == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "__doc__"
            ):
                target = node.args[0]
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def docstring_parts(tree: ast.AST, source: str, tokens: list[tokenize.TokenInfo]) -> dict:
    """Map editable STRING starts to their docstring; runtime inputs remain ordinary tokens."""
    lines = source.split("\n")
    consumed = doc_consumers(tree)

    def position(row, byte_col):
        # AST columns count UTF-8 bytes; tokenize counts Unicode characters.
        return row, len(lines[row - 1].encode("utf-8")[:byte_col].decode("utf-8"))

    spans = []
    for node in ast.walk(tree):
        if isinstance(node, DOC_OWNERS) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                c = first.value
                if getattr(node, "name", "") in consumed or ">>>" in c.value or "doctest:" in c.value:
                    continue
                spans.append((position(c.lineno, c.col_offset), position(c.end_lineno, c.end_col_offset)))
    spans.sort(reverse=True)
    found = {}
    for tok in tokens:
        if tok.type != tokenize.STRING:
            continue
        while spans and spans[-1][1] <= tok.start:
            spans.pop()
        if spans and spans[-1][0] <= tok.start and tok.end <= spans[-1][1]:
            found[tok.start] = spans[-1][0]
    return found


NATIVE_SUFFIXES = (".cpp", ".hpp", ".cc", ".h")
CPP_TOKEN = re.compile(r"""//[^\r\n]*|R"|/\*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|["']|\\\r?\n""")


def native_comments(source: str):
    """The native tree uses // comments and ordinary, single-line string/character literals."""
    for match in CPP_TOKEN.finditer(source):
        text = match.group()
        if text.startswith("//"):
            if not text.endswith("\\"):
                yield match
                continue
        elif len(text) >= 2 and text[0] in "\"'":
            continue
        # Never guess where a raw string, continued line or block comment ends.
        raise ValueError(f"unsupported C++ syntax at line {source.count(chr(10), 0, match.start()) + 1}")


def native_code(source: str) -> str:
    pieces = []
    last = 0
    for comment in native_comments(source):
        pieces.append(source[last:comment.start() + 2])
        last = comment.end()
    return "".join(pieces) + source[last:]


def config_code(path: str, source: str) -> str:
    """Only mask standalone comments. Never guess whether a # is inside a multiline value."""
    if path.endswith(".toml"):
        if '"""' in source or "'''" in source:
            raise ValueError("cannot verify multiline TOML values")
    else:
        if re.search(r"\[=*\[|\\\r?\n", source):
            raise ValueError("cannot verify CMake bracket arguments or line continuations")
        for line in source.splitlines():
            if not re.fullmatch(r'(?:[^"\\#]|\\.|"(?:[^"\\]|\\.)*")*(?:#.*)?', line):
                raise ValueError("cannot verify multiline CMake quotes")
    return re.sub(r"(?m)^([ \t]*#)[^\r\n]*", r"\1", source)


class _StripDocstrings(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        body = node.body
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:]
        return node

    visit_Module = visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = _strip


def executable_dump(source: str, filename: str) -> str:
    tree = _StripDocstrings().visit(ast.parse(source, filename=filename))
    return ast.dump(tree, include_attributes=False)


@dataclass
class Tokens:
    code: list = field(default_factory=list)        # (type, string, start, end) outside docs/comments
    strings: list = field(default_factory=list)     # non-docstring string tokens, same form
    docstrings: list = field(default_factory=list)  # (row, text)
    comments: list = field(default_factory=list)    # (row, text)
    masked: str = ""


def split_tokens(source: str, filename: str) -> Tokens:
    tree = ast.parse(source, filename=filename)
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    parts = docstring_parts(tree, source, tokens)
    docs = {}
    offsets = [0] + [m.end() for m in re.finditer("\n", source)]
    masked = []
    last = 0
    out = Tokens()
    for tok in tokens:
        if tok.type == tokenize.COMMENT or (tok.type == tokenize.STRING and tok.start in parts):
            masked.append(source[last:offsets[tok.start[0] - 1] + tok.start[1]])
            last = offsets[tok.end[0] - 1] + tok.end[1]
            if tok.type == tokenize.COMMENT:
                out.comments.append((tok.start[0], tok.string))
                masked.append("#")
            else:
                docs.setdefault(parts[tok.start], []).append(tok.string)
                masked.append('""')
        elif tok.type in (tokenize.NL, tokenize.ENCODING):
            continue
        else:
            item = (tok.type, tok.string, tok.start, tok.end)
            if tok.type in STRING_TYPES:
                out.strings.append(item)
            out.code.append(item)
    out.masked = "".join(masked) + source[last:]
    out.docstrings = [(row, "".join(parts)) for (row, _), parts in docs.items()]
    return out


def letter_substitution(old: str, new: str) -> bool:
    return len(old) == len(new) and all(a == b or (a.isalpha() and b.isalpha()) for a, b in zip(old, new))


def fenced_examples(tokens: Tokens) -> list[str]:
    """Protect code and its output. Standalone plaintext displays also contain math prose."""
    fences = re.compile(r"(?ims)^(?P<output>[ \t]*(?:expected )?output:\s*\n)?"
                        r"[ \t]*(?P<fence>```|~~~)(?P<lang>[^\n]*)\n.*?^[ \t]*(?P=fence)[ \t]*$")
    return [m.group() for _, doc in tokens.docstrings for m in fences.finditer(doc)
            if m["output"] or m["lang"].strip().lower() != "plaintext"]


@dataclass
class FileResult:
    path: str
    status: str = "ok"
    problems: list = field(default_factory=list)
    docstrings_changed: int = 0
    comments_changed: int = 0
    non_substitution: list = field(default_factory=list)


def first_difference(a_list, b_list, what):
    for a, b in zip(a_list, b_list):
        if a[:2] != b[:2]:
            return f"{what} changed at line {a[2][0]} col {a[2][1]}: {a[1][:70]!r} -> {b[1][:70]!r}"
    if len(a_list) != len(b_list):
        return f"number of {what}s changed: {len(a_list)} -> {len(b_list)}"
    return None


def compare_python(path: str, old: str, new: str) -> FileResult:
    res = FileResult(path)
    try:
        dump_old, dump_new = executable_dump(old, path), executable_dump(new, path)
        tok_old, tok_new = split_tokens(old, path), split_tokens(new, path)
    except (SyntaxError, tokenize.TokenError, ValueError) as exc:
        res.status = "FAIL"
        res.problems.append(f"cannot parse: {exc}")
        return res
    if dump_old != dump_new:
        res.problems.append("executable AST differs (docstrings removed)")
    if fenced_examples(tok_old) != fenced_examples(tok_new):
        res.problems.append("fenced docstring example or expected output changed")
    if diff := first_difference(tok_old.strings, tok_new.strings, "string literal"):
        res.problems.append(diff)
    if diff := first_difference(tok_old.code, tok_new.code, "token outside docstrings/comments"):
        res.problems.append(diff)
    elif tok_old.masked != tok_new.masked:
        lines = zip_longest(tok_old.masked.split("\n"), tok_new.masked.split("\n"))
        line = next(i for i, (a, b) in enumerate(lines, 1) if a != b)
        res.problems.append(f"source outside docstrings/comments changed at masked line {line}")
    for kind, a_list, b_list in (("docstring", tok_old.docstrings, tok_new.docstrings),
                                 ("comment", tok_old.comments, tok_new.comments)):
        if len(a_list) != len(b_list):
            res.problems.append(f"number of {kind}s changed: {len(a_list)} -> {len(b_list)}")
            continue
        for (row_a, a), (_, b) in zip(a_list, b_list):
            if a != b:
                if kind == "docstring":
                    res.docstrings_changed += 1
                else:
                    res.comments_changed += 1
                if not letter_substitution(a, b):
                    res.non_substitution.append((kind, row_a))
    res.status = "FAIL" if res.problems else "ok"
    return res


def read_rev(root: str, rev: str, path: str) -> str:
    return git(root, "show", f"{rev}:{path}")


def read_tree(root: str, path: str) -> str:
    with open(os.path.join(root, path), encoding="utf-8", newline="") as fh:
        return fh.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="a directory inside the repository (default: .)")
    ap.add_argument("--base", required=True, help="old revision")
    ap.add_argument("--head", default=None, help="new revision (default: the work tree)")
    ap.add_argument("--allow-suffix", action="append", default=None,
                    help="suffix of non-Python files whose changes are expected (default: .md)")
    ap.add_argument("--allow-path", action="append", default=[],
                    help="glob of other paths whose change (or addition) is expected; repeatable")
    ap.add_argument("--verbose", action="store_true",
                    help="list each docstring/comment edit that is not a pure letter substitution")
    args = ap.parse_args(argv)
    root = git(args.root, "rev-parse", "--show-toplevel").strip()
    suffixes = tuple(args.allow_suffix or [".md"])

    def allowed_path(p):
        return any(fnmatch.fnmatch(p, g) for g in args.allow_path)

    cmd = ["diff", "-z", "--name-status", "--no-renames", args.base] + ([args.head] if args.head else [])
    entries = git(root, *cmd).split("\0")[:-1]
    changed = dict(zip(entries[1::2], entries[::2]))
    if not args.head:
        for p in git(root, "ls-files", "-z", "--others", "--exclude-standard").split("\0")[:-1]:
            changed[p] = "A"
    base_py = {p for p in git(root, "ls-tree", "-rz", "--name-only", args.base).split("\0") if p.endswith(".py")}

    results, other_ok, other_fail = [], [], []
    native, config = [], []
    for path in sorted(base_py | changed.keys()):
        status = changed.get(path, "")
        is_config = path.endswith((".cmake", ".toml")) or os.path.basename(path) == "CMakeLists.txt"
        if not is_config and not path.endswith((".py", *NATIVE_SUFFIXES)):
            (other_ok if path.endswith(suffixes) or allowed_path(path) else other_fail).append((status, path))
            continue
        if status in ("A", "D"):
            if not path.endswith(".py"):
                other_fail.append((status, path))
                continue
            res = FileResult(path, status="ok" if allowed_path(path) else "FAIL")
            res.problems.append({"A": "added", "D": "deleted"}[status]
                                + (" (allowed by --allow-path)" if allowed_path(path) else ""))
            results.append(res)
            continue
        old = read_rev(root, args.base, path)
        new = read_rev(root, args.head, path) if args.head else read_tree(root, path)
        if path.endswith(".py"):
            results.append(compare_python(path, old, new))
        else:
            try:
                if is_config:
                    if config_code(path, old) == config_code(path, new):
                        config.append(path)
                    else:
                        other_fail.append(("outside full-line # comments", path))
                elif native_code(old) == native_code(new):
                    native.append(path)
                else:
                    other_fail.append(("outside // comments", path))
            except ValueError as exc:
                other_fail.append((str(exc), path))

    failed = [r for r in results if r.status == "FAIL"]
    print(f"base {args.base} against {args.head or 'the work tree'}")
    print(f"python files at base: {len(base_py)}; compared: {sum(r.path in base_py and changed.get(r.path) != 'D' for r in results)}; "
          f"changed, added or deleted: {sum(r.path in changed for r in results)}; failed: {len(failed)}")
    print(f"docstrings changed: {sum(r.docstrings_changed for r in results)}; "
          f"comments changed: {sum(r.comments_changed for r in results)}; "
          f"edits that are not a pure letter substitution: {sum(len(r.non_substitution) for r in results)}")
    for r in results:
        if r.path not in changed and not r.problems:
            continue
        extra = f"; not a pure letter substitution: {len(r.non_substitution)}" if r.non_substitution else ""
        print(f"  {'FAIL' if r.status == 'FAIL' else 'ok  '} {r.path}: docstrings {r.docstrings_changed}, "
              f"comments {r.comments_changed}{extra}")
        for p in r.problems:
            print(f"       {p}")
        if args.verbose:
            for kind, row in r.non_substitution:
                print(f"       {kind} at line {row} is not a pure letter substitution")
    print(f"native files with only // comment changes: {len(native)}")
    print(f"CMake/TOML files with only # comment changes: {len(config)}")
    print(f"other files changed as expected (suffix {', '.join(suffixes)} or --allow-path): {len(other_ok)}")
    for status, path in other_ok:
        print(f"  {status} {path}")
    print(f"other files changed unexpectedly: {len(other_fail)}")
    for status, path in other_fail:
        print(f"  FAIL {status} {path}")
    ok = not failed and not other_fail
    print("executable AST equivalence and unchanged string literals: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
