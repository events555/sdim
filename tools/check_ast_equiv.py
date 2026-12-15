#!/usr/bin/env python3
"""Check that a documentation-only change left every Python file's executable code unchanged.

Every .py file that differs between BASE and the compared tree is checked three ways:

1. Executable AST equivalence: ``ast.dump`` of the old and the new version, with the docstrings
   removed (the string constant that is the first statement of a module, class or function), must
   be identical.
2. String literals: every string literal that is not a docstring must be unchanged token for token,
   spelling included (prefix, quotes and escapes), and in the same order. f-string parts count.
3. Tokens: the token stream without comments, blank-line tokens and docstrings must be identical,
   positions included, so a change outside docstrings and comments is reported with its line even
   where 1 and 2 would not name it.

Each changed docstring and comment is also tested for being a pure letter substitution (same
length, every changed character a letter changed into a letter); edits that are not are counted and
listed with ``--verbose`` as information, not as failures.

A .py file that was added or deleted fails unless ``--allow-path`` matches it. Files that are not
.py are listed by status; their changes are expected when the suffix is given with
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
import subprocess
import sys
import tokenize
from dataclasses import dataclass, field

DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
STRING_TYPES = {tokenize.STRING} | {getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE",
                                                                    "FSTRING_END") if hasattr(tokenize, n)}


def git(root: str, *args: str) -> str:
    out = subprocess.run(["git", "-C", root, *args], check=True, capture_output=True)
    return out.stdout.decode("utf-8")


def docstring_constants(tree: ast.AST) -> list[ast.Constant]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, DOC_OWNERS) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                found.append(first.value)
    return found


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


def split_tokens(source: str, filename: str) -> Tokens:
    tree = ast.parse(source, filename=filename)
    spans = {(c.lineno, c.col_offset): (c.end_lineno, c.end_col_offset) for c in docstring_constants(tree)}
    out = Tokens()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            out.comments.append((tok.start[0], tok.string))
        elif tok.type in (tokenize.NL, tokenize.ENCODING):
            continue
        elif tok.type == tokenize.STRING and spans.get(tok.start) == tok.end:
            # A docstring of one token. One written as several implicitly concatenated tokens
            # stays in the code stream, so an edit to it fails the token check (conservative).
            out.docstrings.append((tok.start[0], tok.string))
        else:
            item = (tok.type, tok.string, tok.start, tok.end)
            if tok.type in STRING_TYPES:
                out.strings.append(item)
            out.code.append(item)
    return out


def letter_substitution(old: str, new: str) -> bool:
    return len(old) == len(new) and all(a == b or (a.isalpha() and b.isalpha()) for a, b in zip(old, new))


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
        if a != b:
            return (f"{what} changed at line {a[2][0]} col {a[2][1]}: {a[1][:70]!r} -> {b[1][:70]!r}"
                    + ("" if a[:2] != b[:2] else f" (moved to line {b[2][0]} col {b[2][1]})"))
    return f"number of {what}s changed: {len(a_list)} -> {len(b_list)}"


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
    if tok_old.strings != tok_new.strings:
        res.problems.append(first_difference(tok_old.strings, tok_new.strings, "string literal"))
    if tok_old.code != tok_new.code:
        res.problems.append(first_difference(tok_old.code, tok_new.code, "token outside docstrings/comments"))
    for kind, a_list, b_list in (("docstring", tok_old.docstrings, tok_new.docstrings),
                                 ("comment", tok_old.comments, tok_new.comments)):
        if len(a_list) != len(b_list):
            res.problems.append(f"number of {kind}s changed: {len(a_list)} -> {len(b_list)}")
            continue
        for (row_a, a), (row_b, b) in zip(a_list, b_list):
            if row_a != row_b:
                res.problems.append(f"{kind} moved from line {row_a} to line {row_b}")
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
    with open(os.path.join(root, path), encoding="utf-8") as fh:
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

    cmd = ["diff", "--name-status", "--no-renames", args.base] + ([args.head] if args.head else [])
    changed = {}
    for line in git(root, *cmd).splitlines():
        status, path = line.split("\t", 1)
        changed[path] = status[0]
    if not args.head:
        for p in git(root, "ls-files", "--others", "--exclude-standard").splitlines():
            changed[p] = "A"
    n_py = sum(1 for p in git(root, "ls-tree", "-r", "--name-only", args.base).splitlines() if p.endswith(".py"))

    results, other_ok, other_fail = [], [], []
    for path, status in sorted(changed.items()):
        if not path.endswith(".py"):
            (other_ok if path.endswith(suffixes) or allowed_path(path) else other_fail).append((status, path))
            continue
        if status in "AD":
            res = FileResult(path, status="ok" if allowed_path(path) else "FAIL")
            res.problems.append({"A": "added", "D": "deleted"}[status]
                                + (" (allowed by --allow-path)" if allowed_path(path) else ""))
            results.append(res)
            continue
        old = read_rev(root, args.base, path)
        new = read_rev(root, args.head, path) if args.head else read_tree(root, path)
        results.append(compare_python(path, old, new))

    failed = [r for r in results if r.status == "FAIL"]
    print(f"base {args.base} against {args.head or 'the work tree'}")
    print(f"python files at base: {n_py}; changed, added or deleted: {len(results)}; failed: {len(failed)}")
    print(f"docstrings changed: {sum(r.docstrings_changed for r in results)}; "
          f"comments changed: {sum(r.comments_changed for r in results)}; "
          f"edits that are not a pure letter substitution: {sum(len(r.non_substitution) for r in results)}")
    for r in results:
        extra = f"; not a pure letter substitution: {len(r.non_substitution)}" if r.non_substitution else ""
        print(f"  {'FAIL' if r.status == 'FAIL' else 'ok  '} {r.path}: docstrings {r.docstrings_changed}, "
              f"comments {r.comments_changed}{extra}")
        for p in r.problems:
            print(f"       {p}")
        if args.verbose:
            for kind, row in r.non_substitution:
                print(f"       {kind} at line {row} is not a pure letter substitution")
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
