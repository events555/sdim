"""
Proves that a notation rewrite changed no executable code: compiled bytecode of every changed
Python file, and the object file of every changed native source, before and after.

The checkout must hold the rewrite as uncommitted changes on top of BASE (the state
tools/regen_notation.py leaves), or BASE..HEAD must be the rewrite commit(s) with a clean tree.

Python: each changed .py file is compiled before and after, at optimize=2 (docstrings and asserts
dropped) and at optimize=0 (docstrings kept, then masked), and every code object is compared
recursively: bytecode, constants, names, variables, flags, argument counts, stack size and
exception table. Line tables are compared too and reported separately (they differ only when a
docstring or comment changed its number of lines).

Native: with --build DIR (a configured CMake build directory of native/ in this checkout, Unix
Makefiles), each changed native source is compiled with the project's flags after and before
(the old text is written to the same path, so __FILE__ and the flags are the same), and the
object files are compared byte for byte. The new text is put back afterwards.

    python tools/notation_proof.py [--base REV] [--root DIR] [--build DIR]

Exit 0 when nothing differs, 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile

ATTRS = ("co_code", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
         "co_flags", "co_names", "co_varnames", "co_freevars", "co_cellvars", "co_name",
         "co_qualname", "co_stacksize", "co_exceptiontable")
LINE_ATTRS = ("co_firstlineno", "co_linetable")
NATIVE = (".cpp", ".cc", ".cxx", ".h", ".hpp")


def git(root, *args):
    return subprocess.run(["git", "-C", root, *args], check=True, capture_output=True,
                          text=True).stdout


def docstrings(src: str) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                out.add(body[0].value.value)
    return out


def norm(c):
    """A constant as a comparable value: the type with the value, so that 1 != True and
    0.0 != -0.0; frozensets in a fixed order (their repr follows the string hash seed)."""
    if isinstance(c, frozenset):
        return ("frozenset", tuple(sorted(norm(x) for x in c)))
    if isinstance(c, tuple):
        return ("tuple", tuple(norm(x) for x in c))
    return (type(c).__name__, repr(c))


def compare_code(a, b, docs_a, docs_b, where, diffs, line_diffs):
    for attr in ATTRS:
        if getattr(a, attr, None) != getattr(b, attr, None):
            diffs.append(f"{where}: {attr}")
    for attr in LINE_ATTRS:
        if getattr(a, attr) != getattr(b, attr):
            line_diffs.append(f"{where}: {attr}")
    ca, cb = a.co_consts, b.co_consts
    if len(ca) != len(cb):
        diffs.append(f"{where}: number of constants {len(ca)} != {len(cb)}")
        return
    for i, (x, y) in enumerate(zip(ca, cb)):
        if hasattr(x, "co_code") and hasattr(y, "co_code"):
            compare_code(x, y, docs_a, docs_b, f"{where}.{x.co_qualname}", diffs, line_diffs)
        elif isinstance(x, str) and isinstance(y, str) and x in docs_a and y in docs_b:
            continue
        elif norm(x) != norm(y):
            diffs.append(f"{where}: constant {i} {x!r:.60} != {y!r:.60}")


def python_proof(root, base, paths):
    failed = 0
    line_changed = 0
    for path in paths:
        old = git(root, "show", f"{base}:{path}")
        with open(os.path.join(root, path), encoding="utf-8") as fh:
            new = fh.read()
        diffs, line_diffs = [], []
        for opt in (2, 0):
            a = compile(old, path, "exec", optimize=opt, dont_inherit=True)
            b = compile(new, path, "exec", optimize=opt, dont_inherit=True)
            da, db = (docstrings(old), docstrings(new)) if opt == 0 else (set(), set())
            compare_code(a, b, da, db, f"O{opt}:<module>", diffs, line_diffs)
        if diffs:
            failed += 1
            print(f"  DIFF {path}")
            for d in diffs[:20]:
                print(f"       {d}")
        if line_diffs:
            line_changed += 1
            print(f"  note {path}: line table differs in {len(line_diffs)} code objects")
    print(f"python: {len(paths)} changed files compiled before and after; "
          f"bytecode, constants and names differ in {failed}; line tables differ in {line_changed}")
    return failed


def native_proof(root, base, paths, build):
    if not paths:
        print("native: no changed native sources")
        return 0
    srcs = [p for p in paths if p.endswith((".cpp", ".cc", ".cxx"))]
    headers = [p for p in paths if p not in srcs]
    if headers:
        print(f"native: changed headers {headers}: rebuild every object (not supported here)")
        return 1
    rel = os.path.relpath(os.path.join(root, "native"), root)
    # make's target for native/src/x.cpp is src/x.o; CMake writes it to CMakeFiles/_native.dir/src/x.cpp.o.
    targets = {p: os.path.splitext(os.path.relpath(p, rel))[0] + ".o" for p in srcs}
    objs = {p: os.path.join(build, "CMakeFiles", "_native.dir", os.path.relpath(p, rel) + ".o")
            for p in srcs}
    keep = {}
    for p in srcs:
        with open(os.path.join(root, p), "rb") as fh:
            keep[p] = fh.read()
    tmp = tempfile.mkdtemp(prefix="notation-proof-")
    failed = 0
    try:
        for state in ("after", "before"):
            os.makedirs(os.path.join(tmp, state))
            if state == "before":
                for p in srcs:
                    data = subprocess.run(["git", "-C", root, "show", f"{base}:{p}"], check=True,
                                          capture_output=True).stdout
                    with open(os.path.join(root, p), "wb") as fh:
                        fh.write(data)
            for p in srcs:
                if os.path.exists(objs[p]):
                    os.remove(objs[p])
            subprocess.run(["make", "-C", build, "-j", os.environ.get("JOBS", "4"),
                            *(targets[p] for p in srcs)], check=True, capture_output=True)
            for p in srcs:
                shutil.copy(objs[p], os.path.join(tmp, state, os.path.basename(objs[p])))
    finally:
        for p, data in keep.items():
            with open(os.path.join(root, p), "wb") as fh:
                fh.write(data)
    for p in srcs:
        name = os.path.basename(objs[p])
        same = filecmp.cmp(os.path.join(tmp, "before", name), os.path.join(tmp, "after", name),
                           shallow=False)
        size = os.path.getsize(os.path.join(tmp, "after", name))
        print(f"  {'same' if same else 'DIFF'} {p}: {name} {size} bytes")
        failed += not same
    shutil.rmtree(tmp)
    print(f"native: {len(srcs)} changed sources compiled before and after; object files differ in {failed}")
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--root", default=".")
    ap.add_argument("--base", default="HEAD", help="the tree before the rewrite (default HEAD)")
    ap.add_argument("--build", help="configured CMake build directory of native/ (Unix Makefiles)")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.root)
    changed = [p for p in git(root, "diff", "--name-only", "--diff-filter=M", args.base).split("\n") if p]
    added = [p for p in git(root, "diff", "--name-only", "--diff-filter=ADR", args.base).split("\n") if p]
    print(f"base {git(root, 'rev-parse', args.base).strip()}: {len(changed)} files modified, "
          f"{len(added)} added, deleted or renamed: {added}")
    py = [p for p in changed if p.endswith(".py")]
    native = [p for p in changed if p.endswith(NATIVE)]
    failed = python_proof(root, args.base, py)
    if args.build:
        failed += native_proof(root, args.base, native, os.path.abspath(args.build))
    elif native:
        print(f"native: {len(native)} changed sources not compiled (no --build)")
    print("PROOF: " + ("PASS" if not failed else f"FAIL ({failed})"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
