"""Test-integrity audit of a git range: python benchmarks/compat/ast_test_audit.py REPO OLD NEW [paths...]

For every changed test file, compare each test function (module::Class::name) between OLD and NEW:
removed tests, fewer asserts / pytest.raises / pytest.warns, new or changed skip/skipif/xfail/importorskip,
changed numeric constants in rtol/atol/abs/rel/approx/timeout/seed keywords, changed pytest.raises match=,
and changed parametrize lists (fewer cases). Prints one line per observation, then a summary.
"""
import ast
import subprocess
import sys

MARKS = ("skip", "skipif", "xfail", "importorskip")
TOLS = ("rtol", "atol", "abs", "rel", "timeout", "seed", "tol", "places", "delta")


def show(repo, rev, path):
    r = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def facts(fn, src):
    f = {"assert": 0, "raises": 0, "warns": 0, "marks": [], "tols": [], "match": [], "param": 0}
    for dec in fn.decorator_list:
        d = dec.func if isinstance(dec, ast.Call) else dec
        name = dotted(d)
        if any(name.endswith("mark." + m) for m in MARKS):
            f["marks"].append(ast.get_source_segment(src, dec))
        if name.endswith("mark.parametrize") and isinstance(dec, ast.Call) and len(dec.args) > 1:
            a = dec.args[1]
            f["param"] += len(a.elts) if isinstance(a, (ast.List, ast.Tuple)) else -1
    for n in ast.walk(fn):
        if isinstance(n, ast.Assert):
            f["assert"] += 1
        elif isinstance(n, ast.Call):
            name = dotted(n.func)
            if name.endswith("raises"):
                f["raises"] += 1
                for k in n.keywords:
                    if k.arg == "match":
                        f["match"].append(ast.get_source_segment(src, k.value))
            elif name.endswith("warns"):
                f["warns"] += 1
            elif any(name.endswith(m) for m in ("pytest.skip", "pytest.xfail", "pytest.importorskip")):
                f["marks"].append(ast.get_source_segment(src, n))
            elif name.endswith(("assert_array_equal", "assert_equal", "assert_allclose", "assert_array_almost_equal")):
                f["assert"] += 1
            for k in n.keywords:
                if k.arg in TOLS:
                    f["tols"].append(f"{k.arg}={ast.get_source_segment(src, k.value)}")
    return f


def tests(src):
    out = {}
    if src is None:
        return out
    tree = ast.parse(src)

    def visit(body, prefix):
        for n in body:
            if isinstance(n, ast.ClassDef):
                visit(n.body, prefix + n.name + "::")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + n.name] = facts(n, src)
    visit(tree.body, "")
    return out


def main():
    repo, old, new, *paths = sys.argv[1:]
    paths = paths or ["tests", "shepherd/tests"]
    files = subprocess.run(["git", "-C", repo, "diff", "--name-status", old, new, "--", *paths],
                           capture_output=True, text=True, check=True).stdout.split("\n")
    n_obs = 0
    n_files = 0
    for line in filter(None, files):
        status, *names = line.split("\t")
        path = names[-1]
        if not path.endswith(".py"):
            print(f"NONPY {status} {path}")
            continue
        n_files += 1
        a = tests(show(repo, old, names[0]))
        b = tests(show(repo, new, path))
        for name, fa in a.items():
            fb = b.get(name)
            where = f"{path}::{name}"
            if fb is None:
                print(f"REMOVED {where}")
                n_obs += 1
                continue
            for k in ("assert", "raises", "warns"):
                if fb[k] < fa[k]:
                    print(f"FEWER-{k.upper()} {where}: {fa[k]} -> {fb[k]}")
                    n_obs += 1
            if fb["param"] < fa["param"]:
                print(f"FEWER-PARAMS {where}: {fa['param']} -> {fb['param']}")
                n_obs += 1
            for k in ("marks", "tols", "match"):
                if sorted(fb[k]) != sorted(fa[k]):
                    print(f"CHANGED-{k.upper()} {where}: {fa[k]} -> {fb[k]}")
                    n_obs += 1
        for name, fb in b.items():
            if name not in a and (fb["marks"]):
                print(f"NEW-WITH-MARK {path}::{name}: {fb['marks']}")
                n_obs += 1
        added = [n for n in b if n not in a]
        print(f"FILE {status} {path}: {len(a)} -> {len(b)} functions, {len(added)} added")
    print(f"SUMMARY files={n_files} observations={n_obs}")


if __name__ == "__main__":
    main()
