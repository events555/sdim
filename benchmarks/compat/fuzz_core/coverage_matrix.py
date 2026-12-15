"""
Coverage matrix of the fuzz harness against the public API (sdim only).

    python -P coverage_matrix.py dump API.json                     # in a venv with sdim installed
    python coverage_matrix.py matrix API.json --seeds 0:20000 [--new NEW_API.json] [--coverage OUT/coverage.json ...]

`dump` runs ../api_surface.py's dump for sdim alone.  `matrix` generates the cases of the given seeds with
gen.py, renders their steps (plus the bodies of the PRELUDE helpers a case calls), and counts for every
public name of every public module, and every public member of every public class, in how many cases the
code names it: a class or function by its name, a member as `.member`, a special method through its
syntax (str(), pickle, copy, ==, len(), [...], +, ...).  A text match over-counts generic member names
(copy, append, ...) that lists and dicts share.  The keywords seen per call come from coverage.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SPECIAL = {
    "__init__": None,
    "__call__": r"\)\(",
    "__getstate__": r"pickle|_rt\(|_pickle_digest\(",
    "__setstate__": r"pickle|_rt\(|_pickle_digest\(",
    "__reduce__": r"pickle|_rt\(|_pickle_digest\(",
    "__reduce_ex__": r"pickle|_rt\(|_pickle_digest\(",
    "__copy__": r"copy\.copy\(|_rt\(",
    "__deepcopy__": r"deepcopy\(|_rt\(",
    "__eq__": r"==|!=",
    "__hash__": r"\bhash\(",
    "__len__": r"\blen\(",
    "__iter__": r"\blist\(|\bfor\b|\biter\(|\btuple\(",
    "__getitem__": r"\w\[",
    "__repr__": r"\brepr\(|_cirq_circ\(|_sampler\(",
    "__str__": r"\bstr\(|_try\(|_iadd\(|_imul\(|_io\(",
    "__enter__": r"\bwith\b",
    "__exit__": r"\bwith\b",
    "__add__": r"\+",
    "__mul__": r"\*",
    "__contains__": r"\bin\b",
}


def dump(path):
    sys.path.insert(0, os.path.dirname(HERE))
    import api_surface

    api_surface.PACKAGES = ("sdim",)
    api_surface.dump(path)


def _helpers():
    import interp

    out = {}
    for m in re.finditer(r"^def (_\w+)\(.*?(?=^def |^class |\Z)", interp.PRELUDE, re.S | re.M):
        out[m.group(1)] = m.group(0)
    return out


def _case_texts(first, last):
    import gen
    import interp

    helpers = _helpers()
    called = re.compile(r"\b(" + "|".join(map(re.escape, helpers)) + r")\(")
    for seed in range(first, last):
        case = gen.make_case(seed)
        text = "\n".join(source for source, _label in interp.render_case(case))
        seen = set()
        for _ in range(3):
            new = set(called.findall(text)) - seen
            if not new:
                break
            seen |= new
            text += "\n" + "\n".join(helpers[h] for h in sorted(new))
        yield case["kind"], text


def _targets(api):
    """(module, owner, name, regex) for every public name and class member."""
    out = []
    for module, entry in sorted(api["modules"].items()):
        for name, desc in sorted(entry["names"].items()):
            out.append((module, None, name, r"\b%s\b" % re.escape(name)))
            if desc.get("kind") != "class":
                continue
            for member, mdesc in sorted(desc.get("members", {}).items()):
                if member.startswith("__"):
                    pattern = SPECIAL.get(member)
                    if pattern is None:
                        continue
                else:
                    pattern = r"\.%s\b" % re.escape(member)
                out.append((module, name, member, pattern))
    return out


def matrix(api_path, seeds, new_path=None, coverage_paths=()):
    api = json.load(open(api_path))
    targets = _targets(api)
    added = []
    if new_path:
        known = {(m, o, n) for m, o, n, _ in targets}
        added = [t for t in _targets(json.load(open(new_path))) if t[:3] not in known]
    first, last = map(int, seeds.split(":"))
    compiled = [(t, re.compile(t[3])) for t in targets + added]
    hits = {t[:3]: 0 for t in targets + added}
    kinds = {}
    cases = 0
    for kind, text in _case_texts(first, last):
        cases += 1
        kinds[kind] = kinds.get(kind, 0) + 1
        for t, rx in compiled:
            if rx.search(text):
                hits[t[:3]] += 1
    kwargs = {}
    for path in coverage_paths:
        cov = json.load(open(path))["coverage"]["kwargs"]
        for key, count in cov.items():
            call, _, names = key.partition(":")
            for name in filter(None, names.split(",")):
                kwargs.setdefault(call, {}).setdefault(name, 0)
                kwargs[call][name] += count

    print(f"# fuzz-core coverage matrix: {cases} generated cases, seeds {first}..{last - 1}")
    print()
    print("kinds: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
    print()
    print("Cases that name each public name of OLD's API (`*` = not named in any case).")
    print()
    by_module = {}
    for module, owner, name, _ in targets:
        by_module.setdefault(module, []).append((owner, name))
    print("| module | public names named | class members named | not named |")
    print("|---|---|---|---|")
    for module, items in by_module.items():
        top = [(o, n) for o, n in items if o is None]
        mem = [(o, n) for o, n in items if o is not None]
        top_hit = sum(1 for o, n in top if hits[(module, o, n)])
        mem_hit = sum(1 for o, n in mem if hits[(module, o, n)])
        missing = [n if o is None else f"{o}.{n}" for o, n in items if not hits[(module, o, n)]]
        print(f"| {module} | {top_hit}/{len(top)} | {mem_hit}/{len(mem)} | {', '.join(missing) or '-'} |")
    print()
    sdim_all = api["modules"]["sdim"]["__all__"] or []
    print("## sdim.__all__")
    print()
    print("| name | cases | members named / public members |")
    print("|---|---|---|")
    for name in sdim_all:
        mem = [(o, n) for o, n in by_module["sdim"] if o == name]
        mem_hit = sum(1 for o, n in mem if hits[("sdim", o, n)])
        print(f"| {name} | {hits[('sdim', None, name)]} | {mem_hit}/{len(mem)} |" if mem else
              f"| {name} | {hits[('sdim', None, name)]} | - |")
    print()
    print("## Members of the classes in sdim.__all__ (cases naming each)")
    print()
    for name in sdim_all:
        mem = [(o, n) for o, n in by_module["sdim"] if o == name]
        if mem:
            cells = ", ".join(f"{n} {hits[('sdim', o, n)]}" if hits[("sdim", o, n)] else f"*{n}*"
                              for o, n in mem)
            print(f"- **{name}:** {cells}")
    if added:
        print()
        print("## Public names that are new in the candidate")
        print()
        cells = ", ".join(f"{m}:{o + '.' if o else ''}{n} {hits[(m, o, n)]}" for m, o, n, _ in added)
        print(cells)
    if kwargs:
        print()
        print("## Keywords passed (counts from coverage.json)")
        print()
        for call in sorted(kwargs):
            if call[:1].islower() and not call.startswith("_"):
                print(f"- `{call}`: " + ", ".join(f"{k} {v}" for k, v in sorted(kwargs[call].items())))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out")
    m = sub.add_parser("matrix")
    m.add_argument("api")
    m.add_argument("--seeds", default="0:20000")
    m.add_argument("--new")
    m.add_argument("--coverage", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "dump":
        dump(a.out)
    else:
        matrix(a.api, a.seeds, a.new, a.coverage)


if __name__ == "__main__":
    main()
