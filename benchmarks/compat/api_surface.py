"""
Public API surface of the installed sdim and shepherd (audit, WP7 Part B(1)).

    python -P benchmarks/compat/api_surface.py dump OUT.json        # in each venv
    python benchmarks/compat/api_surface.py diff OLD.json NEW.json  # anywhere

`dump` imports every public module of sdim and shepherd (no component starting with "_") and records,
for each public name (its __all__ if it has one, else dir() without leading "_"): its kind, where it is
defined, the signature of callables (parameters, kinds, defaults, annotations), and for classes their
bases, public methods/properties/attributes and the signatures of the methods. `diff` lists every
difference and classifies it as additive, breaking or cosmetic.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import re
import sys
import types
import warnings

PACKAGES = ("sdim", "shepherd")


def _sig(obj):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError) as e:
        return {"error": type(e).__name__}
    params = []
    for p in sig.parameters.values():
        params.append({"name": p.name, "kind": p.kind.name,
                       "default": None if p.default is inspect.Parameter.empty else repr(p.default),
                       "has_default": p.default is not inspect.Parameter.empty,
                       "annotation": None if p.annotation is inspect.Parameter.empty else str(p.annotation)})
    ret = None if sig.return_annotation is inspect.Signature.empty else str(sig.return_annotation)
    return {"params": params, "return": ret}


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _const(value):
    if isinstance(value, (int, float, str, bool, bytes, type(None))):
        return repr(value)[:200]
    if isinstance(value, (tuple, frozenset, list, set, dict)) and len(value) <= 64:
        try:
            return _ADDRESS.sub("", repr(value))[:400]
        except Exception:
            return None
    return None


def _describe(obj, depth=0):
    if inspect.ismodule(obj):
        return {"kind": "module", "name": obj.__name__}
    if inspect.isclass(obj):
        out = {"kind": "class", "module": getattr(obj, "__module__", None), "qualname": obj.__qualname__,
               "bases": [f"{b.__module__}.{b.__qualname__}" for b in obj.__mro__[1:]],
               "init": _sig(obj), "members": {}}
        if depth == 0:
            for name in sorted(dir(obj)):
                if name.startswith("_") and name not in ("__init__", "__call__", "__getstate__", "__setstate__",
                                                         "__reduce__", "__reduce_ex__", "__eq__", "__hash__",
                                                         "__len__", "__iter__", "__getitem__", "__repr__",
                                                         "__str__", "__copy__", "__deepcopy__", "__enter__",
                                                         "__exit__", "__add__", "__mul__", "__contains__"):
                    continue
                try:
                    raw = inspect.getattr_static(obj, name)
                except AttributeError:
                    continue
                owner = next((k.__qualname__ for k in obj.__mro__ if name in vars(k)), None)
                if owner == "object":
                    continue
                if isinstance(raw, property):
                    out["members"][name] = {"kind": "property", "settable": raw.fset is not None, "owner": owner}
                elif isinstance(raw, (staticmethod, classmethod)):
                    out["members"][name] = {"kind": type(raw).__name__, "sig": _sig(getattr(obj, name)), "owner": owner}
                elif callable(raw):
                    out["members"][name] = {"kind": "method", "sig": _sig(raw), "owner": owner}
                elif name.startswith("__"):
                    out["members"][name] = {"kind": "special", "value": None if raw is None else type(raw).__name__,
                                            "owner": owner}
                else:
                    out["members"][name] = {"kind": "attribute", "type": type(raw).__name__, "value": _const(raw),
                                            "owner": owner}
        return out
    if callable(obj):
        return {"kind": "callable", "type": type(obj).__name__, "module": getattr(obj, "__module__", None),
                "sig": _sig(obj)}
    return {"kind": "value", "type": type(obj).__name__, "value": _const(obj)}


def dump(path):
    warnings.simplefilter("ignore")
    result = {"python": sys.version, "modules": {}, "import_errors": {}}
    for pkg_name in PACKAGES:
        pkg = importlib.import_module(pkg_name)
        result[f"{pkg_name}.__file__"] = pkg.__file__
        names = [pkg_name] + [m.name for m in pkgutil.walk_packages(pkg.__path__, pkg_name + ".")]
        for name in sorted(names):
            if any(part.startswith("_") for part in name.split(".")[1:]):
                continue
            try:
                mod = importlib.import_module(name)
            except Exception as e:  # noqa: BLE001
                result["import_errors"][name] = f"{type(e).__name__}: {e}"[:300]
                continue
            has_all = hasattr(mod, "__all__")
            public = list(mod.__all__) if has_all else [n for n in dir(mod) if not n.startswith("_")]
            entry = {"__all__": sorted(mod.__all__) if has_all else None, "names": {}}
            for n in sorted(set(public)):
                try:
                    obj = getattr(mod, n)
                except AttributeError:
                    entry["names"][n] = {"kind": "MISSING (in __all__ but not defined)"}
                    continue
                # Names imported from other packages (numpy, typing, ...) are not this API's.
                home = getattr(obj, "__module__", None) if not inspect.ismodule(obj) else obj.__name__
                if not has_all and home and not str(home).startswith(PACKAGES) and (inspect.isclass(obj)
                                                                                     or inspect.isfunction(obj)
                                                                                     or inspect.ismodule(obj)):
                    continue
                if not has_all and isinstance(obj, types.ModuleType) and not obj.__name__.startswith(PACKAGES):
                    continue
                entry["names"][n] = _describe(obj)
            result["modules"][name] = entry
    with open(path, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)


def _sig_diff(where, a, b, out):
    if a == b:
        return
    if "error" in a or "error" in b:
        out.append(("cosmetic" if "error" in a and "error" in b else "check", where, f"signature {a} -> {b}"))
        return
    pa = {p["name"]: p for p in a["params"]}
    pb = {p["name"]: p for p in b["params"]}
    order_a = [p["name"] for p in a["params"] if p["kind"] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    order_b = [p["name"] for p in b["params"] if p["kind"] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    var_kw_b = any(p["kind"] == "VAR_KEYWORD" for p in b["params"])
    for n, p in pa.items():
        if n not in pb:
            out.append(("breaking" if not var_kw_b else "check", where, f"parameter {n!r} removed"))
        else:
            q = pb[n]
            if p["kind"] != q["kind"]:
                cls = "additive" if (p["kind"] == "KEYWORD_ONLY" and q["kind"] == "POSITIONAL_OR_KEYWORD") else "breaking"
                out.append((cls, where, f"parameter {n!r} kind {p['kind']} -> {q['kind']}"))
            if p["has_default"] != q["has_default"]:
                out.append(("additive" if q["has_default"] else "breaking", where,
                            f"parameter {n!r} default {'added' if q['has_default'] else 'removed'}: {q['default']}"))
            elif p["default"] != q["default"]:
                out.append(("breaking", where, f"parameter {n!r} default {p['default']} -> {q['default']}"))
            if p["annotation"] != q["annotation"]:
                out.append(("cosmetic", where, f"parameter {n!r} annotation {p['annotation']} -> {q['annotation']}"))
    for n, q in pb.items():
        if n not in pa:
            ok = q["has_default"] or q["kind"] in ("VAR_POSITIONAL", "VAR_KEYWORD")
            out.append(("additive" if ok else "breaking", where,
                        f"parameter {n!r} added ({q['kind']}, default {q['default']})"))
    common = [n for n in order_a if n in order_b]
    if [n for n in order_b if n in order_a] != common:
        out.append(("breaking", where, f"positional order {order_a} -> {order_b}"))
    else:
        # A new positional parameter inserted before an old one shifts positional calls.
        for i, n in enumerate(order_b):
            if n not in pa and any(m in pa for m in order_b[i + 1:]):
                out.append(("breaking", where, f"new positional parameter {n!r} inserted before old ones"))
    if a["return"] != b["return"]:
        out.append(("cosmetic", where, f"return annotation {a['return']} -> {b['return']}"))


def _obj_diff(where, a, b, out):
    if a.get("kind") != b.get("kind"):
        out.append(("breaking", where, f"kind {a.get('kind')} -> {b.get('kind')}"))
        return
    kind = a["kind"]
    if kind == "class":
        if a["bases"] != b["bases"]:
            lost = [x for x in a["bases"] if x not in b["bases"]]
            out.append(("breaking" if lost else "additive", where, f"bases {a['bases']} -> {b['bases']}"))
        _sig_diff(where + "()", a["init"], b["init"], out)
        ma, mb = a["members"], b["members"]
        for n in sorted(set(ma) | set(mb)):
            w = f"{where}.{n}"
            if n not in mb:
                out.append(("breaking", w, f"member removed ({ma[n]['kind']})"))
            elif n not in ma:
                out.append(("additive", w, f"member added ({mb[n]['kind']})"))
            else:
                x, y = ma[n], mb[n]
                if x["kind"] != y["kind"]:
                    out.append(("check", w, f"member kind {x['kind']} -> {y['kind']}"))
                elif "sig" in x:
                    _sig_diff(w, x["sig"], y["sig"], out)
                elif x["kind"] == "property" and x["settable"] != y["settable"]:
                    out.append(("breaking" if x["settable"] else "additive", w, f"settable {x['settable']} -> {y['settable']}"))
                elif x["kind"] == "attribute" and (x["type"], x["value"]) != (y["type"], y["value"]):
                    out.append(("check", w, f"value {x['type']} {x['value']} -> {y['type']} {y['value']}"))
    elif kind == "callable":
        _sig_diff(where, a["sig"], b["sig"], out)
        if a["type"] != b["type"]:
            out.append(("cosmetic", where, f"type {a['type']} -> {b['type']}"))
    elif kind == "value":
        if (a["type"], a["value"]) != (b["type"], b["value"]):
            out.append(("check", where, f"value {a['type']} {a['value']} -> {b['type']} {b['value']}"))


def diff(path_a, path_b):
    A = json.load(open(path_a))
    B = json.load(open(path_b))
    out = []
    for name, err in B["import_errors"].items():
        out.append(("breaking" if name in A["modules"] else "check", name, f"import error in NEW: {err}"))
    for name in sorted(set(A["modules"]) | set(B["modules"])):
        if name not in B["modules"]:
            if name not in B["import_errors"]:
                out.append(("breaking", name, "module removed"))
            continue
        if name not in A["modules"]:
            out.append(("additive", name, "module added"))
            continue
        ma, mb = A["modules"][name], B["modules"][name]
        if ma["__all__"] != mb["__all__"]:
            sa, sb = set(ma["__all__"] or []), set(mb["__all__"] or [])
            out.append(("breaking" if sa - sb else "additive", name,
                        f"__all__ -{sorted(sa - sb)} +{sorted(sb - sa)}"))
        for n in sorted(set(ma["names"]) | set(mb["names"])):
            w = f"{name}.{n}"
            if n not in mb["names"]:
                out.append(("breaking", w, f"name removed ({ma['names'][n]['kind']})"))
            elif n not in ma["names"]:
                out.append(("additive", w, f"name added ({mb['names'][n]['kind']})"))
            else:
                _obj_diff(w, ma["names"][n], mb["names"][n], out)
    order = {"breaking": 0, "check": 1, "additive": 2, "cosmetic": 3}
    out.sort(key=lambda r: (order[r[0]], r[1]))
    counts = {}
    for cls, where, what in out:
        counts[cls] = counts.get(cls, 0) + 1
        print(f"{cls:9s} {where}: {what}")
    print("counts:", counts)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        diff(sys.argv[2], sys.argv[3])
