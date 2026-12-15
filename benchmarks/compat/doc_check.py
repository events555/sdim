"""
Runs the code examples of the documentation and compares what they print with what the text says
(WP7 audit, Part C).

    python doc_check.py run FILE.md [FILE.md ...] --out RESULT.json [--timeout 900]
    python doc_check.py compare A.json B.json

`run` executes the ```python blocks of each Markdown file in order, in one namespace per file and in a
fresh temporary working directory, the way a reader pastes them one after the other. For each block it
records the stdout, the exception if any, and the time. Documented output is read from:

- a ```plaintext block preceded by a line "prints" right after the code block (compared exactly);
- trailing comments of print lines, `print(x)  # 4 [0, 0]` (listed next to the printed line, for review;
  `# Shape (...)` comments on assignments are checked against the array's shape when the name is an array).

It also lists every other fenced block (bash, json, ...) with the files and options it names.
Run it once in native mode and once with SDIM_NO_NATIVE=1 and `compare` the two results.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import signal
import sys
import tempfile
import time
import traceback

FENCE = re.compile(r"^(\s*)```\s*([\w+-]*)\s*$")


def blocks(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    out, i = [], 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        indent, lang = m.group(1), m.group(2)
        j = i + 1
        while j < len(lines) and not FENCE.match(lines[j]):
            j += 1
        body = "\n".join(line[len(indent):] if line.startswith(indent) else line for line in lines[i + 1:j])
        prev = next((lines[k].strip() for k in range(i - 1, -1, -1) if lines[k].strip()), "")
        out.append({"line": i + 1, "lang": lang or "", "code": body, "prev": prev})
        i = j + 1
    return out


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


PRINT_COMMENT = re.compile(r"^\s*print\((.*)\)\s*#\s*(.+)$")
SHAPE_COMMENT = re.compile(r"^\s*([A-Za-z_][\w, ]*?)\s*=\s*.*#\s*Shape\s*(\([^)]*\))", re.I)


def run_file(path, timeout):
    import numpy as np
    bl = blocks(path)
    namespace = {"__name__": "__doc_example__"}
    results = []
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for n, b in enumerate(bl):
                entry = {"file": path, "line": b["line"], "lang": b["lang"]}
                if b["lang"] != "python":
                    entry["code"] = b["code"][:400]
                    results.append(entry)
                    continue
                stdout = io.StringIO()
                t0 = time.perf_counter()
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(timeout)
                try:
                    with contextlib.redirect_stdout(stdout):
                        exec(compile(b["code"], f"{path}:{b['line']}", "exec"), namespace)
                    entry["status"] = "ok"
                except Timeout:
                    entry["status"] = "timeout"
                except BaseException as e:  # noqa: BLE001
                    tb = traceback.extract_tb(e.__traceback__)
                    where = next((f"{f.filename}:{f.lineno}" for f in reversed(tb) if f.filename.startswith(path)), "")
                    entry["status"] = "raise"
                    entry["error"] = f"{type(e).__name__}: {e}"[:1500]
                    entry["where"] = where
                finally:
                    signal.alarm(0)
                entry["seconds"] = round(time.perf_counter() - t0, 2)
                entry["stdout"] = stdout.getvalue()
                # Documented output.
                if n + 1 < len(bl):
                    nxt = bl[n + 1]
                    if nxt and nxt["lang"] in ("plaintext", "text", "") and nxt["prev"].lower().startswith("prints"):
                        entry["expected"] = nxt["code"]
                        entry["matches"] = entry["stdout"].rstrip("\n") == nxt["code"].rstrip("\n")
                comments = []
                for line in b["code"].split("\n"):
                    m = PRINT_COMMENT.match(line)
                    if m:
                        comments.append(m.group(2).strip())
                    m = SHAPE_COMMENT.match(line)
                    if m and entry["status"] == "ok":
                        names = [x.strip() for x in m.group(1).split(",")]
                        shapes = [list(np.shape(namespace[x])) for x in names if x in namespace]
                        entry.setdefault("shape_claims", []).append({"line": line.strip(), "shapes": shapes})
                if comments:
                    entry["print_comments"] = comments
                entry["code"] = b["code"]
                results.append(entry)
        finally:
            os.chdir(cwd)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("files", nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--timeout", type=int, default=900)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        import sdim
        try:
            from sdim._backend import _native
            native = _native() is not None
        except Exception:  # noqa: BLE001
            native = None
        meta = {"sdim": sdim.__file__, "native": native, "SDIM_NO_NATIVE": os.environ.get("SDIM_NO_NATIVE")}
        out = {"meta": meta, "blocks": []}
        for f in args.files:
            out["blocks"].extend(run_file(os.path.abspath(f), args.timeout))
            with open(args.out, "w") as fh:
                json.dump(out, fh, indent=1)
        py = [b for b in out["blocks"] if b["lang"] == "python"]
        print(json.dumps(meta))
        for b in py:
            mark = {True: "MATCH", False: "DIFFERS", None: ""}[b.get("matches")]
            print(f"{os.path.relpath(b['file'])}:{b['line']}: {b['status']} {b['seconds']}s {mark}"
                  + (f" {b.get('error', '')[:200]}" if b["status"] != "ok" else ""))
    else:
        a, b = (json.load(open(p)) for p in (args.a, args.b))
        ka = {(x["file"], x["line"]): x for x in a["blocks"] if x["lang"] == "python"}
        kb = {(x["file"], x["line"]): x for x in b["blocks"] if x["lang"] == "python"}
        same = 0
        for k in ka:
            x, y = ka[k], kb.get(k)
            if y is None:
                print("only in a:", k)
            elif (x["status"], x["stdout"], x.get("error")) != (y["status"], y["stdout"], y.get("error")):
                print(f"{os.path.relpath(k[0])}:{k[1]} differs: {x['status']} vs {y['status']}")
                print("  a:", (x.get("error") or x["stdout"])[:600].replace("\n", "\n     "))
                print("  b:", (y.get("error") or y["stdout"])[:600].replace("\n", "\n     "))
            else:
                same += 1
        print(f"{same} of {len(ka)} python blocks print the same")


if __name__ == "__main__":
    sys.exit(main())
