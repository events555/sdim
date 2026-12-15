"""strict_includes.py <compile_commands.json> [extra compiler flags]: re-run every native/src compile
command of a build with -fsyntax-only, so that a translation unit relying on a header that another
standard header happens to pull in fails.  Run it on the llvm-mingw build (`ninja -t compdb` in the
build directory): libc++ 23 already drops its transitive includes there unless
_LIBCPP_KEEP_TRANSITIVE_INCLUDES_LLVM23 is defined, so a TU that passes includes what it uses.
JOBS sets the number of parallel compiles (default 2).  Exit status 1 when a TU fails."""
import json, os, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

cmds = {}
for e in json.load(open(sys.argv[1])):
    a = shlex.split(e["command"]) if "command" in e else list(e["arguments"])
    if not a or "clang-scan-deps" in a[0] or not e["file"].endswith(".cpp") or "/native/src/" not in e["file"]:
        continue
    out, skip = [], False
    for t in a:
        if skip:
            skip = False
        elif t in ("-o", "-MF", "-MT"):
            skip = True
        elif t not in ("-c", "-MD") and not (t.startswith("@") and t.endswith(".modmap")):
            # CMake's C++20 module map, written by the build: absent from a configured-only tree.
            out.append(t)
    cmds[e["file"]] = (e["directory"], out + ["-fsyntax-only"] + sys.argv[2:])


def run(item):
    f, (cwd, a) = item
    p = subprocess.run(a, cwd=cwd, capture_output=True, text=True)
    return f, p.returncode, p.stderr


bad = 0
with ThreadPoolExecutor(int(os.environ.get("JOBS", "2"))) as ex:
    for f, rc, err in ex.map(run, sorted(cmds.items())):
        print("ok  " if rc == 0 else "FAIL", os.path.basename(f))
        bad += rc != 0
        if rc:
            print("\n".join(l for l in err.splitlines() if "error" in l)[:3000])
print(f"{len(cmds)} TUs, {bad} failed")
sys.exit(1 if bad or not cmds else 0)
