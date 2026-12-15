"""Steps of .github/workflows/wp7-probe.yml, a diagnostic run that finishes green by design.

    python .github/wp7-probe/probe.py start          deadline of the job, runner facts
    python .github/wp7-probe/probe.py census         compile every unit of native/ (keep going)
    python .github/wp7-probe/probe.py build          the cp313 wheel with cibuildwheel 4.4.0
    python .github/wp7-probe/probe.py install        that wheel, pytest, pymatching, shepherd
    python .github/wp7-probe/probe.py backend        smoke.py: sdim._backend.report() and more
    python .github/wp7-probe/probe.py fingerprints   fingerprints.py --all-modes --no-fail
    python .github/wp7-probe/probe.py tests          the five test files of the CI, one by one
    python .github/wp7-probe/probe.py summary        the table of this leg (exit status 0)
    python .github/wp7-probe/probe.py aggregate DIR  the table of every leg (exit status 0)

Every command writes its log and a JSON record to probe-out/ at the top of the checkout. A phase
exits non-zero when it fails (its step has continue-on-error: true, so the job stays green), and
ends its commands in time: each command has a limit, cut to the deadline that `start` sets
(PROBE_BUDGET_MINUTES after it runs), so that the summary and the upload still run before the
job's timeout-minutes. Lines meant for grep start with PROBE-.
"""
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "probe-out")
CENSUS_DIR = os.path.join(ROOT, "census-build")  # outside probe-out/, so not uploaded
TEST_FILES = ("test_native", "test_frame_sampler", "test_program", "test_circuit", "test_dem_compact")
LEGS = ("windows-msvc", "macos-arm64", "macos-intel", "linux-x86_64")
PHASES = ("compile", "link", "wheel", "install", "backend", "fingerprints") + TEST_FILES
WINDOWS = os.name == "nt"
LEG = os.environ.get("LEG", "local")


def out(*parts):
    return os.path.join(OUT, *parts)


def save(name, record):
    os.makedirs(OUT, exist_ok=True)
    with open(out(f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)


def load(name):
    try:
        with open(out(f"{name}.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def lines_of(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [line.rstrip("\r\n") for line in f]
    except OSError:
        return []


def fresh_log(name):
    os.makedirs(OUT, exist_ok=True)
    path = out(name)
    open(path, "w").close()
    return path


def deadline():
    value = os.environ.get("PROBE_DEADLINE") or next(iter(lines_of(out("deadline.txt"))), "")
    try:
        return float(value)
    except ValueError:
        return None


def kill_tree(process):
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except OSError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            pass


def run(name, cmd, limit_minutes, log, cwd=ROOT, env=None):
    """Runs cmd with its output to the console and appended to log, for at most limit_minutes and
    not past the deadline. Writes probe-out/NAME.json; returns the exit status (124: timed out,
    125: not run for lack of time, 127: could not start)."""
    budget = limit_minutes * 60.0
    end = deadline()
    if end is not None:
        budget = min(budget, end - time.time())
    text = " ".join(cmd)
    record = dict(cmd=text, rc=None, seconds=0, timed_out=False, limit_minutes=round(budget / 60, 1))
    if budget < 30:
        record.update(rc=125, skipped="no time left before the deadline")
        save(name, record)
        print(f"PROBE-RUN {name}: not run, no time left before the deadline", flush=True)
        return 125
    print(f"PROBE-RUN {name}: {text} (cwd {os.path.relpath(cwd, ROOT)}, limit {budget / 60:.0f} min)", flush=True)
    kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WINDOWS else dict(start_new_session=True)
    start = time.time()
    with open(log, "ab") as sink:
        sink.write(f"\n### PROBE-RUN {name}: {text}\n".encode())
        sink.flush()
        try:
            process = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        except OSError as error:
            sink.write(f"PROBE-RUN {name}: cannot start: {error}\n".encode())
            print(f"PROBE-RUN {name}: cannot start: {error}", flush=True)
            record.update(rc=127, error=str(error))
            save(name, record)
            return 127

        def pump():
            for chunk in iter(process.stdout.readline, b""):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                sink.write(chunk)

        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        try:
            rc = process.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            kill_tree(process)
            rc, record["timed_out"] = 124, True
        thread.join(timeout=30)
        if record["timed_out"]:
            sink.write(f"\nPROBE-RUN {name}: TIMEOUT after {budget / 60:.0f} min, process tree killed\n".encode())
    record.update(rc=rc, seconds=round(time.time() - start))
    save(name, record)
    print(f"PROBE-RUN {name}: rc={rc} seconds={record['seconds']}" + (" TIMEOUT" if record["timed_out"] else ""),
          flush=True)
    return rc


def py():
    return [sys.executable]


# ---------------------------------------------------------------------------------------------
def start():
    os.makedirs(OUT, exist_ok=True)
    budget = float(os.environ.get("PROBE_BUDGET_MINUTES", "100"))
    end = time.time() + budget * 60
    with open(out("deadline.txt"), "w") as f:
        f.write(f"{end:.0f}\n")
    if os.environ.get("GITHUB_ENV"):
        with open(os.environ["GITHUB_ENV"], "a") as f:
            f.write(f"PROBE_DEADLINE={end:.0f}\n")
    facts = dict(leg=LEG, runner=os.environ.get("RUNNER_LABEL", "?"), os=os.environ.get("RUNNER_OS", sys.platform),
                 arch=os.environ.get("RUNNER_ARCH", "?"),
                 image=f"{os.environ.get('ImageOS', '?')} {os.environ.get('ImageVersion', '?')}",
                 python=sys.version.split()[0], sha=os.environ.get("GITHUB_SHA", "?"), budget_minutes=budget)
    save("start", facts)
    print("PROBE-START " + " ".join(f"{k}={v}" for k, v in facts.items()), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
def msvc_env():
    """The environment of vcvarsall.bat x64 of the newest Visual Studio with the x64 C++ tools."""
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    info = {}
    for extra in ([], ["-prerelease"]):
        query = [vswhere, "-latest", *extra, "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-format", "json"]
        found = json.loads(subprocess.run(query, capture_output=True).stdout.decode("utf-8", "replace") or "[]")
        if found:
            info = found[0]
            break
    if not info:
        raise RuntimeError(f"{vswhere} found no Visual Studio with the x64 C++ tools")
    vcvarsall = os.path.join(info["installationPath"], "VC", "Auxiliary", "Build", "vcvarsall.bat")
    # As setuptools does: cmd /u writes the output of `set` in UTF-16.
    dump = subprocess.run(f'cmd /u /c "{vcvarsall}" x64 && set', capture_output=True)
    text = dump.stdout.decode("utf-16le", "replace")
    if dump.returncode:
        raise RuntimeError(f"{vcvarsall} x64 failed: {text[-500:]}")
    env = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key.upper()] = value
    version = info.get("catalog", {}).get("productDisplayVersion") or info.get("installationVersion", "?")
    return env, f"{info.get('displayName', '?')} {version}"


COMPILER_RE = re.compile(r"The CXX compiler identification is (.+)$")


def census():
    """Configures native/ with Ninja (Release) outside scikit-build-core and builds it with
    `ninja -k 0`, so that every unit that does not compile is listed, not only the first."""
    log = fresh_log("census.log")
    record = dict(configure="NOT-RUN", compile="NOT-RUN", link="NOT-RUN", compiler="?", toolchain="",
                  units=0, units_ok=0, failed_units=[], module="", seconds=0)
    t0 = time.time()
    env = dict(os.environ, SDIM_REQUIRE_NATIVE="1", PYTHONUNBUFFERED="1")
    if WINDOWS:
        try:
            vc, record["toolchain"] = msvc_env()
            env.update(vc)
            env["CC"] = env["CXX"] = "cl"
        except Exception as error:  # reported; the configure step below then fails visibly
            record["toolchain"] = f"no MSVC environment: {error}"
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"CMake Error: probe: {record['toolchain']}\n")
    elif sys.platform == "darwin":
        env.setdefault("MACOSX_DEPLOYMENT_TARGET",
                       "11.0" if os.environ.get("RUNNER_ARCH") == "ARM64" else "10.15")
    rc = run("census-pip", py() + ["-m", "pip", "install", "ninja", "nanobind>=2.0"], 10, log, env=env)
    try:
        record["cmake"] = subprocess.run(["cmake", "--version"], capture_output=True, text=True,
                                         timeout=60).stdout.split("\n")[0].replace("cmake version ", "")
    except (OSError, subprocess.SubprocessError):
        record["cmake"] = "?"
    shutil.rmtree(CENSUS_DIR, ignore_errors=True)
    configure = ["cmake", "-S", os.path.join(ROOT, "native"), "-B", CENSUS_DIR, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
                 "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    if rc == 0:
        rc = run("census-configure", configure, 10, log, env=env)
        record["configure"] = "PASS" if rc == 0 else ("TIMEOUT" if rc == 124 else "FAIL")
    for line in lines_of(log):
        if m := COMPILER_RE.search(line):
            record["compiler"] = m.group(1).strip()
    if rc == 0:
        rc = run("census-build", ["cmake", "--build", CENSUS_DIR, "--", "-k", "0"], 25, log, env=env)
        units = []
        try:
            with open(os.path.join(CENSUS_DIR, "compile_commands.json"), encoding="utf-8") as f:
                units = json.load(f)
        except (OSError, ValueError):
            pass
        failed = []
        for unit in units:
            obj = os.path.join(unit.get("directory", CENSUS_DIR), unit.get("output", ""))
            if not unit.get("output") or not os.path.isfile(obj):
                failed.append(os.path.relpath(unit["file"], ROOT).replace("\\", "/"))
        modules = [p for p in glob.glob(os.path.join(CENSUS_DIR, "_native*")) if p.endswith((".so", ".pyd"))]
        timed_out = (load("census-build") or {}).get("timed_out")
        record.update(units=len(units), units_ok=len(units) - len(failed), failed_units=failed,
                      module=os.path.basename(modules[0]) if modules else "")
        record["compile"] = ("TIMEOUT" if timed_out else "FAIL") if failed or not units else "PASS"
        record["link"] = "PASS" if modules else ("NOT-RUN" if failed or timed_out else "FAIL")
    record["seconds"] = round(time.time() - t0)
    record["errors"] = error_lines(lines_of(log), 40)
    save("census", record)
    print(f"PROBE-CENSUS leg={LEG} configure={record['configure']} compile={record['compile']} "
          f"units={record['units_ok']}/{record['units']} link={record['link']} compiler=\"{record['compiler']}\" "
          f"toolchain=\"{record['toolchain']}\" seconds={record['seconds']}", flush=True)
    for unit in record["failed_units"]:
        print(f"PROBE-CENSUS-FAILED {unit}", flush=True)
    return 0 if record["compile"] == "PASS" and record["link"] == "PASS" else 1


ERROR_RE = re.compile(r"error C\d{4}|error LNK\d{4}|fatal error|\berror:|: error |CMake Error|"
                      r"undefined reference|Undefined symbols|\bld: |LINK : |collect2|cibuildwheel: error|"
                      r"^Error: |Traceback \(most recent call last\)|ERROR: ")
NOISE_RE = re.compile(r"^FAILED: |^ninja: build stopped|^### PROBE-RUN|^\s*\[\d+/\d+\]")


def error_lines(lines, limit):
    roots = {ROOT + os.sep, ROOT.replace("\\", "/") + "/", ROOT.replace("/", "\\") + "\\"}
    seen, picked = set(), []
    for line in lines:
        if not ERROR_RE.search(line) or NOISE_RE.search(line):
            continue
        for root in roots:
            line = line.replace(root, "")
        line = re.sub(r"\s+", " ", line).strip()[:300]
        if line and line not in seen:
            seen.add(line)
            picked.append(line)
            if len(picked) == limit:
                break
    return picked


# ---------------------------------------------------------------------------------------------
def build():
    """The cp313 wheel as wheels.yml builds it: cibuildwheel 4.4.0 with [tool.cibuildwheel] of
    pyproject.toml, and CIBW_BUILD=cp313-* and CIBW_TEST_SKIP=* from the workflow."""
    log = fresh_log("build.log")
    rc = run("build-pip", py() + ["-m", "pip", "install", "cibuildwheel==4.4.0"], 10, log)
    if rc == 0:
        shutil.rmtree(os.path.join(ROOT, "wheelhouse"), ignore_errors=True)
        rc = run("build", py() + ["-m", "cibuildwheel", "--output-dir", "wheelhouse"], 45, log)
    else:
        save("build", dict(rc=rc, seconds=0, timed_out=False, skipped="pip install cibuildwheel failed"))
    wheels = sorted(glob.glob(os.path.join(ROOT, "wheelhouse", "*.whl")))
    for wheel in wheels:
        shutil.copy(wheel, OUT)
    print(f"PROBE-BUILD leg={LEG} rc={rc} wheels={','.join(map(os.path.basename, wheels)) or 'none'}", flush=True)
    return 0 if rc == 0 and len(wheels) == 1 else 1


def install():
    """The wheel of `build` or, when there is none but the census linked, a fallback wheel of
    `pip wheel .` (scikit-build-core's default generator, not repaired); then the test requirements."""
    log = fresh_log("install.log")
    wheels = sorted(glob.glob(out("*.whl")))
    record = dict(source="cibuildwheel" if wheels else "none", wheel="", rc=None)
    if not wheels and (load("census") or {}).get("link") == "PASS":
        fallback = out("fallback")
        shutil.rmtree(fallback, ignore_errors=True)
        env = dict(os.environ, SDIM_REQUIRE_NATIVE="1")
        rc = run("install-fallback", py() + ["-m", "pip", "wheel", "--no-deps", "-w", fallback, ROOT], 30, log, env=env)
        wheels = sorted(glob.glob(os.path.join(fallback, "*.whl")))
        if rc == 0 and wheels:
            record["source"] = "fallback pip wheel (not repaired)"
    if len(wheels) != 1:
        record.update(rc=1, reason=f"{len(wheels)} wheels to install")
        save("install", record)
        print(f"PROBE-INSTALL leg={LEG} result=FAIL reason=\"{record['reason']}\"", flush=True)
        return 1
    record["wheel"] = os.path.basename(wheels[0])
    env = dict(os.environ)
    if sys.platform == "darwin" and os.environ.get("RUNNER_ARCH", "") == "X64":
        env["PIP_ONLY_BINARY"] = "numba,llvmlite"  # the *-macosx_x86_64 override of pyproject.toml
    rc = run("install-wheel", py() + ["-m", "pip", "install", wheels[0], "pytest", "pymatching"], 20, log, env=env)
    if rc == 0:
        rc = run("install-shepherd", py() + ["-m", "pip", "install", "--no-deps", os.path.join(ROOT, "shepherd")],
                 5, log, env=env)
    with open(out("pip-list.txt"), "w") as f:
        subprocess.run(py() + ["-m", "pip", "list"], stdout=f, stderr=subprocess.STDOUT)
    record["rc"] = rc
    save("install", record)
    print(f"PROBE-INSTALL leg={LEG} result={'PASS' if rc == 0 else 'FAIL'} source=\"{record['source']}\" "
          f"wheel={record['wheel']}", flush=True)
    return 0 if rc == 0 else 1


def backend():
    return run("backend", py() + ["-P", os.path.join(HERE, "smoke.py")], 10, fresh_log("backend.log"), cwd=OUT)


def fingerprints():
    log = fresh_log("fingerprints.log")
    bench = os.path.join(ROOT, "benchmarks")
    cmd = py() + ["-P", os.path.join(bench, "fingerprints.py"), "--check", os.path.join(bench, "fingerprints.json"),
                  "--all-modes", "--dump", "fingerprint-dump", "--no-fail"]
    cmd += os.environ.get("PROBE_FINGERPRINT_ARGS", "").split()  # empty in the workflow; for dry runs
    rc = run("fingerprints", cmd, 50, log, cwd=OUT)
    fp = parse_fingerprints(lines_of(log))
    print(f"PROBE-FINGERPRINTS leg={LEG} rc={rc} changed={fp['changed']} total={fp['total']} "
          f"modes={fp['checked']}/{fp['modes']} failed_modes={fp['failed']}", flush=True)
    return 0 if rc == 0 and fp["changed"] == 0 and fp["checked"] and fp["checked"] == fp["modes"] else 1


def tests():
    env = dict(os.environ, PYTHONPATH=HERE)
    worst = 0
    for stem in os.environ.get("PROBE_TEST_FILES", " ".join(TEST_FILES)).split():
        log = fresh_log(f"pytest-{stem}.log")
        cmd = py() + ["-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "wp7_probe_where",
                      "--import-mode=append", "--durations=5", f"--junitxml=junit-{stem}.xml",
                      os.path.join(ROOT, "tests", f"{stem}.py")]
        rc = run(f"pytest-{stem}", cmd, 25, log, cwd=OUT, env=env)
        print(f"PROBE-TESTS leg={LEG} file={stem} rc={rc} {test_counts(stem)['text']}", flush=True)
        worst = worst or rc
    return 0 if worst == 0 else 1


# ---------------------------------------------------------------------------------------------
MODE_RE = re.compile(r"^--- (.+), q = [\d ]+$")
CHECK_RE = re.compile(r"^check against (.+): (\d+) equal, (\d+) changed, (\d+) missing, (\d+) new$")
MODES_RE = re.compile(r"^modes: (\d+), failed: (.+)$")


def parse_fingerprints(lines):
    """fingerprints.py --all-modes prints "--- MODE, q = ..." before each mode, "check against PATH:
    E equal, C changed, M missing, N new" for each, and "modes: K, failed: NAMES|none" at the end."""
    modes, current, declared, failed = [], "default", None, None
    for line in lines:
        line = line.strip()
        if m := MODE_RE.match(line):
            current = m.group(1)
        elif m := CHECK_RE.match(line):
            equal, changed, missing, new = map(int, m.group(2, 3, 4, 5))
            modes.append(dict(mode=current, equal=equal, changed=changed, missing=missing, new=new))
        elif m := MODES_RE.match(line):
            declared, failed = int(m.group(1)), m.group(2).strip()
    changed = sum(m["changed"] + m["missing"] + m["new"] for m in modes)
    total = sum(m["equal"] + m["changed"] + m["missing"] for m in modes)
    return dict(changed=changed, total=total, modes=declared if declared is not None else len(modes),
                checked=len(modes), failed=failed or ("none" if modes and not changed else "?"), per_mode=modes)


def test_counts(stem):
    try:
        root = ET.parse(out(f"junit-{stem}.xml")).getroot()
    except (OSError, ET.ParseError):
        return dict(junit=False, tests=0, failures=0, errors=0, text="junit=missing", failed_cases=[])
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    n = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    failed = [f"{c.get('classname', '?')}::{c.get('name', '?')}" for c in root.iter("testcase")
              if c.find("failure") is not None or c.find("error") is not None]
    passed = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
    return dict(junit=True, **n, passed=passed, failed_cases=failed,
                text=f"passed={passed} failed={n['failures']} errors={n['errors']} skipped={n['skipped']}")


def status(record):
    if record is None or record.get("skipped"):
        return "NOT-RUN"
    if record.get("timed_out"):
        return "TIMEOUT"
    return "PASS" if record.get("rc") == 0 else "FAIL"


REPAIR = (("no external dependencies are needed", "delvewheel: nothing to vendor"),
          ("External dependencies to copy into the wheel are", "delvewheel vendored DLLs"),
          ("Copied to package .dylibs directory", "delocate vendored dylibs"),
          ("Fixed-up wheel written to", "auditwheel repaired"))


def leg_summary():
    phases = {}
    c = load("census")
    if c is None:
        phases["compile"] = phases["link"] = ("NOT-RUN", "")
    else:
        detail = f"{c['units_ok']}/{c['units']} units, {c['compiler']}"
        detail += f", {c['toolchain']}" if c.get("toolchain") else ""
        detail += f", CMake {c.get('cmake', '?')}, Ninja -k 0, {c['seconds']} s"
        if c["configure"] != "PASS":
            detail = f"configure {c['configure']}; " + detail
        if c["failed_units"]:
            detail += "; failed: " + ", ".join(os.path.basename(u) for u in c["failed_units"])
        phases["compile"] = (c["compile"] if c["configure"] == "PASS" else "FAIL", detail)
        phases["link"] = (c["link"], c["module"])
    b = load("build")
    blog = lines_of(out("build.log"))
    wheels = sorted(os.path.basename(p) for p in glob.glob(out("*.whl")))
    repair = next((label for key, label in REPAIR if any(key in line for line in blog)), "")
    compiler = next((m.group(1).strip() for line in blog if (m := COMPILER_RE.search(line))), "")
    wheel_status = status(b)
    if wheel_status == "PASS" and len(wheels) != 1:
        wheel_status = "FAIL"
    phases["wheel"] = (wheel_status, ", ".join(x for x in (",".join(wheels) or "no wheel", compiler, repair,
                                                           f"{(b or {}).get('seconds', 0)} s") if x))
    i = load("install")
    phases["install"] = (("PASS" if i["rc"] == 0 else "FAIL") if i else "NOT-RUN",
                         ", ".join(x for x in (i["source"], i.get("wheel"), i.get("reason")) if x) if i else "")
    smoke = lines_of(out("backend.log"))
    pick = [line.split(": ", 1)[1] for key in ("dispatch", "report")
            for line in smoke if line.startswith(f"SMOKE {key}: ")]
    smoke_failed = next((line for line in smoke if line.startswith("SMOKE FAILED")), "")
    phases["backend"] = (status(load("backend")), smoke_failed or "; ".join(pick))
    f = load("fingerprints")
    fp = parse_fingerprints(lines_of(out("fingerprints.log")))
    if f is None:
        phases["fingerprints"] = ("NOT-RUN", "")
    else:
        fp_status = status(f)
        if fp_status == "PASS" and (fp["changed"] or not fp["checked"] or fp["checked"] != fp["modes"]):
            fp_status = "FAIL"
        per_mode = "; ".join(f"{m['mode']}: {m['changed'] + m['missing'] + m['new']} of "
                             f"{m['equal'] + m['changed'] + m['missing']}" for m in fp["per_mode"])
        phases["fingerprints"] = (fp_status, f"changed={fp['changed']} of {fp['total']} keys, modes "
                                             f"{fp['checked']}/{fp['modes']}, {f.get('seconds', 0)} s"
                                  + (f" ({per_mode})" if fp["changed"] else ""))
    failed_cases = []
    for stem in TEST_FILES:
        r = load(f"pytest-{stem}")
        n = test_counts(stem)
        st = status(r)
        if st == "PASS" and (not n["junit"] or n["failures"] or n["errors"] or not n["tests"]):
            st = "FAIL"
        phases[stem] = (st, f"{n['text']}, {r.get('seconds', 0)} s" if r else "")
        failed_cases += n["failed_cases"]
    errors = list((c or {}).get("errors", []))
    errors += [e for e in error_lines(blog, 40) if e not in errors]
    return dict(leg=LEG, facts=load("start") or {}, phases=phases, errors=errors[:40],
                failed_cases=failed_cases[:30], imported_from=next(iter(lines_of(out("sdim-imported-from.txt"))), ""))


def leg_markdown(s):
    facts = s["facts"]
    text = [f"### wp7-probe {s['leg']} ({facts.get('runner', '?')}, {facts.get('image', '?')}, "
            f"{facts.get('arch', '?')}, sha {str(facts.get('sha', '?'))[:12]})", "",
            "| phase | result | detail |", "|---|---|---|"]
    text += [f"| {p} | {s['phases'][p][0]} | {s['phases'][p][1].replace('|', '/')} |" for p in PHASES if p in s["phases"]]
    if s["imported_from"]:
        text += ["", f"tests imported sdim from `{s['imported_from']}`"]
    if s["failed_cases"]:
        text += ["", "failed tests:", ""] + [f"- `{x}`" for x in s["failed_cases"]]
    text += ["", f"first {len(s['errors'])} distinct error lines (census, then the wheel build):", ""]
    text += ["```"] + (s["errors"] or ["(none)"]) + ["```", ""]
    return "\n".join(text)


def summary():
    s = leg_summary()
    save(f"summary-{LEG}", s)
    md = leg_markdown(s)
    with open(out(f"summary-{LEG}.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md, flush=True)
    print("PROBE-LEG leg=" + LEG + " " + " ".join(f"{p}={s['phases'][p][0]}" for p in PHASES), flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


def aggregate(directory):
    found = {}
    for path in glob.glob(os.path.join(directory, "**", "summary-*.json"), recursive=True):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            found[data["leg"]] = data
        except (OSError, ValueError, KeyError):
            pass
    legs = list(LEGS) + sorted(x for x in found if x not in LEGS)
    head = ["leg"] + list(PHASES)
    text = ["## wp7-probe: every leg", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for leg in legs:
        if leg not in found:
            text.append(f"| {leg} | " + " | ".join(["MISSING"] * len(PHASES)) + " |")
            print(f"PROBE-LEG leg={leg} MISSING (no summary: the job did not run, was cancelled or timed out)")
            continue
        p = found[leg]["phases"]
        cells = []
        for name in PHASES:
            result, detail = p.get(name, ("NOT-RUN", ""))
            if name == "fingerprints" and (m := re.match(r"changed=(\d+)", detail)):
                result += f" ({m.group(1)})"
            if name in TEST_FILES and (m := re.match(r"passed=(\d+) failed=(\d+) errors=(\d+)", detail)):
                result += f" ({m.group(1)}/{m.group(2)}/{m.group(3)})"
            cells.append(result)
        text.append(f"| {leg} | " + " | ".join(cells) + " |")
        print("PROBE-LEG leg=" + leg + " " + " ".join(f"{n}={p.get(n, ('NOT-RUN',))[0]}" for n in PHASES))
    text += ["", "fingerprints: changed keys in parentheses; tests: passed/failed/errors in parentheses.", ""]
    text += [leg_markdown(found[leg]) for leg in legs if leg in found]
    md = "\n".join(text)
    print(md, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


def main(argv):
    for stream in (sys.stdout, sys.stderr):  # Windows pipes are cp1252; GCC quotes are not
        stream.reconfigure(errors="backslashreplace")
    commands = dict(start=start, census=census, build=build, install=install, backend=backend,
                    fingerprints=fingerprints, tests=tests, summary=summary)
    name = argv[1] if len(argv) > 1 else ""
    if (len(argv) == 2 and name in commands) or (len(argv) == 3 and name == "aggregate"):
        try:
            return aggregate(argv[2]) if name == "aggregate" else commands[name]()
        except Exception as error:  # a bug here must not hide the other phases
            import traceback
            traceback.print_exc()
            print(f"PROBE-ERROR {name}: {error!r}", flush=True)
            return 0 if name in ("summary", "aggregate") else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
