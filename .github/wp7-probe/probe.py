"""Steps of .github/workflows/wp7-probe.yml, a diagnostic run that finishes green by design.

    python .github/wp7-probe/probe.py start          deadline of the job, runner facts
    python .github/wp7-probe/probe.py census         compile every unit of native/ (keep going)
    python .github/wp7-probe/probe.py build          the wheel of this Python with cibuildwheel 4.4.0
    python .github/wp7-probe/probe.py install        that wheel, pytest, pymatching, shepherd
    python .github/wp7-probe/probe.py backend        smoke.py: sdim._backend.report() and more
    python .github/wp7-probe/probe.py fingerprints   fingerprints.py --all-modes --no-fail
    python .github/wp7-probe/probe.py tests          the five test files of the CI, one by one
    python .github/wp7-probe/probe.py suite          the full suite, as the cp313 wheel's test-command
    python .github/wp7-probe/probe.py timing         PROBE_MODE=timing: the two wall-clock tests, then timing.py;
                                                     PROBE_MODE=timing2: timing2.py (variants, A/B, fork tests)
    python .github/wp7-probe/probe.py summary        the table of this leg (exit status 0)
    python .github/wp7-probe/probe.py aggregate DIR  the table of every leg (exit status 0)
    python .github/wp7-probe/probe.py matrix         the legs of PROBE_MODE, as matrix=JSON

PROBE_MODE (the env value at the top of the workflow) is the single switch between "full" (every leg,
every fingerprint, the full suite) and "quick" (the five main legs only; fingerprints of QUICK_FINGERPRINT_ARGS;
the suite phase runs only QUICK_SUITE, the native and DEM test files), a check of new native code that
fits in about 30 minutes on macos-15-intel. "timing" runs the five main legs on cp313 only, with the wheel,
install and backend phases and a `timing` phase (the two wall-clock tests of tests/ as they are, then
timing.py, 30 fresh processes each) instead of census, fingerprints, the five files and the suite: a leg
fits in about 15 minutes. "timing2" is the same legs with timing2.py as the timing phase: variants of the two
tests in fresh processes, an A/B of the old and the new test files, and the fork tests (about 25 minutes).

Every command writes its log and a JSON record to probe-out/ at the top of the checkout. A phase
exits non-zero when it fails (its step has continue-on-error: true, so the job stays green), and
ends its commands in time: each command has a limit, cut to the deadline that `start` sets
(PROBE_BUDGET_MINUTES after it runs), so that the summary and the upload still run before the
job's timeout-minutes. A command named in PROBE_SKIP (the legs of the other Pythons skip census,
fingerprints and suite) does nothing, and its phases show SKIP. Lines meant for grep start with
PROBE-.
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
MAIN_LEGS = ("windows-msvc", "macos-arm64", "macos-intel", "linux-x86_64", "linux-aarch64")
# The Pythons of wheels.yml's binary job on each runner (pyproject.toml skips cp314-macosx_x86_64),
# and those other than cp313 that have a leg of their own here.
BINARY_PYTHONS = {leg: ("311", "312", "313") if leg == "macos-intel" else ("311", "312", "313", "314")
                  for leg in MAIN_LEGS}
OTHER_PYTHONS = {"windows-msvc": ("311", "312", "314"), "macos-arm64": ("311", "312", "314"),
                 "macos-intel": ("311", "312"), "linux-x86_64": (), "linux-aarch64": ()}
LEGS = MAIN_LEGS + tuple(f"{leg}-cp{v}" for leg in MAIN_LEGS for v in OTHER_PYTHONS[leg])
COMMAND_PHASES = dict(census=("compile", "link"), build=("wheel",), install=("install",), backend=("backend",),
                      fingerprints=("fingerprints",), tests=TEST_FILES, suite=("suite",), timing=("timing",))
SKIP = set(os.environ.get("PROBE_SKIP", "").split())
SUITE_MINUTES = 75
SLOWEST = 40
WINDOWS = os.name == "nt"
LEG = os.environ.get("LEG", "local")
MODE = os.environ.get("PROBE_MODE", "full").strip() or "full"
QUICK = MODE == "quick"
TIMING2 = MODE == "timing2"
TIMING = MODE in ("timing", "timing2")
PHASES = ("compile", "link", "wheel", "install", "backend", "fingerprints") + TEST_FILES + ("suite",) \
         + (("timing",) if TIMING else ())
TIMING_RUNS = int(os.environ.get("PROBE_TIMING_RUNS", "30"))  # fresh processes per series (timing.py)
TIMING_MINUTES = float(os.environ.get("PROBE_TIMING_MINUTES", "7"))  # of the fresh processes, wall time
# timing2.py: wall-time budgets of the variants, the A/B and the fork tests (cut to the job deadline), fork runs
VAR_MINUTES = float(os.environ.get("PROBE_VAR_MINUTES", "8"))
AB_MINUTES = float(os.environ.get("PROBE_AB_MINUTES", "5"))
FORK_MINUTES = float(os.environ.get("PROBE_FORK_MINUTES", "4"))
FORK_RUNS = int(os.environ.get("PROBE_FORK_RUNS", "20"))
# the two tests that failed on macos-15, run once each as they are (stem of their log and junit file, target)
TIMING_TESTS = (("timing-expo", "test_dem_tables.py::test_compile_time_is_near_linear_in_the_circuit_size"),
                ("timing-law", "test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count"))
QUICK_FINGERPRINT_ARGS = ("--q", "2", "3", "--isa-q", "2")
QUICK_SUITE = ("test_native.py", "test_native_dem_args.py", "test_dem*.py")
RUNNERS = {"windows-msvc": "windows-latest", "macos-arm64": "macos-15", "macos-intel": "macos-15-intel",
           "linux-x86_64": "ubuntu-latest", "linux-aarch64": "ubuntu-24.04-arm"}


def mode_legs():
    return LEGS if MODE == "full" else MAIN_LEGS


def matrix():
    """The include list of the probe job for PROBE_MODE, printed as matrix=JSON for $GITHUB_OUTPUT."""
    if MODE not in ("quick", "full", "timing", "timing2"):
        print(f"PROBE-ERROR matrix: PROBE_MODE={MODE!r} is none of quick, full, timing, timing2", file=sys.stderr,
              flush=True)
        return 2
    rows = []
    for leg in mode_legs():
        main = leg in MAIN_LEGS
        skip = "census fingerprints tests suite" if TIMING else "" if main else "census fingerprints suite"
        rows.append(dict(leg=leg, os=RUNNERS[leg if main else leg.rsplit("-cp", 1)[0]],
                         python="3.13" if main else f"3.{leg[-2:]}", skip=skip,
                         budget="32" if TIMING2 else "25" if TIMING else "150",
                         timeout=45 if TIMING2 else 35 if TIMING else 180))
    print("matrix=" + json.dumps({"include": rows}, separators=(",", ":")), flush=True)
    print(f"PROBE-MODE {MODE}: {len(rows)} legs: {' '.join(r['leg'] for r in rows)}", file=sys.stderr, flush=True)
    return 0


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
    pid = process.pid
    if not isinstance(pid, int) or pid <= 1:  # never -1, 0 or 1: those signal far more than the child
        raise ValueError(f"refusing to signal process id {pid!r}")
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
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
                 python=sys.version.split()[0], sha=os.environ.get("GITHUB_SHA", "?"), budget_minutes=budget,
                 cibw_build=cibw_build(), skip=" ".join(sorted(SKIP)), started=round(time.time()))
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


def native_unit(path, root=None, pathmod=os.path):
    """PATH relative to ROOT ("native/src/x.cpp") when it is under ROOT/native/, else None. On
    Windows a path on another drive (C:\\Program Files\\...\\std.ixx against D:\\a\\sdim\\sdim) makes
    commonpath and relpath raise ValueError: such a path is not a unit of native/ either."""
    root = ROOT if root is None else root
    try:
        native = pathmod.normcase(pathmod.normpath(pathmod.join(root, "native")))
        full = pathmod.normpath(path)
        if pathmod.commonpath([native, pathmod.normcase(full)]) != native:
            return None
        return pathmod.relpath(full, root).replace("\\", "/")
    except ValueError:
        return None


def classify_units(units, census_dir, root=None, pathmod=os.path, isfile=os.path.isfile):
    """Splits the entries of compile_commands.json into the units of ROOT/native/, which the census
    counts, and the others, which it does not: nanobind's sources in site-packages, and the
    `import std` module units (std.cc, std.ixx, std.compat.*) that CMake 4.5 lists but only scans.
    A unit is built when its object file exists. Returns (native, native_failed, others,
    others_not_built); native paths relative to ROOT, the others as base names."""
    native, failed, others, not_built = [], [], [], []
    for unit in units:
        directory = unit.get("directory") or census_dir
        path = unit.get("file", "")
        if path and not pathmod.isabs(path):
            path = pathmod.join(directory, path)
        output = unit.get("output", "")
        built = bool(output) and isfile(pathmod.join(directory, output))
        rel = native_unit(path, root, pathmod) if path else None
        if rel is None:
            name = pathmod.basename(path) or "?"
            others.append(name)
            if not built:
                not_built.append(name)
        else:
            native.append(rel)
            if not built:
                failed.append(rel)
    return native, failed, others, not_built


def census():
    """Configures native/ with Ninja (Release) outside scikit-build-core and builds it with
    `ninja -k 0`, so that every unit of native/ that does not compile is listed, not only the
    first. A bug of this function still writes census.json, with compile and link PROBE-ERROR."""
    log = fresh_log("census.log")
    record = dict(configure="NOT-RUN", compile="NOT-RUN", link="NOT-RUN", compiler="?", toolchain="",
                  units=0, units_ok=0, failed_units=[], other_units=0, other_built=0, other_not_built=[],
                  module="", seconds=0)
    t0 = time.time()
    try:
        census_steps(record, log)
    except Exception as error:
        import traceback
        traceback.print_exc()
        record["probe_error"] = repr(error)
        for key in ("compile", "link"):
            if record[key] == "NOT-RUN":
                record[key] = "PROBE-ERROR"
        print(f"PROBE-ERROR census: {error!r}", flush=True)
    record["seconds"] = round(time.time() - t0)
    record["errors"] = error_lines(lines_of(log), 40)
    save("census", record)
    print(f"PROBE-CENSUS leg={LEG} configure={record['configure']} compile={record['compile']} "
          f"units={record['units_ok']}/{record['units']} other={record['other_built']}/{record['other_units']} "
          f"link={record['link']} compiler=\"{record['compiler']}\" "
          f"toolchain=\"{record['toolchain']}\" seconds={record['seconds']}", flush=True)
    for unit in record["failed_units"]:
        print(f"PROBE-CENSUS-FAILED {unit}", flush=True)
    if record["other_not_built"]:
        print("PROBE-CENSUS-NOT-COUNTED not built, outside native/: " + ", ".join(record["other_not_built"]),
              flush=True)
    return 0 if record["compile"] == "PASS" and record["link"] == "PASS" else 1


def census_steps(record, log):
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
        native, failed, others, not_built = classify_units(units, CENSUS_DIR)
        modules = [p for p in glob.glob(os.path.join(CENSUS_DIR, "_native*")) if p.endswith((".so", ".pyd"))]
        timed_out = (load("census-build") or {}).get("timed_out")
        record.update(units=len(native), units_ok=len(native) - len(failed), failed_units=failed,
                      other_units=len(others), other_built=len(others) - len(not_built), other_not_built=not_built,
                      module=os.path.basename(modules[0]) if modules else "")
        record["compile"] = ("TIMEOUT" if timed_out else "FAIL") if failed or not native else "PASS"
        record["link"] = "PASS" if modules else ("NOT-RUN" if failed or timed_out else "FAIL")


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
def cibw_build():
    """CIBW_BUILD of the workflow, else the identifier of the Python that runs the probe, so that
    `install` can install the wheel that `build` makes."""
    return os.environ.get("CIBW_BUILD") or f"cp{sys.version_info[0]}{sys.version_info[1]}-*"


def build():
    """The wheel of this Python as wheels.yml builds it: cibuildwheel 4.4.0 with [tool.cibuildwheel]
    of pyproject.toml, CIBW_BUILD=cpXY-* (see cibw_build) and CIBW_TEST_SKIP=* from the workflow."""
    log = fresh_log("build.log")
    env = dict(os.environ, CIBW_BUILD=cibw_build())
    rc = run("build-pip", py() + ["-m", "pip", "install", "cibuildwheel==4.4.0"], 10, log)
    if rc == 0:
        shutil.rmtree(os.path.join(ROOT, "wheelhouse"), ignore_errors=True)
        rc = run("build", py() + ["-m", "cibuildwheel", "--output-dir", "wheelhouse"], 45, log, env=env)
    else:
        save("build", dict(rc=rc, seconds=0, timed_out=False, skipped="pip install cibuildwheel failed"))
    wheels = sorted(glob.glob(os.path.join(ROOT, "wheelhouse", "*.whl")))
    for wheel in wheels:
        shutil.copy(wheel, OUT)
    print(f"PROBE-BUILD leg={LEG} rc={rc} CIBW_BUILD={env['CIBW_BUILD']} "
          f"wheels={','.join(map(os.path.basename, wheels)) or 'none'}", flush=True)
    return 0 if rc == 0 and len(wheels) == 1 else 1


IMAGE_RE = re.compile(r"Starting container image (\S+?)\.{3}")


def pymatching_in_container(log):
    """On Linux cibuildwheel installs the test-requires of the cp313 wheel (pytest, pymatching) in
    its manylinux container, where pip builds pymatching from source when PyPI has no wheel for it
    (aarch64). The same here, timed: `pip wheel pymatching` with the cp313 of the image that
    build.log names (cibuildwheel's pinned manylinux_2_28), else of the newest manylinux_2_28.
    Returns dict(image, rc, seconds, source, wheel) and leaves the wheel in probe-out/pymatching-wheel."""
    image = next((m.group(1) for line in lines_of(out("build.log")) if (m := IMAGE_RE.search(line))), "")
    image = image or f"quay.io/pypa/manylinux_2_28_{os.uname().machine}"
    target = out("pymatching-wheel")
    shutil.rmtree(target, ignore_errors=True)
    os.makedirs(target)
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-v", f"{OUT}:/probe-out", image, f"/opt/python/{tag}-{tag}/bin/python", "-m", "pip", "wheel", "-v",
           "--no-deps", "-w", "/probe-out/pymatching-wheel", "pymatching"]
    rc = run("install-pymatching-container", cmd, 30, log)
    text = lines_of(log)
    built = any("Building wheel for pymatching" in line or re.search(r"pymatching-[\d.]+\.tar\.gz", line)
                for line in text)
    wheels = sorted(os.path.basename(p) for p in glob.glob(os.path.join(target, "*.whl")))
    info = dict(image=image, rc=rc, seconds=(load("install-pymatching-container") or {}).get("seconds", 0),
                source="built from source" if built else "wheel from PyPI", wheel=",".join(wheels))
    print(f"PROBE-PYMATCHING leg={LEG} rc={rc} source=\"{info['source']}\" seconds={info['seconds']} "
          f"wheel={info['wheel'] or 'none'} image={image}", flush=True)
    return info


def install():
    """The wheel of `build` or, when there is none but the census linked, a fallback wheel of
    `pip wheel .` (scikit-build-core's default generator, not repaired); then the test requirements:
    pytest, pymatching and shepherd as for the cp313 wheel, or pytest alone (the test-requires of
    the other Pythons) on a leg that skips both fingerprints and suite. On Linux, pymatching first
    in cibuildwheel's container (pymatching_in_container), and the host installs that wheel."""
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
    full = not {"fingerprints", "suite"} <= SKIP
    requires = ["pytest", "pymatching"] if full else ["pytest"]
    if full and sys.platform.startswith("linux") and shutil.which("docker"):
        record["pymatching"] = pymatching_in_container(log)
        if record["pymatching"]["wheel"]:
            requires += ["--find-links", out("pymatching-wheel")]
    rc = run("install-wheel", py() + ["-m", "pip", "install", wheels[0], *requires], 20, log, env=env)
    if rc == 0 and full:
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
    cmd += list(QUICK_FINGERPRINT_ARGS) if QUICK else []
    cmd += os.environ.get("PROBE_FINGERPRINT_ARGS", "").split()  # empty in the workflow; for dry runs
    rc = run("fingerprints", cmd, 60, log, cwd=OUT)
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


def suite_targets(tests_dir):
    """The full suite (tests/, test_tomography.py ignored), or with PROBE_MODE=quick the QUICK_SUITE files."""
    if QUICK:
        return sorted({p for pattern in QUICK_SUITE for p in glob.glob(os.path.join(tests_dir, pattern))})
    return [tests_dir, "--ignore=" + os.path.join(tests_dir, "test_tomography.py")]


def suite():
    """The full suite as the cp313 override of pyproject.toml runs it in wheels.yml, after the
    fingerprints: `pytest -q -p no:cacheprovider --import-mode=append {project}/tests
    --ignore={project}/tests/test_tomography.py`, serial and without -x, here with -rfE,
    --durations=40 instead of 5, junit XML and the import check of wp7_probe_where."""
    log = fresh_log("pytest-suite.log")
    env = dict(os.environ, PYTHONPATH=HERE)
    tests_dir = os.path.join(ROOT, "tests")
    cmd = py() + ["-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "wp7_probe_where",
                  "--import-mode=append", f"--durations={SLOWEST}", "-rfE", "--junitxml=junit-suite.xml"]
    targets = suite_targets(tests_dir)
    if not targets:
        print(f"PROBE-ERROR suite: no file of {QUICK_SUITE} in {tests_dir}", flush=True)
        return 1
    if QUICK:
        print(f"PROBE-SUITE-QUICK leg={LEG} files={len(targets)}: " + " ".join(map(os.path.basename, targets)),
              flush=True)
    cmd += targets
    cmd += os.environ.get("PROBE_SUITE_ARGS", "").split()  # empty in the workflow; for dry runs
    rc = run("pytest-suite", cmd, SUITE_MINUTES, log, cwd=OUT, env=env)
    n = test_counts("suite")
    print(f"PROBE-SUITE leg={LEG} rc={rc} {n['text']} seconds={(load('pytest-suite') or {}).get('seconds', 0)}",
          flush=True)
    for case in n["detail"]:
        print(f"PROBE-SUITE-{case['kind'].upper()} {case['id']}", flush=True)
    return 0 if rc == 0 and n["junit"] and n["tests"] and not n["detail"] else 1


def timing_data():
    """timing-LEG.json written by timing.py, or None."""
    try:
        with open(out(f"timing-{LEG}.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def timing2_scale(wanted, end, now):
    """The factor for the three budgets of timing2.py: 1, or less when WANTED minutes (of the three
    phases) do not fit before END (the deadline, seconds, or None) at NOW, keeping 5 minutes for the end."""
    if end is None:
        return 1.0
    return min(1.0, max(0.1, ((end - now) / 60 - 5) / wanted))


def timing2():
    """PROBE_MODE=timing2: timing2.py, its budgets cut to what is left before the deadline."""
    scale = timing2_scale(VAR_MINUTES + AB_MINUTES + FORK_MINUTES, deadline(), time.time())
    var, ab, fork = (round(m * scale, 2) for m in (VAR_MINUTES, AB_MINUTES, FORK_MINUTES))
    cmd = py() + ["-P", os.path.join(HERE, "timing2.py"), "--leg", LEG, "--out", OUT, "--runs", str(TIMING_RUNS),
                  "--var-minutes", str(var), "--ab-minutes", str(ab), "--fork-runs", str(FORK_RUNS),
                  "--fork-minutes", str(fork)]
    rc = run("timing", cmd, var + ab + fork + 8, fresh_log("timing.log"), cwd=ROOT)
    return 0 if rc == 0 and timing_data() else 1


def timing():
    """PROBE_MODE=timing: the two wall-clock tests once each, as they are, then timing.py (fresh
    processes of the same quantities, serial, nothing else running). Succeeds when timing.py got
    data; the outcome of the two real tests is reported next to it, not judged here."""
    if not TIMING:
        print(f"PROBE-SKIP timing: PROBE_MODE={MODE}, not timing", flush=True)
        return 0
    if TIMING2:
        return timing2()
    env = dict(os.environ, PYTHONPATH=HERE)
    for stem, target in TIMING_TESTS:
        path, _, test = target.partition("::")
        cmd = py() + ["-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "wp7_probe_where",
                      "--import-mode=append", "--durations=5", "-rfE", f"--junitxml=junit-{stem}.xml",
                      os.path.join(ROOT, "tests", path) + "::" + test]
        rc = run(f"pytest-{stem}", cmd, 8, fresh_log(f"pytest-{stem}.log"), cwd=OUT, env=env)
        n = test_counts(stem)
        print(f"PROBE-TIMING-TEST leg={LEG} test={target} rc={rc} {n['text']}", flush=True)
        for case in n["detail"]:
            print(f"PROBE-TIMING-TEST-FAILURE {case['id']}: " + " | ".join(case["lines"]), flush=True)
    cmd = py() + ["-P", os.path.join(HERE, "timing.py"), "--leg", LEG, "--out", OUT, "--runs", str(TIMING_RUNS),
                  "--minutes", str(TIMING_MINUTES)]
    rc = run("timing", cmd, TIMING_MINUTES + 6, fresh_log("timing.log"), cwd=ROOT)
    return 0 if rc == 0 and timing_data() else 1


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


def node_id(classname, name):
    """pytest's node id (tests/test_x.py::Class::test[p]) of a junit testcase: its classname is
    the dotted path of the module from the rootdir (ROOT), then the classes."""
    parts = classname.split(".") if classname else []
    for i in range(len(parts), 0, -1):
        if os.path.isfile(os.path.join(ROOT, *parts[:i]) + ".py"):
            return "::".join(["/".join(parts[:i]) + ".py", *parts[i:], name])
    return f"{classname}::{name}" if classname else name


LOCATION_RE = re.compile(r"^\S+:\d+: \S")


def first_error_lines(element, limit=5):
    """The first LIMIT lines of pytest's report that start with "E " (the exception and the
    assertion's explanation), else the message and the last lines; and the file:line of the error."""
    lines = [line.rstrip() for line in (element.text or "").splitlines()]
    picked = [line for line in lines if line.startswith("E ")][:limit]
    if not picked:
        message = element.get("message", "")
        picked = (([message] if message else []) + [line for line in lines if line.strip()][-limit:])[:limit]
    where = next((line for line in reversed(lines) if LOCATION_RE.match(line)), "")
    return [line[:300] for line in picked], where[:300]


def test_counts(stem):
    """Counts of junit-STEM.xml, the ids of its failed and erroring tests (failed_cases) and, in
    detail, dict(id, kind, lines, where) for each with its first 5 error lines."""
    try:
        root = ET.parse(out(f"junit-{stem}.xml")).getroot()
    except (OSError, ET.ParseError):
        return dict(junit=False, tests=0, failures=0, errors=0, skipped=0, passed=0, text="junit=missing",
                    failed_cases=[], detail=[])
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    n = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    detail = []
    for case in root.iter("testcase"):
        for kind in ("failure", "error"):
            element = case.find(kind)
            if element is not None:
                lines, where = first_error_lines(element)
                detail.append(dict(id=node_id(case.get("classname", ""), case.get("name", "?")), kind=kind,
                                   lines=lines, where=where))
    passed = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
    return dict(junit=True, **n, passed=passed, failed_cases=[d["id"] for d in detail], detail=detail,
                text=f"passed={passed} failed={n['failures']} errors={n['errors']} skipped={n['skipped']}")


DURATIONS_HEAD_RE = re.compile(r"^=+ slowest (\d+ )?durations =+$")
DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)s (call|setup|teardown)\s+(\S.*)$")
SHORT_RE = re.compile(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$")


def slowest(lines, limit=SLOWEST):
    """The --durations table of a pytest log: [dict(seconds, when, test)], slowest first."""
    picked, inside = [], False
    for line in lines:
        line = line.strip()
        if DURATIONS_HEAD_RE.match(line):
            inside = True
        elif inside and (m := DURATION_RE.match(line)):
            picked.append(dict(seconds=float(m.group(1)), when=m.group(2), test=m.group(3)))
        elif inside and line.startswith("="):
            break
    return picked[:limit]


def short_summary(lines, limit=300):
    """The FAILED/ERROR lines of pytest's -rfE short test summary."""
    return [line.strip()[:300] for line in lines if SHORT_RE.match(line.strip())][:limit]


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


def minutes(*names):
    """Minutes of the commands NAMES (from their JSON records), None when none of them ran."""
    seconds = [r.get("seconds", 0) for r in map(load, names) if r and not r.get("skipped")]
    return round(sum(seconds) / 60, 1) if seconds else None


def phase_minutes():
    """Wall minutes of each phase of this leg and of the whole leg, from Start to the summary."""
    census_record = load("census")
    started = (load("start") or {}).get("started")
    return dict(census=round(census_record["seconds"] / 60, 1) if census_record else None,
                wheel=minutes("build-pip", "build"),
                install=minutes("install-fallback", "install-pymatching-container", "install-wheel", "install-shepherd"),
                pymatching=minutes("install-pymatching-container"),
                backend=minutes("backend"), fingerprints=minutes("fingerprints"),
                tests=minutes(*(f"pytest-{stem}" for stem in TEST_FILES)), suite=minutes("pytest-suite"),
                **(dict(timing=minutes("timing", *(f"pytest-{stem}" for stem, _ in TIMING_TESTS))) if TIMING else {}),
                total=round((time.time() - started) / 60, 1) if started else None)


def over_counts(quantities, suffix, prefix="expo_"):
    """(over limit, n) summed over the quantities whose name starts with PREFIX and ends with SUFFIX."""
    rows = [q for q in quantities if q["name"].startswith(prefix) and q["name"].endswith(suffix)]
    return sum(q["over_limit"] or 0 for q in rows), sum(q["n"] for q in rows)


def timing_phase():
    """The (status, detail) of the timing phase and its record for the summary JSON."""
    r, t = load("timing"), timing_data()
    real = {}
    for stem, target in (() if TIMING2 else TIMING_TESTS):
        n, rec = test_counts(stem), load(f"pytest-{stem}") or {}
        real[target] = dict(label=stem[len("timing-"):], rc=rec.get("rc"), text=n["text"], junit=n["junit"],
                            failures=n["detail"][:5])
    if r is None:
        return ("NOT-RUN", ""), dict(real_tests=real, data=False)
    result = "PASS" if r.get("rc") == 0 and t else "TIMEOUT" if r.get("timed_out") else "FAIL"
    if t is None:
        return (result, f"no timing-{LEG}.json, rc={r.get('rc')}"), dict(real_tests=real, data=False)
    q = t["quantities"]
    if TIMING2:
        return timing2_phase(r, t, real)
    expo = "; ".join(f"expo N{n} {a}/{b}" + (f" (warm {c}/{d})" if d else "")
                     for n in (3, 7) for (a, b), (c, d) in [(over_counts(q, f"_N{n}"), over_counts(q, f"_N{n}_warm"))]
                     if b)
    law = next((x for x in q if x["name"] == "law_cold"), None)
    warm = next((x for x in q if x["name"] == "law_warm"), None)
    law_text = (f"; law cold {law['over_limit']}/{law['n']}" + (f" warm {warm['over_limit']}/{warm['n']}" if warm else "")
                if law else "")
    real_text = ", ".join(f"{v['label']}: {v['text']}" for v in real.values())
    detail = (f"{t['rounds']}/{t['runs_requested']} rounds" + (" (CUT to fit the budget)" if t["cut"] else "")
              + f", {t['seconds']} s, over limit: {expo}{law_text}; the two real tests: {real_text}"
              + (f"; {len(t['failures'])} failed processes" if t["failures"] else ""))
    return (result, detail), dict(data=True, rounds=t["rounds"], runs_requested=t["runs_requested"], cut=t["cut"],
                                  seconds=t["seconds"], failed_processes=len(t["failures"]), quantities=q,
                                  real_tests=real, law_limit=t["law_limit"], python=t["python"])


def timing2_phase(r, t, real):
    """The (status, detail) and record of the timing2 phase."""
    result = "PASS" if r.get("rc") == 0 and t else "TIMEOUT" if r.get("timed_out") else "FAIL"
    q = t["quantities"]
    over = [f"{x['name']} {x['over_limit']}/{x['n']}" for x in q if x["limit"] is not None and x["over_limit"]]
    fork = t.get("fork") or {}
    fork_text = ("fork skipped (Windows)" if fork.get("skipped") else
                 f"fork {fork.get('failures', '?')}/{fork.get('n', 0)} failed" if fork.get("n") else "fork not run")
    ab = t.get("ab") or {}
    detail = (f"variants {t['rounds']}/{t['runs_requested']} rounds" + (" CUT" if t["cut"] else "")
              + f", A/B {ab.get('rounds', 0)}/{ab.get('runs_requested', 0)} rounds" + (" CUT" if ab.get("cut") else "")
              + f", {t['seconds']} s; {fork_text}; over limit: " + ("; ".join(over) if over else "none")
              + (f"; {len(t['failures'])} failed processes" if t["failures"] else ""))
    return (result, detail), dict(data=True, rounds=t["rounds"], runs_requested=t["runs_requested"], cut=t["cut"],
                                  seconds=t["seconds"], failed_processes=len(t["failures"]), quantities=q,
                                  real_tests=real, law_limit=t["law_limit"], python=t["python"],
                                  fork={k: v for k, v in fork.items() if k != "runs"},
                                  fork_failures=[x for x in fork.get("runs", []) if x["rc"] != 0][:5])


def fork_markdown(fork, failures):
    """One line of the fork-test runs of a leg (and its failed runs)."""
    if fork.get("skipped"):
        return "fork tests: skipped (no os.fork on Windows)"
    text = [f"fork tests (tests/test_circuit_bulk.py -k fork): n={fork.get('n', 0)} failures={fork.get('failures', '?')} "
            f"min={fork.get('min')} median={fork.get('median')} max={fork.get('max')} s"
            + (", CUT" if fork.get("cut") else "")]
    for x in failures:
        text.append(f"- run {x['run']} rc={x['rc']}: " + " / ".join(x.get("tail", [])[-15:]).replace("|", "/"))
    return "\n".join(text)


def timing_table(info):
    """Markdown lines of the quantities of a leg's timing record."""
    text = ["", "timing (n fresh runs; expo_*: fitted exponent, limit 1.35; t*, law_*: seconds; _N3 = the test as "
            "it is, _N7 = best of 7, _warm = same-process repeats):", "",
            "| quantity | n | min | median | p90 | max | limit | over limit |", "|---|---|---|---|---|---|---|---|"]
    for x in info["quantities"]:
        g = lambda v: "-" if v is None else f"{v:.6g}"
        over = "-" if x["limit"] is None else f"{x['over_limit']}/{x['n']}"
        text.append(f"| {x['name']} | {x['n']} | {g(x['min'])} | {g(x['median'])} | {g(x['p90'])} | {g(x['max'])} | "
                    f"{g(x['limit'])} | {over} |")
    return text


def leg_summary():
    phases = {}
    c = load("census")
    if c is None:
        phases["compile"] = phases["link"] = ("NOT-RUN", "")
    else:
        detail = f"{c['units_ok']}/{c['units']} units of native/, {c['compiler']}"
        if c.get("other_units"):
            detail += f" (+{c['other_built']}/{c['other_units']} other units built, not counted"
            if c.get("other_not_built"):
                detail += "; not built: " + ", ".join(c["other_not_built"])
            detail += ")"
        detail += f", {c['toolchain']}" if c.get("toolchain") else ""
        detail += f", CMake {c.get('cmake', '?')}, Ninja -k 0, {c['seconds']} s"
        if c["configure"] != "PASS":
            detail = f"configure {c['configure']}; " + detail
        if c.get("probe_error"):
            detail = f"probe error {c['probe_error']}; " + detail
        if c["failed_units"]:
            detail += "; failed: " + ", ".join(os.path.basename(u) for u in c["failed_units"])
        compile_status = c["compile"] if c["configure"] == "PASS" or c["compile"] == "PROBE-ERROR" else "FAIL"
        phases["compile"] = (compile_status, detail)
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
    pm = (i or {}).get("pymatching")
    pm_text = (f"pymatching in {pm['image'].split('@')[0]}: {pm['source']}, "
               f"{'PASS' if pm['rc'] == 0 and pm['wheel'] else 'FAIL rc=' + str(pm['rc'])}, {pm['seconds']} s") if pm else ""
    phases["install"] = (("PASS" if i["rc"] == 0 else "FAIL") if i else "NOT-RUN",
                         ", ".join(x for x in (i["source"], i.get("wheel"), i.get("reason"), pm_text) if x)
                         if i else "")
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
    r = load("pytest-suite")
    n = test_counts("suite")
    slog = lines_of(out("pytest-suite.log"))
    st = status(r)
    if st == "PASS" and (not n["junit"] or n["failures"] or n["errors"] or not n["tests"]):
        st = "FAIL"
    detail = ""
    if r:
        detail = f"{n['text']}, {round(r.get('seconds', 0) / 60, 1)} min" + (", quick: " + " ".join(QUICK_SUITE)
                                                                          if QUICK else "")
        if r.get("rc") not in (0, 1, None):
            detail += f", pytest rc={r['rc']}"
    phases["suite"] = (st, detail)
    timing_info = None
    if TIMING:
        phases["timing"], timing_info = timing_phase()
    suite_info = dict(ran=r is not None, rc=(r or {}).get("rc"), timed_out=bool((r or {}).get("timed_out")),
                      seconds=(r or {}).get("seconds", 0),
                      counts={k: n[k] for k in ("tests", "passed", "failures", "errors", "skipped")},
                      failures=n["detail"][:500], failures_total=len(n["detail"]),
                      slowest=slowest(slog), short_summary=short_summary(slog))
    for command in sorted(SKIP):
        for phase in COMMAND_PHASES.get(command, ()):
            phases[phase] = ("SKIP", "not a phase of this leg (PROBE_SKIP)")
    errors = list((c or {}).get("errors", []))
    errors += [e for e in error_lines(blog, 40) if e not in errors]
    if QUICK and f is not None:
        phases["fingerprints"] = (phases["fingerprints"][0],
                                  phases["fingerprints"][1] + ", quick: " + " ".join(QUICK_FINGERPRINT_ARGS))
    return dict(leg=LEG, mode=MODE, facts=load("start") or {}, phases=phases, errors=errors[:40],
                failed_cases=failed_cases[:30], suite=suite_info, minutes=phase_minutes(), timing=timing_info,
                imported_from=next(iter(lines_of(out("sdim-imported-from.txt"))), ""))


MINUTE_KEYS = ("census", "wheel", "install", "pymatching", "backend", "fingerprints", "tests", "suite") \
              + (("timing",) if TIMING else ()) + ("total",)


def minutes_text(m):
    return ", ".join(f"{k} {m[k]}" for k in MINUTE_KEYS if m.get(k) is not None) or "none"


def leg_markdown(s):
    facts = s["facts"]
    text = [f"### wp7-probe {s['leg']} [{s.get('mode', 'full')}] ({facts.get('runner', '?')}, {facts.get('image', '?')}, "
            f"{facts.get('arch', '?')}, Python {facts.get('python', '?')}, sha {str(facts.get('sha', '?'))[:12]})",
            "", "| phase | result | detail |", "|---|---|---|"]
    text += [f"| {p} | {s['phases'][p][0]} | {s['phases'][p][1].replace('|', '/')} |" for p in PHASES if p in s["phases"]]
    text += ["", f"wall minutes: {minutes_text(s.get('minutes') or {})}"]
    info = s.get("timing")
    if info:
        for target, v in info["real_tests"].items():
            text += [f"- real test `{target}` as it is: rc={v['rc']} {v['text']}"]
            for case in v["failures"]:
                text += [f"  - `{case['id']}` ({case['kind']}): " + " / ".join(case["lines"])]
        if info.get("data"):
            text += timing_table(info)
        fork = info.get("fork")
        if fork:
            text += ["", fork_markdown(fork, info.get("fork_failures", []))]
    if s["imported_from"]:
        text += ["", f"tests imported sdim from `{s['imported_from']}`"]
    if s["failed_cases"]:
        text += ["", "failed tests of the five files:", ""] + [f"- `{x}`" for x in s["failed_cases"]]
    suite_info = s.get("suite") or {}
    if suite_info.get("ran"):
        counts = suite_info["counts"]
        scope = "quick suite" if s.get("mode") == "quick" else "full suite"
        text += ["", f"{scope}: passed={counts['passed']} failed={counts['failures']} errors={counts['errors']} "
                     f"skipped={counts['skipped']} of {counts['tests']}, rc={suite_info['rc']}"
                     + (" TIMEOUT" if suite_info["timed_out"] else "")
                     + f", {round(suite_info['seconds'] / 60, 1)} min"]
        failures = suite_info["failures"]
        if failures:
            text += ["", f"failing and erroring tests of the {scope} ({suite_info['failures_total']}; "
                         "first 5 error lines each, 50 at most here, every one in the JSON up to 500):", ""]
            for case in failures[:50]:
                text += [f"- `{case['id']}` ({case['kind']})" + (f" at `{case['where']}`" if case["where"] else ""),
                         "", "  ```"] + [f"  {line}" for line in case["lines"]] + ["  ```"]
            text += [f"- `{case['id']}` ({case['kind']})" for case in failures[50:300]]
        if suite_info["slowest"]:
            text += ["", f"the {len(suite_info['slowest'])} slowest tests of the {scope}:", "", "```"]
            text += [f"{d['seconds']:8.2f}s {d['when']:<8} {d['test']}" for d in suite_info["slowest"]] + ["```"]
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
    print("PROBE-LEG leg=" + LEG + " " + " ".join(f"{p}={s['phases'][p][0]}" for p in PHASES) + f" mode={MODE}",
          flush=True)
    print(f"PROBE-MINUTES leg={LEG} " + " ".join(f"{k}={'-' if v is None else v}" for k, v in s["minutes"].items()),
          flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


def binary_estimate(leg, found):
    """A rough wall time of wheels.yml's binary job on the runner of the main leg LEG: for every
    Python of the job (BINARY_PYTHONS) its wheel and install, plus backend, fingerprints and the
    full suite (the cp313 wheel's tests) and the five test files of every other Python. The minutes
    of the leg LEG-cpXY when it ran, else those of the cp313 leg. Returns (minutes or None, legs used,
    the cp313 phases without minutes: the estimate is then a lower bound)."""
    m = found[leg].get("minutes") or {}
    missing = [k for k in ("wheel", "install", "fingerprints", "suite") if m.get(k) is None]
    if all(m.get(k) is None for k in ("wheel", "fingerprints", "suite")):
        return None, [leg], missing
    total = sum(m.get(k) or 0 for k in ("backend", "fingerprints", "suite"))
    used = [leg]
    for v in BINARY_PYTHONS[leg]:
        other = found.get(f"{leg}-cp{v}", {}).get("minutes") if v != "313" else None
        if other:
            used.append(f"{leg}-cp{v}")
        src = other or m
        total += (src.get("wheel") or 0) + (src.get("install") or 0) + ((src.get("tests") or 0) if v != "313" else 0)
        if not other and v != "313":  # only the cp313 wheel's tests need pymatching
            total -= m.get("pymatching") or 0
    return round(total, 1), used, missing


def aggregate_timing(found, legs):
    """The timing quantities side by side: over-limit count / n, then median and max, per leg."""
    have = [leg for leg in legs if leg in found and (found[leg].get("timing") or {}).get("data")]
    text = ["", "### timing of the two wall-clock tests, every leg (over limit / n, median, max)", ""]
    if not have:
        return text + ["no leg has timing data."]
    for leg in have:
        info = found[leg]["timing"]
        print(f"PROBE-TIMING-LEG leg={leg} rounds={info['rounds']}/{info['runs_requested']} "
              f"cut={'yes' if info['cut'] else 'no'} failed_processes={info['failed_processes']} "
              f"seconds={info['seconds']}")
    names = []
    for leg in have:
        names += [x["name"] for x in found[leg]["timing"]["quantities"] if x["name"] not in names]
    text += ["| quantity | " + " | ".join(have) + " |", "|" + "---|" * (len(have) + 1)]
    for name in names:
        cells = []
        for leg in have:
            x = next((q for q in found[leg]["timing"]["quantities"] if q["name"] == name), None)
            if x is None:
                cells.append("-")
            else:
                over = "" if x["limit"] is None else f"{x['over_limit']}/{x['n']} "
                cells.append(f"{over}{x['median']:.4g} {x['max']:.4g}")
        text.append(f"| {name} | " + " | ".join(cells) + " |")
    if TIMING2:
        text += ["", "fork tests (tests/test_circuit_bulk.py -k fork, fresh processes):", ""]
        for leg in have:
            fork = found[leg]["timing"].get("fork") or {}
            line = fork_markdown(fork, found[leg]["timing"].get("fork_failures", []))
            text.append(f"- {leg}: " + line.replace("\n", " "))
            print(f"PROBE-FORK-LEG leg={leg} " + ("skipped=yes" if fork.get("skipped") else
                  f"n={fork.get('n', 0)} failures={fork.get('failures', '?')}"))
    text += ["", "real tests as they are (pytest, once each): "]
    for leg in have:
        for target, v in found[leg]["timing"]["real_tests"].items():
            text.append(f"- {leg} `{target}`: rc={v['rc']} {v['text']}")
    return text


def aggregate(directory):
    found = {}
    for path in glob.glob(os.path.join(directory, "**", "summary-*.json"), recursive=True):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            found[data["leg"]] = data
        except (OSError, ValueError, KeyError):
            pass
    legs = list(mode_legs()) + sorted(x for x in found if x not in mode_legs())
    head = ["leg"] + list(PHASES)
    text = [f"## wp7-probe: every leg (PROBE_MODE={MODE})", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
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
            if (name in TEST_FILES or name == "suite") and (m := re.match(r"passed=(\d+) failed=(\d+) errors=(\d+)",
                                                                           detail)):
                result += f" ({m.group(1)}/{m.group(2)}/{m.group(3)})"
            cells.append(result)
        text.append(f"| {leg} | " + " | ".join(cells) + " |")
        print("PROBE-LEG leg=" + leg + " " + " ".join(f"{n}={p.get(n, ('NOT-RUN',))[0]}" for n in PHASES))
    text += ["", "fingerprints: changed keys in parentheses; tests and suite: passed/failed/errors in parentheses; "
                 "SKIP: not a phase of that leg."
             + (f" Quick probe: fingerprints {' '.join(QUICK_FINGERPRINT_ARGS)}; suite = {' '.join(QUICK_SUITE)}."
                if QUICK else ""), "",
             "### wall minutes per phase", "",
             "| leg | " + " | ".join(MINUTE_KEYS) + " | binary job estimate (timeout 120) |",
             "|" + "---|" * (len(MINUTE_KEYS) + 2)]
    for leg in legs:
        if leg not in found:
            continue
        m = found[leg].get("minutes") or {}
        estimate = ""
        if leg in MAIN_LEGS and found[leg].get("mode", "full") in ("quick", "timing", "timing2"):
            estimate = ("n/a (timing probe: no fingerprints, no suite)" if found[leg].get("mode") in ("timing", "timing2")
                        else "n/a (quick probe: reduced fingerprints and suite)")
            print(f"PROBE-ESTIMATE leg={leg} binary_job_minutes=n/a mode={found[leg].get('mode')}")
        elif leg in MAIN_LEGS:
            value, used, missing = binary_estimate(leg, found)
            gap = f"; at least: no minutes of {', '.join(missing)}" if missing and value is not None else ""
            estimate = "n/a (no minutes)" if value is None else f"{value} ({'+'.join(used)}{gap})"
            print(f"PROBE-ESTIMATE leg={leg} binary_job_minutes={'n/a' if value is None else value} "
                  f"from={','.join(used)}" + (f" missing={','.join(missing)}" if missing else ""))
        text.append(f"| {leg} | " + " | ".join("" if m.get(k) is None else str(m[k]) for k in MINUTE_KEYS)
                    + f" | {estimate} |")
    if TIMING:
        text += aggregate_timing(found, legs)
    text += ["", "pymatching: its build in cibuildwheel's manylinux container (Linux legs), part of install.",
             "binary job estimate: for every Python of wheels.yml's binary job, wheel + install, plus backend, "
                 "fingerprints and suite (the cp313 tests), plus the five test files of each other Python; a "
                 "LEG-cpXY leg's minutes where it ran, else the cp313 leg's. Rough: no checkout, setup or upload.", ""]
    text += [leg_markdown(found[leg]) for leg in legs if leg in found]
    md = "\n".join(text)
    print(md, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


def main(argv):
    for stream in (sys.stdout, sys.stderr):  # Windows pipes are cp1252; GCC quotes are not
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    commands = dict(start=start, census=census, build=build, install=install, backend=backend,
                    fingerprints=fingerprints, tests=tests, suite=suite, timing=timing, summary=summary,
                    matrix=matrix)
    name = argv[1] if len(argv) > 1 else ""
    if (len(argv) == 2 and name in commands) or (len(argv) == 3 and name == "aggregate"):
        if name in SKIP and name in COMMAND_PHASES:
            print(f"PROBE-SKIP {name}: not a phase of leg {LEG} (PROBE_SKIP)", flush=True)
            return 0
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
