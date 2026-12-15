"""Focused probe checks; optionally pass a probe.py path, without building SDIM."""
import contextlib
import importlib.util
import io
import json
import math
import ntpath
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch


probe_path = sys.argv.pop(1) if len(sys.argv) > 1 else Path(__file__).with_name("probe.py")
spec = importlib.util.spec_from_file_location("probe", probe_path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def load_timing(name="timing"):
    path = Path(probe_path).resolve().with_name(f"{name}.py")
    module_spec = importlib.util.spec_from_file_location(f"wp7_{name}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


class ProbeChecks(unittest.TestCase):
    def test_macos_census_targets(self):
        for arch, expected in (("ARM64", "11.0"), ("X64", "10.15")):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as temp:
                calls = []

                def run(name, cmd, limit, log, **kwargs):
                    calls.append((name, kwargs["env"]))
                    return 0 if name == "census-pip" else 1

                with patch.object(probe, "WINDOWS", False), \
                     patch.object(probe.sys, "platform", "darwin"), \
                     patch.object(probe, "OUT", temp), \
                     patch.object(probe, "CENSUS_DIR", os.path.join(temp, "build")), \
                     patch.object(probe, "run", side_effect=run), \
                     patch.object(probe.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "cmake version 4.5.1\n")), \
                     patch.dict(os.environ, {"RUNNER_ARCH": arch}, clear=True), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(probe.census(), 1)
                self.assertEqual([name for name, _ in calls], ["census-pip", "census-configure"])
                self.assertEqual(calls[-1][1]["MACOSX_DEPLOYMENT_TARGET"], expected)

    def test_expired_budget_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(probe, "OUT", temp), \
             patch.object(probe, "deadline", return_value=100), \
             patch.object(probe.time, "time", return_value=71), \
             patch.object(probe.subprocess, "Popen") as popen, \
             contextlib.redirect_stdout(io.StringIO()):
            rc = probe.run("budget", [sys.executable, "-V"], 25, os.path.join(temp, "budget.log"))
            self.assertEqual(rc, 125)
            self.assertEqual(probe.status(probe.load("budget")), "NOT-RUN")
            popen.assert_not_called()

    def test_diagnostic_green_aggregate_retains_failures_and_missing_legs(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(probe, "OUT", temp), \
             patch.object(probe, "LEG", "linux-x86_64"), \
             patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": os.path.join(temp, "step-summary.md")}), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            summary = probe.leg_summary()
            summary["phases"]["fingerprints"] = ("FAIL", "changed=2 of 100 keys")
            probe.save("summary-linux-x86_64", summary)
            self.assertEqual(probe.aggregate(temp), 0)
            text = output.getvalue()
            self.assertIn("PROBE-LEG leg=windows-msvc MISSING", text)
            self.assertIn("FAIL (2)", text)
            self.assertIn("fingerprints=FAIL", text)
            self.assertEqual(text[text.index("## wp7-probe:"):].rstrip(),
                             Path(temp, "step-summary.md").read_text().rstrip())


    def test_census_counts_only_native_units_posix(self):
        # CMake 4.5 lists the `import std` units of GCC 15 in compile_commands.json but only scans
        # them; nanobind's sources lie outside the checkout. Run 49522287857 called this compile=FAIL.
        with tempfile.TemporaryDirectory() as temp:
            root, build = os.path.join(temp, "sdim"), os.path.join(temp, "sdim", "census-build")
            os.makedirs(os.path.join(root, "native", "src"))
            units = [dict(directory=build, file=os.path.join(root, "native", "src", f"{n}.cpp"),
                          output=f"CMakeFiles/_native.dir/src/{n}.cpp.o") for n in ("tableau", "dem_walk")]
            units.append(dict(directory=build, file=os.path.join(temp, "site-packages", "nanobind", "src",
                                                                 "nb_func.cpp"),
                              output="CMakeFiles/nanobind-static.dir/nb_func.cpp.o"))
            units += [dict(directory=build, file=f"/usr/include/c++/15/bits/{n}",
                           output=f"CMakeFiles/__cmake_cxx_std_20.dir/{n}.o") for n in ("std.cc", "std.compat.cc")]

            def run(name, cmd, limit, log, **kwargs):
                if name == "census-configure":
                    with open(log, "a") as f:
                        f.write("-- The CXX compiler identification is GNU 15.2.0\n")
                if name == "census-build":
                    os.makedirs(build, exist_ok=True)
                    with open(os.path.join(build, "compile_commands.json"), "w") as f:
                        json.dump(units, f)
                    for unit in units[:3]:
                        os.makedirs(os.path.dirname(os.path.join(build, unit["output"])), exist_ok=True)
                        Path(build, unit["output"]).touch()
                    Path(build, "_native.cpython-313-x86_64-linux-gnu.so").touch()
                return 0

            with patch.object(probe, "WINDOWS", False), patch.object(probe.sys, "platform", "linux"), \
                 patch.object(probe, "ROOT", root), patch.object(probe, "OUT", os.path.join(root, "probe-out")), \
                 patch.object(probe, "CENSUS_DIR", build), patch.object(probe, "run", side_effect=run), \
                 patch.object(probe.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, "cmake version 4.5.1\n")), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                os.makedirs(probe.OUT)
                self.assertEqual(probe.census(), 0)
                record = probe.load("census")
                compile_status, detail = probe.leg_summary()["phases"]["compile"]
            self.assertEqual((record["compile"], record["link"]), ("PASS", "PASS"))
            self.assertEqual((record["units_ok"], record["units"], record["failed_units"]), (2, 2, []))
            self.assertEqual((record["other_built"], record["other_units"]), (1, 3))
            self.assertEqual(record["other_not_built"], ["std.cc", "std.compat.cc"])
            self.assertEqual(compile_status, "PASS")
            self.assertIn("2/2 units of native/", detail)
            self.assertIn("not built: std.cc, std.compat.cc", detail)
            self.assertIn("PROBE-CENSUS-NOT-COUNTED", output.getvalue())

    def test_census_units_windows_other_drive(self):
        # Run 49522287857: relpath(C:\...\std.ixx, D:\a\sdim\sdim) raised ValueError, and no census.json.
        root, build = "D:\\a\\sdim\\sdim", "D:\\a\\sdim\\sdim\\census-build"
        modules = "C:\\Program Files\\Microsoft Visual Studio\\18\\Enterprise\\VC\\Tools\\MSVC\\14.52.37025\\modules"
        with self.assertRaises(ValueError):
            ntpath.relpath(modules + "\\std.ixx", root)
        units = [dict(directory=build, file="D:/a/sdim/sdim/native/src/tableau.cpp",
                      output="CMakeFiles\\_native.dir\\src\\tableau.cpp.obj"),
                 dict(directory=build, file="..\\native\\src\\Dem_Walk.cpp",
                      output="CMakeFiles\\_native.dir\\src\\Dem_Walk.cpp.obj"),
                 dict(directory=build, file="d:\\a\\sdim\\sdim\\NATIVE\\src\\frame.cpp",
                      output="CMakeFiles\\_native.dir\\src\\frame.cpp.obj"),
                 dict(directory=build, file=modules + "\\std.ixx", output="CMakeFiles\\std.ixx.obj"),
                 dict(directory=build, file=modules + "\\std.compat.ixx", output="CMakeFiles\\std.compat.ixx.obj"),
                 dict(directory=build, file="C:\\hostedtoolcache\\windows\\Python\\3.13.11\\x64\\Lib\\site-packages"
                                           "\\nanobind\\src\\nb_func.cpp", output="CMakeFiles\\nb_func.cpp.obj")]
        built = {ntpath.join(build, u["output"]) for u in units if "std" not in u["output"]
                 and "frame" not in u["output"]}
        native, failed, others, not_built = probe.classify_units(units, build, root, ntpath, built.__contains__)
        self.assertEqual(native, ["native/src/tableau.cpp", "native/src/Dem_Walk.cpp", "NATIVE/src/frame.cpp"])
        self.assertEqual(failed, ["NATIVE/src/frame.cpp"])
        self.assertEqual(others, ["std.ixx", "std.compat.ixx", "nb_func.cpp"])
        self.assertEqual(not_built, ["std.ixx", "std.compat.ixx"])
        self.assertIsNone(probe.native_unit("E:\\elsewhere\\native\\x.cpp", root, ntpath))
        self.assertIsNone(probe.native_unit("D:\\a\\sdim\\sdim\\native2\\x.cpp", root, ntpath))

    def test_suite_failures_slowest_and_minutes(self):
        junit = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" errors="2"
 failures="1" skipped="1" tests="5" time="700.0">
<testcase classname="tests.test_alpha" name="test_ok" time="0.1"/>
<testcase classname="tests.test_alpha" name="test_x[3.5-a]" time="1.0"><failure message="assert 1 == 2">def test_x():
&gt;       assert one() == 2
E       assert 1 == 2
E        +  where 1 = one()

tests/test_alpha.py:12: AssertionError</failure></testcase>
<testcase classname="tests.test_beta.TestK" name="test_y" time="0.0"><error message="failed on setup with &quot;OSError&quot;">E   OSError: boom
tests/test_beta.py:4: OSError</error></testcase>
<testcase classname="" name="tests.test_gamma" time="0.0"><error message="collection failure">ImportError while importing test module</error></testcase>
<testcase classname="tests.test_alpha" name="test_skip" time="0.0"><skipped message="no">x</skipped></testcase>
</testsuite></testsuites>"""
        log = """....F.E
============================= slowest 40 durations =============================
142.10s call     tests/test_magic.py::test_magic_chains[7]
2.00s setup    tests/test_beta.py::TestK::test_y

(3 durations < 0.005s hidden.  Use -vv to show these durations.)
=========================== short test summary info ============================
FAILED tests/test_alpha.py::test_x[3.5-a] - assert 1 == 2
ERROR tests/test_beta.py::TestK::test_y - OSError: boom
ERROR tests/test_gamma.py
1 failed, 1 passed, 1 skipped, 2 errors in 700.00s (0:11:40)
"""
        with tempfile.TemporaryDirectory() as temp:
            root = os.path.join(temp, "sdim")
            os.makedirs(os.path.join(root, "tests"))
            for name in ("test_alpha", "test_beta"):
                Path(root, "tests", f"{name}.py").touch()
            with patch.object(probe, "ROOT", root), patch.object(probe, "OUT", temp), \
                 patch.object(probe, "LEG", "linux-x86_64"), \
                 patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": os.path.join(temp, "step.md")}), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                Path(temp, "junit-suite.xml").write_text(junit)
                Path(temp, "pytest-suite.log").write_text(log)
                probe.save("pytest-suite", dict(rc=1, seconds=700, timed_out=False))
                probe.save("start", dict(started=0))
                probe.save("fingerprints", dict(rc=0, seconds=600))
                s = probe.leg_summary()
                md = probe.leg_markdown(s)
                probe.save("summary-linux-x86_64", s)
                probe.aggregate(temp)
        self.assertEqual(s["phases"]["suite"][0], "FAIL")
        self.assertTrue(s["phases"]["suite"][1].startswith("passed=1 failed=1 errors=2 skipped=1"))
        self.assertEqual([c["id"] for c in s["suite"]["failures"]],
                         ["tests/test_alpha.py::test_x[3.5-a]", "tests/test_beta.py::TestK::test_y", "tests.test_gamma"])
        first = s["suite"]["failures"][0]
        self.assertEqual(first["lines"], ["E       assert 1 == 2", "E        +  where 1 = one()"])
        self.assertEqual(first["where"], "tests/test_alpha.py:12: AssertionError")
        self.assertEqual(s["suite"]["failures"][2]["lines"][0], "collection failure")
        self.assertEqual(s["suite"]["slowest"][0], dict(seconds=142.1, when="call",
                                                        test="tests/test_magic.py::test_magic_chains[7]"))
        self.assertEqual(len(s["suite"]["slowest"]), 2)
        self.assertEqual(len(s["suite"]["short_summary"]), 3)
        self.assertEqual((s["minutes"]["suite"], s["minutes"]["fingerprints"]), (11.7, 10.0))
        self.assertIn("`tests/test_beta.py::TestK::test_y` (error) at `tests/test_beta.py:4: OSError`", md)
        self.assertIn("  142.10s call     tests/test_magic.py::test_magic_chains[7]", md)
        text = output.getvalue()
        self.assertIn("| FAIL (1/1/2) |", text)
        self.assertIn("PROBE-ESTIMATE leg=linux-x86_64 binary_job_minutes=21.7 from=linux-x86_64 missing=wheel,install",
                      text)

    def test_skipped_phases_of_another_python(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(probe, "OUT", temp), patch.object(probe, "LEG", "macos-intel-cp311"), \
             patch.object(probe, "SKIP", {"census", "fingerprints", "suite"}), \
             patch.dict(os.environ, {}, clear=False), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            os.environ.pop("GITHUB_STEP_SUMMARY", None)
            for name in ("census", "fingerprints", "suite"):
                self.assertEqual(probe.main(["probe.py", name]), 0)
            self.assertEqual(os.listdir(temp), [])
            for name, seconds in (("build", 120), ("install-wheel", 60), ("pytest-test_native", 30)):
                probe.save(name, dict(rc=0, seconds=seconds))
            s = probe.leg_summary()
            probe.save("summary-macos-intel-cp311", s)
            main = probe.leg_summary()
            main.update(leg="macos-intel", minutes=dict(wheel=2.0, install=1.0, backend=0.5, fingerprints=32.0,
                                                         tests=1.0, suite=36.0))
            probe.save("summary-macos-intel", main)
            probe.aggregate(temp)
        for phase in ("compile", "link", "fingerprints", "suite"):
            self.assertEqual(s["phases"][phase][0], "SKIP")
        self.assertEqual(s["phases"]["wheel"][0], "FAIL")  # rc 0 but no wheel file in this synthetic leg
        self.assertEqual((s["minutes"]["wheel"], s["minutes"]["install"], s["minutes"]["tests"]), (2.0, 1.0, 0.5))
        text = output.getvalue()
        self.assertIn("PROBE-SKIP census", text)
        self.assertIn("PROBE-LEG leg=windows-msvc-cp314 MISSING", text)
        # cp311 measured (2+1+0.5), cp312 from cp313 (2+1+1), cp313 (2+1), plus 0.5+32+36
        self.assertIn("PROBE-ESTIMATE leg=macos-intel binary_job_minutes=79.0 from=macos-intel,macos-intel-cp311", text)
        # a summary without minutes (the b17 probe's) has no estimate; a suite without minutes, a lower bound
        self.assertEqual(probe.binary_estimate("windows-msvc", {"windows-msvc": {"leg": "windows-msvc"}}),
                         (None, ["windows-msvc"], ["wheel", "install", "fingerprints", "suite"]))
        partial = {"linux-x86_64": {"minutes": dict(wheel=1.5, install=0.5, fingerprints=10.0, suite=None)}}
        self.assertEqual(probe.binary_estimate("linux-x86_64", partial), (18.0, ["linux-x86_64"], ["suite"]))

    def test_kill_tree_never_signals_pid_one_or_less(self):
        for windows in (False, True):
            for pid in (-1, 0, 1, None):
                with self.subTest(windows=windows, pid=pid), patch.object(probe, "WINDOWS", windows), \
                     patch.object(probe.os, "killpg", create=True) as killpg, \
                     patch.object(probe.subprocess, "run") as run:
                    with self.assertRaises(ValueError):
                        probe.kill_tree(SimpleNamespace(pid=pid))
                    killpg.assert_not_called()
                    run.assert_not_called()

    def test_linux_pymatching_built_in_the_cibuildwheel_container(self):
        image = "quay.io/pypa/manylinux_2_28_aarch64@sha256:dfe4867a"
        calls = {}
        with tempfile.TemporaryDirectory() as temp:
            def run(name, cmd, limit, log, **kwargs):
                calls[name] = cmd
                if name == "install-pymatching-container":
                    with open(log, "a") as f:
                        f.write("  Building wheel for pymatching (pyproject.toml): started\n")
                    Path(temp, "pymatching-wheel", "pymatching-2.4.0-cp313-cp313-linux_aarch64.whl").touch()
                probe.save(name, dict(rc=0, seconds=300 if name == "install-pymatching-container" else 20))
                return 0

            with patch.object(probe, "OUT", temp), patch.object(probe, "LEG", "linux-aarch64"), \
                 patch.object(probe, "SKIP", set()), patch.object(probe.sys, "platform", "linux"), \
                 patch.object(probe.shutil, "which", return_value="/usr/bin/docker"), \
                 patch.object(probe, "run", side_effect=run), patch.object(probe.subprocess, "run"), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                Path(temp, "sdim-0.1-cp313-cp313-manylinux_2_28_aarch64.whl").touch()
                Path(temp, "build.log").write_text(f"Starting container image {image}...\n")
                self.assertEqual(probe.install(), 0)
                s = probe.leg_summary()
        docker = calls["install-pymatching-container"]
        self.assertEqual(docker[:2], ["docker", "run"])
        self.assertIn(image, docker)
        self.assertEqual(docker[-1], "pymatching")
        self.assertIn("--find-links", calls["install-wheel"])
        self.assertIn("install-shepherd", calls)
        self.assertIn("pymatching in quay.io/pypa/manylinux_2_28_aarch64: built from source, PASS, 300 s",
                      s["phases"]["install"][1])
        self.assertEqual((s["minutes"]["pymatching"], s["minutes"]["install"]), (5.0, 5.7))
        self.assertIn("PROBE-PYMATCHING leg=linux-aarch64 rc=0 source=\"built from source\" seconds=300", output.getvalue())

    def test_probe_mode_switch_drives_matrix_fingerprints_and_suite(self):
        workflow = (Path(probe_path).resolve().parent.parent / "workflows" / "wp7-probe.yml").read_text()
        switch = re.findall(r"^env:\n  PROBE_MODE: (\w+)$", workflow, re.M)
        self.assertEqual(len(switch), 1)
        self.assertIn(switch[0], ("quick", "full", "timing", "timing2"))
        self.assertIn("matrix: ${{ fromJSON(needs.legs.outputs.matrix) }}", workflow)
        self.assertIn("PROBE_BUDGET_MINUTES: ${{ matrix.budget }}", workflow)
        self.assertIn("timeout-minutes: ${{ matrix.timeout }}", workflow)
        self.assertIn("probe.py matrix | tee -a \"$GITHUB_OUTPUT\"", workflow)

        def rows(mode):
            out, err = io.StringIO(), io.StringIO()
            with patch.object(probe, "MODE", mode), patch.object(probe, "QUICK", mode == "quick"), \
                    patch.object(probe, "TIMING", mode in ("timing", "timing2")), \
                    patch.object(probe, "TIMING2", mode == "timing2"), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = probe.matrix()
            line = out.getvalue().strip()
            return rc, (json.loads(line.split("=", 1)[1])["include"] if rc == 0 else line), err.getvalue()

        rc, full, _ = rows("full")
        self.assertEqual(rc, 0)
        self.assertEqual(tuple(r["leg"] for r in full), probe.LEGS)
        self.assertEqual(len(full), 13)
        for r in full:
            main = r["leg"] in probe.MAIN_LEGS
            self.assertEqual(r["python"], "3.13" if main else f"3.{r['leg'][-2:]}")
            self.assertEqual(r["skip"], "" if main else "census fingerprints suite")
            self.assertEqual((r["budget"], r["timeout"]), ("150", 180))
            self.assertEqual(r["os"], probe.RUNNERS[r["leg"] if main else r["leg"].rsplit("-cp", 1)[0]])
        self.assertEqual({r["os"] for r in full if r["leg"] == "macos-intel-cp312"}, {"macos-15-intel"})
        rc, quick, err = rows("quick")
        self.assertEqual((rc, tuple(r["leg"] for r in quick)), (0, probe.MAIN_LEGS))
        self.assertEqual(quick, full[:5])
        self.assertIn("PROBE-MODE quick: 5 legs", err)
        rc, line, err = rows("Quick")
        self.assertEqual((rc, line), (2, ""))
        self.assertIn("none of quick, full, timing", err)
        rc, timing_rows, err = rows("timing")
        self.assertEqual((rc, tuple(r["leg"] for r in timing_rows)), (0, probe.MAIN_LEGS))
        for r in timing_rows:
            self.assertEqual((r["python"], r["skip"], r["budget"], r["timeout"]),
                             ("3.13", "census fingerprints tests suite", "25", 35))
        self.assertEqual([r["os"] for r in timing_rows],
                         ["windows-latest", "macos-15", "macos-15-intel", "ubuntu-latest", "ubuntu-24.04-arm"])
        self.assertIn("PROBE-MODE timing: 5 legs", err)
        rc, timing2_rows, err = rows("timing2")
        self.assertEqual((rc, tuple(r["leg"] for r in timing2_rows)), (0, probe.MAIN_LEGS))
        for r in timing2_rows:
            self.assertEqual((r["python"], r["skip"], r["budget"], r["timeout"]),
                             ("3.13", "census fingerprints tests suite", "32", 45))
        self.assertIn("PROBE-MODE timing2: 5 legs", err)

        with tempfile.TemporaryDirectory() as tests_dir:
            for name in ("test_native.py", "test_native_dem_args.py", "test_native_compile.py", "test_dem_b.py",
                         "test_dem_a.py", "test_program.py", "dem_helper.py"):
                Path(tests_dir, name).write_text("")
            with patch.object(probe, "QUICK", True):
                quick_targets = probe.suite_targets(tests_dir)
            with patch.object(probe, "QUICK", False):
                full_targets = probe.suite_targets(tests_dir)
        self.assertEqual([os.path.basename(t) for t in quick_targets],
                         ["test_dem_a.py", "test_dem_b.py", "test_native.py", "test_native_dem_args.py"])
        self.assertEqual(full_targets, [tests_dir, "--ignore=" + os.path.join(tests_dir, "test_tomography.py")])

        calls = {}
        with tempfile.TemporaryDirectory() as out_dir, patch.object(probe, "OUT", out_dir), \
                patch.object(probe, "run", lambda name, cmd, *a, **k: calls.setdefault(name, cmd) and 0), \
                contextlib.redirect_stdout(io.StringIO()):
            for quick in (True, False):
                calls.clear()
                with patch.object(probe, "QUICK", quick), patch.dict(os.environ, {"PROBE_FINGERPRINT_ARGS": ""}):
                    probe.fingerprints()
                self.assertEqual(calls["fingerprints"][-5:] == ["--q", "2", "3", "--isa-q", "2"], quick)

    def test_timing_statistics_and_rounds(self):
        timing = load_timing()
        row = timing.stats([4.0, 1.0, 3.0, 2.0, 5.0], limit=3.0)
        self.assertEqual((row["n"], row["min"], row["median"], row["max"]), (5, 1.0, 3.0, 5.0))
        self.assertAlmostEqual(row["p90"], 4.6)
        self.assertEqual(row["over_limit"], 3)  # the tests assert `value < limit`: 3.0 itself is over
        self.assertEqual(timing.stats([1.0, float("nan")], limit=2.0)["over_limit"], 1)
        self.assertIsNone(timing.stats([1.0])["over_limit"])
        # N=3 is the min of the first 3 samples of each size, N=7 the min of all 7
        trial = dict(small=[2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0], large=[16.0, 16.0, 16.0, 8.0, 8.0, 8.0, 8.0])
        self.assertAlmostEqual(timing.exponent(trial, 8.0, 3), math.log(8.0) / math.log(8.0))
        self.assertAlmostEqual(timing.exponent(trial, 8.0, 7), 1.0)
        trial = dict(small=[1.0] * 7, large=[8.0, 8.0, 8.0] + [64.0] * 4)
        self.assertAlmostEqual(timing.exponent(trial, 8.0, 3), 1.0)
        self.assertAlmostEqual(timing.exponent(trial, 8.0, 7), 1.0)

        # rounds: every series has the same n, and a round that might not fit is not started
        clock = SimpleNamespace(now=1000.0)
        calls = []

        def spawn(kind, d, tables):
            calls.append((kind, d, tables))
            clock.now += 2.0
            return (dict(kind=kind), None, 2.0) if len(calls) != 7 else (None, "rc=1: boom", 2.0)

        with contextlib.redirect_stdout(io.StringIO()):
            results, failures, rounds, durations, cut = timing.collect(30, 1.0, spawn, lambda: clock.now)
        self.assertEqual((rounds, cut, len(calls)), (5, True, 25))  # 10 s a round, 60 s budget: no 6th round (1.2 x 10 s)
        self.assertEqual([len(v) for v in results.values()], [5, 4, 5, 5, 5])
        self.assertEqual(failures, [dict(series="expo_d3_tables", round=1, error="rc=1: boom")])
        self.assertEqual(calls[:5], [("expo", 3, False), ("expo", 3, True), ("expo", 2147483629, False),
                                     ("expo", 2147483629, True), ("law", None, None)])
        clock.now, calls[:] = 0.0, []
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, rounds, _, cut = timing.collect(4, 60.0, lambda k, d, t: (dict(), None, 0.0), lambda: clock.now)
        self.assertEqual((rounds, cut), (4, False))

    def test_timing2_variants_ab_fork_and_budgets(self):
        t2 = load_timing("timing2")
        nan = float("nan")
        # (wall, cpu) samples: the first three large calls are slow in wall time, cpu time is steady
        trial = dict(small=[(1.0, 1.0)] * 15, large=[(24.0, 8.0)] * 3 + [(8.0, 8.0)] * 12)
        self.assertAlmostEqual(t2.expo_value(trial, 8.0, 0, 3), math.log(24) / math.log(8))
        self.assertAlmostEqual(t2.expo_value(trial, 8.0, 0, 7), 1.0)
        self.assertAlmostEqual(t2.expo_value(trial, 8.0, 1, 3), 1.0)
        self.assertTrue(math.isnan(t2.expo_value(dict(small=[(0.0, 0.0)], large=[(1.0, 1.0)]), 8.0, 1, 3)))
        self.assertEqual(t2.base.stats([nan], limit=1.35)["over_limit"], 1)

        calls = [(1.2, 0.5), (0.3, 0.3), (0.3, 0.3), (0.2, 0.2), (0.2, 0.2), (0.25, 0.2)]
        results = dict(expo=[dict(kind="seq", d=3, tables=False, ratio=8.0, trials=[trial, trial, trial]),
                             dict(kind="inter", d=3, tables=False, ratio=8.0, trials=[trial] * 3)],
                       law=[dict(calls=calls, correct=True)])
        ab = [dict(version="old", rc=1, seconds=3.0, outcomes={
                   "tests/test_dem_tables_old.py::test_compile_time_is_near_linear_in_the_circuit_size[3-False]": "FAILED",
                   "tests/test_law_oracle_old.py::test_expression_cost_does_not_grow_with_the_record_count": "PASSED"}),
              dict(version="v1", rc=0, seconds=3.5, outcomes={
                   "tests/test_dem_tables_v1.py::test_compile_time_is_near_linear_in_the_circuit_size[3-False]": "PASSED",
                   "tests/test_law_oracle_v1.py::test_expression_cost_does_not_grow_with_the_record_count": "PASSED"}),
              dict(version="new", rc=1, seconds=4.0, outcomes={})]  # the new run crashed before any test
        rows = {name: (values, limit) for name, values, limit in t2.quantities(results, 1.0, ab)}
        over = lambda name: (lambda v, l: (t2.base.stats(v, l)["over_limit"], len(v)))(*rows[name])
        self.assertEqual(over("expo_plain_seq_wall_N3"), (1, 1))
        self.assertEqual(over("expo_plain_seq_wall_N11"), (0, 1))
        self.assertEqual(over("expo_plain_seq_cpu_N3_warm"), (0, 2))
        self.assertEqual(over("expo_plain_inter_wall_N7_warm"), (0, 2))
        self.assertNotIn("expo_plain_inter_wall_N3", rows)  # interleaved uses N = 7, 11, 15
        self.assertFalse([n for n in rows if n.startswith("expo_tables")])
        self.assertEqual(over("law_wall_one"), (1, 1))
        self.assertEqual(over("law_wall_best3"), (0, 1))
        self.assertEqual((over("law_wall_one_warm"), rows["law_wall_best3_warm"][0]), ((0, 3), [0.2]))
        self.assertEqual((over("ab_old_expo"), over("ab_old_law")), ((1, 1), (0, 1)))
        self.assertEqual((over("ab_v1_expo"), over("ab_v1_law")), ((0, 1), (0, 1)))
        self.assertEqual((over("ab_new_expo"), over("ab_new_law")), ((1, 1), (1, 1)))  # missing counts as failed
        self.assertEqual(rows["ab_old_seconds"], ([3.0], None))

        text = "x\ntests/test_a.py::test_b[3-False] PASSED [ 33%]\ntests/test_a.py::test_c FAILED [100%]\n  tests/t.py::x passed\n"
        self.assertEqual(t2.parse_outcomes(text), {"tests/test_a.py::test_b[3-False]": "PASSED",
                                                   "tests/test_a.py::test_c": "FAILED"})
        self.assertEqual(t2.fork_stats([dict(rc=0, seconds=3.0), dict(rc=14, seconds=20.0), dict(rc=0, seconds=2.0)]),
                         dict(n=3, failures=1, min=2.0, median=3.0, max=20.0))

        # variants: the plain series every round, the tables series every 6th, one law process per round
        seen = []

        def spawn(kind, mode=None, d=None, tables=None):
            seen.append((kind, mode, tables))
            return dict(kind=mode, tables=tables, calls=[]), None

        with contextlib.redirect_stdout(io.StringIO()):
            got, failures, durations, cut = t2.collect_variants(7, 60.0, spawn)
        self.assertEqual((len(got["expo"]), len(got["law"]), len(durations), cut, failures), (7 * 4 + 2 * 4, 7, 7, False, []))
        self.assertEqual(sum(t is True for _, _, t in seen), 2 * 4)

        # A/B: old, v1 and new rotate, a failure keeps the last 15 lines, the copied old and v1 files are removed
        order = []

        def runner(args):
            order.append(args[-1].split("::")[0].rsplit("_", 1)[-1][:-3])
            return (1, "\n".join(f"line {i}" for i in range(40)), 1.0) if len(order) == 3 else (0, "tests/a.py::t PASSED", 1.0)

        with tempfile.TemporaryDirectory() as root, patch.object(t2, "ROOT", root), \
                contextlib.redirect_stdout(io.StringIO()):
            os.mkdir(os.path.join(root, "tests"))
            runs, durations, cut = t2.collect_ab(2, 60.0, runner)
            self.assertEqual(os.listdir(os.path.join(root, "tests")), [])
        self.assertEqual(order, ["old", "v1", "oracle", "v1", "oracle", "old"])
        self.assertEqual([(r["version"], r["rc"]) for r in runs],
                         [("old", 0), ("v1", 0), ("new", 1), ("v1", 0), ("new", 0), ("old", 0)])
        self.assertEqual(runs[2]["tail"], [f"line {i}" for i in range(25, 40)])
        self.assertTrue(os.path.isfile(Path(probe_path).resolve().with_name("old-tests") / "test_law_oracle_old.py"))
        self.assertTrue(os.path.isfile(Path(probe_path).resolve().with_name("old-tests") / "test_dem_tables_v1.py"))

        # fork: n runs, rc and the last line, a failure keeps its tail; nothing on Windows
        def fork_runner(args):
            return (14, "boom\nFAILED x", 20.0) if fork_runner.n == 1 else (0, "2 passed in 3s", 3.0)

        def counting(args):
            result = fork_runner(args)
            fork_runner.n += 1
            return result

        fork_runner.n = 0
        with contextlib.redirect_stdout(io.StringIO()):
            records, cut, skipped = t2.collect_fork(3, 60.0, counting)
        self.assertEqual(([r["rc"] for r in records], skipped), ([0, 14, 0], False))
        self.assertEqual((records[1]["tail"], records[0]["last"]), (["boom", "FAILED x"], "2 passed in 3s"))
        self.assertEqual(t2.fork_line("l", records, cut, skipped).split("failures=")[1][:1], "1")
        with patch.object(t2.sys, "platform", "win32"):
            self.assertEqual(t2.collect_fork(3, 60.0, counting), ([], False, True))

        # the budgets of the three phases shrink to what is left before the deadline, 5 minutes kept
        now = 1000.0
        self.assertEqual(probe.timing2_scale(17, None, now), 1.0)
        self.assertEqual(probe.timing2_scale(17, now + 40 * 60, now), 1.0)
        self.assertAlmostEqual(probe.timing2_scale(17, now + 15 * 60, now), 10 / 17)
        self.assertEqual(probe.timing2_scale(17, now + 60, now), 0.1)

    def test_timing2_phase_and_aggregate(self):
        record = dict(rounds=30, runs_requested=30, cut=False, seconds=900.0, failures=[], law_limit=1.0, python="3.13.1",
                      quantities=[dict(name="expo_plain_seq_wall_N3", n=30, min=1.0, median=1.1, p90=1.3, max=1.6, limit=1.35,
                                       over_limit=4),
                                  dict(name="ab_new_expo", n=60, min=0.0, median=0.0, p90=0.0, max=0.0, limit=0.5,
                                       over_limit=0)],
                      ab=dict(rounds=30, runs_requested=30, cut=False),
                      fork=dict(skipped=False, cut=False, n=20, failures=1, min=3.0, median=3.1, max=20.0,
                                runs=[dict(run=4, rc=14, seconds=20.0, last="1 failed", tail=["x", "FAILED y"])]))
        with tempfile.TemporaryDirectory() as temp, patch.object(probe, "OUT", temp), patch.object(probe, "LEG", "macos-arm64"), \
                patch.object(probe, "MODE", "timing2"), patch.object(probe, "TIMING", True), \
                patch.object(probe, "TIMING2", True), patch.object(probe, "QUICK", False), \
                patch.object(probe, "PHASES", probe.PHASES + ("timing",)), \
                patch.object(probe, "MINUTE_KEYS", probe.MINUTE_KEYS[:-1] + ("timing", "total")), \
                patch.object(probe, "SKIP", {"census", "fingerprints", "tests", "suite"}):
            Path(temp, "timing-macos-arm64.json").write_text(json.dumps(record))
            probe.save("timing", dict(rc=0, seconds=900))
            s = probe.leg_summary()
            self.assertEqual(s["phases"]["timing"][0], "PASS")
            self.assertIn("fork 1/20 failed; over limit: expo_plain_seq_wall_N3 4/30", s["phases"]["timing"][1])
            self.assertEqual(s["timing"]["real_tests"], {})
            md = probe.leg_markdown(s)
            self.assertIn("fork tests (tests/test_circuit_bulk.py -k fork): n=20 failures=1", md)
            self.assertIn("- run 4 rc=14: x / FAILED y", md)
            probe.save("summary-macos-arm64", s)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                probe.aggregate(temp)
            text = output.getvalue()
            self.assertIn("PROBE-FORK-LEG leg=macos-arm64 n=20 failures=1", text)
            self.assertIn("| expo_plain_seq_wall_N3 | 4/30 1.1 1.6 |", text)
        with patch.object(probe, "TIMING", True), patch.object(probe, "TIMING2", True), \
                patch.object(probe, "timing2", lambda: 7), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(probe.timing(), 7)

    def test_timing_phase_summary_and_aggregate(self):
        timing = load_timing()
        trial = lambda small, large: dict(small=[small] * 7, large=[large] * 7)

        def fake_spawn(kind, d, tables):
            if kind == "law":
                return dict(times=[1.35] + [0.9] * 5, correct=True), None, 1.0
            first = dict(small=[1e-3] * 7, large=[17e-3] * 3 + [8e-3] * 4)  # best of 3 is over the limit, best of 7 is not
            return dict(d=d, tables=tables, ratio=8.0, trials=[first] + [trial(1e-3, 8e-3)] * 2), None, 1.0

        junit = ('<testsuite tests="4" failures="1" errors="0" skipped="0"><testcase classname="tests.test_dem_tables" '
                 'name="test_compile_time_is_near_linear_in_the_circuit_size[3-False]" time="0.1"><failure '
                 'message="assert 1.3516 &lt; 1.35">AssertionError: (0.0009, 0.0148, 1.3516)</failure></testcase></testsuite>')
        with tempfile.TemporaryDirectory() as temp, patch.object(probe, "OUT", temp), \
                patch.object(probe, "LEG", "macos-arm64"), patch.object(probe, "MODE", "timing"), \
                patch.object(probe, "TIMING", True), patch.object(probe, "QUICK", False), \
                patch.object(probe, "PHASES", probe.PHASES + ("timing",)), \
                patch.object(probe, "MINUTE_KEYS", probe.MINUTE_KEYS[:-1] + ("timing", "total")), \
                patch.object(probe, "SKIP", {"census", "fingerprints", "tests", "suite"}), \
                patch.object(timing, "spawn", fake_spawn), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GITHUB_STEP_SUMMARY", None)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(timing.main(["--leg", "macos-arm64", "--out", temp, "--runs", "2", "--minutes", "5"]), 0)
            lines = output.getvalue().splitlines()
            e3 = f"{math.log(17) / math.log(8):.6g}"
            self.assertIn(f"PROBE-TIMING leg=macos-arm64 quantity=expo_d3_plain_N3 n=2 min={e3} median={e3} "
                          f"p90={e3} max={e3} limit=1.35 over_limit=2/2", lines)
            self.assertIn("PROBE-TIMING leg=macos-arm64 quantity=expo_d3_plain_N7 n=2 min=1 median=1 p90=1 max=1 "
                          "limit=1.35 over_limit=0/2", lines)
            self.assertTrue(any(x.startswith("PROBE-TIMING leg=macos-arm64 quantity=law_cold n=2 min=1.35 ") and
                                x.endswith("limit=1 over_limit=2/2") for x in lines))
            self.assertTrue(any(x.startswith("PROBE-TIMING leg=macos-arm64 quantity=law_warm n=10 ") and
                                x.endswith("limit=1 over_limit=0/10") for x in lines))
            self.assertTrue(any(x.startswith("PROBE-TIMING leg=macos-arm64 quantity=expo_d3_plain_N3_warm n=4 ")
                                and x.endswith("over_limit=0/4") for x in lines))
            self.assertIn("PROBE-TIMING-RUNS leg=macos-arm64 rounds=2/2 cut=no failed_processes=0 seconds=0", [
                re.sub(r"seconds=\d+", "seconds=0", x) for x in lines])
            self.assertTrue(os.path.isfile(os.path.join(temp, "timing-macos-arm64.json")))
            probe.save("timing", dict(rc=0, seconds=60))
            for stem, expect in (("timing-expo", junit), ("timing-law", junit.replace("failures=\"1\"", "failures=\"0\""))):
                Path(temp, f"junit-{stem}.xml").write_text(expect)
                probe.save(f"pytest-{stem}", dict(rc=1 if stem == "timing-expo" else 0, seconds=30))
            s = probe.leg_summary()
            self.assertEqual(s["phases"]["timing"][0], "PASS")
            self.assertIn("over limit: expo N3 8/8 (warm 0/16); expo N7 0/8 (warm 0/16); law cold 2/2 warm 0/10",
                          s["phases"]["timing"][1])
            self.assertIn("expo: passed=3 failed=1", s["phases"]["timing"][1])
            self.assertEqual([s["phases"][p][0] for p in ("compile", "fingerprints", "test_native", "suite")], ["SKIP"] * 4)
            self.assertEqual(s["minutes"]["timing"], 2.0)
            md = probe.leg_markdown(s)
            self.assertIn("real test `test_dem_tables.py::test_compile_time_is_near_linear_in_the_circuit_size`", md)
            self.assertIn("test_compile_time_is_near_linear_in_the_circuit_size[3-False]", md)
            self.assertIn("| expo_d3_plain_N3 | 2 |", md)
            probe.save("summary-macos-arm64", s)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                probe.aggregate(temp)
            text = output.getvalue()
            self.assertIn("### timing of the two wall-clock tests, every leg", text)
            self.assertIn("PROBE-TIMING-LEG leg=macos-arm64 rounds=2/2 cut=no failed_processes=0", text)
            self.assertIn("| law_cold | 2/2 1.35 1.35 |", text)
            self.assertIn("n/a (timing probe: no fingerprints, no suite)", text)
        # without PROBE_MODE=timing the command does nothing
        with patch.object(probe, "TIMING", False), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(probe.timing(), 0)
        self.assertIn("PROBE-SKIP timing", output.getvalue())


unittest.main()
