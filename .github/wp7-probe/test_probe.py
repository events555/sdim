"""Focused probe checks; optionally pass a probe.py path, without building SDIM."""
import contextlib
import importlib.util
import io
import json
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
        self.assertEqual(re.findall(r"^env:\n  PROBE_MODE: (\w+)$", workflow, re.M), ["quick"])
        self.assertIn("matrix: ${{ fromJSON(needs.legs.outputs.matrix) }}", workflow)
        self.assertIn("probe.py matrix | tee -a \"$GITHUB_OUTPUT\"", workflow)

        def rows(mode):
            out, err = io.StringIO(), io.StringIO()
            with patch.object(probe, "MODE", mode), patch.object(probe, "QUICK", mode == "quick"), \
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
            self.assertEqual(r["os"], probe.RUNNERS[r["leg"] if main else r["leg"].rsplit("-cp", 1)[0]])
        self.assertEqual({r["os"] for r in full if r["leg"] == "macos-intel-cp312"}, {"macos-15-intel"})
        rc, quick, err = rows("quick")
        self.assertEqual((rc, tuple(r["leg"] for r in quick)), (0, probe.MAIN_LEGS))
        self.assertEqual(quick, full[:5])
        self.assertIn("PROBE-MODE quick: 5 legs", err)
        rc, line, err = rows("Quick")
        self.assertEqual((rc, line), (2, ""))
        self.assertIn("neither quick nor full", err)

        with tempfile.TemporaryDirectory() as tests_dir:
            for name in ("test_native.py", "test_native_dem_args.py", "test_native_compile.py", "test_dem_b.py",
                         "test_dem_a.py", "test_program.py", "dem_helper.py"):
                Path(tests_dir, name).write_text("")
            with patch.object(probe, "QUICK", True):
                quick_targets = probe.suite_targets(tests_dir)
            with patch.object(probe, "QUICK", False):
                full_targets = probe.suite_targets(tests_dir)
            with patch.object(probe, "QUICK", True), patch.object(probe, "SUITE_ALL", True):
                quick_all_targets = probe.suite_targets(tests_dir)
        self.assertEqual([os.path.basename(t) for t in quick_targets],
                         ["test_dem_a.py", "test_dem_b.py", "test_native.py", "test_native_dem_args.py"])
        self.assertEqual(full_targets, [tests_dir, "--ignore=" + os.path.join(tests_dir, "test_tomography.py")])
        self.assertEqual(quick_all_targets, full_targets)

        calls = {}
        with tempfile.TemporaryDirectory() as out_dir, patch.object(probe, "OUT", out_dir), \
                patch.object(probe, "run", lambda name, cmd, *a, **k: calls.setdefault(name, cmd) and 0), \
                contextlib.redirect_stdout(io.StringIO()):
            for quick in (True, False):
                calls.clear()
                with patch.object(probe, "QUICK", quick), patch.dict(os.environ, {"PROBE_FINGERPRINT_ARGS": ""}):
                    probe.fingerprints()
                self.assertEqual(calls["fingerprints"][-5:] == ["--q", "2", "3", "--isa-q", "2"], quick)


unittest.main()
