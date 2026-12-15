"""Focused probe checks; optionally pass a probe.py path, without building SDIM."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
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


unittest.main()
