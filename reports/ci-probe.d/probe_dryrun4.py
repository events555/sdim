"""Dry run of .github/workflows/wp7-probe.yml on a Linux login node, as its linux-x86_64 leg.

    python probe_dryrun4.py WORKSPACE [--quick]

v4 (timing probe): an `if:` may also end in `&& env.PROBE_MODE == 'X'` (the workflow-level env), and
PROBE_TIMING_RUNS / PROBE_TIMING_MINUTES of the caller's environment reach the steps (a short dry run).

v3 (t27): the workflow-level env (PROBE_MODE) applies to every step, and the matrix row comes from
the legs job's command (`probe.py matrix`, under the workflow's PROBE_MODE) when the matrix is
`fromJSON(needs.legs.outputs.matrix)`. Without --quick the workflow's own quick mode is what runs.

Runs every `run:` step of the job `probe` with bash -eo pipefail (as GitHub's `shell: bash`), with
the job's and the step's env (matrix values of the linux-x86_64 leg), the step outcomes for `if:`
(`always()`, `!cancelled() && steps.ID.outcome == 'success'`), continue-on-error, and the lines
that a step appends to $GITHUB_ENV; `uses:` steps are skipped (the caller's Python stands in for
setup-python). Then the `table` job's last step on the leg's summary. A login node has no Docker
for cibuildwheel's manylinux container, so a shim package `cibuildwheel` (put first on
PYTHONPATH) turns `python -m cibuildwheel --output-dir DIR` into `pip wheel --no-deps
--no-build-isolation -w DIR .`. --quick sets PROBE_FINGERPRINT_ARGS="--q 2 3 --isa-q 2" and
PROBE_TEST_FILES=test_native. Prints each step's outcome and conclusion, and the job's result.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

workspace = os.path.abspath(sys.argv[1])
quick = "--quick" in sys.argv
with open(os.path.join(workspace, ".github/workflows/wp7-probe.yml")) as f:
    wf = yaml.safe_load(f)
job = wf["jobs"]["probe"]
wf_env = {k: str(v) for k, v in (wf.get("env") or {}).items()}
if isinstance(job["strategy"]["matrix"], str):
    import json
    legs = subprocess.run([sys.executable, os.path.join(workspace, ".github/wp7-probe/probe.py"), "matrix"],
                          env=dict(os.environ, **wf_env), capture_output=True, text=True, check=True)
    print("[dry] legs job: " + legs.stderr.strip(), flush=True)
    rows = json.loads(legs.stdout.strip().split("=", 1)[1])["include"]
else:
    rows = job["strategy"]["matrix"]["include"]
matrix = next(m for m in rows if m["leg"] == "linux-x86_64")
shim = tempfile.mkdtemp(prefix="cibw-shim-")
os.makedirs(os.path.join(shim, "cibuildwheel"))
with open(os.path.join(shim, "cibuildwheel", "__init__.py"), "w") as f:
    f.write("")
with open(os.path.join(shim, "cibuildwheel", "__main__.py"), "w") as f:
    f.write("import subprocess, sys\n"
            "out = sys.argv[sys.argv.index('--output-dir') + 1]\n"
            "print('cibuildwheel shim of probe_dryrun.py: pip wheel instead of cibuildwheel', flush=True)\n"
            "sys.exit(subprocess.call([sys.executable, '-m', 'pip', 'wheel', '-v', '--no-deps',\n"
            "                          '--no-build-isolation', '-w', out, '.']))\n")


def expand(text):
    return re.sub(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", lambda m: str(matrix[m.group(1)]), str(text))


outcomes = {}


def should_run(cond, job_failed):
    if cond is None:
        return not job_failed
    cond = cond.strip()
    if cond == "always()":
        return True
    m = re.fullmatch(r"\$\{\{\s*!cancelled\(\) && steps\.(\w+)\.outcome == 'success'"
                     r"(?: && env\.(\w+) == '(\w+)')?\s*\}\}", cond)
    if m:
        return outcomes.get(m.group(1)) == "success" and (m.group(2) is None or wf_env.get(m.group(2)) == m.group(3))
    raise SystemExit(f"unknown if: {cond}")


summary = os.path.join(workspace, "step-summary.md")
github_env = os.path.join(workspace, "github-env.txt")
for path in (summary, github_env):
    open(path, "w").close()
env_base = dict(os.environ)
env_base.update(wf_env)
env_base.update({k: expand(v) for k, v in job["env"].items()})
env_base.update(RUNNER_OS="Linux", RUNNER_ARCH="X64", GITHUB_WORKSPACE=workspace, GITHUB_STEP_SUMMARY=summary,
                GITHUB_ENV=github_env, GITHUB_SHA=subprocess.run(["git", "-C", workspace, "rev-parse", "HEAD"],
                                                                 capture_output=True, text=True).stdout.strip(),
                ImageOS="perlmutter-login", ImageVersion="dry-run",
                PYTHONPATH=shim + os.pathsep + os.environ.get("PYTHONPATH", ""))
if quick:
    env_base.update(PROBE_FINGERPRINT_ARGS="--q 2 3 --isa-q 2", PROBE_TEST_FILES="test_native")
job_failed = False
for k, step in enumerate(job["steps"]):
    name = step.get("name") or step.get("uses") or step.get("run", "").splitlines()[0]
    if "uses" in step:
        print(f"[dry] step {k}: {name}: skipped (uses:)", flush=True)
        continue
    sid = step.get("id", f"s{k}")
    if not should_run(step.get("if"), job_failed):
        outcomes[sid] = "skipped"
        print(f"[dry] step {k}: {name}: skipped (if)", flush=True)
        continue
    env = dict(env_base)
    for line in open(github_env):
        key, sep, value = line.rstrip("\n").partition("=")
        if sep:
            env[key] = value
    env.update({key: expand(v) for key, v in step.get("env", {}).items()})
    cwd = os.path.join(workspace, step.get("working-directory", "."))
    print(f"[dry] step {k}: {name}: running", flush=True)
    rc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", expand(step["run"])],
                        cwd=cwd, env=env).returncode
    outcomes[sid] = "success" if rc == 0 else "failure"
    tolerated = rc != 0 and step.get("continue-on-error") is True
    conclusion = "success" if rc == 0 or tolerated else "failure"
    print(f"[dry] step {k}: {name}: outcome {outcomes[sid]} (exit {rc}), conclusion {conclusion}", flush=True)
    if conclusion == "failure":
        job_failed = True
print(f"[dry] job probe: {'failure' if job_failed else 'success'}"
      f"{' (tolerated: job continue-on-error)' if job_failed and job.get('continue-on-error') else ''}", flush=True)

summaries = os.path.join(workspace, "summaries")
shutil.rmtree(summaries, ignore_errors=True)
os.makedirs(summaries)
for name in os.listdir(os.path.join(workspace, "probe-out")):
    if name.startswith("summary-") and name.endswith(".json"):
        shutil.copy(os.path.join(workspace, "probe-out", name), summaries)
last = wf["jobs"]["table"]["steps"][-1]["run"].replace("python3", sys.executable)
print(f"[dry] job table: {last}", flush=True)
rc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", last], cwd=workspace,
                    env=dict(env_base, GITHUB_STEP_SUMMARY=os.path.join(workspace, "table-summary.md"))).returncode
print(f"[dry] job table: exit {rc}", flush=True)
print(f"[dry] outcomes: {outcomes}", flush=True)
shutil.rmtree(shim, ignore_errors=True)
