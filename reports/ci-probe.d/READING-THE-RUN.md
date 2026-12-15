# Reading the diagnostic probe, v2 on b20 and the quick probe on t27 (coordinator only)

Quick probe (PROBE_MODE switch, branch `wp7-probe-t27`, head `6f2cb98`): section 10. Sections 0-9 describe v2.

Prepared by ci-probe-2, 2026-12-15. Current status and pushed SHA: [../ci-probe.md](../ci-probe.md).
v2 = branch `wp7-probe-b20` = `wp7-merge-b20` `d857717` + the probe tooling, head `4eb97bc`
(4eb97bc9742a2c999944df57e6c8cd04f8eb91a0, pushed `[skip ci]` 03:48 PST: the tooling was built on b19 as
1ab5a0b, then b20 was merged in when it appeared; only `.github/` differs from b20). v1 = branch `wp7-probe-b17` (run 49522287857 of trigger be5555b). This file is for v2;
what changed since v1 is in section 0. It does not authorize a trigger. Never merge the branch's workflow
deletions into the candidate.

## 0. What v2 changes (versus run 49522287857 of v1)

- **Census counts only units of `native/`.** CMake 4.5 lists its `import std` module units in
  `compile_commands.json` (GCC 15: `/usr/include/c++/15/bits/std.cc`, `std.compat.cc`; MSVC 14.52:
  `C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Tools\MSVC\14.52.37025\modules\std.ixx`,
  `std.compat.ixx`) but only scans them. v1 counted them as failed units (Linux compile=FAIL "37/39"), and
  on Windows `os.path.relpath` of a `C:` path against the `D:` checkout raised ValueError, swallowed by
  `main()`, so no `census.json` and compile/link NOT-RUN. v2 counts the units under `<checkout>/native/`
  (26 on b19 and b20) as `units`; everything else (nanobind's 11 sources, the std module units) is reported as
  `other_units`/`other_built`/`other_not_built` and never decides the phase. A path on another drive is
  simply "not native" (ValueError guarded). A bug inside the census now still writes `census.json` with
  `probe_error` and compile/link `PROBE-ERROR` instead of NOT-RUN.
- **New last phase `suite`** on the five cp313 legs: the full suite exactly as the cp313 wheel's
  test-command of `pyproject.toml` runs it after the fingerprints (`python -P -m pytest -q -p no:cacheprovider
  --import-mode=append <checkout>/tests --ignore=<checkout>/tests/test_tomography.py`), serial, no `-x`,
  plus `-rfE --durations=40 --junitxml=junit-suite.xml` and the `wp7_probe_where` import check.
- **Eight legs of the other Pythons** (Windows and both macOS; cp311, cp312, cp314; no cp314 on Intel, as
  `pyproject.toml` skips `cp314-macosx_x86_64`): wheel, install with pytest only (their real test-requires),
  backend and the five test files; census, fingerprints and suite show `SKIP`.
- **Wall minutes per phase and leg**, and in the table job a rough estimate of the real `binary` job of
  `wheels.yml` per runner against its 120-minute timeout.
- **Fifth main leg `linux-aarch64` on `ubuntu-24.04-arm`** (wheels.yml's binary matrix has five runners; v1
  had no arm Linux leg): census with the runner's GCC, the cibuildwheel cp313 manylinux_2_28 aarch64 wheel in
  its container (default image of cibuildwheel 4.4.0, as wheels.yml), install, backend (expect `neon`),
  fingerprints, five files, suite. The label already ran this repository's binary job in run 48901025953
  (29.5 min), so it is available to the public repo without approval or billing.
- **pymatching in the manylinux container, timed.** On both Linux legs `install` first runs
  `docker run <cibuildwheel's image> /opt/python/cp313-cp313/bin/python -m pip wheel --no-deps pymatching`
  (the image is read from build.log's `Starting container image ...`), as cibuildwheel installs the cp313
  test-requires in that container; on aarch64 PyPI has no pymatching wheel, so this is the source build of
  the real job. The host then installs that wheel (`--find-links`). Result line `PROBE-PYMATCHING leg=...
  rc=... source="built from source"|"wheel from PyPI" seconds=... wheel=... image=...`; the install detail
  says `pymatching in <image>: <source>, PASS|FAIL rc=N, S s`; `minutes.pymatching` holds its minutes. If
  the container build fails, the host pip tries again by itself (from source on aarch64); read `install.log`.
- Budget: Start deadline 150 min (was 100), job timeout 180 (was 120), fingerprints 60/65 (was 50/55),
  suite 75/85. `kill_tree` refuses any process id <= 1 (ValueError) before signalling.

## 1. What runs, and what green means

Only `.github/workflows/wp7-probe.yml` remains on this branch. Its only trigger is a push to `wp7-probe-**`.
There is no dispatch, PR, publishing, docs, or second test workflow on it. Every preparation commit ends
`[skip ci]`; only loop C makes and pushes a non-skip trigger, after reading PROBE READY and the offline checks.
Do not approve, trigger or re-run the 58 old cloud-agent runs. A local SSH push is sufficient; no user click
is expected. If a new run is gated, report it and stop rather than approving old runs.

Thirteen probe legs and one `table (every leg)` job:

| leg / API job name | runner | Python | phases | expected wall (v1 run + suite estimate) |
|---|---|---|---|---|
| `probe windows-msvc` | `windows-latest` | 3.13 | all 12 | about 40-50 min (v1 21 + suite 15-28) |
| `probe macos-arm64` | `macos-15` | 3.13 | all 12 | about 25-35 min (v1 14.5 + suite 8-17) |
| `probe macos-intel` | `macos-15-intel` | 3.13 | all 12 | about 80-95 min (v1 38.5 + suite 36-55) |
| `probe linux-x86_64` | `ubuntu-latest` | 3.13 | all 12 | about 25-35 min (v1 14 + suite 10-21) |
| `probe linux-aarch64` | `ubuntu-24.04-arm` | 3.13 | all 12 | about 30-50 min (unmeasured; pymatching source build included) |
| `probe windows-msvc-cp311`, `-cp312`, `-cp314` | `windows-latest` | 3.11/3.12/3.14 | wheel, install, backend, five files | about 5-7 min each |
| `probe macos-arm64-cp311`, `-cp312`, `-cp314` | `macos-15` | 3.11/3.12/3.14 | same | about 4-6 min each |
| `probe macos-intel-cp311`, `-cp312` | `macos-15-intel` | 3.11/3.12 | same | about 7-9 min each |
| `table (every leg)` | `ubuntu-latest` | system | aggregate | under 2 min after the last leg |

v1 measured (run 49522287857, step minutes): census 1.5/0.7/2.0/1.1, wheel 2.2/0.8/2.15/1.7, install
1.1/0.6/1.3/0.5, fingerprints 15.3/11.6/32.0/10.4, five files 0.3/0.45/1.0/0.13 (Windows/arm64/Intel/Linux).
The suite estimates come from wheels.yml run 48901025953 (Dec 11, older code): its Intel cp313 full suite
was "4411 passed, 29 skipped in 2173.14s (0:36:13)". Windows, arm64 and Linux suite times on b20 are
unmeasured until this run. b19's suite has 6200 tests (6135 passed, 65 skipped in the local control, [../ci-probe.md](../ci-probe.md)),
about 1.4x the 4440 of that run, so the upper ends of the suite ranges allow 1.4x. Expected run wall:
about 90-100 min, set by Intel, if the account's macOS
concurrency (7 macOS jobs; 5 at a time assumed for a free public repo) does not queue Intel behind others;
the main legs come first in the matrix.

All diagnostic steps, artifact uploads and jobs tolerate failure. **A green Actions conclusion says nothing
about candidate correctness.** Checkout/setup failure, runner loss, cancellation or timeouts can also remove
evidence; the "always green" intent is not a guarantee against infrastructure failure.

The branch-specific concurrency group cancels an older run of this same branch on a new push. Do not push
again to investigate a running probe.

## 2. Read-only MCP calls (actual available schema)

### Coordinator-only trigger, after PROBE READY

From a clean coordinator clone (this worker did not execute these commands):

```bash
git fetch origin
git switch --create wp7-probe-b20 --track origin/wp7-probe-b20
test "$(git rev-parse HEAD)" = 4eb97bc9742a2c999944df57e6c8cd04f8eb91a0
test -z "$(git status --porcelain)"
git commit --allow-empty -m "wp7 probe v2 on b20: full suite, other Pythons, linux-aarch64" \
  -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
git push origin HEAD:refs/heads/wp7-probe-b20
```

Run each line only if the previous succeeded. If the branch already exists locally, inspect it rather than
resetting it. This is the one intentional non-skip commit, owned exclusively by loop C. No force-push.
Before it: verify the prepared SHA, PROBE READY, Linux dry-run results, unchanged b20 code (only `.github/` differs from `wp7-merge-b20`), and the coordinator's
current MSVC-lint/Wine/zig/manual-kit offline gates. Preparation here does not certify those other streams.
A push to `wp7-probe-b20` does not cancel a run of `wp7-probe-b17` (the concurrency group is per ref).

### Reading the resulting run

All calls below also take `owner="events555", repo="sdim"`. Do not assume a run ID from the old b12 branch.

1. Find the new run:

   ```text
   actions_list(
     method="list_workflow_runs", resource_id="wp7-probe.yml",
     workflow_runs_filter={"branch":"wp7-probe-b20","event":"push"},
     perPage=5, page=1)
   ```

   If the workflow filename is not yet registered, omit `resource_id` and keep the branch/event filters.
   Verify `head_sha` equals loop C's trigger commit, not the skip-CI prepared head. Record `id`, `run_attempt`,
   `status`, `conclusion` and `html_url`.

2. Read run state and jobs:

   ```text
   actions_get(method="get_workflow_run", resource_id="<run-id>")
   actions_list(method="list_workflow_jobs", resource_id="<run-id>",
                workflow_jobs_filter={"filter":"latest"}, perPage=20, page=1)
   ```

   `status` is `queued`, `in_progress` or `completed`. In historical gated runs the representation was
   `status="completed", conclusion="action_required"` with no jobs, not `status="action_required"`.
   Inspect step conclusions too, but do not infer PASS from their tolerated failures.

3. Read the aggregate job **by job ID**, even if every job is green:

   ```text
   get_job_logs(job_id=<table-job-id>, return_content=true, tail_lines=500)
   get_job_logs(job_id=<leg-job-id>, return_content=true, tail_lines=350)
   actions_get(method="get_workflow_job", resource_id="<leg-job-id>")
   ```

   `get_job_logs(run_id=<run-id>, failed_only=true, ...)` is useful for real infrastructure failures,
   **not** the primary diagnostic reader: tolerated failures can leave no failed jobs to retrieve.
   Look for `PROBE-LEG leg=... compile=... link=... wheel=... suite=...`, `PROBE-MINUTES leg=...`,
   `PROBE-ESTIMATE leg=... binary_job_minutes=...` and the markdown tables. In a leg's own log also
   `PROBE-CENSUS ... units=N/M other=x/y`, `PROBE-CENSUS-NOT-COUNTED`, `PROBE-SUITE leg=... rc=...
   passed=... failed=... errors=... skipped=...`, one `PROBE-SUITE-FAILURE <id>` / `PROBE-SUITE-ERROR <id>`
   per failing test, and `PROBE-SKIP <command>` on the legs of the other Pythons. There is no
   `VERDICT strict=...` or `PROBE RESULT` line in this implementation. The table job's log holds every leg's
   full markdown (tables, failing tests with their first 5 error lines, 40 slowest tests), so
   `tail_lines=500` may cut it: use `tail_lines=3000` or the job summary.

4. List and download evidence:

   ```text
   actions_list(method="list_workflow_run_artifacts", resource_id="<run-id>", perPage=10, page=1)
   actions_get(method="download_workflow_run_artifact", resource_id="<artifact-id>")
   actions_get(method="get_workflow_run_logs_url", resource_id="<run-id>")
   ```

   The artifact download method returns a temporary URL. Download promptly into your own `/tmp` directory
   on the assigned node, not HOME or pscratch; do not put signed URLs in reports.
   For an active job whose complete logs are unavailable, wait for completion without re-running it.

These APIs were exercised read-only against historical run `48901025953` (run 32) and v1 run `49522287857`
(jobs, step timings, logs). The b20 branch had no run during preparation.

## 3. Exact artifact and summary names

26 intended artifacts, two per leg, no matrix name collisions: `probe-LEG` (full evidence) and
`summary-LEG` (`summary-LEG.json`), for LEG in `windows-msvc`, `macos-arm64`, `macos-intel`,
`linux-x86_64`, `linux-aarch64`, `windows-msvc-cp311`, `windows-msvc-cp312`, `windows-msvc-cp314`, `macos-arm64-cp311`,
`macos-arm64-cp312`, `macos-arm64-cp314`, `macos-intel-cp311`, `macos-intel-cp312`.
The table job downloads `summary-*`, merges the distinct filenames into `summaries/`, prints the aggregate
and appends it to `$GITHUB_STEP_SUMMARY`. It does not upload a separate table artifact.
Each full artifact contains:

- `start.json` (image, architecture, Python, SHA, budget, `cibw_build`, `skip`, `started`), `deadline.txt`,
  `pip-list.txt`;
- `census.log`, `census.json` (`units`, `units_ok`, `failed_units`, `other_units`, `other_built`,
  `other_not_built`, `probe_error` if any), `census-pip.json`, `census-configure.json`, `census-build.json`;
- `build.log`, `build.json`, the wheel if built, and any fallback wheel under `fallback/`;
- `install.log`, `install.json` (with `pymatching` on Linux), `install-pymatching-container.json`,
  `pymatching-wheel/` (Linux), `backend.log`, `backend.json`;
- `fingerprints.log`, `fingerprints.json` (phase exit/timing record), `fingerprint-dump/` (actual values);
- `pytest-test_NAME.log`, `pytest-test_NAME.json`, `junit-test_NAME.xml` for each of the five files;
- `pytest-suite.log`, `pytest-suite.json`, `junit-suite.xml` (cp313 legs);
- `sdim-imported-from.txt`, `summary-LEG.json`, `summary-LEG.md`.

`summary-LEG.json` keys: `leg`, `facts` (= start.json), `phases` (phase -> [result, detail]), `errors`
(first 40 distinct compiler/linker error lines), `failed_cases` (five files, first 30), `suite` (`ran`,
`rc`, `timed_out`, `seconds`, `counts` {tests, passed, failures, errors, skipped}, `failures` [{id, kind
failure|error, lines (first 5 error lines), where (file:line)}] up to 500, `failures_total`, `slowest`
[{seconds, when, test}] up to 40, `short_summary` (the -rfE lines)), `minutes` (census, wheel, install,
pymatching, backend, fingerprints, tests, suite, total; null when not run), `imported_from`.

Absent phases do not necessarily create all these files; a SKIP phase creates none. Object files and the
census build directory are intentionally not uploaded. The fingerprint dump is of the first/default mode
only; all-mode comparisons are in `fingerprints.log`. `fingerprints.json` at artifact root is **not** the
benchmark baseline.

## 4. Expected phase table and candidate decision

For a clean candidate, require every cell below, not merely the job conclusion. Cells are `result` in the
aggregate; fingerprints show `(changed)`, the test files and the suite show `(passed/failed/errors)`.

| phase | windows-msvc | macos-arm64 | macos-intel | linux-x86_64 | linux-aarch64 | each LEG-cpXY |
|---|---|---|---|---|---|---|
| compile | PASS, 26/26 units of native/ | PASS, 26/26 | PASS, 26/26 | PASS, 26/26 | PASS, 26/26 | SKIP |
| link | PASS, `_native*.pyd` | PASS, `_native*.so` | PASS, `_native*.so` | PASS, `_native*.so` | PASS, `_native*.so` | SKIP |
| wheel | PASS, one cp313 win_amd64 wheel | PASS, one cp313 arm64 wheel | PASS, one cp313 x86_64 wheel | PASS, one cp313 manylinux x86_64 wheel | PASS, one cp313 manylinux_2_28 aarch64 wheel | PASS, one cpXY wheel |
| install | PASS, `cibuildwheel` | PASS | PASS | PASS, pymatching wheel from PyPI | PASS, pymatching built from source, PASS | PASS (pytest only) |
| backend | PASS | PASS (neon) | PASS | PASS | PASS (neon) | PASS |
| fingerprints | PASS (0) | PASS (0) | PASS (0) | PASS (0) | PASS (0) | SKIP |
| five files, each | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) |
| suite | PASS (about 4400/0/0) | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) | PASS (n/0/0) | SKIP |

v1 (run 49522287857 on b17) gave PASS for wheel, install, backend, fingerprints (0) and the five files on
Windows, arm64 and Linux; Intel was still in its fingerprints at handoff. Its compile cells were wrong (v1
parser bugs, section 0). The local b19 and b20 controls (section 9) are the reference for the counts on Linux.
The compile detail reads `26/26 units of native/, <compiler> (+x/y other units built, not counted;
not built: std.cc, std.compat.cc), CMake 4.x, Ninja -k 0, N s`: the "other" part is information, not a
failure. If a `native/` unit fails, `failed:` lists it and compile is FAIL.

`SKIP` means "not a phase of this leg" (PROBE_SKIP of the matrix) and is expected only on the LEG-cpXY rows
for compile, link, fingerprints and suite. `PROBE-ERROR` (compile/link) means the probe itself raised;
read `census.json` `probe_error` and the traceback in the leg log; it is not a candidate result.

The b19 and b20 GCC census compiles 26 units of native/ (plus 11 of nanobind, "other"); a failed dependency scan
also makes its object absent. Ninja `-k 0` means unlimited failed commands before stopping: independent units continue,
but a link depending on failed objects cannot run. It does not pass `-k` to `cl` and does not make errors
successful. A single `cl` invocation can still stop after its own compiler error limit.

The fingerprint step runs the benchmark with `--no-fail`, then independently marks its phase FAIL for
changed/missing/new keys or incomplete mode checks. The aggregate's fingerprint parentheses count all
three categories across modes, not unique keys. Test parentheses mean `passed/failed/errors`, not totals;
skips are shown in the per-leg detail. Require each JUnit file, nonzero tests, zero failures and errors,
and an installed `site-packages/sdim/...` path.

`TIMEOUT`, `NOT-RUN` and `MISSING` are unresolved, never PASS. `MISSING` across a row means no summary was
downloaded: inspect checkout/setup, cancellation, timeout, upload and download steps.
An install from `fallback pip wheel (not repaired)` is useful diagnostic data, **not** a release wheel PASS.
The fallback is attempted only when no cibuildwheel wheel exists and the census linked. It does not turn
the failed `wheel` phase into PASS.

Windows' existing real-candidate fingerprint override is nonblocking, but changed fingerprints still
fail the cross-platform correctness gate. Passing the probe does not replace the real candidate's Linux
ARM, Linux cp311/312/314, musllinux-skipped policy, source, pure, no-compiler and floors jobs; the probe
runs the cp313 suite and the other Pythons' five files, which is what the binary job runs on those runners.

### The suite phase

`suite` is PASS only if pytest exited 0, `junit-suite.xml` exists, it has tests, and no testcase failed
or errored. Read in order: the `full suite:` line of the leg (passed/failed/errors/skipped of N, rc,
minutes), then "failing and erroring tests of the full suite" (node id, kind, `at file:line`, the first
5 `E ` lines; 50 with lines in markdown, the rest as ids; all up to 500 in `summary-LEG.json`
`suite.failures`), then the 40 slowest tests. pytest rc 1 = tests failed; 2 = interrupted or collection
errors; 4 = usage error (also the `wp7_probe_where` guard: the checkout's sdim was imported instead of
the installed wheel); 5 = no tests; 124 = TIMEOUT (75-minute limit or the deadline; the junit file may then
be missing, use `pytest-suite.log`). A collection error shows as an `error` with a module id
(`tests.test_x`) and its message.

Meaning for the candidate: a failure that appears only on one runner is a portability finding for that
platform (path, encoding, wall-clock margin, numerics); a failure on all five main legs, Linux included, is a
candidate bug that the cp313 test-command of wheels.yml would hit as well, since the probe runs the same
command. Slow tests over about 120 s on Intel are the first suspects if the real Intel binary job nears
its timeout.

### Wall minutes and the binary-job estimate

Each leg prints `wall minutes: census a, wheel b, install c, pymatching p, backend d, fingerprints e,
tests f, suite g, total h` (`PROBE-MINUTES`); total runs from Start to Summary (no checkout/setup/upload).
The serial full-suite minutes of Intel and Windows asked for by loop C are the `suite` cells of
`macos-intel` and `windows-msvc`. The table job adds
"wall minutes per phase" with a column `binary job estimate (timeout 120)` per main runner:
sum over the Pythons of the real binary job (cp311, cp312, cp313, cp314; no cp314 on Intel) of wheel +
install, plus backend + fingerprints + suite (the cp313 test-command), plus the five files of each other
Python; a LEG-cpXY leg's measured minutes when it ran, else the cp313 leg's (less its pymatching build,
which only the cp313 tests need). Both Linux legs have no LEG-cpXY legs, so their other Pythons are cp313's. It ignores setup and
cibuildwheel's per-Python environment creation beyond what the wheel phase measured, and the real job runs
cibuildwheel once for all Pythons, so read it as rough; anything above about 100 means the real
`binary` job's 120-minute timeout is at risk (historical Intel binary job: 83.7 min in run 48901025953).
`n/a (no minutes)` means the cp313 leg has no wheel, fingerprints or suite minutes (it died early, or the
summary came from a v1 probe). `at least: no minutes of X` (log: `missing=X`) means phase X of the cp313 leg
has no minutes (not run, timed out before writing its record, or skipped): the estimate is then a lower bound,
and a timed-out suite or fingerprints phase means the real job is at risk whatever the number says.


## 5. Find the first error per translation unit

Read `census.json`'s `failed_units` and the `PROBE-CENSUS-FAILED` lines first. Each leg summary includes only
the first 40 distinct compiler/linker error lines globally; it is not guaranteed to include every failed TU.
For all first error lines, download the full `probe-LEG` artifact and run this on its `census.log`:

```python
import re
import sys

error = re.compile(r"error C\d{4}|error LNK\d{4}|fatal error|\berror:|: error |"
                   r"CMake Error|undefined reference|Undefined symbols|\bld: |LINK : ")
seen = set()
target = "configure"
with open(sys.argv[1], encoding="utf-8", errors="replace") as log:
    for line in log:
        if line.startswith("FAILED: "):
            target = line[len("FAILED: "):].strip()
            match = re.search(r"(\S+\.(?:cpp|cxx|cc|c))\.(?:obj|o)(?:\.ddi)?", target)
            if match:
                target = match.group(1).replace("\\", "/")
        elif re.match(r"^\[\d+/\d+\]", line):
            target = "unattributed (inspect surrounding build log)"
        if error.search(line) and target not in seen:
            print(f"{target}: {line.strip()}")
            seen.add(target)
```

Save as `first_errors.py`, then `python first_errors.py census.log`. Scan failures may name a `.ddi` target;
MSVC errors can point into an included header, so use the failed Ninja target to identify its TU.
Keep the complete block around each error. Compare with `build.log`: census success followed by wheel failure
usually points to generator, packaging, auditwheel/delocate/delvewheel or deployment differences.

For fingerprints, read each `--- MODE, q = ...`, its `check against ... equal, changed, missing, new`, and
the final `modes: K, failed: ...` line. Use `fingerprint-dump/` to inspect the first mode's differing values.
For tests, inspect `<failure>`/`<error>` nodes in the corresponding `junit-test_NAME.xml` and that file's
pytest log; aggregate failed-case lists are truncated to 30. Do not edit the baseline to obtain green.

## 6. Toolchain and deadline audit

- MSVC census calls the runner's `vswhere.exe -latest -products * -requires
  Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json`, retrying prerelease discovery if empty.
  It runs `vcvarsall.bat x64` through `cmd /u`, parses the UTF-16 environment, sets CC/CXX=`cl`, installs
  Ninja/nanobind, configures `-G Ninja -DCMAKE_BUILD_TYPE=Release`, then `cmake --build ... -- -k 0`.
  The wheel remains cibuildwheel's normal Windows generator/settings, not a forced Ninja wheel.
  The Windows bootstrap is read-reviewed, not executed on Perlmutter; no Microsoft license was accepted.
- Both macOS image READMEs list Ninja and CMake. The standalone census now uses 10.15 Intel / 11.0 arm64.
  b20's wheel settings (as b17's and b19's) still say 10.15; cibuildwheel 4.4.0 explicitly clamps arm64 up to 11.0.
  Apple SDK, actual `cl`/Apple clang compilation, repair and imports remain hosted-runner evidence.
- [b17-action-runners.txt](b17-action-runners.txt) records live tag/image checks. All four actions use Node 24.
  `windows-latest` currently maps to Windows 2025 / VS 2026; record the actual image from `start.json` and
  "Set up job" because this alias can change.
- A phase uses `min(phase_limit, deadline - now)`. Fewer than 30 seconds remaining returns 125/NOT-RUN;
  timeout returns 124/TIMEOUT and kills that command's process tree. Launch failure returns 127.
  Start sets a shared 150-minute deadline; each leg has 180 minutes, leaving nominal summary/upload reserve.

| phase | internal command limits, minutes | Actions step limit, minutes |
|---|---|---|
| census | pip 10 + configure 10 + build 25 | 50 |
| wheel | pip 10 + cibuildwheel 45 | 60 |
| install | fallback build up to 30 + pymatching in the container 30 (Linux) + install 20 + shepherd 5 | 90 |
| backend | 10 | 15 |
| fingerprints | 60 | 65 |
| five test files | 25 each, all capped by the same deadline | 100 |
| suite | 75 | 85 |

The limits are ceilings, not reservations: an early slow phase can leave later phases NOT-RUN.
Checkout/setup occur before Start, so the 30-minute reserve is not an absolute guarantee. Intel's expected
sum (about 80 min) leaves about 70 min of budget. MSVC discovery,
`pip list`, summary and artifact actions do not all use the Python deadline; investigate hangs/cancellations
rather than claiming the workflow can never reach its Actions timeout.

## 7. Most likely failures and who needs the evidence

| leg | likely failure points in order | meaning relative to offline checks |
|---|---|---|
| Windows | real MSVC-only TU error; wheel/CRT repair or DLL import; fingerprints | syntax failure contradicts the lint prediction, not proof from real MSVC (none existed); import/CRT failure is outside MinGW/Wine equivalence; fingerprint failure challenges numerical portability |
| macOS arm64 | SDK/deployment/compile; delocate/import; fingerprints | zig cross-link success does not prove Apple SDK/clang behavior or runtime parity |
| macOS Intel | time budget/numba resolution; Apple compile/repair; fingerprints | `PIP_ONLY_BINARY=numba,llvmlite` must retain the older available Intel wheels; no Linux check proves this runtime |
| Linux control | container/download/repair; host vs manylinux compile; runtime/tests | local native cp313 wheel is a control for source/runtime, not Docker/manylinux/auditwheel |

For a TU failure send the report, image/toolchain, command, failed unit and first error block to its native
owner through the coordinator's report channel. For loader/repair issues include the complete build log and
wheel name. Do not trigger another run merely to obtain errors already present under Ninja keep-going.

## 8. Unmerged real-candidate recommendation

[candidate-edits.patch](candidate-edits.patch) applies to b17 and is not committed or merged anywhere:

1. `wheels.yml`: only macos-15-intel gets 180 minutes; every other binary leg remains at 120.
2. `wheels.yml` and `tests.yml`: distinct workflow/ref concurrency groups cancel obsolete same-branch runs.
3. `pyproject.toml`: cp313 macOS fingerprints gain `--no-fail`, so full pytest is not hidden by a mismatch.
   Linux remains strict; Windows already has `--no-fail`; other Python versions and all dependency/repair
   settings stay unchanged, including the Intel numba/llvmlite wheel-only resolver.

**USER DECISION:** item 3 is diagnostic candidate behavior, not a relaxed release correctness criterion.
Keep the unmodified b17 release configuration unless the coordinator accepts manual zero-diff enforcement.
Never equate a green run with matching fingerprints after applying that hunk. The timeout/concurrency
hunks can be taken independently of it.

Verification (re-checked 03:58 PST: applies forward and reverse on b19 and b20, actionlint clean on b20):
actionlint on the b17 detached worktree, patch forward/reverse applicability, TOML parsing,
and cibuildwheel 4.4.0's resolved test/repair/environment options via [check_candidate.py](check_candidate.py).
Pre-existing shellcheck findings in the candidate workflows are not fixed by this patch.

## 9. Repeating the local dry run

[probe_dryrun2.py](probe_dryrun2.py) is the executed end-to-end rerunner. It runs the `linux-x86_64` matrix
row of the workflow: each `run:` step with Bash's `-eo pipefail`, step outcomes, `if:` conditions and
`$GITHUB_ENV` preserved, then the aggregate. `--quick` sets `PROBE_FINGERPRINT_ARGS="--q 2 3 --isa-q 2"` and
runs only test_native of the five files. Two runs on login01 with the same script: on b19 + the v2 tooling
(03:34-03:42 PST, [b20-local/dry_v2.sh](b20-local/dry_v2.sh)) and on the pushed head `4eb97bc` = b20 + tooling
(03:50-03:57 PST, [b20-local/dry_v2_b20.sh](b20-local/dry_v2_b20.sh), which only renames the log):

- a fresh uv CPython 3.13.16 venv with PyYAML, scikit-build-core, nanobind and ninja, first on PATH;
- `CC`/`CXX` = `/opt/cray/pe/gcc-native/14/bin/{gcc,g++}` (GNU 14.3.0), CMake 3.28.3;
- `PROBE_SUITE_ARGS="-k test_native"`, so the suite phase runs the 524 test ids whose names contain
  `test_native`, through exactly the suite command of the probe;
- an injected `tests/test_native_zz_probe.py` with one failing test and one fixture error, deleted after the
  run (never committed), so the failure listing is exercised.

Result on b19 ([b20-local/dry-v2.log](b20-local/dry-v2.log)): compile PASS `units=26/26 other=11/11` (the 11
nanobind units now count as "other"), link, wheel, install, backend PASS, fingerprints PASS
(`changed=0 total=1536 modes=4/4`, quick), test_native PASS 99/0/0, suite FAIL
`passed=486 failed=1 errors=1 skipped=36` with exactly the two injected ids, their error lines and the 40
slowest tests; the aggregate marks the other 12 legs MISSING. All step conclusions are success (diagnostic
green). The minutes are login-node minutes: they validate the arithmetic, not any runner's speed.
Result on 4eb97bc ([b20-local/dry-v2-b20.log](b20-local/dry-v2-b20.log),
[summary](b20-local/summary-linux-x86_64-4eb97bc.md)): the same, with `units=26/26 other=11/11`, fingerprints
`changed=0 total=1536 modes=4/4`, test_native 100/0/0 (b20 adds a test), suite `passed=487 failed=1 errors=1
skipped=36` listing exactly the two injected ids, 12 MISSING legs; the clone was clean afterwards.

```bash
# On login01 only, in your own /tmp tree; check memory.current (limit 25 GB) first.
git clone -q --branch wp7-probe-b20 git@github.com:events555/sdim.git /tmp/$USER-probe/repo
bash dry_v2.sh   # after editing its /tmp/ci-probe2 paths to your tree
```

Not covered locally: cibuildwheel itself (a logged shim runs `pip wheel --no-deps --no-build-isolation`),
manylinux containers, auditwheel, the pymatching container build (no docker on login nodes; its parsing is
covered by `test_probe.py`), MSVC, Apple clang, aarch64, hosted Actions and artifact upload.
The offline checks live on the branch at `.github/wp7-probe/test_probe.py` (10 checks;
`python3.11 -B .github/wp7-probe/test_probe.py`, optional argument: another probe.py to check, e.g. v1's,
which fails the POSIX census check by design).

Keep the tree below 3 GB; with `--quick` the fingerprint dump is small. Without `--quick` the default-mode
dump is about 1.1 GB.

## 10. Quick probe (PROBE_MODE, branch `wp7-probe-t27`)

Prepared by ci-probe-2, 2026-12-15 04:04-04:23 PST. Branch `wp7-probe-t27` = `wp7-merge-t27` `61121ee` +
`839988a` (merge of the v2 tooling `4eb97bc`, not of the trigger `d883f9f`) + `6f2cb98` (the switch), head
`6f2cb982e9346cbbae9d37a9a7b6f9d6c747ade0`, pushed `[skip ci]` as a new branch at 04:17:21 PST (no run listed after it). `git diff --name-only 61121ee 6f2cb98` lists only `.github/`
paths (the five deleted workflows, `wp7-probe.yml`, `.github/wp7-probe/*`), and `.github/workflows/` holds
only `wp7-probe.yml`. The native code, `pyproject.toml` and CMake files are t27's, byte for byte.

### The switch

One env value at the top of `.github/workflows/wp7-probe.yml`:

```yaml
env:
  PROBE_MODE: quick
```

A matrix and a job-level `if:` cannot read `env`, so a small first job `legs (PROBE_MODE)` (ubuntu-latest,
sparse checkout of `.github/wp7-probe`) runs `python3 .github/wp7-probe/probe.py matrix | tee -a
"$GITHUB_OUTPUT"`, and the `probe` job uses `matrix: ${{ fromJSON(needs.legs.outputs.matrix) }}`. Every
step sees `PROBE_MODE` (workflow env), so `probe.py` changes the fingerprints and the suite by itself.
Any other value than `quick` or `full` makes the legs job fail at once (exit 2, `PROBE-ERROR matrix:
PROBE_MODE='...' is neither quick nor full`) and no leg runs.

| | quick (now) | full |
|---|---|---|
| legs | the 5 main legs: windows-msvc, macos-arm64, macos-intel, linux-x86_64, linux-aarch64 | 13 (plus the 8 cp311/cp312/cp314 legs) |
| compile, link (census, `ninja -k 0`) | yes | yes |
| wheel (cibuildwheel 4.4.0, includes the repair: auditwheel, delocate, delvewheel `repair-wheel-command`) | yes | yes |
| install (pytest, pymatching (container build timed on Linux), shepherd) | yes | yes |
| backend (`smoke.py`) | yes | yes |
| fingerprints | `--all-modes --no-fail --q 2 3 --isa-q 2` | `--all-modes --no-fail` (every q) |
| tests (the five CI files) | yes | yes |
| suite | `tests/test_native.py tests/test_native_dem_args.py tests/test_dem*.py` (23 files on t27), serial, `-rfE --durations=40`, `junit-suite.xml` | `tests/ --ignore=tests/test_tomography.py` |
| binary-job estimate in the table | `n/a (quick probe: ...)` | computed |

The repair is part of the wheel phase (cibuildwheel repairs before it writes the wheel); the wheel row's
detail names the tool seen in `build.log` (`auditwheel repaired`, `delocate vendored dylibs`, `delvewheel:
nothing to vendor` / `delvewheel vendored DLLs`). A failing repair is wheel=FAIL with compile=PASS.

### How a quick run reads (in addition to sections 2-5)

- Legs job log: `PROBE-MODE quick: 5 legs: windows-msvc macos-arm64 macos-intel linux-x86_64 linux-aarch64`.
- Table header `## wp7-probe: every leg (PROBE_MODE=quick)`; each leg's heading `### wp7-probe LEG [quick] (...)`;
  `PROBE-LEG ... mode=quick`; `PROBE-ESTIMATE leg=... binary_job_minutes=n/a mode=quick`. No cp3xx rows.
- Fingerprints detail ends `, quick: --q 2 3 --isa-q 2`; a changed key there is a real platform difference
  (q = 2, 3 for every mode, ISA modes at q = 2), not a quick-mode artefact.
- Suite: `PROBE-SUITE-QUICK leg=... files=N: test_dem_....py ... test_native_dem_args.py` then the usual
  `PROBE-SUITE`, `PROBE-SUITE-FAILURE`/`-ERROR` lines; the summary says `quick suite:` instead of `full suite:`.
- What decides the question "a Windows MSVC, AppleClang or aarch64 build problem before the real candidate
  run": compile (units of `native/`, first errors per TU as section 5) and link on each leg, then the wheel
  (repair), then backend (the ISA list), fingerprints and the native/DEM tests.
- Expected wall per leg (not measured; v1 run 49522287857 minutes, the quick fingerprints scaled by keys
  (1536 of 5440) and the quick suite scaled from login01 (5.4 min here, full suite 20.5 min here against
  36-55 on Intel)): windows-msvc 15-25 min, macos-arm64 10-15, macos-intel 20-30, linux-x86_64 10-15,
  linux-aarch64 15-30 (pymatching's source build included). Whole run about 30 min.

Local dry run of the quick linux-x86_64 leg on `6f2cb98` (04:08-04:20 PST, login01, GNU 14.3.0, CMake
3.28.3, fresh uv venv Python 3.13.16, `UV_LINK_MODE=copy`; cibuildwheel shim = `pip wheel`, no injected
test; [t27-local/](t27-local/)): legs `PROBE-MODE quick: 5 legs`; compile PASS `units=26/26 other=11/11`,
link, wheel, install, backend PASS; fingerprints PASS `changed=0 total=1536 modes=4/4`; the five files PASS
(test_native 100 passed, 36 skipped); suite PASS `files=23`, `passed=1914 failed=0 errors=0 skipped=51`;
`PROBE-LEG ... mode=quick`; the table lists the 5 main legs (4 MISSING) and `n/a (quick probe: ...)`.
Login-node minutes (`total=11.7`) are not runner minutes.

### Re-basing it on a newer native head (coordinator; ONE input: the new base sha)

Script [rebase_probe.sh](rebase_probe.sh), in a clean clone of events555/sdim (it switches branches there):

```bash
bash /global/homes/s/sohan100/sdim-wp7-val/reports/ci-probe.d/rebase_probe.sh <NEW_BASE_SHA>          # create + check, no push
bash /global/homes/s/sohan100/sdim-wp7-val/reports/ci-probe.d/rebase_probe.sh <NEW_BASE_SHA> --push   # also push the new branch ([skip ci])
# then, loop C only, the trigger the script prints:
git commit --allow-empty -m "wp7 quick probe on <short>" \
  -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>" && git push origin wp7-probe-<short>
```

What it does: `git fetch`; refuses a dirty work tree and an existing branch `wp7-probe-<short NEW>` (local
or on origin: a push to a branch cancels its running run, concurrency group per ref; `PROBE_BRANCH=name`
overrides the name); `git switch --create wp7-probe-<short> NEW`; removes `.github/workflows` and
`.github/wp7-probe`, takes `.github/workflows/wp7-probe.yml` and `.github/wp7-probe/` from `TOOLING` =
`6f2cb982e9346cbbae9d37a9a7b6f9d6c747ade0`, and commits `wp7 probe tooling (6f2cb98) on <short> [skip ci]`
with the trailer (author = your git config). Then it checks: nothing outside `.github/` differs from NEW;
`.github/workflows/` holds only `wp7-probe.yml`; the tooling is byte-identical to `TOOLING`; the subject ends
`[skip ci]`; `test_probe.py` OK (Python >= 3.8: python3.11 on Perlmutter; login nodes' python3 is 3.6); it
prints the `PROBE_MODE` line. With `--push` it pushes the new branch, never with force, never a trigger.

This overlay (not a merge) is deliberate: it works on any head. Tested on login01 at 04:21 PST without
push on `wp7-merge-t28a` 4b5a339 (contains t27) and on `wp7-dem-speed` 0289151 (does NOT contain t27):
both READY, 0 paths outside `.github/`, 10 checks OK; the test branches were deleted. The merge route
(`git merge TOOLING` into NEW) works only when NEW contains `wp7-merge-t27`: on `wp7-dem-speed` it stops
with conflicts in `native/src/dem_walk.cpp` and `native/src/dem_walk.hpp`, because it would also bring
t27's code.

To flip the mode before a trigger: edit the one line to `  PROBE_MODE: full` (or back to `quick`) and
commit it with a `[skip ci]` subject and the trailer. To repeat the local Linux check first: section 9 with
[probe_dryrun3.py](probe_dryrun3.py) and [t27-local/dry_t27.sh](t27-local/dry_t27.sh) (no `--quick`
override: the workflow's own `PROBE_MODE` runs).

## 11. Timing probe (`PROBE_MODE: timing`, branch `wp7-probe-timing`)

Base `wp7-probe-t31` `b37c948` (= `wp7-merge-t31` `82edc39` + the probe tooling) plus `dd692ea` (the mode, `[skip ci]`)
plus the empty trigger `3a5df76` (`wp7 probe timing on t31`). Only `.github/` differs from `wp7-merge-t31`.
Run `49549094381`. The mode does one thing: on the 5 main legs (cp313), after the wheel, install and backend report, it
measures the two wall-clock quantities that failed on hosted macOS arm64 (law oracle: 1.35 s against `time_budget(1.0)`;
exponent of `test_compile_time_is_near_linear_in_the_circuit_size[3-False]`: 1.3516 against `< 1.35`). It skips census,
fingerprints, the five files and the suite (`PROBE_SKIP="census fingerprints tests suite"`); quick and full are
unchanged (their matrix rows only gain `budget`/`timeout`, equal to the old constants `150`/`180`; the unit tests in
`.github/wp7-probe/test_probe.py` cover both).

### The `timing` phase (`probe.py timing`, then `.github/wp7-probe/timing.py`)

1. The two real tests once each, exactly as the suite runs them (`python -P -m pytest -q -p no:cacheprovider -p
   wp7_probe_where --import-mode=append --durations=5 -rfE`): log lines `PROBE-TIMING-TEST leg=... test=...
   rc=... passed=... failed=... errors=... skipped=...`, junit files `junit-timing-expo.xml` and
   `junit-timing-law.xml`; a failure prints `PROBE-TIMING-TEST-FAILURE` with the first lines of the error.
2. `timing.py`: rounds; in each round one fresh process (`python -P timing.py child ...`, cwd = the checkout, the
   installed `sdim` first on `sys.path`; a child that imports `sdim` from the checkout exits 4) for each of five
   series: the exponent for d = 3 and d = 2147483629, each with and without tables, and the law-oracle call. Rounds are
   serial and stop when the next one might not fit in 7 minutes (`PROBE_TIMING_MINUTES`; `PROBE_TIMING_RUNS`=30 is the
   target), so every series has the same n; `cut=yes` in `PROBE-TIMING-RUNS` says the target was not reached.
   - exponent child: compile the kernels with a 2-round circuit, then 3 trials of 7 samples for the 60-round and the
     480-round chain (small first, as the test does). Trial 1 is the fresh-process value: **N3** = min of its first 3
     samples (the test as it is), **N7** = min of all 7 (the candidate fix: more repeats). Trials 2 and 3 are the warm
     repeats in the same process (`_warm`). Exponent = ln(t_large / t_small) / ln(len(large.operations) /
     len(small.operations)), limit `< 1.35`.
   - law child: the circuit of `test_expression_cost_does_not_grow_with_the_record_count`, six calls of
     `law.propagate_fault(c, 1, {0: (1, 0)})` timed with `perf_counter`, with the equality check inside the timing as in
     the test: call 1 = `law_cold` (the first call of a fresh process, what the test sees), calls 2-6 = `law_warm`;
     limit `time_budget(1.0)` (1.0 unless `SDIM_TEST_TIME_SCALE` is set, or a sanitizer runtime is mapped).

### Reading the output

One line per quantity, in the job log of each leg (step "Timing of the two wall-clock tests"):

```
PROBE-TIMING leg=<leg> quantity=<name> n=<runs> min=.. median=.. p90=.. max=.. limit=.. over_limit=<count>/<n>
```

Names: `expo_d3_plain_N3`, `expo_d3_plain_N7`, `expo_d3_tables_N3`, ..., `expo_d2147483629_tables_N7` (and `_warm`
twins), `law_cold`, `law_warm`; `PROBE-TIMING-DETAIL` lines (`tsmall_*`, `tlarge_*`, seconds, no limit) give the two
times behind each exponent. `over_limit` counts the values that are not `< limit` (a failure of the real test). The
raw values are in `probe-out/timing-<leg>.json` (artifact `probe-<leg>`; keys `quantities`, the statistics, and `raw`, the values of every process), the
same table in the job summary of the leg, and the aggregate job `table (every leg)` prints one cross-leg table and
`PROBE-TIMING-LEG` lines. Read a leg: `get_job_logs` with `failed_only=false`, `job_id`, `return_content=true`,
`tail_lines=600` (the step comes before the skipped Fingerprints/Tests/Suite steps and the Summary step; the
`PROBE-TIMING` lines and the markdown table are about 100 lines together). Phase `timing` of `PROBE-LEG` is PASS when all five series produced values and the law call returned the
right record; a PASS does not mean the quantities are within their limits.

| result | meaning |
|---|---|
| N3 `over_limit` > 0 on a leg | the first three samples produced a threshold violation; the fraction is an observed frequency, not a known failure probability |
| N3 > 0 and N7 = 0 | no violation observed with seven repeats for this series; this does not exclude future violations |
| N7 > 0 | seven repeats still produced violations; compare both `tsmall` and `tlarge` before attributing a cause |
| `_warm` over limit, fresh not | a violation occurred on a later trial, not on the first trial |
| `law_cold` over limit, `law_warm` not | only the first call exceeded its budget in this sample |
| `law_cold` and `law_warm` over limit | violations were seen on both first and subsequent calls |
| `cut=yes` | fewer than 30 runs; the counts are fractions of the smaller n |

In [run 49549094381](https://github.com/events555/sdim/actions/runs/49549094381), the 7-minute sampling cap
cut Windows to 22/30 and macOS Intel to 11/30, not because either job reached 15 minutes. The other three
legs completed 30/30. For the [t31 report](../ci-probe.md#timing-on-hosted-runners-t31), count the union
of violating round indices across the four exponent cases, not the sum of per-case counts. The law
denominators are `n` cold and `5*n` warm. Keep these results separate from the later timing-fix runs.

The numbers of one runner type are not those of Perlmutter and are not claimed anywhere else. The choice between a
scale factor (`SDIM_TEST_TIME_SCALE`, `tests/_timing.py`) and more repeats belongs to the user.

To repeat the local check first: `bash` [timing-local/dry_timing.sh](timing-local/dry_timing.sh) with
[probe_dryrun4.py](probe_dryrun4.py) (the workflow's own `env.PROBE_MODE`, `PROBE_TIMING_RUNS=2`, `PROBE_TIMING_MINUTES=3`);
a node's numbers say nothing about hosted runners.

## 12. Timing-fix probe (`PROBE_MODE: timing2`, branch `wp7-probe-timing2`)

Branch `wp7-probe-timing2` = `wp7-timing-fix` (`wp7-merge-b24` `833185b` + the two edited timing tests: v1 `4082c49`, v2 `63fe74f`
as `1d982f6` on the probe branch) + the cherry-pick `75802c8` of `wp7-pyver` `194afcf` (`tests/test_lazy_imports.py`, a test-only
fix) + the tooling commits (`f1444eb`, `1b8b415`, `[skip ci]`) + the empty triggers (`c59133d` run 49555466999, `1773181` run
49558650028, `a0e1709` run 49564241034). Only `.github/` (plus the one pyver test file) differs from `wp7-timing-fix`; under
`.github/workflows` only `wp7-probe.yml` remains. Same five legs (cp313 only), same wheel, install and backend phases as section 11; the `timing` phase is
`.github/wp7-probe/timing2.py` (the mode switch is `env.PROBE_MODE: timing2` at the top of the workflow; `timing` and `quick`
and `full` are unchanged and still covered by `.github/wp7-probe/test_probe.py`, 14 tests, run with
`python -P .github/wp7-probe/test_probe.py`).

### What the phase measures (three parts, budgets 8 + 5 + 4 minutes, cut to fit the 32 minute leg budget)

1. **Variants** (fresh process per run; each run: three trials, trial 1 = the fresh value, trials 2 and 3 = `_warm`).
   - Exponent, series `expo_<plain|tables>_<seq|inter>_<wall|cpu>_N<n>`: `seq` = n small calls then n large calls and
     the minimum of each (the old test is `seq` N3), `inter` = n rounds of one small and one large call, the minimum of
     each size (the fix is `inter` wall N11); `wall` = `time.perf_counter`, `cpu` = `tests._timing.cpu_clock` (the same
     calls, both clocks read around each call). Both d (3 and 2147483629) are in every series; `tables` series run
     every sixth round. Limit 1.35.
   - Law oracle, series `law_<wall|cpu>_<one|best3>`: `one` = the first call of the trial (the old test), `best3` = the
     minimum of three calls (the fix). Limit `time_budget(1.0)`.
2. **A/B of the real tests** (`ab_<old|v1|new>_<expo|law>`, value 1 = the test did not pass, limit 0.5; and
   `ab_<old|v1|new>_seconds`; runs 1 and 2 had only `old` and `new` = v1): per round three real `python -P -m pytest ...`
   invocations in fresh processes (old = the b24 tests, v1 = the first fix, new = `tests/` = v2; old and v1 are copied from
   `.github/wp7-probe/old-tests/` to `tests/*_old.py` and `tests/*_v1.py` for the phase and removed afterwards), each running
   the two plain exponent cases and the law test; the order rotates by round. The log lines `TIMING-AB-FAILURE` (version,
   round, last 15 lines) and the table show the invocations in which any of the three tests did not pass. Read it per round:
   the proof that a version helps is a round in which `old` failed and the other version passed (the failing round is in
   `ab.runs[*].round`); two versions failing in the same round mean a stall longer than that version covers.
3. **Fork repeats** (not on Windows): `python -P -m pytest -q -p no:cacheprovider --import-mode=append
   tests/test_circuit_bulk.py -k fork` 20 times in fresh processes from the installed wheel; `PROBE-FORK leg=<leg> n=..
   failures=.. min=.. median=.. max=.. cut=..`; a failing run prints `PROBE-FORK-FAILURE` with the last 15 lines. Read
   `fork.runs[0]` apart from the rest: in every leg of runs 1 and 2 the first fork invocation took 9.5-35 s and the others
   1.3-5 s (cold numba cache: 105 cache files written by the first process; the forked child compiles inside `signal.alarm(20)`;
   macOS Intel run 2: the first invocation failed with wait status 14). A failure in run 0 only is that cold-cache case.

Output: `probe-out/timing-<leg>.json` (keys `quantities` = list of `{name, n, min, median, p90, max, limit, over_limit}`,
`ab.runs`, `fork.runs`, `raw`), rewritten after every part, so a deadline cut loses only the running part. Offline reading:
`python reports/ci-probe.d/analyze_timing2.py <dir with the timing-*.json files>`.

### Runs so far and the v3 follow-up

- Runs: 49555466999 (calm on macOS arm64), 49558650028 (stalled on macOS arm64: old failed in rounds 0, 13, 27, 29), 49564241034
  (calm; old failed once on macOS Intel, round 4, v1 and v2 passed in the same round). Pool them with
  `python3.11 reports/ci-probe.d/pool_ab.py timing-fix/run1-49555466999=v1 timing-fix/run2-49558650028=v1 timing-fix/run3-49564241034`
  (`=v1` marks the runs whose `new` was v1). Pooled invocations failed / invocations: macOS arm64 old 4/90, v1 1/90, v2 0/30; macOS Intel
  old 1/90, v1 0/90, v2 0/30; the other three legs 0 everywhere.
- A calm run says nothing: an A/B counts only when `old` fails somewhere. Run 3 is the model of a calm run (old 0/30 on arm64).
- `wp7-timing-fix` is now `2c73152` (v3: the law-oracle refusal windows use `best_cpu_time`, the shortest `cpu_clock` of three runs).
  The timing2 probe measures the v2 exponent and expression tests only; the six refusal windows were checked locally
  (`ci-probe.d/timing-fix/ctl3-*.txt`) and have not run on a hosted runner. To sample them: put the v3 `tests/test_law_oracle.py` into the probe branch
  (the `old` copy stays the b24 file under `.github/wp7-probe/old-tests/`), add `-k "refuses or expression_cost"` tests to the A/B
  command in `.github/wp7-probe/timing2.py`, and push one non-skip commit.

