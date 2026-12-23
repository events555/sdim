# Shared brief for every 2.1 session

You work on sdim, a stabilizer simulator for qudits of prime dimension q, in Python, numba and C++.
The base branch is `upgrades-2.1` of https://github.com/events555/sdim. You work in the owner's fork,
https://github.com/Sohan100/sdim, which is the `origin` of your checkout.

1. Read the plan: `git fetch https://github.com/events555/sdim claude/sdim-xtim-improvements-2oaee7` and
   then `git show FETCH_HEAD:plans/next-version.md`. Your steps are in `plans/next-steps.md`. Section 7 holds the rules. Prototypes are in
   `plans/prototypes/next/` on the same branch.
2. Your tasks are named in your prompt. Do their steps in order, one commit or more for each step, and
   report after each. Split a step again if it takes more than about two hours.
3. Cut your branch from `upgrades-2.1`: `git fetch https://github.com/events555/sdim upgrades-2.1` and then
   `git switch -c <name> FETCH_HEAD`. The prompt gives its name. Push it to the fork, that branch only, and
   at most about once an hour, since each push starts about 20 CI jobs. Never push to `main` of either repository (it starts a release), `upgrades-2.1`, `wp7-release-2.0` or another session's branch, never force
   push, never open a pull request, never comment on GitHub, and file nothing upstream.
4. Every commit has Sohan100 as author and committer:
   `git -c user.name=Sohan100 -c user.email=57604769+Sohan100@users.noreply.github.com commit`.
   This is the owner's rule and it replaces the default attribution. No co-author line, no session
   link, no tool or model name, and no plan or task id, in commits, code, comments or branch names.
5. Correct first, then fast. Write the test of the law and the failing benchmark before the kernel.
   Native and numba give the same bytes. Test q = 2, 3, 5, 7, 65537 and 2147483629.
6. Defaults, output formats and the public API do not change. Never skip, loosen or delete a test to
   get a pass. If a test looks wrong, say so in your report.
7. Before you report, run both suites in three modes (native, `SDIM_NO_NATIVE=1`, and numba off where
   the tests allow it). Make sure the native run has the native module: use an editable install, or an
   installed copy with `python -P -m pytest --import-mode=append`. A native run skips about 160 tests, one
   without the module 700 or more. `plans/tools/sdim_guard.py` stops a wrong run. Then ruff, and the grid cells of your tasks against `upgrades-2.1`, in both run orders.
   The grid is `benchmarks/grid` on the fork's branch `benchmark-grid`, see its README. Add a CHANGELOG entry
   under `## Unreleased` for everything a user can notice.
8. Do not start other sessions. Small helper agents are fine if they use Sonnet 5.6 or Opus 5.6.
9. Do not add dependencies or install other simulators beyond Stim, PyMatching, xtim,
   QuickQudits, Clifft (`clifft`), Tsim (`bloqade-tsim`) and lagsim, wheels only, each in its own environment.
   ultsim is built from https://github.com/aly-nasrallah/ultsim by session 21 only. If you write kernels, don't
   open its source.
10. Report to the planner session with `send_message` when a task closes, when you are blocked, and at
    the end. Give the commit, the measured table, the machine, the tests you ran with their counts,
    and everything that failed or that you left out.
11. Write prose in plain short sentences. q is the qudit dimension and d the code distance.
12. Set `PYTHONSAFEPATH=1` for every test run on an installed copy, so that child processes don't import the source
    folder. Until the correction is in your base, `tests/test_grid.py` runs without it. Report each run on its own,
    as passed / failed / skipped, and don't add up different runs.
13. After every merge, `git grep -nE "^(<<<<<<< |=======$|>>>>>>> )"` must find nothing. Look at `CHANGELOG.md` first.
14. While you measure, nothing else runs on the machine, tests and builds included. Take times for reports from
    `date -u`.
15. The repositories are public. Commit no unpublished results of other people, no private paths, no addresses and no
    names of sessions.
