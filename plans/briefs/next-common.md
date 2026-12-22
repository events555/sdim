# Shared brief for every 2.1 session

You work on sdim, a stabilizer simulator for qudits of prime dimension q, in Python, numba and C++.
Repository: https://github.com/events555/sdim. The base branch is `upgrades-2.1`.

1. Read the plan: `git fetch origin claude/sdim-xtim-improvements-2oaee7` and then
   `git show FETCH_HEAD:plans/next-version.md`. Section 7 holds the rules. Prototypes are in
   `plans/prototypes/next/` on the same branch.
2. Your tasks are named in your prompt. Do them in order. Split a task into small commits.
3. Cut your branch from `upgrades-2.1`. The prompt gives its name. Push to that branch only, and often.
   Never push to `main`, `upgrades-2.1`, `wp7-release-2.0` or another session's branch, never force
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
   the tests allow it), ruff, and the grid cells of your tasks against `upgrades-2.1`, in both run orders.
8. Do not start other sessions. Small helper agents are fine if they use Sonnet 5.6 or Opus 5.6.
9. Do not add dependencies or install other simulators beyond Stim, PyMatching, xtim and QuickQudits.
10. Report to the planner session with `send_message` when a task closes, when you are blocked, and at
    the end. Give the commit, the measured table, the machine, the tests you ran with their counts,
    and everything that failed or that you left out.
11. Write prose in plain short sentences. q is the qudit dimension and d the code distance.
