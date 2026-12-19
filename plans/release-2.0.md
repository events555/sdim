# sdim 2.0.0 release plan

This file is the handoff for anyone who picks up the release, person or agent. It lives on the
planning branch only and never merges into the release.

Last updated 2026-12-19 06:25 UTC.

## Goal

Ship sdim 2.0.0 from branch `wp7-release-2.0` through PR #6 (events555/sdim). The release is a
fast-forward of `main` to the release head. A push to `main` publishes to PyPI and deploys the docs.

## Decisions the owner made

1. The release waits for all of these:
   1. every AI review finding on PR #6 fixed, with a test that fails before the fix;
   2. the xtim speed round (branch `speed-xtim`);
   3. every non-Clifford feature of xtim at every prime q, q = 2 included. These are the rows
      marked as gating in `docs/xtim-features.md` on branch `magic-parity`.
2. The other xtim features ship in 2.0.0 if they are merged by then, and otherwise in the next version.
3. GPU sampling is out of this release.
4. Work as fast as possible and stay fully correct. Running out of usage is acceptable. Copilot
   continues from this file and the status files.
5. A random stream may change in 2.0.0 if a real speed win needs it. The fingerprints are
   regenerated once, must be equal on every platform, and the CHANGELOG says which samplers changed.
6. Default output formats and the existing public API stay as they are. New features are additive.
7. The publish workflow keeps the PyPI API token. Trusted publishing needs the owner's PyPI settings.
8. Notation: q is the qudit dimension and d is the code distance, in code, docs and messages.

## Rules for every commit and push

1. Author and committer are both `Sohan100 <57604769+Sohan100@users.noreply.github.com>`.
2. No Co-Authored-By lines, no Claude or Copilot mentions, no "Generated with" footers and no model
   names in commits, files, PR text or comments.
3. Commit messages describe the code change only. No plan words: no work package names, task
   numbers, build labels or session names. Merge messages are written with `git merge -m` and do
   not name `wp7-release-2.0`.
4. Never put "Copilot" in a branch name.
5. No force push. Nothing is pushed to `main` except the final fast-forward below.
6. No new pull requests. No comments, replies or reviews on GitHub. Review threads on PR #6 are
   resolved without text, once the fix is pushed and CI passes.
7. Nothing is filed with xtim, PyMatching or any other upstream project.
8. Push after each working change. Never hold more than about 30 minutes of unpushed work.

## Correctness gates

1. `benchmarks/fingerprints.py --check benchmarks/fingerprints.json --all-modes` passes, and CI runs
   it on Linux x86_64 and ARM, macOS and Windows.
2. The numba fallback gives byte-identical output to the native extension.
3. Sampling, DEMs and corrections are exact. Every cost stays flat in q and is correct up to
   q = 2147483629. Costs stay linear in rounds.
4. New non-Clifford features are checked against the statevector at q = 2, 3, 5 and 7, against xtim
   at q = 2, and at q = 65537, 1000003 and 2147483629. Their definitions and proofs are in
   `sdim/tableau/MAGIC.md`.
5. Both test suites pass locally, native and numba-only, tomography included.
6. Every CI job on the release head is green, including the PR #6 publish dry run
   ("Publish Python Package" on pull_request). The 3.15 canary workflow does not gate.
7. A session that did not write a change reviews it before it merges into `wp7-release-2.0`.

## Sessions and branches

| Role | Session | Branch | Scope |
|---|---|---|---|
| Planner | session_012n4FDyU3YZCmo3kHEmDXTh | claude/sdim-xtim-improvements-2oaee7 | plans only |
| Ship lead | session_012n4FDutYL93YQttbXLjSTx | wp7-release-2.0, ship-fix-* | PR #6 findings, release workflows, final release check |
| Speed lead | session_012n4FDwfsNpUfhrCiZeE2ST | speed-xtim, speed-* | beat xtim at frame and DEM sampling, setup and first calls |
| Parity lead | session_012n4FDvC7zZKyCKeXHk2Fdr | magic-parity, parity-* | xtim features at every prime q |
| Copilot (VS Code, the owner's machine) | none | assist-* | tasks listed in `plans/status/copilot.md` |

Each lead keeps a status file on this branch: `plans/status/ship.md`, `plans/status/speed.md`,
`plans/status/parity.md`. A status file says what is done (with commit ids), what is in progress,
the next steps in order, open questions, and how to check the work.

The Copilot sessions and the Claude sessions talk through `plans/status/copilot.md`. Copilot
claims tasks there and reports results under "Copilot to Claude". The planner reads it every hour,
and each lead reads it at each status update. A lead that has self-contained work no Claude session
owns adds it to that file's task table. Copilot pushes only to `assist-*` branches, and the lead who
owns the base branch reviews and merges them.

## Final merge, in order

Hold, set by the owner on 2026-12-17: "dont do PRs just yet, first complete all tasks that co pilot
and you are working on." Until the owner lifts it, nobody opens a pull request, merges PR #6 or pushes
to `main`. The steps below start only after every Claude task and every task in
`plans/status/copilot.md` is done or dropped by the owner, and step 5 also needs the owner's go-ahead
given after that point.

PR #6 stays open and no second PR is opened. How #6 lands is the owner's choice, still open: a
fast-forward of `main` to #6's head (step 5 below, which marks #6 merged and keeps every commit by
Sohan100) or GitHub's merge of #6 (which adds a merge commit made by GitHub).

1. `magic-parity` is merged into `wp7-release-2.0` first. `speed-xtim` follows, carrying the
   `sdim/circuit.py` and `sdim/gatedata.py` conflict resolution and the magic sampler bridge.
   `parity-xdem-speed` (the xdem sampler and reader, currently 14 to 34 times slower than xtim's)
   lands after `magic-parity`, before or after `speed-xtim`, whichever is ready first. The ship lead
   reviews each merge. Six more speed branches against xtim, also cut from `magic-parity` and
   landing after it, each with a failing benchmark gate and byte-identical outputs: small rotating
   circuits and packed magic output (both sampling, so they gate 2.0), and Stim text parse, cold
   compile, warm compile of small circuits and DEM text (whether these gate 2.0 is the owner's call).
2. The ship lead runs its final check on that head and reports it.
3. Check all of this on the same head:
   1. every CI job green, including the publish dry run;
   2. fingerprints equal on every platform;
   3. no open AI finding on PR #6, and every addressed thread resolved;
   4. every gating row of `docs/xtim-features.md` present at every prime q;
   5. `benchmarks/COMPARISON.md` has the new results, with no win against Stim or QuickQudits lost;
   6. every commit since `main` is by Sohan100 with no Claude or Copilot lines.
4. Run `git fetch origin` and check `git merge-base --is-ancestor origin/main origin/wp7-release-2.0`.
5. Fast-forward: `git push origin origin/wp7-release-2.0:refs/heads/main`. Don't use the GitHub merge
   button, which adds a merge commit by GitHub.
6. Watch "Publish Python Package" and the docs workflow on `main` to the end. Check that 2.0.0 is on
   PyPI with every wheel and the sdist.

## After the release, with the owner's OK

1. Point `test` at the new `main`.
2. Delete the finished work branches and leftover scheduled tasks.
3. Write the final report, including the open items listed in `plans/wp7-status.md`.
