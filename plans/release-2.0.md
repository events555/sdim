# sdim 2.0.0 release plan

This file is the handoff for anyone who picks up the release, person or agent. It lives on the
planning branch only and never merges into the release.

Last updated 2026-12-21 22:00 UTC.

## Holding for a fixed pillow

The lint job fails on `poetry.lock` since 2026-12-22 00:26 UTC. The advisory CVE-2026-137940 covers
pillow 13.0.0 and older and names no fixed version, and `publish.yml` needs the lint job. The owner was
asked and decided to wait for a fixed pillow. Add no exception to `audit_pins.py`. When a fixed version
is on PyPI, raise pillow in `poetry.lock` and add the owner as an author in `pyproject.toml` and
`CITATION.cff` in the same push, set the release date, then run every check once more and ask the owner
before the merge.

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

Scope, set by the owner on 2026-12-21: push what we have now to the pull request, leave the other
upgrades for later, and speed up the merge. This replaces the hold of 2026-12-17. PR #6 points to
`af2fd979`, which is frozen: only a fix for a wrong result, a crash or a failed check goes in. It is
`2be44b2b` plus the fixes of everything the final reviews found, the small points included, as the
owner asked on 2026-12-21. The
chain streams, the xdem gate and the setup gate against Stim no longer hold 2.0.0. They are in
`plans/next-version.md`. The merge itself still needs the owner's word, because it uploads 2.0.0 to
PyPI and that can't be undone.

PR #6 stays open and no second PR is opened. How #6 lands is the owner's choice, still open: a
fast-forward of `main` to #6's head (step 5 below, which marks #6 merged and keeps every commit by
Sohan100) or GitHub's merge of #6 (which adds a merge commit made by GitHub).

1. Done: `af2fd979` holds `magic-parity` (`5f31503d`), `speed-xtim` (`a3daa109`) and the later fixes.
2. The planner runs the final check on that head: three independent reviews, both suites, fingerprints.
   The reviews did not all run on the final head. The native C++ review ran on `2be44b2b`, and one line
   of native source changed after it (`.noconvert()` in the `dem_mechanisms` binding). The packaging
   review ran before the last fixes to the readers, which it asked for. The `sdim.magic` review ran on
   `c5c323c9` and compared `707f0da6`. Only the iterator fix came after, and Copilot checked that one.
3. Check all of this on the same head:
   1. every CI job green, including the publish dry run;
   2. fingerprints equal on every platform;
   3. no open AI finding on PR #6, and every addressed thread resolved;
   4. every gating row of `docs/xtim-features.md` present at every prime q;
   5. `benchmarks/COMPARISON.md` has the new results, with no win against Stim or QuickQudits lost;
      Since the owner's decision of 2026-12-21 speed no longer holds 2.0.0. Against Stim the count is the
      same, 156 of 192, but not the same cells: the repetition L3 build and the rotated L5 DEM setup are
      lost, and the repetition L3 DEM construction and L5 decoder setup are gained. The two lost cells go
      to item 2 and item 7 of `plans/next-version.md`. The QuickQudits result is from an older head;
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
