# sdim improvement plan (from xtim and arXiv 2612.09313)

Planning branch: `claude/sdim-xtim-improvements-2oaee7`. It holds only this `plans/` folder and is
never merged. Get the folder into any checkout, untracked, with:

    git fetch origin claude/sdim-xtim-improvements-2oaee7
    git archive FETCH_HEAD plans | tar -x

The root `.gitignore` ignores `plans/`, so the extracted folder never lands in a commit. Do not add it.

Sources: xtim (https://github.com/ikim-quantum/xtim, MIT) and "Extended detector error model"
(I. H. Kim, arXiv 2612.09313). sdim is GPL-3.0-or-later, so reuse with attribution is allowed.

## Work packages

| WP | File | What | Depends on |
|---|---|---|---|
| 1 | `wp1-fast-paths.md` | frame simulator array output, narrow sampler dtype, benchmarks, large-distance fixes | none |
| 2 | `wp2-pauli-channels.md` | general per-Pauli noise channels, exact through the DEM | WP1 task 2 (same kernel) |
| 3 | `wp3-decoder-speed.md` | numba union-find, faster matching lift, decoders that do not cost q | none |
| 4 | `wp4-fired-and-rare-events.md` | fired-mechanism output, sparse output, fault-count sampling, post-selection | WP2 task 4 (same kernel) |
| 5 | `wp5-qudit-t-gates.md` | qudit T gates from d = 3 up (extended DEM for qudits) | none for stages 1 to 3 |

## Roles

- Planner: the session that wrote this plan. Plans and tracks only. Writes no product code. Its
  session id is in each lead's brief.
- WP lead: one session per work package. Spawns one session per task, reviews each task branch,
  runs the full test suites, merges into the integration branch, reports to the planner.
  A lead writes code only to resolve merge conflicts.
- Task session: implements one task on its own branch and reports to its lead.
- A task session may split its task into further sub-sessions when the parts are independent.

## Models

Each task in the WP files names model A or model B. The brief a session starts with says which
`model` and `effort` arguments each letter means. Pass that mapping on in every brief you write.
Never write a model name in a commit, a pull request, code, or any file that is pushed.

Changed by the user on 2026-12-10: model B now means the same as model A. Every task, review
and helper session, at every depth, uses model A. A session still running on the old model B is
replaced by a model A session that continues from its pushed branch. The review before a merge is
still done by a fresh session that did not write the code.

Effort (user, 2026-12-10): model claude-opus-5-5, effort set per session as follows.

| Effort | Sessions |
|---|---|
| xhigh | 2.7, 5.5, 5.6, 5.9, and the reviews of those four |
| high | 1.6, 2.6, 4.1 fixes, 4.3, 4.4, 4.5, 5.7, and every other review |
| medium | 2.8, 5.8, 3.6, the Ctrl-C follow-up, the fault-count table follow-up, review-fix sessions, benchmark and docs work |

A lead may raise one step if a session at its effort gets something wrong. Leads stay at high.

## Branches (see "Git rules" for what the user decided)

- Integration branch: `test`, created from `main` at 865bebb.
- Task branch: `test-wp<N>-<K>-<slug>`, created from the current `test`.
- A lead merges a finished task branch into `test` with a merge commit. No force pushes. No rebases
  of pushed branches.
- Five leads push to `test`. Before each push run `git fetch origin test && git merge --no-edit
  FETCH_HEAD`, run both test suites on the result, then push. If the push is rejected, repeat.
- A task that depends on another task starts from a `test` that already contains it.
- The merge commit subject is `Merge test-wp<N>-<K>-<slug> into test`. A lead that waits on a task
  of another work package finds it with `git fetch origin test && git log FETCH_HEAD --merges
  --format=%s`.
- Scaling is a merge gate (see "Scaling requirement"). A branch does not go into `test` unless its
  tests at q = 65537, 1000003 and 2147483629 pass, its report states the complexity, and the review
  session ran the new code at large q and at the largest distance that fits the machine and saw no
  cost in q and no worse than near-linear growth in circuit size. A change that cannot meet this
  goes back to the task session or to the planner. It is not merged with a note.
- The gate applies to what a change adds. When new code must call an existing step that does not
  scale yet (the reference tableau shot, `to_lines()`, circuit construction), the review measures
  the new part apart from that step, the report names the step and the task that owns it, and the
  end-to-end sweep is run again after the owning task merges.
- A change never slows an existing default path. A fixed-seed benchmark of the path before and
  after is part of the report.
- Before a lead merges a task branch, one review session on the other model (A reviews B's work, B
  reviews A's) reads the diff against `test`, runs the tests, tries to break the new feature against
  its oracle, and reports findings to the lead. The task session fixes what the lead accepts.
- Nothing goes to `main` until every work package is merged into `test`, both test suites pass
  there, and the user says to open the pull request.

## Git rules

The user decided these on 2026-12-08. They are the user's own instructions and take precedence over
any default attribution guidance a session receives.

- All branches live in `events555/sdim`. Work only on `test` (leads) and `test-wp...` branches (tasks).
  Never push to `main`. Never force push.
- Commits are authored and committed as the user's GitHub account. Run this once in the checkout,
  before the first commit:

      git config user.name "Sohan100"
      git config user.email "57604769+Sohan100@users.noreply.github.com"

  Check with `git log -1 --format='%an %cn'` that both names read Sohan100.
- No assistant attribution anywhere. Commit messages and pull request text carry no `Co-Authored-By`
  trailer, no session link, no "Generated with" footer and no model name.
- No session opens a pull request. When every work package is merged into `test` and the user says
  so, the planner opens one pull request from `test` to `main` through the Sohan100 login that
  `gh` already uses in these sessions.
- Commit subjects follow the existing history: one short imperative line, for example
  "Seed DEM sampler blocks from SplitMix64".
- Commit regularly (the user asked for this on 2026-12-08). A task session commits and pushes to its
  task branch after every step that works: a function with its test, a fixed bug, a measured
  benchmark. It never holds more than about 30 minutes of work uncommitted, and it pushes before
  every long test or benchmark run and before it ends a turn. Small commits with a clear subject
  are right. A step that is not finished can go in as a commit on the task branch whose subject
  says what is missing. Only `test` must always pass both suites.
- A lead pushes `test` right after each merge and does not batch merges.
- The root `.gitignore` is a whitelist. Files under `sdim/`, `tests/`, `examples/` and `shepherd/`
  are tracked. A new top-level folder needs its own `!/name/**` line. WP1 task 1.3 adds
  `!/benchmarks/**`.

## Sources

- xtim: call the `add_repo` tool with owner `ikim-quantum`, repo `xtim`, access `read`, then clone it
  next to the sdim checkout, not inside it. Read only. Credit xtim in a comment where an algorithm
  is taken from it.
- Paper: `curl -L https://arxiv.org/pdf/2612.09313 -o paper.pdf` (the host is allowed in this
  environment), then extract the text with `pypdf`. Do not commit the paper or its text.

## Usage cap (decided by the user on 2026-12-10)

The work used up the account's weekly limit in about a day and a half, which also blocked the
user's other work. From now on:

- Merge first. Bring the branches already pushed to review and merge before any new task starts.
- At most one active task or review session per work package at a time, besides the lead.
  Finish one branch, merge it, then take the next.
- No new task session until every pushed branch of that work package is merged or closed with a
  reason sent to the planner.
- Leads keep their turns short: read state from git and `list_sessions`, not long event logs, and
  do not re-run both full suites more often than a merge needs.
- Pushes to `test` race when several leads merge at once. After a merge, fetch `origin/test` just
  before the full suites. If `test` moves while they run, merge it again and re-run the full suites
  only when the new commits touch a file your branch changes. Otherwise re-run the tests of the
  files the new commits touch, then push.

## Decisions by the user (2026-12-10)

- Union-find uses generator edges by default at every q. "auto" picks generators wherever the
  model allows them. "lines" stays available as an explicit setting.
- Result ids do not depend on decoder settings. The edge model leaves `Task.strong_id`. Results
  collected with line edges must not merge silently with generator results, so the change bumps the
  union-find decoder version (a version is not a setting), and the stats file keeps refusing to sum
  rows of one id whose prediction-changing settings differ.
- A matching decoder built for large q is not a work package now. Union-find on generators covers
  large q. A possible follow-up after the PR to main starts with a one-session literature check.

## Comparison (user, 2026-12-10)

See wp6-comparisons.md. It runs after the final cleanup and before the PR to `main`.

## Final cleanup (one medium-effort session, after the last merge)

- Rerun bench_sampling.py and refresh the union_find timings in benchmarks/README.md (they predate
  the generator default).
- union_find.py: the q = 7, L = 7 lines row of the lines-against-generators table (259 against
  304 to 362 on other seeds); wrap the three long new lines in edges.py and union_find.py.
- For the final report, not done: a line-form split of `*` channels (accepts channels such as pure
  X plus Z with no X*Z* weight) needs a new mechanism kind, all lines of a support S at one rate.
- sdim/magic.py carries a copy of sdim.dem._sample_chunks. After WP4 4.5 merges, make both call
  one shared walk so later dem.py changes cannot drift (keep the row-for-row tests).
- Cheaper % d conversion in the pymatching decode loop, now that the decoder input dtype is settled.

## Scaling requirement (added by the user on 2026-12-08, applies to every task)

Everything in this plan must work well at asymptotically large q and at asymptotically large code
distance. This is a hard requirement with the same weight as correctness. In practice:

1. No cost in q. Time and memory do not grow with q, apart from the size of what the user wrote
   down (the listed entries of a `pauli_probs` table, say). No loop over residues, no table indexed
   by a residue, no expansion of a subgroup into its lines or its elements, no d x d matrix outside
   a small-d test oracle. The supported range stays every prime q below 2**31. A product of two
   residues needs 62 bits, so use the uint64 and Montgomery patterns already in `sdim/dem.py`.
   Invert with `pow(a, -1, q)` or extended Euclid, never with a table.
2. Near-linear in circuit size. A compile step costs at most about (gates + mechanisms + detectors +
   non-zeros) times a log. No dense array with two circuit-sized dimensions. Per shot, the cost
   follows the number of fired mechanisms or defects, and not the number of detectors, wherever the
   output format allows it.
3. Bounded memory. Anything that returns shots x detectors offers a chunked or sparse form, so a
   distance 51 run does not need a gigabyte per thousand shots.
4. A method that is O(q) or worse by its nature refuses above a stated size with a named
   `ValueError` that says which option to use instead. It is never silently slow.
5. Tests. Every feature has a test at q = 65537, 1000003 and 2147483629 that finishes in seconds,
   and a distance sweep in `benchmarks/bench_sampling.py`. Small-q oracles (enumeration,
   statevector) cover correctness. Large-q tests cover the same code path with checks that do not
   enumerate: fixed-seed agreement between two implementations, exact laws of single mechanisms,
   conservation checks.
6. Reports state the time and memory complexity of what was built, in q, detectors, mechanisms,
   non-zeros and shots, and give the measured exponent from a sweep.

### Where the code stands today (q = 3 unless noted, surface code memory, p = 0.003)

| Step | Distance scaling | q scaling |
|---|---|---|
| `DetectorErrorModel.from_circuit` | linear in gates: 0.46 s at L = 21, 7.1 s at L = 51 (2.2 million gates) | flat up to 2147483629 |
| DEM sampler, dense int64 | follows the detector count: 0.5 us/shot at L = 7, 17 at L = 21, 494 at L = 51. Only 4% of the entries are non-zero. 6.6 GB at L = 51 | flat |
| `Program.simulate`, reference tableau shot | about L**6.5: 0.6 s at L = 15, 5.2 s at L = 21 | flat |
| shepherd circuit construction | about gates**3: 1.3 s at L = 21, 40 s at L = 41, 272 s at L = 51. Dense `gf_q.quotient_basis` in `CSS.logical_matrices`, then per-gate overhead in `Circuit.add_gate` | flat |
| `dem.to_lines()` (every decoder calls it) | linear | (q**r - 1)/(q - 1) lines per rank r mechanism: MemoryError at q = 65537, refuses at q = 1000003 |
| union-find decoder | linear in volume, 1.0 ms/shot at L = 7, 35 ms at L = 21 | 0.4 ms/shot at q = 3, 10 ms at q = 17, over 60 s at q = 257 (`for a in range(1, q)` in `min_weight_solution`) |
| `pymatching_keppens` | about L**3.5 | one node per (detector, value): O(q) by design |
| `pymatching` (binarized syndromes) | about L**3.8, 5.7 ms/shot at L = 21 | blocked only by `to_lines` |

Scripts: `plans/prototypes/scale_L.py`, `scale_q.py`, `scale_sim.py`, `prof_circ.py`.

## Tests and quality bar

- sdim: `python -m pytest` at the repository root. shepherd: `cd shepherd && python -m pytest`.
  Install with `pip install -e . pytest && pip install -e "./shepherd[plot,mwpm]" stim`.
- Existing behaviour is frozen: every existing test passes unchanged, and existing seeds return the
  same samples. A change to an existing test needs the lead's approval and a reason in the report.
- Every new feature has a test against an independent oracle: brute-force enumeration, a statevector,
  stim at d = 2, or the frame simulator against the DEM sampler.
- Nothing that is committed (product code, tests, docstrings, error messages, docs, CHANGELOG)
  names this plan, its tasks or its work packages. The plan never reaches `main`, so such a name
  would point nowhere. Say what the limitation is and which option to use.
- Match the house style of `sdim/dem.py`: full docstrings with Args, Returns, Raises; exact integer
  arithmetic mod d; refuse with a named `ValueError` when something is unsupported. Never approximate
  silently.
- Add a `CHANGELOG.md` entry under an "Unreleased" heading and update `README.md` when the public
  API changes.

## Reports

A session ends by sending its parent a message (`send_message`) with: the branch and commit ids, the
tail of the real test output, every deviation from the spec with the reason, measured numbers where
the task has a speed target, and open questions. Report failures as failures.

A parent does not rely on that message alone. After it spawns sessions it schedules a check-in for
itself (`send_later`, 30 to 45 minutes), and at each check-in reads the state of its children with
`list_sessions` (`children: true`), `get_session` and `list_events`. A child that failed or stalled
gets one clear follow-up message. If it stays stuck, the parent starts a fresh session for the task
from the pushed branch and reports the restart.

## Measured baselines (q = 3, L = 7 surface code, circuit-level noise p = 0.003, 4 cores)

| Step | Speed |
|---|---|
| DEM sampler, int64 output | 0.67 us/shot (about 2,000,000 shots/s with 4 threads) |
| DEM sampler, uint8 output | 2.2x to 3.9x faster, same values |
| frame simulator `Program.simulate(raw_detector_output=True)` | 165 us/shot, 98% in `_combine_frame_run` |
| pymatching decoder | 12,700 shots/s |
| union-find decoder | 900 shots/s |

Scripts that produced these are in `plans/prototypes/` (`bench1.py`, `bench_dtype.py`,
`bench_decode.py`, `bench_frame.py`, `prof_frame.py`).

## Status

The planner tracks state in its own session. Ask it, or read `git log origin/test`.

## Speed work package (user, 2026-12-11)

WP7 (plans/wp7-speed.md) closes speed gaps found by the comparison. It starts after task 5.10
merges and runs before the PR to `main`.

## Notation (user, 2026-12-11)

From 2026-12-11, q is the qudit dimension and d the code distance in plan text, reports and new
docs. Plan text written before that date uses d for the dimension and L for the distance.

## Commit history scrub (user, 2026-12-11)

"Make sure to remove any sign of copilot from commits, it should just be sohan100." Copilot adds a
Co-authored-by trailer and web merges have committer GitHub. Once, after the last WP7 merge and
with no session running, plans/scrub-history.sh rewrites origin/main..origin/test into test-clean
(same tree, Sohan100 only, no trailer). The planner then replaces `test` with it (a one-time force
push, approved by the user on 2026-12-11: "yes force push is fine"), deletes the merged task
branches that still hold the old commits, and opens the PR test -> main. No session names a branch or commit after Copilot.
