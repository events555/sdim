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
| 1 | `wp1-fast-paths.md` | frame simulator array output, narrow sampler dtype, benchmarks | none |
| 2 | `wp2-pauli-channels.md` | general per-Pauli noise channels, exact through the DEM | WP1 task 2 (same kernel) |
| 3 | `wp3-decoder-speed.md` | numba union-find, faster matching lift | none |
| 4 | `wp4-fired-and-rare-events.md` | fired-mechanism output, fault-count sampling, post-selection | WP2 task 4 (same kernel) |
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
- The root `.gitignore` is a whitelist. Files under `sdim/`, `tests/`, `examples/` and `shepherd/`
  are tracked. A new top-level folder needs its own `!/name/**` line. WP1 task 1.3 adds
  `!/benchmarks/**`.

## Sources

- xtim: call the `add_repo` tool with owner `ikim-quantum`, repo `xtim`, access `read`, then clone it
  next to the sdim checkout, not inside it. Read only. Credit xtim in a comment where an algorithm
  is taken from it.
- Paper: `curl -L https://arxiv.org/pdf/2612.09313 -o paper.pdf` (the host is allowed in this
  environment), then extract the text with `pypdf`. Do not commit the paper or its text.

## Tests and quality bar

- sdim: `python -m pytest` at the repository root. shepherd: `cd shepherd && python -m pytest`.
  Install with `pip install -e . pytest && pip install -e "./shepherd[plot,mwpm]" stim`.
- Existing behaviour is frozen: every existing test passes unchanged, and existing seeds return the
  same samples. A change to an existing test needs the lead's approval and a reason in the report.
- Every new feature has a test against an independent oracle: brute-force enumeration, a statevector,
  stim at d = 2, or the frame simulator against the DEM sampler.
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
