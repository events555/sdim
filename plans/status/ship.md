# Ship lead status

Last updated 2026-12-17 04:12 UTC. Release branch head: `4d8b59f` (merges held until its CI run finishes, then one batch).

## What the ship lead owns

1. Every AI review finding on PR #6: fix it with a test that fails before the fix, push, wait for
   CI to pass, then resolve the thread without text.
2. Independent correctness reviews of the release diff (native; DEM, magic and wide; shepherd,
   workflows and packaging), with fixes on `ship-fix-*` branches.
3. The release workflows, including the publish dry run on pull requests into main.
4. The speed comparison against d352275 and the win counts.
5. The final release check (below). It runs after `speed-xtim` and `magic-parity` are merged.

## Done, on `wp7-release-2.0`

| Commit | What |
|---|---|
| `640df1c` | tests/test_shared_builds.py compares fired lists of shared and unshared DEM plans (Copilot summary finding on 27bff77). |
| `32e5c9e` | benchmarks/xplat/apply_layer.sh: rootfs setup tolerates only tar's Cannot mknod errors, and writes `.complete` only after every layer. compare_dumps.sh fails when diff exits above 1. Tests: tests/test_xplat_scripts.py. Threads 4956420098 and 4956420146. |
| `8470ec8` | Merge of `8cca2e5`: wheels.yml installs and tests the sdist and the pure wheel that publish uploads. |
| `f8b71fc` | Layer loops read an unterminated last line of layers.txt (remaining gap of thread 4956420098). |
| `13155ab` | Merge of `d07b2ca`: tests/test_wide_gap_stats.py (statistics and rounding margin of sdim.wide's gap draws, 27bff77). |
| `548019f` | benchmarks/xplat/aarch64/results.sh: the aarch64 runners take pass or fail from pytest's summary and the fingerprint check line, not proot's exit status (summary of Copilot review 6384589247). |
| `a595a02` | Merge of the release workflow overhaul. publish.yml calls tests.yml and wheels.yml and uploads only after both pass. It runs as a dry run on pull requests into main. Actions are pinned to SHAs, permissions narrowed, wheels built once per push, docs built to their own folder with a pages concurrency group, tomography on main and on PRs into main, and canary.yml added. |
| `97dd014` | Merge of the PyPI release-state check (`.github/scripts/pypi_release_state.py`, decided by sha256), pinned cibuildwheel test requirements, and actionlint and zizmor in the lint job. |
| `4d8b59f` | benchmarks/compare/review: bench_cells.py maps repetition, rotated and unrotated to Spec, and run_cells.sh validates its cells and stops on a failed run (summary of Copilot review 6384673828). Tests: tests/test_review_scripts.py. |

Merge commits `8470ec8` and `13155ab` name the release branch in their messages. They were pushed
before the plain-message rule, and cannot change without a force push, so they stay as they are.

Review results so far:
- DEM, magic, wide: nothing must-fix. Native 3154 passed; numba-only 2976 passed, 178 skipped.
  Fingerprints green in all modes.
- Shepherd, workflows, packaging: one must-fix (`8cca2e5`). Shepherd 1266 passed native, 1168
  numba-only. build and twine check --strict pass. sdist and wheel contents are clean. The version
  is 2.0.0 everywhere.
- Native: in progress.

## Waiting for the batch merge (reviewed by a session that did not write them)

| Branch | Head | What | Review |
|---|---|---|---|
| `ship-fix-lead` | `0d8b463` | review fixes of the lead's own script commits (race log, missing results.sh, deselected-only, compare_dumps non-directory, tar locale and literal names, empty layers.txt, CELLS_CPU); gap tail statistic without censored gaps (Copilot review 6384907866); per-file runners pass a file that holds no tests (tests/test_dem_sampler.py) | passed (independent agent), last commit is the reviewer's own suggested fix |
| `ship-fix-shepherd-packaging` | `9f13898` | push to main decided by version change (hashes) or file names; "## Unreleased" accepted | passed (ship lead) |
| `ship-fix-deps` | `d70908e` | no live pin vulnerable (main's 43 alerts are pillow 12.3.0, the branch has 13.0.0); .github/scripts/audit_pins.py in the lint job (needs network to PyPI and OSV) | passed (ship lead) |
| `ship-fix-dem` | `76d9365` | sdim.wide m to q, N2 bound, lock; shepherd postselection, q in text, decoder cache (payload sha256), README links | first review found the cache must-fix, fixed; re-review in progress |
| `ship-fix-native` | `0f12c20` + follow-ups | subnormal event rate in the packed frame layout (OverflowError); follow-ups: AVX-512 guard with BMI1/BMI2/LZCNT/POPCNT, invalid SDIM_NATIVE_ISA raises on the q > 2 event path, exception-safe flat_generators, DEM sample(-1) message | review of 0f12c20 in progress; follow-ups in progress |

Merge order: ship-fix-lead, ship-fix-shepherd-packaging, ship-fix-deps, ship-fix-dem, ship-fix-native, each with `git merge --no-ff -m "<plain message>"`, then one push without [skip ci].
Expect a conflict-free merge except tests/test_packaging.py (packaging and deps both add tests) and CHANGELOG.md.

## PR #6 review state

- Copilot reviews: 6384097171 (27bff77), 6384405397 (32e5c9e), 6384589247 (8470ec8),
  6384673828 (548019f), 6384907866 (4d8b59f; gap tail bias and empty shards, fixed on ship-fix-lead).
- Thread 4956420098 (aarch64 setup_rootfs.sh): fixed by `32e5c9e` and `f8b71fc`, still open,
  outdated. Resolve once CI on a head that contains `f8b71fc` is green.
- Thread 4956420146 (compare_dumps.sh): resolved.
- The summary findings of reviews 6384589247 and 6384673828 have no threads. Fixed in `548019f` and `4d8b59f`.

## CI

A newer push cancels the runs of the older head (concurrency per ref). On `4d8b59f`: tests push
49969682795, wheels push 49969682796, Publish Python Package dry run (pull_request) 49969686792.
List: `gh api "repos/events555/sdim/actions/runs?branch=wp7-release-2.0&per_page=12"`.

## Speed comparison (in progress, local to this session's container)

Worktrees of d352275 and 27bff77, each with its native extension, run
`benchmarks/compare/run.py --tools sdim --suites stim,xtim,quickqudits` in five rounds. Both builds
run at once on two pinned cores, and the cores swap each round. Only timing steps run: a local
patch skips stats_*, ler and dem_lines, and the per-shot target is 0.25 s. One run of every tool on
the 27bff77 build gives the win counts. Both are repeated on the release head after the speed-xtim
merge. If this session stops, rerun them as described under "How to run the final release check".

## Next steps, in order

1. Merge `ship-fix-native`, `ship-fix-dem` and the next `ship-fix-shepherd-packaging` head, each
   after a session that did not write it has reviewed it. Plain merge messages.
2. Check PR #6 every 30 minutes: reviews (summary bodies too), pulls/6/comments, issues/6/comments,
   pulls/6/ccr/review_threads. Fix each AI finding with a test that fails before the fix.
3. Merge `ship-fix-deps` after its review.
4. Report the speed table and win counts.
5. After `speed-xtim` and `magic-parity` are merged: run the final release check on that head.

## How to run the final release check

On the merged head, from a clean clone:

1. CI: every job of tests, wheels and the Publish Python Package dry run on PR #6 is green
   (`gh api "repos/events555/sdim/actions/runs?head_sha=<sha>"`). The canary does not gate.
2. Local suites, with the native extension and numba-only. Set up with
   `SDIM_REQUIRE_NATIVE=1 uv pip install -e . pytest stim pytest-xdist && uv pip install -e "./shepherd[mwpm]"`,
   then:
   - `python -m pytest -q -n 4`, which includes tests/test_tomography.py, and
     `SDIM_NO_NATIVE=1 python -m pytest -q -n 4`;
   - `cd shepherd && python -m pytest -q` in both modes;
   - `python benchmarks/fingerprints.py --check benchmarks/fingerprints.json --all-modes`.
3. Packaging: run `python -m build`, then `twine check --strict dist/*`. In a clean venv outside the
   checkout, install the wheel and `./shepherd[mwpm]`. Then run `python -I plans/status/ship-smoke.py`
   from that venv. It covers samplers at q = 2, 3 and 65537, sdim.wide at q above 2**31, the T-gate
   example of docs/t-gates.md, and shepherd decoding with and without `MatchingDecoder(fast=True)`.
4. Speed: the comparison above against d352275, interleaved, five rounds, medians. Any regression
   over 5% beyond noise is fixed or explained in the CHANGELOG. Win counts against Stim, xtim and
   QuickQudits from `benchmarks/compare/run.py` with every tool (environments in benchmarks/compare/README.md).
5. No open AI finding on PR #6, and every addressed thread resolved.
