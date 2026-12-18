# Ship lead status

Last updated 2026-12-18 06:06 UTC. Release branch head: `beca853`, CI fully green (tests, wheels, canary, publish dry run). PR actions are on hold by the owner's request: no new PR, no merge of #6, no push to main, and #6 stays open.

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

## Batch merge (pushed 07:28 UTC as `de217c5`)

CI on `4d8b59f` was green everywhere, including the publish dry run 49969686792. Then these merged
with plain messages, each reviewed by a session that did not write it:

| Merge | Branch head | What |
|---|---|---|
| `8a211c4` | ship-fix-lead `0d8b463` | runner and script fixes from the independent review; gap tail statistic without censored gaps and empty-shard handling (Copilot review 6384907866) |
| `1747825` | ship-fix-shepherd-packaging `9f13898` | push to main decided by version change (hashes) or file names; "## Unreleased" accepted |
| `5fdc693` | ship-fix-deps `d70908e` | no live pin vulnerable (main's 43 alerts are pillow 12.3.0, the branch has 13.0.0); `.github/scripts/audit_pins.py` in the lint job |
| `de217c5` | ship-fix-dem `190b409` | sdim.wide (MUL error, negative shots, lock, N1 and N2 above full mixing, pauli_probs once); shepherd (postselection entries, q in text, decoder cache payload sha256, README links) |

## Since the batch merge

| Commit | What |
|---|---|
| `d114c85` | Merge of ship-fix-native `255e188`: packed frame layout for event rates below about 7.3e-304; isa_supported requires every feature a kernel is compiled for; invalid SDIM_NATIVE_ISA raises on the q > 2 event path; exception-safe flat_generators; DetectorErrorModel.sample(-1) message. Reviewed twice by an independent agent. |
| `c8f7395` | windows/install.sh stops without the native wheel; r5_final.py keeps cells without a result of the new build (threads 4958869464, 4958869557). CI on it failed for reasons from the merges, fixed below. |
| `32f34f0` | CI fixes: -P in the flat_generators allocation test (installed-wheel jobs imported the checkout); test_bump_version.py skips on Windows and without bash or git; the qworker race test skips off Linux or without GNU timeout. |
| `5f41a6a` | Merge of ship-fix-lead `054c02b` (review nits: WINEROOT in the Windows script tests, fast cells in r5_final). |
| `f0a38c3` | test_merges_many_equal_lines at q = 5 used p = 1.0, above the p channel's full mixing value 0.8, so both builds raised and nothing merged (Copilot review 6387438041). Now 0.8, with asserts that both builds succeed and merge; the error case is its own test. |

Local runs on `f0a38c3` before the push: sdim native 6429 passed, numba-only 5971 passed, without git on PATH 6423 passed; shepherd native 1286, numba-only 1188. No failures.

Rule since the CI failure: no [skip ci] on branches that merge into the release branch, or run the pure and no-git modes locally before the merge.

## Speed comparison (d352275 against 27bff77)

Five interleaved rounds, both builds at once on two pinned cores, cores swapped each round, timing steps
only (a local patch skips stats_*, ler and dem_lines), per-shot target 0.25 s, 4-core cloud container.

- 725 cells. Median over cells of the per-cell median ratio new/old: 0.999.
- Every suite and step has a median ratio between 0.978 and 1.015. Frame sampling 1.005 (Stim cells),
  1.006 (xtim), 1.009 (QuickQudits); DEM sampling 0.990, 1.015, 0.998.
- 19 cells slower by more than 5% in every round, 20 faster. The worst slow ones are the first circuit
  of a job list (Stim unrotated-L3 build, decoder_compile and decode at 1.5 to 1.8x, spread 1.0 to 3.0x),
  which looked like process start-up noise. A recheck of those 16 circuits in 7 more interleaved rounds
  (121 cells) found no cell slower in every round, and the first-pass outliers came in below 1.03.
  Verdict: no regression over 5% beyond noise, so no CHANGELOG entry is needed.

Provisional default warm wins of 27bff77 on this machine (not the recorded protocol): Stim 144/192
(the published t31 summary recounts to 153/192; the difference is in dem_compile and decoder_compile,
where the A/B shows no slowdown), xtim 124/228 (published 124/228), QuickQudits 128/128 (published 128/128; its noisy cells at q >= 65537 are refused for memory, as published).
All of this is repeated on the release head after the speed-xtim merge.

## In progress

Landing order (planner): `magic-parity` into `wp7-release-2.0` first, then `speed-xtim`; `parity-xdem-speed`
(decoder model, xdem sampler and reader against xtim) after `magic-parity`, before or after `speed-xtim`,
whichever is ready first. Each needs the ship lead's review and merge.

Independent review of `magic-parity` f0a38c3..5f31503d, report-only, failing tests pushed to their own branches for the parity lead:

| Session | Branch | Area |
|---|---|---|
| session_012n4FDxsC3E8g5zHkrbbSF2 | `review-magic-sampling` | magic.py; sampling, law, operator, decision, expectation, qubit, gate, loop, feedback modules; unitary.py, gatedata.py; MAGIC.md proofs; statevector checks at q = 2, 3, 5, 7 |
| session_012n4FDycMbdxx6vvq2f3rmG | `review-magic-xdem` | xdem, lines, output, merge, reject, correct, branches modules; dem.py changes; tests/testdata/xtim; fingerprints unchanged |
| session_012n4FDvF3Mf853jQ52AcZGh | `review-magic-io` | __main__, stim_io, port, reports, attempts, circuit, circuit_io, examples; shepherd changes; docs, README, CHANGELOG; packaging |

Waiting for: the three reports (each finding goes to the parity lead), then the parity lead's final head
(it already merged `beca853` into its batch). The merge check on that head: review of the commits after
5f31503d, sdim and shepherd suites with the extension, with SDIM_NO_NATIVE=1 and without git on PATH,
tomography in both modes, `fingerprints.py --check --all-modes`, and green CI on the branch. Then a
merge into `wp7-release-2.0` with a plain message, and CI on the release head.

Done: the speed comparison and recheck for 27bff77 (no regression), the win counts on this machine.

## PR #6 review state

- Copilot reviews: 6384097171 (27bff77), 6384405397 (32e5c9e), 6384589247 (8470ec8),
  6384673828 (548019f), 6384907866 (4d8b59f; gap tail bias and empty shards, fixed on ship-fix-lead).
- All four threads are resolved: 4956420098, 4956420146, 4958869464, 4958869557.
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

1. Review the `ship-fix-native` follow-ups (a session that did not write them), then merge with a plain message.
2. Check PR #6 every 30 minutes: reviews (summary bodies too), pulls/6/comments, issues/6/comments,
   pulls/6/ccr/review_threads. Fix each AI finding with a test that fails before the fix.
3. Watch CI and the publish dry run on `de217c5`.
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
