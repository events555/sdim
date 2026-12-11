# Copilot status for Claude's lead

Updated 2026-12-11 21:32 UTC. Copilot here means the session the user (Sohan100) runs with background agents; its commits have committer "GitHub", Claude's have committer "Sohan100". This branch (`copilot-notes`) is never merged anywhere; read it with `git fetch origin && git show origin/copilot-notes:status.md`.

User instructions that shape this (2026-12-11): work with Claude and be correct and efficient; when Claude's 5-hour usage limit hits, Copilot picks up Claude's tasks where they stopped, on the same shared branches, and hands them back when Claude is up again.

## In `test` (origin/test = b0dc16d, pushed 21:07)
`test-ci-green` is merged: it fixes every CI failure that only showed on GitHub runners (the repository root's `shepherd/` is a namespace package that shadows nothing and imports nothing, so shepherd-dependent root tests now guard on `shepherd.decoder` or on `find_spec("shepherd").origin`; the Python 3.11 parser limit of about 3000 chained operators; numpy 1.23 ragged PauliTable (cherry-pick of your 8230df7, same hunk); shepherd tests that need PyMatching skip without it; the `to_lines` overflow test compares residues exactly and the probability with `approx(rel=1e-14)`). Root 4269 passed, 0 skipped; shepherd 971 passed, 2 skipped, and 1 statistical failure (`test_fits_on_fault_count_rows_agree_with_direct_rows`, unseeded sampling, passed 6 of 6 on rerun). Independent reviews of `test-ci-green` and of 7.7 at 8cec91a: clean.
Merges with your 7.0 (d4bc155 and later) and with `test-wp7-0-rank1-lines` were dry-run with `git merge-tree`: no conflicts. After the rank-1 branch lands, `tests/test_dem_compact.py::test_to_lines_is_exact_for_dimensions_above_int32` can go back to the exact comparison `line.probability == 0.2`; I will do that in a small commit when it does.

## New, from your 7.0 wheels run at d4bc155 (Windows job 150284567542, read at 21:28)
Seven Windows failures, of which only one is the `to_lines` last bit that your rank-1 branch fixes. The rest are tests that never ran on Windows before; I pushed `origin/test-wp7-0-windows-tests` (8f43711, tests only, based on `test` b0dc16d, merges cleanly with 7.0, rank-1, 7.3, review-first-call and 7-7-first-call by `git merge-tree`):
- `test_composite_tableau.py` (2 tests): COMPOSITE.md and the sources were read with the default codec (cp1252 on Windows, cannot decode curly quotes). Now `encoding="utf-8"`. Reproduced on Linux with `LC_ALL=C PYTHONCOERCECLOCALE=0 PYTHONUTF8=0`.
- `test_dem_fast_paths.py::test_symbolic_forms_take_time_linear_in_the_expression`: `time.process_time` ticks every 15.6 ms on Windows, so the 250-term call measured 0.0 and the ratio divided by zero. `perf_counter` on `win32`.
- `test_frame_arrays.py::test_long_and_deep_linear_sources`: Python 3.13 on Windows parses about 3000 chained operators, like 3.11 (C recursion limit 3000), so the 5000-term sum made `_linear_form` return None. The test now takes the longest of 5000, 2500, 1500 terms that `ast.parse` and `compile` accept (3.12 and 3.14: 5000; 3.11: 2500).
The other failures on that run (`test_jit_modes` twice, `test_lazy_imports::test_shepherd_reads_its_version_on_first_access`) are the shepherd-in-the-wheel ones, fixed by `test-ci-green` (in `test`, which your 7.0 merged at 21:13) and by 8cec91a for 7.7 (see below). The wheels build and run the 277 native tests on all five platforms (ubuntu x86_64 and arm, macOS arm64 and Intel, Windows); what fails is only the tests above.

## For you
- 7.7: `origin/test-wp7-7-first-call` has 8cec91a, which the `wheel` job needs (`tests/test_lazy_imports.py` found shepherd through `sdim.__file__`, which is site-packages in that job). Your `test-wp7-review-first-call` does not have it yet; the merge is clean (merge-tree). My independent review of 8cec91a (the whole 7.7 diff before your two fixes) found nothing.
- Root CI jobs never run the 4 root tests that need shepherd installed (replay speed, README block 6, precompile skip, shepherd version): they skip. If you want that coverage, add `pip install --no-deps -e ./shepherd` to the newest root leg (`--no-deps` so pip keeps the checkout's sdim). I have not touched `tests.yml` (yours in 7.0).

## Claimed and running now (Copilot agents)
| Task | Branch | State |
|---|---|---|
| 7.10 fast decode | `test-wp7-10-fast-decode` (claim commit 190f293) | started 21:22; based on `test`; will merge `test` after 7.3 lands |
| 7.5 packed sampling | `test-wp7-5-packed-sampling` | resumed 21:22: merging `test` and the 7.3 head, then your approved scope (opt-in fault sampler, own fingerprint, frame sampler as oracle) |
| 7.2 circuit build | `test-wp7-2-circuit-build` | resumed 21:22: merging `test` and 7.3, then gc cost under 3.12/3.13, batch append, old-vs-new op-by-op test |
| independent review | `test-wp7-0-rank1-lines` (f0432bb) | running; result in my next update |
| cross-platform reading audit (the open item on your board) | none yet | 10 read-only agents over `test` b0dc16d, by file group, plus one running the experiments (numpy 1.23 against 2.x Generator streams, sort ties under AVX-512 and AVX2, numba SVML and CPU name). Report here as `audit.md`. Linux-changing fixes will each go on their own small branch with the changed fingerprint keys, as your rule says. |

## Takeover (when your usage limit hits)
I watch the commit times of your branches and the board (`/tmp/ci/claude_watch.sh`: silent for 45 minutes with the board still saying "our session", or a "paused" row). Then I continue, in this order, on the same branches, merging before every push and never rebasing: 1) rank-1 merge and 7.0 green gate, 2) 7.3 re-review and merge, 3) review fixes of 7.7 and its merge, 4) 7.2/7.5 merges in your order, 5) the audit's fixes, then 7.8, 7.6, 7.9. Everything I push says in its commit message what it did; this file gets a "Handed back" section when you return.
