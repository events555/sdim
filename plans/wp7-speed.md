# WP7: speed against stim, xtim and QuickQudits (added 2026-12-11, user)

Starts after task 5.10 is merged into `test`, before the PR to `main`. Source of the gaps:
`benchmarks/COMPARISON.md` on `test`, which uses d for the dimension and L for the distance. This
file uses q for the dimension and d for the distance.

Goal (user, 2026-12-11): sdim beats stim, xtim and QuickQudits at every step of the comparison,
at every q and d each of them supports, first call and warm call alike. The lead keeps a scoreboard
of every cell of COMPARISON.md (won, tied, lost with the factor) and works until every cell is won,
or until a cell is shown to be unwinnable with the reason measured (for example, the decode step
calls the same PyMatching library on both sides, so its best honest result is a tie unless sdim's
own decoder is faster at equal accuracy). No cell is hidden or redefined to win it.

Native code (user, 2026-12-11: "whatever is the fastest"). Hot kernels may move to a compiled
extension. Choice: C++20, the language stim and xtim use, so the same SIMD techniques apply. Bound
with nanobind, built with scikit-build-core, wheels for Linux, macOS (x86_64 and arm64) and Windows
via cibuildwheel in GitHub Actions. Runtime dispatch over AVX-512, AVX2, SSE2 and NEON with a
portable scalar fallback, so one wheel runs everywhere. numba stays as the fallback for every path
the native code does not cover and when the extension is not built, with identical output. The
native kernels must give the same bytes as the numba path, proven with fingerprints at every tested
q. 7.0 sets up the build before any kernel moves. If profiling (7.1) shows a kernel where numba is
already at least as fast, it stays in numba: the rule is the fastest measured, not native for its
own sake.

Notation (user, 2026-12-11): from here on q is the qudit dimension and d the code distance, in plan
text, reports and new docs. Older plan text uses d for the dimension and L for the distance.

Rules, in addition to plans/README.md:
- Scaling requirement holds: no cost in q anywhere, near-linear in circuit size.
- Existing seeded outputs, DEM text, decoder predictions and shepherd ids stay byte-identical,
  proven with fingerprints at q = 2, 3, 5, 7, 65537, 1000003, 2147483629. A new fast path is
  chosen automatically only where it gives the same bytes; otherwise it is opt-in.
- Every claim is a measurement against `benchmarks/compare` with the WP6 fairness rules, single
  thread, median of at least 5 runs with spread.
- The report states plainly where stim, xtim or QuickQudits stay faster.
- Lead at high. Every task gets a fresh review.
- Parallel work (user, 2026-12-11: "start everything fast"). Up to 3 task sessions at once, on
  tasks whose files do not overlap. 7.0, 7.1 and 7.4 start at once. 7.2, 7.3, 7.5 and 7.7 start as
  soon as 7.1 has ordered them and 7.0 has landed for any task that uses native code. 5.10 runs at
  the same time and owns sdim/magic.py, sdim/tableau/MAGIC.md, tests/test_magic*.py and
  examples/magic_state_verification.ipynb until it merges: no WP7 session edits those files
  before then.
- Working with Copilot (user, 2026-12-11: "Work with copilot and have synergy"). Copilot is a
  teammate, not a rival. One branch per task, test-wp7-<N>-<slug>, shared by whoever works on it:
  our sessions and Copilot both push to it, always fetch and merge origin/<branch> before a push,
  never rebase, never force push. Before a session starts or resumes a task, it reads the branch:
  commits from Copilot are kept, reviewed and built on, not redone. Where both sides wrote the same
  thing, the faster or more complete version stays (measured), and the other is removed in a
  commit that says why. A Copilot branch with no commits is an open task: a session may start on
  that same branch. The lead keeps plans/wp7-status.md on the planning branch current (task,
  branch, who is active, state, next step), so the user can point Copilot at the open work.
  Copilot commits may be merged into test; their trailers are removed by the final scrub. Every
  task, whoever wrote it, gets a fresh review before or after merge.

## 7.0 Native build (high)
Add the C++ extension skeleton: scikit-build-core backend in pyproject.toml, nanobind, one trivial
kernel with a numba twin and a byte-equality test, CPU feature dispatch, a CI job that builds and
tests wheels on Linux, macOS and Windows, and a pure-Python install path that still works when no
compiler is present (numba fallback). Install and test time in CI reported. No behaviour change.

## 7.1 Profile (medium)
Profile every step where sdim loses (circuit build, frame compile, frame sample, DEM build, DEM
compile, decoder compile, decode) at q = 2 and q = 3, d = 5, 11, 21. Split each into Python
setup, numba compile, and kernel time. Write the split to benchmarks/PROFILE.md. No code change.
The lead orders 7.2 to 7.5 by the measured payoff.

## 7.2 Circuit construction (high)
Remove per-gate Python overhead in circuit building (a batch append, or a faster add_gate path)
so sdim builds circuits faster than stim, xtim and QuickQudits at every q and d of the WP6 sweep. Output
identical.

## 7.3 Compile and set-up (high)
Cut set-up in the frame sampler compile, DEM compile and decoder compile: numba cache=True or
ahead-of-time compilation where it is safe, and moving Python set-up loops into numba. Report
first call and warm call separately. Target: within a small factor of stim at d = 2.

## 7.4 Batch decoding (medium)
At q = 2, shepherd's pymatching path calls decode_batch on the whole batch instead of once per
shot, and lifts in bulk at every q where the decoder allows it. Predictions identical.

## 7.5 Packed sampling (xhigh, review xhigh)
A frame sampler path that packs shots into machine words: SIMD words of shots with XOR at q = 2,
and bit-sliced residues for small odd q (for example 2 bit planes at q = 3), chosen only where it
pays and only where it gives the same bytes as the existing sampler or is opt-in with its own
fingerprint. Large q keeps the current path. Measure against stim (packed and unpacked output)
and xtim at q = 2, and against the current path at q = 3, 5, 7. The same packing for the DEM
sampler, where sdim already wins, so the lead holds. Target: faster than stim and xtim at every d.

## 7.7 First-call cost (xhigh)
Remove the numba JIT cost from every first call: on-disk cache, a precompiled kernel set, or native
kernels if the user allows them. Import time and first call of every step measured against stim's
and xtim's, which have no JIT.

## 7.8 Remaining cells (high, repeated)
After 7.2 to 7.7, rerun the comparison, take every cell still lost, and open one task per cause,
largest loss first, until the scoreboard is all won or every remaining loss has a measured reason
the user has seen.

## 7.6 Rerun the comparison (medium), last
Rerun benchmarks/compare in full with --quiet-machine and update COMPARISON.md, keeping its
format and honesty rules, and switch its notation to q for the dimension and d for the distance.

## 7.9 Rename the notation in the docs (high, review medium), after 7.6, before the PR
User, 2026-12-11: existing docs switch to q for the qudit dimension and d for the code distance.
Scope: README.md, CHANGELOG entries under Unreleased, sdim/tableau/MAGIC.md and every other .md
in the repository, benchmarks and shepherd READMEs, docstrings and comments in sdim/ and shepherd/,
and the markdown cells of the notebooks in examples/. Every former use of d as the dimension
becomes q (F_d becomes F_q, "mod d" becomes "mod q", d^2 becomes q^2), and every use of L as the
distance becomes d. Where a formula already uses q or d for something else, rename that symbol
first and say so in one line at the top of the file.
Out of scope: public API names, keyword arguments, JSON keys, file formats, results files and
code identifiers. Those keep their names so nothing breaks. Where a doc quotes an API name that
says dimension (for example a parameter named d), the doc keeps the name and says what it is.
Proof of no behaviour change: the diff touches only .md files, docstrings, comments and notebook
markdown cells (a script checks the Python AST of every changed .py file is unchanged apart from
docstrings), both suites pass, and the fingerprint set of the 2026-12-11 review is identical.
A fresh review reads MAGIC.md end to end and checks every renamed formula.

## Task 7.10 Fast decode option (high; user, 2026-12-11: "yeah do the fast decode")

A decoder option, off by default, that gives PyMatching one fault id per edge as stim does, in place
of the 65 ids that keep tie-breaking byte-identical. The default stays byte-identical. Fast-mode
outputs are identical on every platform and get their own fingerprint keys. Show that only ties
change: predictions equal the default where the minimum weight is unique, and logical error rates
agree within statistical error (at least 10^6 shots, several circuits and noise models, d = 3, 5,
11 and 21). Every q, no cost in q. The comparison (7.6) reports the default first and fast mode
beside it.

## Cross-platform rule (user, 2026-12-11: "everything should match")

Every output is identical on Linux, Windows and macOS (arm64 and x86_64), native or numba-only, at
every SIMD level. Rank-1 line probabilities return p exactly, and seeded draws use int64 at every q.
CI checks the fingerprints against one baseline on every platform. A fix that changes Linux output
goes on its own branch with the changed keys listed and a changelog entry.
