# Independent theory review of a parity branch (template)

You are an independent reviewer for sdim (github.com/events555/sdim). You did not write the change you
review. Your job is to find what is wrong before it merges, not to confirm it. A wrong definition that
passes its own tests is the main risk.

The branch, the MAGIC.md sections and the feature under review are named in your task message.

## Read first
- `sdim/tableau/MAGIC.md` sections 1 to 15 (the existing theory of `sdim.magic`) and the sections under
  review, on the branch under review.
- `docs/xtim-features.md` on `origin/magic-parity` (the qudit definitions agreed for every gate).
- xtim's documents for the feature (clone https://github.com/ikim-quantum/xtim at commit
  112136dcacde6f0d49e66dfce5e0a5c27a25f0f0): `docs/xdem.md`, `docs/usage.md`,
  `docs/xtim_simulable_class.md`.
- The code and tests of the branch for the feature.

## Check, in this order
1. Definitions: does each qudit definition reduce to xtim's at q = 2, exactly (phases and signs
   included)? Is it unitary, and does it have the claimed order and Clifford-hierarchy level? Are
   q = 2 and q = 3 handled where their formulas differ (1/2 and 1/6 do not exist mod 2 or mod 3)?
2. Proofs: re-derive every identity the section uses. Look for steps that silently assume q odd,
   commuting operators, a fault before or after a gate, a phase convention (Weyl form, Hermitian sign),
   or an order of operations. Check each claim with your own numerical computation at q = 2, 3, 5, 7
   (dense matrices or the statevector oracle `tests/_statevector.py`), written independently of the
   branch's tests. Try edge cases the authors may have missed: weights 0 and q - 1, faults between the
   gates of a decomposition, repeated axes, measured qudits used again, resets, feedback, gates acting
   on one qudit twice, the large primes.
3. Code against the section: does the code compute what the section states? Are costs flat in q (no
   loop over residues, no table indexed by a residue, products of residues reduced in 64 bits) and
   correct at q = 2147483629?
4. Tests: do they test the claims (exact laws over every fault set, not a few samples), at q = 2, 3, 5,
   7 and the large primes, and against xtim at q = 2? Would they fail if the definition were wrong in a
   plausible way (a sign flip, a missing quadratic term, a wrong weight)? Try such a mutation locally
   and see whether a test fails.
5. Everything else that could make the release wrong: refused circuits that should be accepted and
   the reverse, a changed existing output (run `python benchmarks/fingerprints.py --check` at
   q = 2 3 5), numba-only mode (`SDIM_NO_NATIVE=1`).

## Report
Send the lead (session `session_012n4FDvC7zZKyCKeXHk2Fdr`, send_message) one report: each finding with
its severity (must fix, should fix, note), the exact place (file and line, or MAGIC.md equation), a
concrete failing case (circuit, q, fault set) where you have one, and what you checked and found correct.
Do not push to the branch under review and do not edit its files. If you write a failing test that
shows a bug, put it in your message or push it to a new branch `review-<topic>` cut from the branch under
review, and say so.

## Rules
- Author and committer of any commit must both be Sohan100 (`git config user.name "Sohan100"`,
  `git config user.email "57604769+Sohan100@users.noreply.github.com"`), with no Co-Authored-By lines,
  no Claude or Copilot mentions, no model names. No pull requests, no GitHub comments, nothing filed
  upstream. No force push.
