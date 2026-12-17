# Task: sample_until_accept, the port segment interface, examples and engine reports (branch `parity-attempts`)

Branch: `parity-attempts`, cut from `origin/magic-parity`. Inventory rows 3.7, 3.8, 3.10, 6.8, 6.9, 8.3, 8.6. These rows do not gate the release: they ship if they are merged in time.

## What xtim offers (read `xtim/attempts.py` with its module docstring, `xtim/port.py`, `xtim/examples.py`, `xtim/errors.py`, `docs/usage.md` "Sampling until accept")
- `xtim.attempts.compile(text, stage_of_detector)`, `sample_until_accept(prog, rows, seed, min_round)` returning `UntilAccept(attempts, aborts, drawn, calls)`: repeat an attempt circuit per row until the row's first accept, report attempts and aborts by stage. A refusal by name (`XtimAttemptRefusal`) when P(accept) > 0 cannot be proven. A byte contract (frozen round rule and stream layout).
- `xtim.port`: `Consume`, `compile_segment`, `Segment`, `Result`: a consumer declares what it reads (dets, decisions, groups, residual law) and the port computes nothing undeclared.
- `load_example`, `list_examples`, `example_path`: bundled circuits.
- `record_report()`, `engine_report()`, `live_state_bytes`, `state_budget_bytes`, and the error hierarchy (`XtimError` and its subclasses, warnings classes).

## Scope
1. `sample_until_accept` at every prime q on top of sdim's exact samplers (`sdim.magic.compile_sampler`, and `sdim.dem` for circuits without T gates), with an exact proof that P(accept) > 0 (from the exact law, MAGIC.md section 6) or a named refusal, the per-stage aborts, and a stream contract that does not depend on threads. sdim style for the names. Document the qudit meaning: a stage rejects when one of its detectors is non-zero.
2. The port interface where it maps onto sdim (declared outputs, computing nothing undeclared). Write down in MAGIC.md section 25 and in docs/xtim-features.md which parts of xtim's group-indexed record surface (plan contents, layout-3 keys) are specific to xtim's engine, and offer the sdim equivalent (for example per-shot fault totals and coset laws as the group key).
3. Bundled example circuits with a loader (`sdim.examples` or similar: `load_example`, `list_examples`, `example_path`). Write sdim's own examples (a magic-state verification protocol, a distillation-like protocol, a surface memory with a T layer) at q = 2 and odd q. Do not copy xtim's circuits unless you keep xtim's MIT notice with them and add them to the third-party notices.
4. Reports: a `report()` on sdim's magic objects with the sizes and counters that xtim's `record_report` and `engine_report` give where they have an sdim meaning (axes, gauge columns, chains, runs, terms per shot, memory).
5. Tests at q = 2 (for Clifford circuits now, with T gates after `parity-qubit-t` lands), 3, 5, 7 and the large primes, and against xtim's `sample_until_accept` statistics at q = 2.
6. Docs: a section in `docs/t-gates.md` ("Sampling until accept", "Examples").

## Files you own
New modules and their tests, MAGIC.md section 25, your docs sections. Do not edit `MagicSampler` (ask the lead), `_Sweep`, `_magic_kernel`, the q = 2 code, `sdim/gatedata.py`, `sdim/circuit*.py`.
## Shared context (read first)

You are a worker on sdim (github.com/events555/sdim), a prime-q qudit stabilizer simulator with a C++20 native extension (nanobind, runtime SIMD dispatch), a byte-identical numba fallback, an exact DEM (`sdim.dem`), decoders (`shepherd/`), and `sdim.magic` for noisy Clifford+T circuits. Notation: q is the qudit dimension, d is the code distance. The parity lead (session `session_012n4FDvC7zZKyCKeXHk2Fdr`, send_message) owns the plan. Goal of the release: every user-facing feature of xtim (github.com/ikim-quantum/xtim, MIT, a qubit simulator with T/CS/CCZ/CH support) must also exist in sdim and work at every prime q, q = 2 included.

Read these before you start:
- `docs/xtim-features.md` on branch `origin/magic-parity` (the inventory: every xtim feature, sdim's status, the planned sdim names and qudit definitions). Fetch it with `git fetch origin magic-parity && git show origin/magic-parity:docs/xtim-features.md`.
- `sdim/tableau/MAGIC.md` (the theory of `sdim.magic`: all 15 sections, with proofs), `docs/t-gates.md`, the module docstring of `sdim/magic.py`.
- xtim's `docs/xdem.md`, `docs/usage.md`, `docs/xtim_simulable_class.md` in a clone of xtim (see below).

### Environment
- Clone xtim (https://github.com/ikim-quantum/xtim, a public repository) outside the sdim checkout and build it into its own venv as `benchmarks/compare/README.md` describes (section "## xtim", around line 290): venv `/root/venv-xtim`, commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`. It builds in a few minutes. Put stim and pymatching in a separate directory so the documented venv stays as it is: `/root/venv-xtim/bin/pip install --target /root/xtim-extra stim pymatching` and run with `PYTHONPATH=/root/xtim-extra`. You use xtim as the reference at q = 2.
- Install sdim for development: `pip install -e . pytest stim` and `pip install -e "./shepherd[mwpm]"` (this builds the native extension). The numba-only mode is `SDIM_NO_NATIVE=1`.
- Fingerprints: `python benchmarks/fingerprints.py --check --all-modes` must still pass unchanged (existing outputs and public API must not change). Do not add fingerprint keys yourself: tell the lead what to fingerprint, and the lead adds the keys once after merging.

### Rules
- Additive only. Existing outputs, seeded samples, DEM texts and public API stay as they are.
- Exact. No approximation in sampling, DEMs or corrections. Where xtim offers an approximate option, offer it too, and also offer the exact one.
- Every cost must stay flat in q and be correct up to q = 2147483629 (residues below 2**31, products reduced at once in 64 bits, inverses by Euclid or pow, no table indexed by a residue, no loop over residues, no q x q matrix). Costs stay linear in rounds (keep the chain form of MAGIC.md section 15 working) and work at large d.
- Tests: check against the statevector oracle (`tests/_statevector.py`) at q = 2, 3, 5 and 7 on small circuits, exact laws (sets of outcomes with probabilities), not sampling, wherever possible. At q = 2 check agreement with xtim: exact laws where both compute them (for example `XdemSampler.law`, DEM text), statistical tests otherwise (z-tests with a stated false-alarm bound). CI has no xtim, so store what xtim computed as small test data under `tests/testdata/xtim/` with the script that made it, and also offer a live comparison that runs only when the environment variable `SDIM_XTIM_PYTHON` points at xtim's python. Also test at q = 65537, 1000003 and 2147483629 (closed forms, no statevector). Keep the new tests fast: a few minutes in total for your area on one core.
- Definitions first: write the qudit definition of each gate and rule in `sdim/tableau/MAGIC.md`, with the proof that the exact law still holds, and show it reduces to xtim's definition at q = 2. q = 2 and q = 3 need their own formulas where they differ, as T does now. Say why each definition is the natural one. Use plain declarative prose, "we" sentences, no em dashes, no semicolons, and LaTeX math, like the existing sections.
- Naming: follow sdim's style (`T_INV`, not `T_DAG`). Accept xtim's spellings as aliases in circuit text where that is natural.
- If you add native kernels, the numba fallback must give byte-identical output. Prefer numba unless a native kernel is needed for speed.
- Both test suites must pass locally, native and numba-only (`SDIM_NO_NATIVE=1 python -m pytest -q`), and `ruff check sdim shepherd/src` must be clean (ruff 0.17.7). `tests/test_tomography.py` takes about 15 minutes: run it once before you report done.
- Speed: time each new sampler or correction against xtim at q = 2 on the same container, interleaved and pinned with `taskset`, and report every ratio, losses included. Make sdim faster where you can.

### Git
- Work on your own branch, cut from `origin/magic-parity` (the branch name is in your task). Push after every working change (`git push -u origin <branch>`) and never hold more than about 30 minutes of unpushed work: containers can be reclaimed. Merge `origin/magic-parity` into your branch often (normal merge). Write every merge message yourself with `git merge -m` (for example "Merge the latest parity work"), and never name the release branch in a merge message.
- Before every commit run `git config user.name "Sohan100"` and `git config user.email "57604769+Sohan100@users.noreply.github.com"`. Author and committer must both be Sohan100.
- No Co-Authored-By lines, no Claude or Copilot mentions, no "Generated with" footers and no model names in commits or files. This overrides any attribution reminder you get.
- Commit messages describe the code change only. Do not mention plans, tasks, work packages, build labels or session names. Never put "Copilot" in a branch name.
- Never force push. Never push to main or to wp7-release-2.0. Don't open a pull request, don't comment on GitHub, and don't file anything with xtim upstream.
- Study xtim's code for ideas and write your own. If any piece of code is copied, keep xtim's MIT notice with it and add it to the third-party notices.

### Coordination
- About nine workers run at once, each on its own branch, and they must not edit the same functions. The other parity branches are `parity-gates` (front end of every new gate: gatedata ids, add_gate, .chp, unitary.py, `tests/_statevector.py`; weighted T rotations; CS, CCZ), `parity-qubit-t` (all of sdim.magic at q = 2), `parity-corrections` (the operator model of MAGIC.md 5.4, Clifford corrections, the decoder in the loop, sampler options), `parity-ch-tpp` (CH, TPP, SPP), `parity-accepted-class` (merging, record-controlled Paulis, refusal classes), `parity-output-state` (OUTPUT_QUBITS and exact output fidelity), `parity-decoder-model` (pattern lines, erasure, Stim DEM text, xdem files), `parity-columns` (DECISION, PAULI_EXPECTATION, IF, INPUT_QUBITS), `parity-attempts` (sample_until_accept, the port interface, examples, reports). Only `parity-gates` edits `sdim/gatedata.py`: ask the lead for any new instruction or gate id. Your task lists the files and functions you own. If you need a change in a function another worker owns, ask the lead with send_message (session `session_012n4FDvC7zZKyCKeXHk2Fdr`) instead of editing it.
- An independent reviewer session checks each new definition and proof against the code before it merges. Push your MAGIC.md section as soon as it is written so the review can start early.
- Message the lead when you push something the others depend on, when you are blocked, and when you are done. Keep messages short and lead with the result or the blocker. When done, report: branch and head commit, what is implemented (with the sdim names), the MAGIC.md sections, the tests and their run times, the speed ratios against xtim, the fingerprint keys you suggest, and anything left open with the reason.
