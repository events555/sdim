# Parity lead status

Last updated 2026-12-18 05:40 UTC by the parity lead (session_012n4FDvC7zZKyCKeXHk2Fdr).

Goal: every xtim 4.4.0 feature in sdim at every prime q, q = 2 included. The inventory is
`docs/xtim-features.md` on branch `magic-parity`. Rows that gate the release are listed below.

## Done (on `magic-parity`)

| Commit | What |
|---|---|
| 2370b4a | `docs/xtim-features.md`: the inventory (about 75 rows, status before the work, sdim names, qudit definitions) |
| bef08e2 | `sdim/stim_io.py`: Stim circuit text in (`from_stim`, `read_stim`) and out (`to_stim`) at q = 2, subset at odd q. Rows 1.12 to 1.19. Tests `tests/test_stim_io.py` (exact DEM laws against Stim) |
| e0f7b3a | `sdim/_magic_tools.py`: `scale_noise`, `without_noise`, `postselected_logical_error_rate`. Rows 2.3, 8.1, 8.2. Tests `tests/test_magic_tools.py`. Not yet exported from `sdim.magic` (done at integration) |
| 7c27ab4 | Merge of the release branch at a595a02 |
| 8c9dfa6 | `python -m sdim detect` / `analyze_errors` (`sdim/__main__.py`): Stim's 01, b8, dets, r8 at q = 2 byte for byte, residues at q > 2, xtim's exit codes. Rows 9.1 to 9.3 (cutoff and erasure flags wait for parity-decoder-model). Tests `tests/test_cli.py` |
| f92e10a | `tests/_xtim.py`: runs xtim in its venv (SDIM_XTIM_PYTHON, SDIM_XTIM_PATH) for live q = 2 comparisons |
| 7ce294c | Merge of parity-gates' front end (851bf56): gate ids CS 25, CS_INV 26, CCZ 27, CH 28, TPP 29, TPP_INV 30, SPP 31, SPP_INV 32, FEEDBACK 33; T at q = 2; .chp, unitary.py, Cirq, statevector oracle. Fingerprints at q = 2, 3, 5 unchanged |
| 8728c45 | stim_io: CCZ as one gate, xtim gates and feedback written back to Stim text |
| 2240ba2 | Merge of the release branch at de217c5 (full suite: 6600 passed, 37 skipped) |
| 7b26df4 | Merge of parity-accepted-class's kernel ops f91a9ac (DIAG 1000, FEEDBACK_X/Z 1001/1002) and parity-gates up to c1e0017 (OUTPUT_QUBITS 34, DECISION 35, MAGIC.md 16.1 to 16.3, large-prime and xtim law tests). Magic suites 764 passed, fingerprints q = 2, 3, 5 unchanged |
| 6093fb2 | stim_io reads and writes OUTPUT_QUBITS and DECISION as sdim annotations |
| ee01a915 | Batches 4 and 5: parity-qubit-t eda96cb, parity-columns-2 ac3d8bf (decisions, expectations, IF, carried states), parity-corrections c18c802, parity-accepted-class 448db9b (feedback at q = 2), parity-output-state 5dcba2e, parity-decoder-model e90c3fb, parity-ch-tpp ed53dc5 rows, lead-fixes (outside review). Glue: section 24 names exported lazily (PEP 562), xdem kernel through the shared cache, operator model refuses feedback by name. Native 7668 passed and numba-only 7209 passed with 3 failures, all fixed in the push and re-run; fingerprints q = 2, 3, 5 equal |
| beb58fe | Batch 3: parity-corrections bce3946 (operator model, none/r2b/optimal, MagicLoop, sampler options), parity-decoder-model 1f95ba6 (line forms, Stim DEM text, DemWithReject, xdem reader and writer), lead-fixes (outside review fixes), lead-cli (analyze_errors flags), attempts review fixes. Native 7469 passed, numba-only 7010 passed, fingerprints equal |
| 34f43df | Batch 2: parity-qubit-t 7bb37b0 (DIAG/FEEDBACK at q = 2), parity-output-state 92edd16 (output fidelity), parity-accepted-class 0185ff0 (merging, feedback at odd q, class-key fix), glue: the merge pass passes mul_a/mul_inv to the q = 2 sweep, test sweeps forward the merge flag. Native 7095 passed, numba-only 6636 passed |
| 288f548 | Batch 1: parity-ch-tpp 9546e8c (CH, TPP, SPP), parity-attempts 72cf4a8 (attempts, port, examples, reports), parity-gates cacbfc2 (weighted-axis value tests, xtim timing benchmark), from_stim reads TPP/SPP as sdim gates. Native 6930 passed, numba-only 6471 passed, fingerprints q = 2, 3, 5 equal |
| 46024c2 | Merge of parity-qubit-t through 2c22d1d: sdim.magic at q = 2 (MAGIC.md 19), wording fixes (prime instead of odd prime), tests/_xtim.py takes SDIM_XTIM_PATH under python -I, sdim.magic exports postselected_logical_error_rate, scale_noise, without_noise, PostselectedLER, and Circuit.without_noise. Native 6691 passed before the kernel-cache fix, then the affected suites native 484 and numba-only 352 passed; fingerprints q = 2, 3, 5: 750 equal |
| 61f5b4e | Merge of the release head f0a38c3 (native code changed; extension rebuilt). Native full suite 6737 passed, 40 skipped; SDIM_NO_NATIVE=1 6278 passed, 499 skipped; fingerprints q = 2, 3, 5: 750 equal |
| b015e64 | Merge of parity-gates 3e95d74 (weighted rotations: axis_sign holds a signed weight residue, qxdem v3 `T^<w>`, CS, CS_INV, CCZ decompositions) and 2d4dc13 (CH, TPP, TPP_INV, SPP, SPP_INV decompositions, now owned by parity-ch-tpp). Magic suites 861 passed, fingerprints q = 2, 3, 5 unchanged |

xtim reference build: `/root/venv-xtim` (4.4.0, commit 112136d), stim and pymatching in `/root/xtim-extra`
(`PYTHONPATH=/root/xtim-extra`). Build steps: `benchmarks/compare/README.md`, section "xtim".

## Workers

Briefs: `plans/briefs/<branch>.md` on this branch. Each worker branches from `magic-parity` (the first
three from the release branch) and pushes after every working change.

| Branch | Session | Rows | Gating |
|---|---|---|---|
| parity-gates | session_012n4FDurt7fJNwGYtv3GdCR | front end of every new gate (gatedata ids, add_gate, .chp, unitary.py, statevector oracle), weighted T rotations, CS, CS_INV, CCZ: 1.1 (front end), 1.2, 1.3, 1.6 (front end) | yes |
| parity-qubit-t | session_012n4FDurou4bAksjFR6XJDP | all of sdim.magic at q = 2: 1.1, 3.1, 6.1 (model), 7.2 at q = 2 | yes |
| parity-corrections | session_012n4FDv3mwcddhektunX4vs | operator model MAGIC.md 5.4, corrections "optimal" and "r2b", decoder loop, sampler options: 3.2 to 3.4, 6.6 to 6.10, 7.3 to 7.8 | yes |
| parity-ch-tpp | session_012n4FDwxevXr9o98qvxKfKZ | CH, TPP, TPP_INV, SPP, SPP_INV: 1.4, 1.5, 1.6, 5.8 | yes |
| parity-accepted-class | session_012n4FDyeScEv9Nm3RvBBEWs | merging, record-controlled Paulis, refusal classes: 1.7, 5.7, 8.4 to 8.6 | yes |
| parity-output-state | session_012n4FDwCCjdHrB4NqutwBJ2 | OUTPUT_QUBITS, exact output fidelity, output-state helpers, extract_frame: 1.8, 2.6, 3.5, 4.1 to 4.4 | yes |
| parity-decoder-model | session_012n4FDxx7DvhDdc1k5EJ3Cd | pattern lines with clifford_cutoff, erasure, Stim DEM text, DemWithReject, canonical form, xdem files at q = 2: 5.1, 5.3 to 5.5, 6.1 to 6.5 | yes |
| parity-columns-2 (never merge parity-columns: its commits are not authored as Sohan100) | session_012n4FDy2KU6wGnisPfmwbhc | DECISION, PAULI_EXPECTATION, IF, INPUT_QUBITS, carried states: 1.9 to 1.11, 3.6, 3.9, 5.6 | no |
| parity-attempts | session_012n4FDv1WmZ1MD4mYtFUk1R | sample_until_accept, port interface, examples, reports: 3.7, 3.8, 3.10, 8.3 | no |
| (lead) | session_012n4FDvC7zZKyCKeXHk2Fdr | Stim text (done), analysis tools (done), CLI 9.1 to 9.3, integration, docs, fingerprints, speed, final merge | 9.x no |

Reviewers: one independent session per new gate theory before its branch merges.

| Review | Session | Branch, section | State |
|---|---|---|---|
| q = 2 T | session_012n4FDydjh8CugJ5u66k7QP | parity-qubit-t, MAGIC.md 19 | no must-fix; 2 should-fix and test gaps fixed in 65d72d0; re-check of items 1 to 5 and 19.13 running |
| decoder line forms | session_012n4FDyDbPUYRdqJ7jYBhRh | parity-decoder-model, MAGIC.md 21, 23 | 21: all 15 items fixed (re-checked). 23: must-fix in the reader fixed in b5f2749; re-check and writer review running |
| CS/CCZ, weights | session_012n4FDvGDJVyji9VMov17bo | MAGIC.md 16.1 to 16.3 | no must-fix; test gap and notes fixed in parity-gates ccdf7e1 |
| CH/TPP/SPP | session_012n4FDwi1rz1c1mkbjhyMeJ | parity-ch-tpp, MAGIC.md 16.4 to 16.6 | no must-fix; notes done in 9546e8c; from_stim now emits native TPP/SPP (lead) |
| Clifford corrections | session_012n4FDwM7XDy5eDtFKJekPB | parity-corrections, MAGIC.md 20, 5.4 | must-fix: r2b scores at q = 2 differ from xtim (operator model drops stabilizer faults; tested fix given); 3 should-fix. Forwarded |
| merging, feedback | session_012n4FDyAyP26ABpWL3q4TSL | parity-accepted-class, MAGIC.md 17, 18 | no wrong law; 3 should-fix (Pauli tables tested by unit faults only, record/RESET label entries untested, refusal names an irrelevant pair). Forwarded |
| output fidelity | session_012n4FDxDAohsFstPyuVPA7M | parity-output-state, MAGIC.md 22 | odd q right; must-fix: q = 2 ran odd-q formulas (now implemented in e01e2ff); 3 should-fix. Re-check running |
| decisions, expectations, IF | session_012n4FDxe6FbGy9AiHHQN8Rq | parity-columns-2, MAGIC.md 24 | 2 must-fix (q = 3 decision reference when a fault removes a coin; b_g terms untested), 2 should-fix. Forwarded |
| sampling until accept | lead | parity-attempts, MAGIC.md 25 | read by the lead: no findings |

## Gating rows

1.1 to 1.8, 2.6, 3.1 to 3.5, 4.1 to 4.4, 5.1, 5.3, 5.4, 5.5, 5.7, 5.8, 6.1 to 6.10, 7.1 to 7.8, 8.4 to 8.6.
Row 6.11 (GPU) is out of this release. Every other row ships if it is merged in time.

## In progress

- Batch 6 under test (local merge-b6, 5f31503d, on ee01a915): parity-columns-2 2ecdcc4 (DecisionSampler hook),
  parity-output-state 91f09bf (decisions in OutputShots, row 3.5 has), parity-decoder-model dfd7381
  (threads on XdemModel, row 6.5 has; its kernel version taken), parity-corrections fd50fd1 (row 7.7 has),
  lead-fixes 0f83e974 (rows 6.8 and 7.7 notes). Both suites past 50% with no failure.
- Batch 7 assembled on lead-fixes ca032417: compile_sampler(p_factor=) (row 3.1 now has), MAGIC.md sections
  in order and stale t-gates.md text fixed, parity-gates 347e8c3 (feedback timings), parity-qubit-t d0e1763
  (single-word q = 2 solve, rows hash identical, fingerprints all modes equal on the worker).
- Feature table: every gating row has. Non-gating partials: 1.9 and 1.10 (random q = 2 decisions and
  expectations on a T axis refused by name), 5.2 (decompose_errors). 6.11 (GPU) not in 2.0.0.
- Still open: parity-corrections adds record-controlled Paulis to the operator model (rm15rep and
  miniature_oracle against xtim); parity-ch-tpp fills the fingerprint keys of the later features (added
  once at the end, equal across modes); parity-attempts brings CHANGELOG and README in line (parity-docs);
  parity-gates reruns the full xtim comparison at ca032417 (about 1.5 h).
- Then: both suites with tomography, fingerprints --check --all-modes, CI green on magic-parity, the ship
  lead's review, merge into the release branch.

## Next steps, in order

1. (done) Front end merged and forwarded to the dependent workers.
2. When `parity-gates` pushes weights: merge it into `magic-parity`, tell `parity-qubit-t`.
3. Start a reviewer for each theory section as it is pushed.
4. Merge each reviewed branch into `magic-parity`, gating rows first. Export the tools from `sdim.magic`.
5. Fingerprint keys for the new features, docs, CHANGELOG, speed against xtim, both suites, tomography.
6. Merge `magic-parity` into the release branch; tell the ship lead.

## Open questions

None.

## How to check

On `magic-parity`: `python -m pytest -q tests/test_stim_io.py tests/test_magic_tools.py` and
`python benchmarks/fingerprints.py --check --all-modes` (existing keys unchanged).
