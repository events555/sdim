# Parity lead status

Last updated 2026-12-17 13:25 UTC by the parity lead (session_012n4FDvC7zZKyCKeXHk2Fdr).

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
| q = 2 T | session_012n4FDydjh8CugJ5u66k7QP | parity-qubit-t, MAGIC.md 19 | reported 13:19: no must-fix; should-fix: line readings depend on the form at q = 2 (offsets not reduced mod coins), 2^r first-order enumeration; test gaps (5 surviving mutations), 4 MAGIC.md wording fixes. Forwarded; failing cases go to branch review-qubit-t |
| decoder line forms | session_012n4FDyDbPUYRdqJ7jYBhRh | parity-decoder-model, MAGIC.md 21, then 23 | 21: 15 items fixed by the worker, re-check running. 23 reported 13:19: must-fix (xdem reader skips xtim's rank[img or kappa] check, returns a law that is not the file's), 6 should-fix (x field not an operator, writer missing, to_model needs q = 2, extended-file lines refused, tagged lines refused, non-canonical spellings), 6 notes. Forwarded |
| CS/CCZ, weights | session_012n4FDvGDJVyji9VMov17bo | magic-parity, MAGIC.md 16.1 to 16.3 | reported 13:13: no must-fix; should-fix: noiseless values of weighted axes not compared with the statevector (test gap, circuits given); 5 notes. Forwarded to parity-gates (new branch parity-gates-2) |
| CH/TPP/SPP | session_012n4FDwi1rz1c1mkbjhyMeJ | parity-ch-tpp 407891f, MAGIC.md 16.4 to 16.6 | running (13:12) |
| Clifford corrections | session_012n4FDwM7XDy5eDtFKJekPB | parity-corrections, MAGIC.md 20, 5.4 | running |
| merging, feedback | session_012n4FDyAyP26ABpWL3q4TSL | parity-accepted-class, MAGIC.md 17 and 18 (pushed f6262c7) | running |
| output fidelity | session_012n4FDxDAohsFstPyuVPA7M | parity-output-state, MAGIC.md 22 | running (13:23) |
| decisions, expectations, IF | session_012n4FDxe6FbGy9AiHHQN8Rq | parity-columns-2, MAGIC.md 24 | running (13:02) |
| sampling until accept | lead | parity-attempts, MAGIC.md 25 | read by the lead: no findings |

## Gating rows

1.1 to 1.8, 2.6, 3.1 to 3.5, 4.1 to 4.4, 5.1, 5.3, 5.4, 5.5, 5.7, 5.8, 6.1 to 6.10, 7.1 to 7.8, 8.4 to 8.6.
Row 6.11 (GPU) is out of this release. Every other row ships if it is merged in time.

## In progress

Usage-limit pauses: 04:20 to 07:20 and 07:55 to 12:20 UTC. Every session was resumed at 12:57. No work was
lost.

- Lead: q = 2 integration on local branch merge-qubit: 03d3691 (merge of parity-qubit-t de86979, MAGIC.md
  conflict kept 16 then 19), 694d041 (prime instead of odd prime in docstrings, README, t-gates.md), fcad5b0
  (tests/_xtim.py: SDIM_XTIM_PATH on sys.path, python -I ignored PYTHONPATH), 90c8b62, 8a7804f (tools exported
  from sdim.magic, Circuit.without_noise). Native full suite 6691 passed, 40 skipped, 1 failed
  (test_jit_modes: sdim.dem._odd_term_flips is an uncached kernel). Numba-only magic suites 939 passed.
  Fingerprints q = 2, 3, 5: 750 equal. Live xtim comparisons 23 passed. Waiting for the kernel fix from
  parity-qubit-t, then push to magic-parity.
- Release head c8f7395 CI still red; parity-gates merged it (49e745a), so parity-gates is not merged past
  87bd7bf. Its follow-ups go on parity-gates-2 cut from magic-parity.
- parity-gates: review test gap and notes, then benchmarks/xtim_compare.py (speed against xtim at q = 2,
  interleaved, taskset).
- parity-qubit-t: kernel cache fix, then the section 19 review items, then feedback/DIAG at q = 2.
- parity-decoder-model: section 23 review items. parity-corrections: shepherd NoiseModel reads SPP/TPP/CCZ
  qudits from params. parity-ch-tpp: docs, speed. parity-accepted-class: xtim verdict data at q = 2, full runs.
  parity-output-state: export names, q = 2 after integration. parity-columns-2: DECISION params, sampler speed.
  parity-attempts: full runs.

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
