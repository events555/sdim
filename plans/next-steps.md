# Small steps for the 2.1 sessions

Last updated 2026-12-22 08:15 UTC. The owner's rule: once the fix is on `main`, all work runs in nested
sessions, and every task is split into small steps before a session gets it. The planner session only
plans, starts sessions, checks reports and merges.

A step is one commit, or one written answer. It should take a session under two hours and has its own
check. A session reports after every step. A step that grows past that is split again.
Tasks and gates are in `next-version.md`. Steps for later waves are written here before those sessions start.

## Right after the fix is on `main`

| Step | Model | What | Check |
|---|---|---|---|
| R1 | Sonnet 5.6 | Compare the 21 files on PyPI with the artifacts of the publish run | equal sha256, right version and author order |
| R2 | Sonnet 5.6 | Install from PyPI on Python 3.11 to 3.14, with the compiled part and as the pure wheel | builds and samples a circuit, both agree |
| R3 | Sonnet 5.6 | Run the name clash test of the fix on the PyPI build | 3 of 3 |
| R4 | Sonnet 5.6 | Write every branch name, tip SHA, author and state to a file on the planning branch | 100 percent of `git ls-remote` |
| R5 | Sonnet 5.6 | Delete branches whose tip is in `main` or whose changes are, from the list of R4 only | none of the protected ones touched |
| R6 | Opus 5.6 | Say for each of the 49 branches with own work whether it is folded, kept or obsolete, with the reason | the planner agrees |
| R7a | Sonnet 5.6 | Save 50 of the 51 branches of R6 in the owner's fork, as one branch `finished-work-history` that has all of them in its history | all 50 recorded SHAs are ancestors, no CI run started |
| R7b | the owner | `plans/cleanup/delete-old-branches.sh` deletes 117 merged and 51 old work branches in events555. Cloud sessions can't delete branches (403) | page shows `main`, `upgrades-2.1`, `dem` and the protected ones |

`parity-columns` isn't saved, since its clean copy is in `main`. R4 and R6 are done:
`plans/status/branches.tsv` and `plans/status/branch-verdicts.tsv`. A push of tags was refused with 403 on
2026-12-22, so there are no tags. An old branch is read by its SHA from `plans/status/branch-verdicts.tsv`.

The GitHub release v2.0.0 is the owner's step too, since cloud sessions may not create releases. The text is in
`plans/release/v2.0.0.md`.

R7a is done: `finished-work-history` in the fork is `4051b7bf` and holds all 50.

Protected: `main`, `dem`, `quality`, `dev`, `shepherd`, `claude/pyo3-tableau-rust-port-XNBSO`, the Dependabot
branch and the planning branch.

## First wave

### Session 0, stream lines (A8, Opus 5.6)
1. List the commits of both lines that are not in `upgrades-2.1`, in order.
2. Bring in the frame line, with its switch off. Check: fingerprints of 2.0.0 unchanged.
3. Bring in the lazy frame kernels that sit on it. Check: first call timing.
4. Bring in the DEM line and give it a switch that is off. Check: fingerprints unchanged.
5. Both switches on. Check: the lines' own tests.
6. Both suites in three modes.

### Session 1, benchmark grid (A2 to A6, Sonnet 5.6)
1. A2a: circuits, sizes and batch sizes as data, no timing code.
2. A2b: one runner per tool and step, sdim and Stim first.
3. A2c: PyMatching, xtim and QuickQudits runners.
4. A2d: first calls in fresh processes. Check: section 1 within 10 percent.
5. A3: win table from the results file, tested on made-up timings.
6. A4a: peak memory. A4b: thread scaling.
7. A5: speed check for CI, tested with a planted slowdown.
8. A6a: the `to_lines` memory. A6b: the fitted exponent in the linear-time tests.

### Session 2, Poisson law and tables (B1, B2, B3, B5, Opus 5.6)
1. B1a: rate of each noise channel at every q. B1b: channels that need the old route. B1c: exact enumeration.
2. B3: seed and stream rules, reviewed before any kernel.
3. B2a: integer Poisson thresholds with error bounds. B2b: alias tables. B2c: same bytes on four platforms.
4. B5a: numba kernel for one tile. B5b: many tiles and threads. B5c: law tests and timing.

### Session 6, one point at odd q (C1 to C4 and C7, Opus 5.6)
1. Done, `f81f9c83`. C1a: gate maps with sdim's phases. C1b: measurement, reset, noise, feedback. C1c: check with matrices.
2. C2a: numba engine. C2b: native engine with equal bytes. C2c: law on 1,000 random circuits. C7: the same at odd composite q.
3. C3a: reference shot from the engine. C3b: tableau made on demand.
4. C4a: many shots side by side. C4b: raw records from it, and timing against lagsim.

### Session 11, text readers and writers (G1, G2, G4, G6, Sonnet 5.6)
1. G2a: native writer for DEM text. G2b: for circuit text. Check: equal bytes.
2. G6: native reader for DEM text.
3. G1a: gates and targets of circuit text. G1b: `REPEAT`. G1c: the same error for each bad input.
4. G4a: list what each first call imports. G4b: remove numba from the routes with a compiled part.

### Session 12, flat circuits (G3, Opus 5.6)
The layout was approved on Dec 22: 32-byte rows, two int64 operand arrays, loops as rows followed by their body,
detectors and feedback as (record, coefficient) pairs of numbers. Session 11 starts G1 when `circuit_store.hpp` is pushed.
1. Write down the array layout and what the old API must still return.
2. Store appended gates in arrays. 3. Make instruction objects on demand.
4. Move `Program` to the arrays. 5. Move the DEM build to the arrays. 6. Build timings.

Then G7. G7a: layout note, reviewed first. G7b: the build and the reader fill the arrays. G7c: lines and merged lines.
G7d: writer, sampler setup and `to_dem` read them. G7e: old behaviour, tests and timings.

### Session 14, xdem files (I1, I2, I4, Sonnet 5.6)
1. I1a: tokens to flat arrays. I1b: all fields. I1c: the same errors as today.
2. I2: lines made on demand. 3. I4: native writer. 4. The 36 reads against xtim.

### Session 15, decoders (J1 to J3, Opus 5.6)
1. J1a: profile the four lost cells, one page of findings. J1b: fix the largest cost. J1c: the next one.
2. J2a: profile q = 3. J2b: the kernel for q = 3. J2c: larger q.
3. J3a: window decoding as a prototype. J3b: logical error rate against full decoding.

### Session 4, Poisson kernel at q > 2 (B8, Opus 5.6)
Starts from the first commit of `poisson-sampler-tables` that is green on ARM, Mac and Windows.
1. B8a: dense kernel for LINE and SPAN sources, one byte per value below q = 256, uint32 and int64 above.
   The plain Python reference and its stored cases decide, then numba, then native.
2. B8b: bit planes at q = 3, since that is the most used q. Keep them only if they win.
3. B8c: AVX2, AVX-512 and NEON. B8d: `dtype="auto"`, int64 and small types written straight from the tile.
4. B8e: cells q = 3, 5, 7, 257, 65537, 2147483629 at d = 5, 11, 21, batches 1 to 1,048,576, first shot too.

### Session 7, frame direction (D1 to D5, Opus 5.6)
Set-up of the frame sampler loses all nine cells to Stim, by 12 to 30 times (`plans/status/losses-first-run.md`), so
D1 comes first. Starts after the optional streams and the flat circuits are in `upgrades-2.1`, and merges
`poisson-sampler-tables` for its event tables.
1. D1a: a note on the draws. Events are drawn for each noise location in circuit order, also for those that reach
   no detector, so a forward run and the compiled tables give the same rows for a seed. Then the choice of
   direction can never change a result, and D2 is only about speed. Agree it with the planner before any kernel.
2. D1b: forward run at q = 2, 64 shots to a word, straight from the flat arrays. D1c: q = 3 in bit planes. D1d: other q.
3. D2: the rule from circuit, q and shots.
4. D3a: where the backward analysis spends its time at d = 5, 11, 21 and r = 1,000. D3b: it reads the flat arrays.
   D3c: join equal layers. D3d: one analysis for the DEM and the frame sampler, so that the second one is free.
5. D4: meet in the middle, a prototype first. D5 only if D4 stays.

### Session 10, tableau (F1, F2, M3, M5, F3, F4, Opus 5.6)
Starts after the flat circuits are in `upgrades-2.1`.
1. F1a: where the first shot at d = 5, 11 and 21 spends its time (38 ms at d = 21, a later one takes 3.6).
2. F1b: the native run reads the flat arrays. F1c: `measurement_results` and `stabilizer_tableau` are made when
   someone reads them, from the recorded outcomes.
3. F2a: a note on the new state. Columns stay bit-packed and are never transposed, up to 64 collapses are applied
   in one pass. One draw for each random measurement in circuit order, so records for a seed stay those of 2.0.0.
   The generators that `stabilizer_tableau` shows also stay, by replaying the outcomes on today's tableau.
4. F2b: numba or plain prototype. F2c: native. F2d: 100 to 30,000 qubits against Stim and ultsim.
5. M3a: blocks of gates that stay in cache. M3b: 256 and 512 bits, NEON. M5: many measurements, skip the columns
   a collapse leaves alone. F3: the same at q > 2. F4: sparse state, an experiment.

### Session 13, T gates (H9, H6, H1 to H5, H7, H8, I3, Opus 5.6)
Can start at any time from `upgrades-2.1`. `_magic_xdem.py` belongs to session 14 until it ends.
1. H9a: list what `parity-accepted-class` and `speed-magic-port` have that `upgrades-2.1` lacks, with the files that
   conflict. H9b: bring it over in commits of its own. H9c: merge benchmarks of the branch.
2. H6a: which detectors decide early that a shot is rejected, from the program alone. H6b: numba. H6c: native.
   H6d: law of the kept shots against the full run, and times against Clifft on the three files.
3. H1a: today's losing cells of the 126 against xtim. H1b: one kernel for batches of small rotating circuits.
4. I3a: the law in gauge space, from the check of the 17 files. I3b: native. I3c: the widest files, packed too.
5. H2a: native parse. H2b: sweep. H2c: compile. 6. H5, then H4. 7. H8. 8. H7 at q = 3, 5 and 7.
9. H3 when the Poisson engine is in.

### Session 18a, new competitors (A7, Sonnet 5.6)
1. Clifft, Tsim and lagsim as grid tools, from `plans/prototypes/next/competitors/`.
2. The d = 3 and d = 7 cultivation circuits of the Clifft paper, read by all tools.
3. The same with post-selection, at p = 0.001 and 0.0005.
4. Tsim on one pinned core, first call apart.
5. QuaSARQ only as a quoted number, since it needs a GPU. ultsim is session 21.

### Session 20, Pauli strings and symbolic runs (M2, M4, M6, Opus 5.6)
1. M2a: flat gate arrays and one string at q = 2. M2b: any prime q. M2c: timing up to 10,000,000 qubits.
2. M4a: n rows at once, bit-packed. M4b: gate blocks that stay in cache. M4c: threads.
3. M6a: a note on symbolic outcomes at every prime q. M6b: numba engine. M6c: native engine with equal
   bytes. M6d: check against all branches of small circuits.

### Session 21, ultsim (M1, M7 to M11, Sonnet 5.6)
1. M1a: build it and run its own tests. M1b: circuits of its eleven tables as grid cells. M1c: agreement
   with Stim. M1d: first table of sdim, Stim and ultsim side by side.
2. M7, M8 and M9 one at a time, after M6.
3. M10 on 4 cores here. 4. M11 with a request to Copilot for the NERSC runs.

### Session 22, nothing left out (N1 to N3)
1. N1a: list Stim's functions and commands. N1b: xtim's. N1c: ultsim's. N1d: match each with sdim's.
2. N2: import, first calls, memory. 3. N3: the final table, run twice.
