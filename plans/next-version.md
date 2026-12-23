# After 2.0.0: win every comparison

Last updated 2026-12-22 08:45 UTC. q is the qudit dimension, d the code distance, r the rounds.

PR #6 was merged on 2026-12-22 at 07:09 UTC as `90e319de`. Its publish run was cancelled, because numba can
give two saved kernels the same helper names and one then returns wrong values. The fix is `1f34522a`, and
2.0.0 is published from it. This page is the checklist for 2.1. All of its work runs in nested sessions, in
the small steps of `next-steps.md`. No session starts before 2.0.0 is on PyPI and checked. Correctness gates and commit rules are those of `plans/release-2.0.md`,
and the short form that goes into every brief is at the end of this page.

- `[O]` runs on Opus 5.6 (`claude-opus-5-6`), for theory, design, kernels and reviews.
- `[S]` runs on Sonnet 5.6 (`claude-sonnet-5-6`), for bounded work with a clear test.
- No other model is used.

## 1. Where 2.0.0 stands

Measured on 2026-12-22 on one core of a 4-core Xeon at 2.1 GHz, with the compiled build of the release
code, Stim 1.16.0, PyMatching 2.4.0 and xtim 4.4.0. Rotated surface code, depolarizing noise at
p = 0.001 and r = d, unless a row says otherwise. Setup is in ms, sampling and decoding in ns per shot.

| Step | sdim | Stim or PyMatching | xtim | Result today |
|---|---:|---:|---:|---|
| Build, d = 21 | 19.3 | 28.8 | 72.4 | wins |
| Build, d = 5, r = 1,000 | 127 | 96 | 151 | loses to Stim |
| Build, d = 3, r = 5,000 | 429 | 229 | 344 | loses to both |
| Build, repetition d = 9 | 0.41 | 0.25 | 0.39 | loses to both |
| DEM, d = 21 | 84 | 729 | 325 | wins |
| Stim text with `REPEAT` to DEM, d = 5, r = 1,000 | 1,822 | 6.3 | not run | loses by 290 times |
| Frame setup, d = 21 | 21.7 | 1.1 | 497 | loses to Stim, in every cell |
| Frame sampling, d = 11, default / packed | 480 / 333 | 4,542 | 472 | default loses to xtim |
| Frame sampling, repetition d = 81, default / packed | 1,609 / 891 | 31,340 | 1,232 | default loses to xtim |
| DEM sampler setup, d = 21 | 28.2 | 25.9 | 66.3 | loses to Stim |
| DEM sampler setup, repetition d = 81 | 7.2 | 2.1 | 4.6 | loses to both |
| DEM sampling, d = 11, default / packed | 457 / 219 | 5,007 | 264 | default loses to xtim |
| DEM sampling, d = 11, biased noise, default / packed | 1,209 / 660 | 4,755 | 351 | loses to xtim |
| DEM sampling, d = 11, 1,024 shots a call | 397 | not run | 238 | loses to xtim |
| Decoder setup, repetition d = 9 | 0.26 | 0.22 | none | loses |
| Decoding, d = 21 | 46,050 | 53,480 | none | wins |
| Decoding, d = 5, r = 1,000 | 183,800 | 141,300 | none | loses |
| Decoding, d = 3, r = 5,000 | 286,400 | 170,000 | none | loses |
| Decoding, d = 11, biased noise | 11,950 | 7,783 | none | loses |
| Decoding, d = 11, p = 0.01 | 157,000 | 149,400 | none | loses |
| One tableau shot, d = 21, fresh / warm | 64.7 / 10.2 | 5.0 | not run | loses |
| One tableau shot, q = 3, d = 21 | 162 to 188 | cannot | cannot | slow |
| Raw records, q = 3, d = 11 | 10,680 | cannot | cannot | 12 times our own detector sampling |
| Decoding, q = 3, d = 11 | 122,500 | cannot | cannot | 39 times our q = 2 |

Copilot's runs on one EPYC 7713 core, on `c60e6555`, cover the parts this grid does not.

| Comparison | Won | What is lost |
|---|---:|---|
| Non-Clifford sampling against xtim | 114/126 | small rotating circuits |
| Non-Clifford parse, compile and DEM text against xtim | 17/136 | almost everything |
| xdem files against xtim | 19/54 | reads (2 of 36), sampling of the widest file (1.85 times) |
| QuickQudits | 128/128 | nothing (measured on `03e3835f`) |

### Competitors that are new to us

These are the authors' own numbers. Our own first runs are below the table, ultsim included.

| Tool | What it claims | What it means for sdim |
|---|---|---|
| ultsim, [arXiv 2612.28715](https://arxiv.org/abs/2612.28715) | 15 times faster than Stim at measuring all of 10,000 qubits on a laptop, 386 times at 100,000 qubits on 120 threads. No noise | Beating Stim's tableau is no longer enough at q = 2 (F tasks) |
| Clifft 0.15, [arXiv 2604.27058](https://arxiv.org/abs/2604.27058) | 10.4M shots/s on d = 3 cultivation, 135k shots/s on d = 5, one core | Target for exact T-gate sampling (H tasks) |
| Tsim 1.1, [QuEra blog](https://bloqade.quera.com/blog/introducing-tsim-1-0-0/) | 903k shots/s on end-to-end d = 5 cultivation against 178k for Stim's Clifford stand-in | Lower active width and shared states (H tasks) |
| QuaSARQ, [arXiv 2603.14641](https://arxiv.org/abs/2603.14641) | up to 105 times faster than Stim on an RTX 4090 | GPU only (item in section 6) |
| lagsim 0.1, [GitHub](https://github.com/shaupthh/lagsim) | time linear in qubits, gates and measurements at odd prime q. No numbers given | Same idea as the C tasks |

We ran Clifft 0.15.0, Tsim 1.1.0 and lagsim 0.1.0 on 2026-12-22 on the machine above, with the scripts in
`plans/prototypes/next/competitors/`. Clifft, lagsim and sdim were pinned to one core. Each number is a median of
five runs of 400,000 shots for Clifft and sdim. The circuits are the three in `tests/testdata/xtim/xdem`.

| Microseconds per shot | sdim | Clifft | Result |
|---|---:|---:|---|
| `cultivation_d5`, every shot | 0.743 | 2.187 | wins by 2.9 times |
| `color5_cultivation`, every shot | 0.700 | 1.035 | wins by 1.5 times |
| `ch_cultivation`, every shot | 0.002 | 0.035 | wins |
| `cultivation_d5`, post-selected | 0.836 | 0.147 | **loses by 5.7 times** |
| `color5_cultivation`, post-selected | 0.808 | 0.125 | **loses by 6.5 times** |
| `ch_cultivation`, post-selected | 0.008 | 0.015 | wins |
| Read and compile, `cultivation_d5`, ms | 30.1 | 76.5 | wins |
| Read and compile, `ch_cultivation`, ms | 2.3 | 0.6 | **loses** |

- sdim is slower with post-selection than without it, so it does not stop a rejected shot early. H6 fixes
  that and moves to the front of the H tasks.
- Tsim takes about 2.0 microseconds per shot on `cultivation_d5` on all four cores. It wasn't pinned, so this
  is no fair row yet. It cannot read `CH`.
- lagsim against sdim on noiseless qudit surface codes, one shot: 143 ms against 1.2 ms at d = 11, and
  893 against 179 ms at d = 21, q = 3. For 1,000 shots at d = 21 it is 1,173 against 302 ms. lagsim is pure
  Python, so the C tasks aim at our own prototype (0.14 ms) and not at lagsim.
- The laws agree. sdim and Clifft match in all 8 outcomes of `ch_cultivation` at 6,000,000 shots each, and
  sdim and lagsim match on 12 random circuits at q = 3 and 5 (chi squared 2,369 on 2,454).

**ultsim, first round.** Commit `bd94cf3b` of its repository, built here on 2026-12-22 on the owner's OK.
Its own tests pass, without the Qiskit ones. Noiseless circuits, q = 2, one core each, median in ms. sdim
uses `sample_measurements`, for one shot with `method="tableau"`. "First" is sdim's first call on a circuit,
and its later calls reuse work, which ultsim's do not. The outputs were not compared yet (M1c).

| Circuit | One shot: sdim first / again | Stim | ultsim | 1,000 shots: sdim first / again | Stim | ultsim |
|---|---:|---:|---:|---:|---:|---:|
| surface d = 5 | 0.95 / 0.040 | 0.061 | 0.022 | 36.7 / 0.89 | 0.56 | 0.12 |
| surface d = 11 | 5.3 / 0.28 | 0.70 | 0.24 | 21.1 / 10.3 | 11.2 | 0.66 |
| surface d = 21 | 38.2 / 3.6 | 5.7 | 1.9 | 154 / 45.2 | 53.9 | 4.6 |
| repetition d = 100, r = 10 | 4.1 / 0.081 | 0.17 | 0.070 | 23.1 / 4.2 | 4.1 | 0.36 |
| repetition d = 1,000, r = 10 | 42.1 / 2.3 | 2.9 | 1.6 | 192 / 47.6 | 67.9 | 3.8 |
| random, 100 qubits, 20n gates | 0.95 / 0.24 | 0.21 | 0.14 | 11.8 / 0.43 | 0.74 | 0.31 |
| random, 1,000 qubits | 48.5 / 49.2 | 29.5 | 13.7 | 63.3 / 5.6 | 37.9 | 23.2 |
| random, 3,000 qubits | 837 / 807 | 539 | 194 | 771 / 895 | 448 | 142 |
| scrambled, 300 qubits, 200n gates | 17.7 / 10.1 | 5.0 | 3.7 | 34.8 / 2.8 | 10.5 | 4.3 |
| scrambled, 1,000 qubits | 225 / 245 | 42.8 | 36.0 | 307 / 18.7 | 67.5 | 39.9 |

- sdim loses all ten one-shot rows to ultsim, by 1.2 to 6.8 times on repeated calls and by 3.5 to 59 times on
  first ones. First calls matter as much as the kernel here (F1).
- 100,000 shots, ms: surface d = 5, 10.5 against 13.8 for ultsim. d = 11, 173 against 106. d = 21, 948 against
  764. repetition d = 100, 43 against 81, and d = 1,000, 570 against 1,094. sdim's output is packed and
  ultsim's is not, so M7 repeats this with equal output.
- For 1,000 noiseless shots the symbolic run (M6) is the big step. It is 7 to 16 times faster than our
  repeated calls on the surface codes.

## 2. The six structural changes

Small speedups are finished. Two days of them moved the frame setup by 10 percent. These six change
the cost itself. Every one keeps the law exact.

**2.1 Poisson event sampling (B).** Today each mechanism draws its own shots, with skips. Instead, draw
how many hits a whole block of mechanisms has in a tile of shots, then draw which mechanism and which
shot each hit lands on. A mechanism that adds a uniform element of a line with probability p has exactly
the law of a Poisson number of such hits with rate -ln(1 - p). At q = 2 a flip of probability p is a
Poisson number of flips with rate -ln(1 - 2p)/2. Equal symptoms add their rates, hits are independent,
and the cost does not depend on how many different probabilities there are. A prototype measured at equal
batches of 262,144 shots (ns per shot, packed):

| Circuit | Prototype | sdim DEM | xtim DEM | sdim frame | xtim frame |
|---|---:|---:|---:|---:|---:|
| d = 5 | 5.2 | 16.0 | 26.6 | 33.8 | 47.9 |
| d = 11 | 83.6 | 213 | 282 | 322 | 486 |
| d = 11, p = 0.01 | 565 | 1,857 | 2,202 | 2,766 | 3,780 |
| d = 21 | 864 | 1,710 | 2,523 | 2,440 | 4,721 |
| repetition d = 81 | 244 | 705 | 860 | 855 | 1,245 |

That is 2.0 to 3.3 times faster than sdim's DEM sampler and 2.9 to 5.1 times faster than xtim's. The
detection rates agree with the exact law (chi squared per degree of freedom 0.96 to 1.17). The prototype
is `plans/prototypes/next/poisson_tile.cpp`.

**2.2 One point instead of a tableau at odd q (C).** At odd prime q a stabilizer state behaves like a
random point of a classical phase space with 2n coordinates. A gate moves the point with one or two
additions, and a measurement reads one coordinate and redraws its partner. A whole measurement record
then costs one step per gate, for any q, with feedback and noise included. This is known theory (Gross
2006, and lagsim uses it). A prototype gave the same law as sdim on 24 random circuits at q = 3 and 5,
and every detector was zero on noiseless surface codes.

| One full shot, d = 21 | Prototype | sdim's tableau |
|---|---:|---:|
| q = 3 | 0.144 ms | 162 to 188 ms |
| q = 65537 | 0.141 ms | 233 to 261 ms |

It does not work at q = 2, where the F tasks are needed. Prototypes: `odd_q_point.cpp`,
`odd_q_point_law.py` and `odd_q_point_time.py` in `plans/prototypes/next/`.

**2.3 Loops stay folded (E).** Stim reads a circuit with `REPEAT 1000000` in 0.05 ms and gives its error
model in 6.3 ms. sdim unrolls it. We keep the loop from the text to the decoder, find the round from
which the backward sweep repeats itself, and reuse that round. Then we go past Stim and sample folded
too, since Stim unrolls to sample. Tables hold one period, and a hit draws the round and the index in it.

**2.4 Forwards for few shots, backwards for many (D).** sdim analyses the circuit backwards before the
first shot, which costs 21.7 ms at d = 21. Stim runs forwards at once. A forward run in 64-shot words
wins below about 300 shots, and the backward tables win above. The choice depends only on the circuit,
q and the number of shots, never on earlier calls, so the same call gives the same rows everywhere.

**2.5 Meet in the middle (D).** Cut the circuit into time segments, use backward tables inside a segment
and carry the frame forwards between segments. Dense circuits that are not error correction have long
responses, and this keeps them short. It is an experiment and stays only if it wins.

**2.6 No Python per instruction (G, H, I).** Reading, building, compiling, xdem files and circuits with
T gates still spend their time in Python objects. Native readers fill flat arrays, and Python objects
are made only when someone looks at them.

## 3. Targets for 2.1

"Wins" means the median of five runs is at least 3 percent faster, in both run orders.

| Step | Target |
|---|---|
| Every step, every cell, against Stim, PyMatching, xtim and QuickQudits | wins, first call counted separately |
| Frame setup, d = 21 | under 1.0 ms |
| DEM and frame sampling | at least 2 times faster than xtim, default and packed output |
| DEM sampling, 1,024 shots a call, d = 11 | under 120 ns per shot |
| `REPEAT` text to DEM, d = 5, any number of rounds | under 5 ms |
| Sampling d = 5 with 1,000,000 rounds | memory for tables under 10 MB |
| One tableau shot at q = 2, d = 21 | under 2.5 ms, fresh |
| One shot at odd q, d = 21 | under 0.3 ms |
| Raw records at q = 3, d = 11 | under 1,500 ns per shot |
| Decoding | wins at every r, bias and p of the grid |
| Decoding at q = 3, d = 11 | under 12,000 ns per shot |
| xdem reads, and non-Clifford parse, compile and DEM text | wins every file |

Every target also has to hold with cost that does not grow with q.

**The rule for 2.1, set by the owner on 2026-12-22: beat Stim, xtim and ultsim everywhere.** The win table
has a row for every operation of the three tools that sdim has too, at every size, on one thread and on all
threads, first calls and memory included. 2.1 is ready when no row is lost on Linux x86. A row that is still
lost is a task. If one can't be won, it goes to the owner with the number and the reason, and is never left
out of the table. ultsim is timed by us on the same machine, and its paper is only a guide to sizes.

| Operation | Stim | xtim | ultsim | Tasks |
|---|---|---|---|---|
| Read and write circuit text, build, compile | yes | yes | reads Stim circuits | G1 to G4, H2 |
| Detector error model, folded and flat | yes | yes | no | D3, E2, E3, G6 |
| Detector sampling, frame and DEM, default and packed | yes | yes | no | B, D, E4 |
| Raw measurement records, noisy | yes | yes | no | C4, D6 |
| Raw measurement records, noiseless | yes | yes | yes | M7 |
| One shot, surface and repetition code | yes | no | yes | F1, F2, M3 |
| Random circuit, every qubit measured, shallow and scrambled | yes | no | yes | F2, M5 |
| Stim's random circuits with measurements in every layer | yes | no | yes | M5 |
| 1,000 measurements on a large state | yes | no | yes | M5 |
| Gates alone on the full state | yes | no | yes | M3 |
| One Pauli string through a circuit | yes | no | yes | M2 |
| Many chosen Pauli strings, or all generators | builds the tableau | no | yes | M4 |
| All outcome branches in one run | flows only | no | yes | M6 |
| Detectors found without annotations | through flows | no | yes | M8 |
| Expectation values without measuring | yes | no | yes | M9 |
| T gates, xdem files, post-selection | no | yes | no | H, I |
| Decoder setup and decoding (PyMatching) | none | none | none | J |
| Error search, regions, flows, diagrams | yes | in part | no | L2, N1 |
| Threads, memory, import time | one thread | one thread | threads | L1, L9, M10, N2 |

The lost cells of the first grid run, by cause, are in `plans/status/losses-first-run.md`. That run replaces section 1.

## 4. The checklist

State on 2026-12-23 at 00:28 UTC, 100 tasks.

- 25 finished, ticked below. Some of them wait on their branch for the merge.
- 19 written, with last checks or a missed gate open. B2, B5, B8, B12, D1, D2, D3, G1, G4, H1 to H8, I3, J5.
- 56 left, H10 is new. G8 and K1 are under way, A7 has a first round of numbers.

Every task has an id, a model, what it delivers, and the gate that closes it. "Law" as a gate means the
exact tests of section 7.

### A. Base branch and measurements

- [x] A1 `[O, planner]` Cut `upgrades-2.1` from `main` and fold in every upgrade branch that leaves the
      sampler streams alone (section 5). Gate: both suites.
- [x] A8 `[O]` Fold in the frame and DEM chain streams, each behind a switch that is off. The frame line
      turns its stream on by default today, and the DEM line has no switch. Gate: with the switches off,
      every fingerprint of 2.0.0 is unchanged. With them on, the lines' own tests pass.
- [x] A2 `[S]` One grid script for every step: build, read, DEM, setup, sampling, decoding, one shot,
      with `REPEAT` kept, batches of 1, 64, 1,024, 65,536 and 1,048,576 shots, and first calls apart.
      Gate: it reproduces section 1 within 10 percent.
- [x] A3 `[S]` A win table made from the grid, with the rule of section 3 and every loss listed. Gate: a
      test with made-up timings.
- [x] A4 `[S]` Peak memory and thread scaling columns. Gate: numbers for Linux, and a clear "not
      measured" elsewhere.
- [x] A5 `[S]` A speed check for CI that compares sdim with a pinned Stim on the same runner, so a slow
      machine cannot fail it. Advisory at first. Gate: it catches a planted 1.5 times slowdown.
- [x] A6 `[S]` Fix two known costs of the test tools. `fingerprints.py --check` needs 5.9 GB because of
      one `to_lines` call at q = 65537, and the linear-time tests need a fitted exponent and not one
      ratio. Gate: under 2 GB, and a planted quadratic step fails.
- [ ] A7 `[S]` Clifft, Tsim, lagsim, ultsim and QuaSARQ in the grid. The owner approved installing Clifft,
      Tsim and lagsim on 2026-12-22, and a first round is in section 1. Gate: every row pinned and fair.

### B. Poisson sampler

- [x] B1 `[O]` A short note with the proof, the rate of every noise channel at every q, and the list of
      channels that need the old route. Some biased tables give a negative rate, and p above (q-1)/q for
      a full line has none. Gate: exact enumeration on small models at q = 2, 3 and 5.
- [ ] B2 `[O]` Poisson counts and alias tables in integers, with no math library, so every platform gets
      the same bytes. The prototype cuts its thresholds to about 22 bits, which is not enough. Gate:
      error of every probability below 2^-60, same table bytes on four platforms.
- [x] B3 `[O]` The seed and stream rules: one stream per tile of shots, the same rows for any thread
      count, chunk size or instruction set. Written down before any kernel. Gate: review by K1.
- [x] B4 `[O]` The native kernel at q = 2 with blocks by symptom length and by detector region, in plain
      C++, AVX2, AVX-512 and NEON. Gate: same bytes from all, and the prototype's speed.
- [ ] B5 `[O]` The numba twin. Gate: same bytes as native, and no slower than 2.0.0's numba path.
- [ ] B6 `[O]` The DEM sampler on this engine. Gate: section 3, every cell, biased noise included.
- [ ] B7 `[O]` The frame detector sampler on the same engine. Gate: section 3.
- [ ] B8 `[O]` The kernel for q > 2, one byte per value below q = 256 and wider types above. Gate: 2
      times 2.0.0 at q = 3 and 5, and equal time per event from q = 257 to 2147483629.
- [ ] B9 `[S]` A call that allocates nothing but its output, for small batches. The fixed cost is about
      1 ms at d = 21. Gate: under 20 microseconds a call at d = 5.
- [ ] B10 `[S]` Sparse rows made natively at every q. Start from `sparse-rows.patch`, which is unfinished
      and does not compile. Gate: no cell slower than 2.0.0, q = 3 included.
- [ ] B11 `[O]` Fired-mechanism lists and rare-event weights on the new engine, or the old route where the
      merge of equal symptoms loses which mechanism fired. Gate: law of the lists.
- [ ] B12 `[S]` Setup of the tables, native and in one pass. The prototype needs 25 ms at d = 21. Gate:
      under Stim's setup in every cell.
- [ ] B13 `[O]` Compare the finished sampler with the chain streams on the whole grid. Keep the faster one
      as the default and remove the other. Gate: seeded output changes once, in one commit, with a
      changelog entry.

### C. One point instead of a tableau at odd q

- [x] C1 `[O]` The note with the affine map of every sdim gate at odd q, with sdim's phase conventions,
      measurement in X and Z, reset, noise and feedback. Gate: checked against matrices at q = 3, 5, 7.
- [x] C2 `[O]` The native engine and its numba twin. Gate: law on 1,000 random circuits, and section 3.
- [x] C3 `[O]` The reference shot of the frame sampler at odd q comes from it. The tableau is built only
      when someone reads `stabilizer_tableau` or the `deterministic` flags. Gate: same API and types.
- [x] C4 `[O]` Batches of raw records at odd q, many shots side by side. Gate: section 3.
- [ ] C5 `[S]` Feedback circuits (`conditional` gates) at odd q routed here. Gate: law against the
      tableau, and at least 50 times faster at d = 11.
- [ ] C6 `[S]` Documentation, and credit to the papers the method comes from. Gate: docs build.
- [x] C7 `[O]` The same engine at odd composite q, where today's Weyl tableau is far slower. Tested with
      exact laws at q = 9 and 15 (`plans/prototypes/next/phase_space_composite.py`, largest difference
      1e-14). Done together with C2. Gate: laws against `Program` at q = 9, 15, 21, 25, 27.

The engine is an option (`method=`), since it can't repeat the seeded draws of the tableau. The default
keeps its values, and tables show both routes. Whether the default changes is a question for the owner.

### D. Frame direction

- [ ] D1 `[O]` A native forward frame run with no analysis, 64 shots to a word at q = 2, bit planes at
      q = 3, integers above. Gate: d = 21 ready for the first shot in under 1.0 ms.
- [ ] D2 `[O]` The rule that picks the route, from the circuit, q and shots alone. Gate: a test that the
      rows of a call do not depend on what was called before.
- [ ] D3 `[O]` The backward analysis itself, faster. It reads flat arrays, joins equal layers, and shares
      its result with the DEM. Gate: d = 21 under 6 ms.
- [ ] D4 `[O]` Meet in the middle, as an experiment on dense random circuits and long memory circuits.
      Gate: 1.5 times faster on some family and no loss elsewhere, or it is dropped with a written note.
- [ ] D5 `[O]` A cost model that picks forwards, backwards or segments. Only if D4 stays. Gate: within 10
      percent of the best choice on the grid.
- [ ] D6 `[S]` Random measurement results at q = 2 for raw records, with the fills drawn in bulk. Gate:
      no slower than Stim's measurement sampler anywhere on the grid.

### E. Loops

- [ ] E1 `[O]` `REPEAT` kept inside `Circuit` and `Program`, with nesting. `Circuit * n` makes one. The
      old API still sees every instruction. Gate: all old tests pass unchanged.
      `c * n` shares its instruction objects with `c`, in both directions and also when `c` is read later.
      That stays. Deleting from `c.operations` afterwards must not change the product.
- [ ] E2 `[O]` The backward sweep on a folded circuit, with the period found by comparing states up to a
      shift. Gate: same DEM as unrolled on random loops, at q = 2, 3 and 5.
- [ ] E3 `[O]` A folded `DetectorErrorModel`, with `repeat` and `shift_detectors` in its text. Gate:
      section 3, and the unrolled text is unchanged by default.
- [ ] E4 `[O]` Folded sampling for the DEM and frame samplers. Needs B4. Gate: section 3.
- [ ] E5 `[S]` Periods found in circuits that were written without `REPEAT`. Gate: under 5 percent extra
      time where there is no period.
- [ ] E6 `[O]` A folded decoder graph, so its setup costs one period. Gate: r = 1,000,000 under 10 ms.
- [ ] E7 `[S]` Fuzz tests of loops with detectors that cross rounds, observables inside loops, and
      feedback. Gate: 10,000 random circuits agree with unrolled ones.

### F. Tableau at q = 2 and at all q

- [ ] F1 `[O]` A native single shot from flat arrays, with no Python per instruction. Gate: d = 21 fresh
      under 5 ms.
      Also takes the first calls of `simulate`, `method="tableau"` and `sample_measurements` at q > 2 from
      G4, as far as the native gates of the text session (b2706f15, 9023d6da) leave something to do.
- [ ] F2 `[O]` (first step towards M5) Measurements in batches. Store columns, never transpose, and apply up to 64 collapses in
      one pass, written from the ideas in the ultsim paper and not from its code. Gate: section 3, and
      faster than Stim from 100 to 30,000 qubits.
- [ ] F3 `[O]` The same for q > 2, for states and stabilizer output. Gate: 10 times 2.0.0 at q = 3.
- [ ] F4 `[O]` A sparse state whose cost follows the local degree, for codes with local checks. An
      experiment. Gate: beats F2 at d = 31, or it is dropped with a written note.
- [ ] F5 `[O]` The noiseless reference folded over loops. Needs E1. Gate: r = 1,000,000 under 10 ms.
- [ ] F6 `[S]` A proposal for a native `MeasurementResult`, with what would change for users. The owner
      decides before any code.

### G. Reading, building and compiling

- [ ] G1 `[S]` A native reader for Stim circuit text, `REPEAT` kept. Reading 1,000 rounds takes 1,157 ms
      today. Gate: no slower than Stim on every file, and the same errors as today for bad input.
- [x] G2 `[S]` A native writer for circuit text and DEM text. Gate: byte-equal to today's output.
- [x] G3 `[O]` Circuits stored as flat arrays, with instruction objects made on demand. Gate: build wins
      at repetition d = 9, r = 1,000 and r = 5,000.
- [ ] G4 `[S]` First calls. They cost 33 to 90 ms on some routes. No numba import when the compiled part
      is there. Gate: first call of every route under 5 ms after import.
- [ ] G5 `[S]` DEM sampler setup in small and repetition cells, where Stim is up to 3.4 times faster. Gate: wins all.
- [x] G6 `[S]` A native DEM text reader. Gate: faster than Stim at d = 21.
- [x] G7 `[O]` Models stored as flat arrays, with `mechanisms` made on demand. At d = 21 the objects take
      most of the time of a read and `_flatten` takes 17 of the 25 ms of the sampler's setup. Gate: build,
      read, write and sampler setup faster in every cell, reading at r = 1,000 faster than Stim.
- [ ] G8 `[O]` shepherd's `matching_edges` and the set-up of union find read the flat model. After G7 and
      the merge of J1 and J2. Gate: decoder set-up faster in every cell, and below PyMatching's.

### H. T gates and other non-Clifford circuits

- [ ] H1 `[O]` Batches of small rotating circuits in one kernel. Gate: 126 of 126 sampling cells.
- [ ] H2 `[O]` Native parse, sweep and compile. Gate: 136 of 136 cells against xtim.
- [ ] H3 `[O]` Noise drawn with the Poisson engine. Needs B4. Gate: law, and no cell slower.
      Built as the option `events=True`, local. The law holds, the speed gate is not met on small circuits.
- [ ] H4 `[O]` A lower active width by ordering the rotations and measurements. Tsim reports a width of 8
      where Clifft needs 19 on d = 7 cultivation. Gate: our width is no higher than their reported one.
- [ ] H5 `[O]` Shots with the same signs share one state, and their outcomes are split at the end. Gate:
      2 times faster on d = 5 cultivation at p = 0.001.
- [ ] H6 `[O]` Stop a shot as soon as post-selection rejects it. Clifft is 5.7 to 6.5 times faster here, so
      this comes right after H9. Gate: law of the kept shots, and faster than Clifft on every file.
- [ ] H7 `[O]` All of it at every prime q. Gate: q = 3, 5 and 7 on the T-gate circuits we ship.
- [ ] H8 `[O]` Input frames where only one of two merges works (section 6). Gate: the 11 refused frames of
      1,450 in the reviewer's test are served, with the right law.
- [x] H9 `[O]` Bring over the faster merge rounds of `parity-accepted-class`, which conflict with the
      release in six files, and what `speed-magic-port` has that the release lacks. First task of its
      session. Gate: same laws, and the merge benchmarks of the branch.
- [ ] H10 `[O]` The native walk at q = 2 without size limits. It takes at most 128 detectors and observables,
      64 gauge columns and 256 rotatable axes, and no general channels, and larger models still use numba.
      Gate: no fallback because of size, no jump in time at an old limit, no cell slower. Before H3.

### I. xdem files

- [x] I1 `[S]` A native reader into flat arrays. Gate: 36 of 36 reads against xtim.
- [x] I2 `[S]` Lines made only when someone looks at them. Gate: same objects as today.
- [ ] I3 `[O]` The law of each shot worked out in gauge space, which an earlier session checked against
      today's law on all 17 example files. Gate: the widest file wins, packed output included.
- [x] I4 `[S]` A native writer. Gate: byte-equal files, and xtim reads them.

### J. Decoders

- [x] J1 `[O]` Many fired detectors. Find why PyMatching wins at r = 1,000, r = 5,000, biased noise and
      p = 0.01, then fix it. Gate: wins those four cells and loses none.
- [x] J2 `[O]` q > 2 decoding, 39 times slower than q = 2 today. Gate: section 3.
- [ ] J3 `[O]` Decoding in windows for long circuits. Needs E6. Gate: time per round flat to r = 100,000,
      and logical error rate equal to full decoding within error bars.
- [ ] J4 `[S]` Decoder setup in small cells. Gate: wins repetition d = 9.
- [ ] J5 `[S]` Decode straight from sparse rows, with no dense array between. Gate: faster end to end.
      Owner: the Codex session at NERSC, `faster-matching-rows`, rules in `plans/status/sparse-matching-rows.md`.
      No cloud session starts it.
- [ ] J6 `[S]` A table of logical error rates against PyMatching at equal shots. Gate: no worse anywhere.

### K. Reviews

- [ ] K1 `[O]` A review of every stream before it merges, by a session that wrote none of it. It rebuilds
      the law on its own and tries to break it. Gate: written verdict, no open finding.
- [ ] K2 `[O]` A last review of `upgrades-2.1` as a whole. Gate: as for 2.0.0, three reviewers.

### M. Everything ultsim does

ultsim is exact at q = 2 and has no noise. Its paper reports it ahead of Stim on every task it times. All of
these tasks work at every prime q, where ultsim has nothing. The sessions that write kernels use the paper
and never open ultsim's source.

- [ ] M1 `[S]` ultsim in the grid, built from its GitHub source in its own environment, with all eleven
      tables of its paper as cells, at sizes that fit the machine. The owner gave the OK on
      2026-12-22, and a first round is in section 1. Gate: its results agree with Stim, and its margins over Stim are near the paper's.
- [ ] M2 `[O]` One Pauli string through a circuit, as a loop over flat gates with no object per gate. Gate:
      faster than ultsim from 100 to 10,000,000 qubits, and equal cost at q = 3 and q = 65537.
- [ ] M3 `[O]` Gates alone on the full state. Blocks of gates over rows that stay in cache, bit-packed
      columns, 256 and 512 bits, NEON. Gate: faster than ultsim from 100 to 30,000 qubits, one thread and all.
- [ ] M4 `[O]` Many chosen Pauli strings at once, so all n generators cost n rows and not 2n and an
      inversion. Gate: faster than ultsim from 100 to 30,000 qubits.
- [ ] M5 `[O]` Circuits with many measurements, built on F2. Skip the columns that a collapse leaves alone.
      Cells: shallow and scrambled random circuits, 1,000 measurements on a large state, and Stim's random
      circuits. Gate: faster than ultsim on each, one thread and all.
- [ ] M6 `[O]` One run with the outcomes kept as symbols, which covers every branch. Gate: equal to
      enumerating the branches on small circuits at q = 2, 3 and 5, and faster than ultsim's symbolic run.
- [ ] M7 `[S]` Noiseless shots drawn from the record of M6. At odd q compare with C4 and keep the faster.
      Gate: faster than ultsim at 1,000 and 100,000 shots on every surface code, setup included.
- [ ] M8 `[S]` `Circuit` can return a complete set of independent detectors that nobody wrote down, from
      M6. A new function. Gate: the span equals the one from Stim's flows, and brute force at q = 3.
- [ ] M9 `[S]` Expectation values of Pauli strings and the scalar of a state, on demand, with no change to
      the state. Gate: dense vectors at q = 2, 3 and 5, and faster than ultsim.
- [ ] M10 `[S]` Threads inside one tableau run, with the same results for any number. Gate: better scaling
      than ultsim's own on 4 cores here, and on 64 cores at NERSC through Copilot.
- [ ] M11 `[S]` Large sizes at NERSC through Copilot. 100,000 qubits with every qubit measured, a
      surface code at d = 101, and a string on 100,000,000 qubits. Gate: finishes, uses no more memory, wins.

### N. Proof that nothing is left out

- [ ] N1 `[S]` A list of every public function and command of Stim, xtim and ultsim, each with sdim's
      equal, its test and its row in the win table. What sdim lacks becomes a task. Gate: no empty field.
- [ ] N2 `[S]` Import time, first calls and peak memory against the three tools. Gate: wins each, or a task.
- [ ] N3 `[O]` The final win table, run twice by a session that wrote no kernel, on this machine and at
      NERSC. Gate: no lost row against Stim, xtim or ultsim.

### L. Threads, features, platforms, documents

- [ ] L1 `[S]` `threads=` for every sampler, for DEM extraction and for decoding. Default stays as it is.
      Today 4 threads make DEM sampling 2.1 to 2.7 times faster at d = 11, and frame sampling and decoding
      no faster, while xtim reaches 3.2 and 2.0. Gate: same rows for 1 to 16 threads, and 3.2 times faster
      on 4 cores in all three.
- [ ] L9 `[S]` Memory of every step at most that of Stim and xtim, for the same output type. The import is
      already equal. At d = 11 the error model adds 17 MiB (Stim 3), mostly Python objects, and the rest is
      buffers. After G7, B6 and B7. Gate: no lost memory row of the grid, the int64 default listed apart.
- [ ] L2 `[S]` Shortest error search, detecting regions, flows, diagrams, a tableau from a unitary, and
      expectation values without measuring. One commit each, at every prime q. Gate: equal to Stim at
      q = 2 and brute force at q = 3.
- [ ] L3 `[S]` The full grid on Linux x86, Linux ARM, Apple silicon, Intel Mac and Windows, against three
      builds of xtim. Gate: win table with no loss, or each loss listed.
- [ ] L4 `[S]` Fingerprints made once for the new streams and equal on every platform. Gate: CI.
- [ ] L5 `[S]` `COMPARISON.md`, `PROFILE.md` and the user guide with the new numbers, each with the
      commands that make it. Gate: every number traced to a file.
- [ ] L6 `[S]` Tidy the repository. A list of internal benchmark records that could leave `main`,
      `CONTRIBUTING.md` and `SECURITY.md`. The owner decides what moves.

- [ ] L7 `[S]` A version mark in the index of sdim's numba cache, so kernels saved by another sdim are never
      loaded, even with equal file times and sizes. Gate: a test with a kernel saved by an older mark.
- [ ] L8 `[S]` The suite with numba switched off (`NUMBA_DISABLE_JIT=1`). 328 tests in 14 files fail there on 2.0.0
      and on `upgrades-2.1` alike, 207 of them in `test_tableau_runner.py`. Most seem to need the compiled fast
      path. Trace each one, skip with a reason what can't run, and fix the rest. About 580 slow tests did
      not finish and need a smaller size in this mode. Gate: no failure, no unexplained skip.
      With it, one docs warning on Python 3.13: `GeneralizedTGateInverse` lives in `sdim/_circuit_io_cirq.py` but
      names `sdim.circuit_io` as its module.

That is 99 tasks, 56 on Opus 5.6 and 43 on Sonnet 5.6.

## 5. One branch for all of it

Set by the owner on 2026-12-21: once 2.0.0 is merged, the upgrade branches are folded into one branch,
and the work after 2.0.0 starts from there.

- Name: `upgrades-2.1`, cut from `main` right after the merge. Nothing is pushed to it before that.
- 119 of the 173 branches on 2026-12-21 are already inside `2be44b2b`. They need no folding.
- What goes in, in this order. Trial merges onto `2be44b2b` give 0 to 4 conflicted files each.
  1. Both chain streams with every fix. The frame line is `assist-frame-layout`, then `-windows`,
     `-table-workspace`, `-batch`, `-runs`, `-stream-lines`, `assist-raw-q2`, `assist-frame-cdf`,
     `assist-legacy-prob-dist`. The DEM line is `assist-dem-bounded-exact`, then `-pair`, `-count`,
     `-serial`, `-responses`. They stay behind their switch until B13 decides, so that seeded output
     changes only once. The private build `2f84a1d0` shows how its conflicts were resolved.
  2. `assist-tableau-runner-kernels`, `parity-accepted-class`, `parity-gates` (timings).
  3. The review tests that the release lacks: `review-magic-xdem`, `review-columns`, `review-qubit-t`,
     `review-section20`. Each must pass or give a fix.
  4. The magic sampler on the chain stream (`speed-magic-port`), only through the bridge.
  5. Benchmark only, kept as candidates: `assist-fused-qudit-benchmark`, `assist-qudit-event-probe`.
- Notes from the branch review of 2026-12-21:
  - `assist-frame-reference-records` (`c8e4ade1`): only its reference buffer change beyond `ef58763e` is
    missing from the release. Review that part alone.
  - `parity-columns-2` (`71faaafa`) is a merge whose parents are both in the release. Nothing to fold.
  - `speed-magic-port`: H9 decides whether the magic sampler goes on the chain stream at all, since `51f0de23`
    takes it off. The notes that stood here belong to other branches: `7c7a92df` is from
    `assist-tableau-runner-kernels`, `193eb484` from `parity-accepted-class`, `9d27a2b6` from
    `assist-dem-width-limit`.
  - The old branches are saved in `finished-work-history` in the owner's fork, see `plans/status/branch-verdicts.tsv`.
  - Keep the missing tests `5e188374` and `0b208452`. `4c82452c` edits text that no longer exists.
  - The private chain build isn't published as it is, since it holds unpublished failed history. The fold
    starts from the public branch tips, with a clean bridge that is reviewed on its own and states its
    seed and `fast` stream rules.
  - The chain streams change 30 of the magic fingerprints as well as the sampler ones: `x_memory` at all
    seven primes, and rows of `active_reset`, `magic_state_verification`, `coin_reads_axis`,
    `phased_coins`, `checked_t_state_decisions` and `encoded_magic_state_clifford`.
- What stays out: `parity-columns` (its clean copy is in the release), the planning branch, and two older
  branches by another author, `quality` (a cupy frame sampler, useful for the GPU item) and
  `claude/pyo3-tableau-rust-port-XNBSO`. Ask the owner before using those.
- Progress on 2026-12-22: pushed as `683009aa`, with the kernel name fix. Both suites pass, 9,922 tests with the
  compiled part and 9,196 without. All 21 GitHub jobs pass, and output, fingerprints and speed equal those of 2.0.0. In: `assist-frame-stream-lines`,
  `assist-legacy-prob-dist`, `parity-gates`, `review-magic-xdem`, `review-columns`, `review-qubit-t` and the
  lazy tableau kernels `7c7a92df`. Not needed: `review-section20`, since the release has a newer version of
  its file. Left to A8: both chain streams, and the lazy frame kernels that sit on them. Left to H9:
  `parity-accepted-class` and `speed-magic-port`.
- Done when both suites pass in three modes and the sampling grid is no worse than 2.0.0.
- After that, new work branches from `upgrades-2.1` and merges back into it. Old branches are deleted
  only with the owner's OK.

## 6. Sessions, order and dates

One session per row, so two sessions never edit the same file at once. `upgrades-2.1` is on
`events555/sdim`. The working branches are in the owner's fork `Sohan100/sdim`, where Actions are on, so
they don't show on the main repository. Each is deleted after its merge. Names say what the branch does.

| Session | Model | Tasks | Starts | Main files |
|---|---|---|---|---|
| 0 Stream lines | Opus 5.6 | A8 | after A1 | `frame_*.py`, `dem.py`, `native/src/frame_*`, `dem_*` |
| 1 Grid and gates | Sonnet 5.6 | A2 to A6 | after A1 | `benchmarks/` |
| 2 Poisson law, tables and native kernel | Opus 5.6 | B1 to B5, B12 | after A1 | new `sdim/_poisson*.py`, `native/src/poisson*` |
| 3 Poisson sampler routes | Opus 5.6 | B6, B7, B11, B13 | after B4 | `poisson*`, sampler routes in `dem.py`, `frame_events.py` |
| 4 Poisson kernel, q > 2 | Opus 5.6 | B8 | after B3 | `poisson_q*` |
| 5 Small calls and sparse rows | Sonnet 5.6 | B9, B10, G5 | after B6 | sampler entry points |
| 6 Point engine at odd q | Opus 5.6 | C1 to C4, C7 | after A1 | new `sdim/_point.py`, `native/src/point*` |
| 7 Frame direction | Opus 5.6 | D1 to D5 | after A8 | `frame_packed.cpp`, `frame_events.cpp` |
| 8 Loops | Opus 5.6 | E1 to E4, E6, F5 | after G3 is agreed | `circuit.py`, `dem_core.cpp` |
| 9 Loop tests and periods | Sonnet 5.6 | E5, E7, C5, C6, D6 | after E2 and C2 | `tests/` |
| 10 Tableau | Opus 5.6 | F1, F2, M3, M5, F3, F4 | after A1 | `tableau_run.cpp` |
| 11 Readers and writers | Sonnet 5.6 | G1, G2, G4, G6 | after A1 | `stim_io.py`, new `native/src/text*` |
| 12 Flat circuits and models | Opus 5.6 | G3, G7, G8 | after A1 | `circuit.py`, `circuit_append.cpp` |
| 13 T gates | Opus 5.6 | H9, H6, H1 to H5, H7, H8, I3 | after A1 | `magic.py`, `_magic_*.py` |
| 14 xdem files | Sonnet 5.6 | I1, I2, I4 | after A1 | `_magic_xdem.py` |
| 15 Decoders | Opus 5.6 | J1, J2, J3 | after A1 | `union_find.py`, matching code |
| 16 Decoder edges | Sonnet 5.6 | J4, J5, J6 | after J1 | decoder entry points |
| 17 Features and threads | Sonnet 5.6 | L1, L2, L9, F6 | after B7 | new modules |
| 18 Platforms and documents | Sonnet 5.6 | L3 to L8 | after B13 | `docs/`, CI |
| 18a New competitors | Sonnet 5.6 | A7 | after A2 | `benchmarks/` |
| 20 Pauli strings and symbols | Opus 5.6 | M2, M4, M6 | after A1 | new `sdim/_pauli_run.py`, `native/src/pauli_run*` |
| 21 ultsim grid and features | Sonnet 5.6 | M1, M7 to M11 | M1 after A2, the rest after M6 | `benchmarks/`, new modules |
| 22 Final proof | Sonnet 5.6, then Opus 5.6 for N3 | N1 to N3 | N1 now, N3 last | `docs/`, `benchmarks/` |
| 19 Reviewer | Opus 5.6 | K1, K2 | with the first merge | tests only |

At most eight sessions run at once, so that the machines and the usage limit hold. The planner merges,
runs the grid after every merge, and starts the next session.

| Date (Pacific) | What should be finished |
|---|---|
| Dec 22 | 2.0.0 on PyPI and checked, `upgrades-2.1` cut, first eight sessions running |
| Dec 24 | Point engine (C1 to C3), new grid (A) |
| Dec 25 | Poisson sampler at q = 2 (B1 to B7) |
| Dec 28 | Forward start (D1 to D3), sampler at q > 2 (B8) |
| Dec 30 | xdem files (I), small rotating circuits (H1) |
| Dec 31 | Tableau (F1, F2), decoder losses (J1) |
| Jan 1 | Readers, flat circuits, non-Clifford front end (G, H2) |
| Jan 3 | Folded DEM (E1 to E3), q > 2 decoding (J2) |
| Jan 5 | Folded sampling (E4), all reviews (K1) |
| Jan 7 | Everything ultsim does (M), and the list of N1 with no empty field |
| Jan 9 | Final win table and proof on every platform, 2.1 ready for the owner's yes |
| Mid January | Rest of L2, H4 to H8, J3 |

New estimate of 2026-12-23. The first nine hours of the sessions finished 25 tasks and wrote 19 more, so C, I, J1, J2
and H4 to H8 are days ahead of this table. If the pace holds, the code is done on Dec 25, the last reviews and the full
grid on Dec 26, and 2.1 is ready for the owner's yes on Dec 27. Loops (E), the tableau (F) and the ultsim tasks (M)
haven't started and carry most of the risk, so Jan 9 stays as the outer date.

The dates move with the merge and with the usage limit. The Poisson sampler and the point engine carry
the biggest gains and the lowest risk, so they go first.

Items kept from the old list that need the owner or a machine:

- GPU sampling, which xtim has (row 6.11 of `docs/xtim-features.md`). Needs a machine with a GPU.
- Input frames that suit only one of two merges (H8). On a carried state, when either of two merges
  across a port is enough, the model makes one of them for every frame and refuses a frame that only
  suits the other. The retry for a refused decision also merges every rotation of a `CS`, `CCZ` or `CH`
  at once, where one can be enough. Name the axes and not the instructions in `across`
  (`sdim/_magic_merge.py`), and choose the merge per frame. These refusals are safe, and no served law
  is wrong.
- Loss and leakage, which Clifft models and sdim does not. Wanted only if the owner says so.

## 7. Rules in every brief

1. Exact law first. Compare with exact enumeration on small cases, then with chi squared tests on single
   detectors, on pairs and on whole rows. A faster sampler with a wrong law is a failed task.
2. Native equals numba, byte for byte, on every platform and for every thread count.
3. Test q = 2, 3, 5, 7, 65537 and 2147483629. Cost must not grow with q, and must be linear in rounds.
4. A failing benchmark comes first, and it is in the commit that makes it pass.
5. Defaults, output formats and the public API stay as they are. New things are added next to them.
6. Seeded output changes once, in B13, with a changelog entry.
7. Commits have Sohan100 as author and committer, with the noreply address, and no other names or tool
   lines. Messages do not name this plan, its task ids or other tools.
8. No pull request, no push to `main`, no force push, no GitHub comments, nothing filed upstream.
9. Ideas from papers are credited in the docs. Code from other simulators is not copied.
10. Report what was measured, on which machine, and what failed.
