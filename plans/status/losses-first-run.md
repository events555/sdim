# Lost cells of the first grid run

Run of 2026-12-22 by the grid session, sdim at `upgrades-2.1` 683009aa before any merge, warm calls, grown batches,
one thread, mean of both run orders. 150 won, 6 ties, 50 lost of 206. First calls, memory and ultsim are not in it.
The factor is sdim's time over the other tool's.

| Step | Lost | Cells and factors | Fixed by |
|---|---:|---|---|
| Reading text with `REPEAT` | 4 | Stim: d3 r5000 134,816, d5 r1000 32,102. xtim: 31 and 33 | G1, E1 |
| `REPEAT` text to error model | 4 | Stim: d3 r5000 3,372, d5 r1000 441. xtim: 2.1 and 1.8 | E1 to E3 |
| Frame sampler set-up | 9 | Stim: d5 29.7, d21 21.4, d5 r1000 19.2, d11 p0.01 18.4, d11 18.1, rep-d9 17.9, rep-d81 15.4, d3 r5000 12.4, d11 biased 2.4 | D1 |
| One tableau shot | 10 | Stim: rep-d9 6.2 (again 1.25), d3 r5000 3.7, d5 r1000 3.1, rep-d81 2.6, d5 2.5, d11 biased 1.8, d11 p0.01 1.8, d11 1.8, d21 1.5 | F1, F2 |
| Sampling from the error model | 12 | xtim, default output: rep-d81 3.6, d11 biased 3.2, rep-d9 2.6, d11 2.3, d3 r5000 2.0, d5 r1000 2.0, d21 1.9, d5 1.9, d11 p0.01 1.2. Packed: d11 biased 2.4, rep-d81 1.2, d11 p0.01 1.05 | B4 to B7 and the dense writer |
| Set-up of that sampler | 6 | Stim: rep-d81 3.8, rep-d9 2.1, d11 biased 1.8, d5 1.2, d21 1.1. xtim: rep-d81 1.7 | B12, G5, G7 |
| Building a circuit | 2 | d3 r5000: Stim 1.6, xtim 1.1 | G3, done on its branch |
| Decoding | 3 | PyMatching: d3 r5000 1.5, d5 r1000 1.4, d11 biased 1.2 | J1, done on its branch |

Ties: sampler set-up at rep-d9 (xtim) and d5 r1000 (Stim), packed sampling at d11 (xtim), decoding at d11 p0.01
(PyMatching), frame sampling at rep-d81 (xtim), build at rep-d9 (Stim).

Frame sampler set-up is the largest group that no session works on yet, with single shots second.
