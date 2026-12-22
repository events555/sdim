# Progress of 2.1

One line for each finished step. The branches are in the fork `Sohan100/sdim`.

| Date | Step | Branch and commit | Result |
|---|---|---|---|
| Dec 22 | C1 | `single-shot-odd-q` f81f9c83 | Gate maps, measurement, noise and feedback for one point at odd q. 51 tests, run again by the planner |
| Dec 22 | C7, first check | `plans/prototypes/next/phase_space_composite.py` | The method holds at q = 9 and 15, largest difference 1e-14 |
| Dec 22 | B1 | `poisson-sampler-tables` 8b0ad2f6 | Rates of every noise channel with proofs. 103 tests, run again by the planner. Every model of `sdim.dem` can use events |
| Dec 22 | A2a | `benchmark-grid` 7ec4d1fa | Circuits, batches and steps of the grid as data |
| Dec 22 | J1a | `faster-dense-decoding` b5a335fe | In the four lost cells every shot goes to PyMatching. Decides on J1b after the share of ties is known |
| Dec 22 | G3, step 1 | `flat-circuit-storage` | Array layout approved |
