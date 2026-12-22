# Session 2: Poisson law and tables

Model: `claude-opus-5-6`. Branch: `poisson-sampler-tables`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

- B1. A short note with the proof, the rate of every noise channel at every q, and the list of channels that need the old route. Some biased tables give a negative rate, and p above (q-1)/q for a full line has none. Gate: exact enumeration on small models at q = 2, 3 and 5.
- B2. Poisson counts and alias tables in integers, with no math library, so every platform gets the same bytes. The prototype cuts its thresholds to about 22 bits, which is not enough. Gate: error of every probability below 2^-60, same table bytes on four platforms.
- B3. The seed and stream rules: one stream per tile of shots, the same rows for any thread count, chunk size or instruction set. Written down before any kernel. Gate: review by K1.
- B5. The numba twin. Gate: same bytes as native, and no slower than 2.0.0's numba path.

## Notes

Read `poisson_tile.cpp` first. For a mechanism whose nonzero values are drawn uniformly on a line with total probability p, the rate is -ln(1 - pq/(q-1)). For a depolarizing channel on m qudits it is -ln(1 - pQ/(Q-1)) with Q = q^(2m), and each hit is a uniform Pauli, the identity included. Send the stream rules of B3 to the planner before you write the numba twin, since two other sessions wait for them.
