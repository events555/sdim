# Session 15: decoders

Model: `claude-opus-5-6`. Branch: `faster-dense-decoding`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

- J1. Many fired detectors. Find why PyMatching wins at r = 1,000, r = 5,000, biased noise and p = 0.01, then fix it. Gate: wins those four cells and loses none.
- J2. q > 2 decoding, 39 times slower than q = 2 today. Gate: section 3.
- J3. Decoding in windows for long circuits. Needs E6. Gate: time per round flat to r = 100,000, and logical error rate equal to full decoding within error bars.

## Notes

Start with a profile of the four lost cells. Predictions of the default decoder must not change unless the planner agrees first, with logical error rates measured on both sides.
