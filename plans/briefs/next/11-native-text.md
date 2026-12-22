# Session 11: readers and writers

Model: `claude-sonnet-5-6`. Branch: `stim-text-reader-writer`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

- G1. A native reader for Stim circuit text, `REPEAT` kept. Reading 1,000 rounds takes 1,157 ms today. Gate: no slower than Stim on every file, and the same errors as today for bad input.
- G2. A native writer for circuit text and DEM text. Gate: byte-equal to today's output.
- G4. First calls. They cost 33 to 90 ms on some routes. No numba import when the compiled part is there. Gate: first call of every route under 5 ms after import.
- G6. A native DEM text reader. Gate: faster than Stim at d = 21.

## Notes

The reader hands over flat arrays with `REPEAT` kept. Agree on their layout with the flat circuits session through the planner before you write the reader. Keep every error message and line number. Fuzz the reader with broken files under the address sanitizer.
