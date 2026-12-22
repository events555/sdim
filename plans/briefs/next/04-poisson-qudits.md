# Session 4: Poisson kernel at q > 2

Model: `claude-opus-5-6`. Branch: `poisson-sampler-qudits`, cut from the commit of `poisson-sampler-tables` that your prompt names.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

B8. The small steps are under "Session 4" in `plans/next-steps.md`, the gates in `plans/next-version.md`.

## Notes

The reference in plain Python and its stored cases are the truth. Never change a drawn value to gain speed. If a rule of the draw is slow at q > 2, tell the planner before you write a kernel around it.

Start with `native/event-sampler.md` on your base commit. It has the plan fields, the stream calls, what may never
change for a seed, and a section on a kernel for q > 2. Lemma 1a in `docs/noise-events.md` proves the quick count.

State when you start (b3a87e14):
- At q = 2 the native kernel beats the sampler of 2.0.0 in every type and cell, by 2 to 11 times for packed rows. At
  q > 2 numba draws the tiles, and the first shot loses to 2.0.0 (d = 11, q = 3: 1.73 to 1.79 ms against 1.53).
- The native kernel should take `draw_few_rows`, `quick_count` and the sample writer from the start. The builder
  already leaves out the count tables on request, for every q.
- `poisson-sampler-tables` goes on with small set-ups at q = 2 (reading, choice tables, sorting). Put your code in
  files of its own, and tell the planner before you change a file of that branch.

Gate for each cell: faster than the sampler of 2.0.0 at q = 3, 5, 7, 257, 65537 and 2147483629, d = 5, 11 and 21, from
the first shot with set-up up to 1,048,576 shots. Look up in `benchmarks/compare/README.md` and the
grid which other simulators sample detectors at these q, and time those too. If none does, say so with the evidence.
