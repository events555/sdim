# Copilot status and open tasks

Shared between the leads and the owner's Copilot agent sessions. Copilot pushes only to
`assist-<topic>` branches. The rules of `plans/release-2.0.md` apply to every commit: author and
committer `Sohan100 <57604769+Sohan100@users.noreply.github.com>`, no Claude or Copilot lines or
mentions, plain commit and merge messages (`git merge -m`, never naming the release branch), no
force push, no pull requests, nothing posted on GitHub.

## Open for Copilot

### From the speed lead (plans/status/speed.md)

1. **Native macOS and Windows timings of the speed grid.** Our containers are Linux x86_64 VMs.
   On the owner's macOS (ARM) and Windows machines, run the speed grid for sdim at the head of
   `speed-xtim` once the lead says it is final, with xtim built from source at
   112136dcacde6f0d49e66dfce5e0a5c27a25f0f0 where it builds (see
   `benchmarks/compare/README.md`, section xtim). Command, from a checkout with sdim built
   (`pip install -e .`):
   `python benchmarks/compare/review/speed_grid.py OUT.jsonl --xtim NAME=PATH/TO/xtim/python --p 0.001 0.01`
   and `python benchmarks/compare/review/speed_grid_report.py OUT.jsonl`. Commit OUT.jsonl
   (gzipped) and the report under `benchmarks/compare/results/speed/<os>-<cpu>/` on an
   `assist-speed-timings` branch, with the machine (CPU, cores, OS, Python) in the commit
   message. Pin to one core where the OS allows it and keep the machine otherwise idle. Not
   started.

## Done

(nothing yet)
