# WP6: comparison against other simulators

Starts after every other work package is merged into `test` and the final cleanup is done, and
before the PR to `main`, so the comparison ships with it. One lead, one active session at a time.

## Tools

| Tool | What it covers | What we compare |
|---|---|---|
| stim | qubits (d = 2), Clifford, Pauli noise, DEM | correctness and speed at d = 2 |
| xtim (ikim-quantum/xtim) | qubits, extended DEM, per-Pauli channels, T gates | channels and DEM at d = 2; T gates only as a structural note, because sdim's T gates start at d = 3 |
| QuickQudits (QUICK-JKU/QuickQudits, arXiv 2603.23641) | qudits of any dimension, Clifford, noise | correctness and speed at prime d, including large d where it runs |

Each task installs pinned versions in a separate virtual environment and records them. Read each
tool's own docs and use its fastest documented API. Never patch another tool. Never contact authors
or file issues.

## Fair-comparison rules

- Same machine, same thread count, stated in every table.
- Compile or JIT time is measured and reported separately from steady-state time.
- Median of at least 5 runs after a warm-up, with the spread.
- A timeout per cell (default 300 s). Timeouts, refusals and errors are table entries, not gaps.
- Every result where another tool is faster is reported as plainly as the ones where sdim is faster.
- Sweeps in distance L and in q. Large q (65537, 1000003, 2147483629) wherever a tool accepts it,
  and "not supported" where it does not.

## Tasks

### 6.1 Harness (high)
`benchmarks/compare/`: one circuit description (repetition and surface memory, rotated and
unrotated, depolarizing and biased per-Pauli noise) written out in each tool's format, and a runner
with `--quick`. Equivalence of the generated circuits is checked op by op where formats allow.

### 6.2 stim at d = 2 (high)
Correctness: detector and observable marginals and pairwise correlations agree within statistical
error at 10^7 shots, DEMs agree mechanism by mechanism up to merging, and the logical error rate
with the same decoder (pymatching) agrees within error bars. Speed: circuit build, DEM build,
sampling shots/s, decoding, against L.

### 6.3 xtim at d = 2 (high)
Correctness of per-Pauli and biased channels against xtim's channel-as-mechanism sampler, and of
the DEM and its decoder lines. Speed of the same steps. A short section on T gates states what each
tool supports and compares the structure of the extended DEM, without numbers that are not
like for like.

### 6.4 QuickQudits at prime d (xhigh)
Correctness: measurement and detector statistics at d = 3, 5, 7 and the large primes where it runs,
on Clifford circuits with noise. Speed: tableau simulation, sampling, and DEM-based sampling where
QuickQudits has an equivalent, against L and against q.

### 6.5 Report (medium)
`benchmarks/COMPARISON.md`: method, versions, machine, one table per step, fitted exponents, plots,
and a plain summary of where each tool is ahead. Every number reproducible from one command.
