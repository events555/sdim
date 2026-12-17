# sdim.magic against xtim at q = 2

Made by `benchmarks/xtim_compare.py` with sdim 2.0.0 (native extension) and xtim 4.4.0 xtim-engine-19. sdim ran at commit 0e8e939, and a99a63f for cs_ccz x1000, ch x10, ch x100, ch x1000, tpp x10, tpp x100, tpp x1000, spp x10, spp x100, spp x1000. There were 5 runs of each tool, alternating, every run pinned to core 3 with `taskset`, on Intel(R) Xeon(R) Processor. Each cell is the median of the warm runs. The ratio is sdim / xtim: above 1, sdim is slower. See the docstring of the script for what each step times. `compile (cold)` is the first compile in a fresh process, numba's on-disk cache and xtim's first allocations included.

## memory

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| surface d=3 rounds=2 | parse | 0.7 ms | 0.1 ms | 7.95 |
| surface d=3 rounds=2 | compile | 2.0 ms | 1.5 ms | 1.40 |
| surface d=3 rounds=2 | sample_1e5 | 3.3 ms | 1.8 ms | 1.82 |
| surface d=3 rounds=2 | sample_1e6 | 26.2 ms | 17.8 ms | 1.48 |
| surface d=3 rounds=2 | dem | 2.6 ms | 0.7 ms | 3.50 |
| surface d=3 rounds=2 | compile (cold) | 147.1 ms | 4.2 ms | 35.16 |
| surface d=3 rounds=5 | parse | 1.5 ms | 0.1 ms | 9.74 |
| surface d=3 rounds=5 | compile | 3.0 ms | 2.8 ms | 1.06 |
| surface d=3 rounds=5 | sample_1e5 | 7.9 ms | 4.2 ms | 1.89 |
| surface d=3 rounds=5 | sample_1e6 | 60.1 ms | 33.8 ms | 1.78 |
| surface d=3 rounds=5 | dem | 4.4 ms | 1.7 ms | 2.65 |
| surface d=3 rounds=5 | compile (cold) | 148.0 ms | 5.7 ms | 26.06 |
| surface d=3 rounds=10 | parse | 2.8 ms | 0.3 ms | 10.82 |
| surface d=3 rounds=10 | compile | 4.6 ms | 5.7 ms | 0.80 |
| surface d=3 rounds=10 | sample_1e5 | 12.3 ms | 18.0 ms | 0.68 |
| surface d=3 rounds=10 | sample_1e6 | 117.8 ms | 125.1 ms | 0.94 |
| surface d=3 rounds=10 | dem | 7.6 ms | 4.0 ms | 1.88 |
| surface d=3 rounds=10 | compile (cold) | 151.6 ms | 9.4 ms | 16.14 |
| surface d=5 rounds=2 | parse | 1.5 ms | 0.2 ms | 10.18 |
| surface d=5 rounds=2 | compile | 3.2 ms | 3.0 ms | 1.04 |
| surface d=5 rounds=2 | sample_1e5 | 6.7 ms | 3.6 ms | 1.87 |
| surface d=5 rounds=2 | sample_1e6 | 65.2 ms | 31.5 ms | 2.07 |
| surface d=5 rounds=2 | dem | 4.9 ms | 1.7 ms | 2.93 |
| surface d=5 rounds=2 | compile (cold) | 149.9 ms | 6.0 ms | 24.94 |
| surface d=5 rounds=5 | parse | 3.6 ms | 0.3 ms | 12.46 |
| surface d=5 rounds=5 | compile | 5.9 ms | 7.8 ms | 0.76 |
| surface d=5 rounds=5 | sample_1e5 | 16.3 ms | 25.8 ms | 0.63 |
| surface d=5 rounds=5 | sample_1e6 | 160.7 ms | 188.7 ms | 0.85 |
| surface d=5 rounds=5 | dem | 10.1 ms | 4.8 ms | 2.11 |
| surface d=5 rounds=5 | compile (cold) | 149.8 ms | 12.5 ms | 11.94 |
| surface d=5 rounds=10 | parse | 7.8 ms | 0.6 ms | 13.96 |
| surface d=5 rounds=10 | compile | 11.1 ms | 18.4 ms | 0.60 |
| surface d=5 rounds=10 | sample_1e5 | 31.7 ms | 242.3 ms | 0.13 |
| surface d=5 rounds=10 | sample_1e6 | 402.5 ms | 1.80 s | 0.22 |
| surface d=5 rounds=10 | dem | 18.7 ms | 18.3 ms | 1.02 |
| surface d=5 rounds=10 | compile (cold) | 187.7 ms | 28.8 ms | 6.51 |
| surface d=7 rounds=2 | parse | 2.9 ms | 0.3 ms | 11.55 |
| surface d=7 rounds=2 | compile | 5.0 ms | 5.8 ms | 0.86 |
| surface d=7 rounds=2 | sample_1e5 | 12.5 ms | 7.9 ms | 1.58 |
| surface d=7 rounds=2 | sample_1e6 | 121.1 ms | 61.3 ms | 1.98 |
| surface d=7 rounds=2 | dem | 8.2 ms | 2.9 ms | 2.83 |
| surface d=7 rounds=2 | compile (cold) | 152.4 ms | 9.9 ms | 15.35 |
| surface d=7 rounds=5 | parse | 7.5 ms | 0.6 ms | 11.96 |
| surface d=7 rounds=5 | compile | 10.6 ms | 17.5 ms | 0.60 |
| surface d=7 rounds=5 | sample_1e5 | 30.5 ms | 123.5 ms | 0.25 |
| surface d=7 rounds=5 | sample_1e6 | 373.2 ms | 1.05 s | 0.36 |
| surface d=7 rounds=5 | dem | 22.1 ms | 8.7 ms | 2.55 |
| surface d=7 rounds=5 | compile (cold) | 163.2 ms | 28.1 ms | 5.80 |
| surface d=7 rounds=10 | parse | 15.8 ms | 1.1 ms | 13.70 |
| surface d=7 rounds=10 | compile | 22.1 ms | 54.8 ms | 0.40 |
| surface d=7 rounds=10 | sample_1e5 | 54.4 ms | 1.29 s | 0.04 |
| surface d=7 rounds=10 | sample_1e6 | 686.2 ms | 10.70 s | 0.06 |
| surface d=7 rounds=10 | dem | 37.9 ms | 38.3 ms | 0.99 |
| surface d=7 rounds=10 | compile (cold) | 198.5 ms | 80.7 ms | 2.46 |

## xtim

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| worked_example | parse | 0.2 ms | 0.0 ms | 8.83 |
| worked_example | compile | 1.5 ms | 0.8 ms | 1.88 |
| worked_example | sample_1e5 | 1.7 ms | 1.8 ms | 0.96 |
| worked_example | sample_1e6 | 18.5 ms | 19.1 ms | 0.97 |
| worked_example | dem | 1.8 ms | 0.4 ms | 4.37 |
| worked_example | compile (cold) | 160.7 ms | 3.7 ms | 42.96 |
| magic_protocol | parse | 0.5 ms | 0.1 ms | 9.09 |
| magic_protocol | compile | 1.7 ms | 1.0 ms | 1.78 |
| magic_protocol | sample_1e5 | 8.4 ms | 3.8 ms | 2.21 |
| magic_protocol | sample_1e6 | 84.5 ms | 38.0 ms | 2.22 |
| magic_protocol | dem | 2.2 ms | 0.6 ms | 3.56 |
| magic_protocol | compile (cold) | 158.0 ms | 3.9 ms | 40.79 |
| hidden | parse | 0.3 ms | 0.0 ms | 7.26 |
| hidden | compile | 1.6 ms | 0.8 ms | 1.91 |
| hidden | sample_1e5 | 5.2 ms | 2.5 ms | 2.12 |
| hidden | sample_1e6 | 51.8 ms | 24.3 ms | 2.13 |
| hidden | dem | 2.0 ms | 0.5 ms | 4.14 |
| hidden | compile (cold) | 153.1 ms | 3.5 ms | 43.69 |
| shared_gauge | parse | 0.3 ms | 0.0 ms | 7.32 |
| shared_gauge | compile | 1.6 ms | 0.8 ms | 1.88 |
| shared_gauge | sample_1e5 | 8.4 ms | 3.3 ms | 2.55 |
| shared_gauge | sample_1e6 | 83.5 ms | 32.0 ms | 2.61 |
| shared_gauge | dem | 2.1 ms | 0.5 ms | 4.21 |
| shared_gauge | compile (cold) | 151.9 ms | 3.5 ms | 43.51 |
| mid_measure | parse | 0.5 ms | 0.1 ms | 7.13 |
| mid_measure | compile | 1.7 ms | 1.0 ms | 1.78 |
| mid_measure | sample_1e5 | 10.4 ms | 4.5 ms | 2.29 |
| mid_measure | sample_1e6 | 104.4 ms | 42.4 ms | 2.46 |
| mid_measure | dem | 2.3 ms | 0.8 ms | 2.99 |
| mid_measure | compile (cold) | 153.6 ms | 3.7 ms | 40.98 |
| reset_reuse | parse | 0.5 ms | 0.1 ms | 7.65 |
| reset_reuse | compile | 1.7 ms | 1.0 ms | 1.75 |
| reset_reuse | sample_1e5 | 10.5 ms | 4.3 ms | 2.43 |
| reset_reuse | sample_1e6 | 105.4 ms | 41.2 ms | 2.56 |
| reset_reuse | dem | 2.3 ms | 0.7 ms | 3.43 |
| reset_reuse | compile (cold) | 159.1 ms | 3.7 ms | 42.66 |
| x_repetition_gadget | parse | 1.1 ms | 0.1 ms | 7.14 |
| x_repetition_gadget | compile | 2.3 ms | 1.4 ms | 1.64 |
| x_repetition_gadget | sample_1e5 | 10.0 ms | 6.2 ms | 1.63 |
| x_repetition_gadget | sample_1e6 | 96.8 ms | 60.5 ms | 1.60 |
| x_repetition_gadget | dem | 2.7 ms | 1.2 ms | 2.21 |
| x_repetition_gadget | compile (cold) | 151.7 ms | 4.2 ms | 36.16 |
| ccz_twice | parse | 0.2 ms | 0.0 ms | 10.21 |
| ccz_twice | compile | 1.6 ms | 0.7 ms | 2.20 |
| ccz_twice | sample_1e5 | 3.0 ms | 1.6 ms | 1.89 |
| ccz_twice | sample_1e6 | 30.5 ms | 15.9 ms | 1.92 |
| ccz_twice | dem | 1.8 ms | 0.3 ms | 6.96 |
| ccz_twice | compile (cold) | 144.3 ms | 3.1 ms | 46.64 |
| cultivation_d3_faithful | parse | 2.5 ms | 0.4 ms | 6.19 |
| cultivation_d3_faithful | compile | 3.2 ms | 3.5 ms | 0.91 |
| cultivation_d3_faithful | sample_1e5 | 15.5 ms | 3.8 ms | 4.11 |
| cultivation_d3_faithful | sample_1e6 | 142.0 ms | 34.7 ms | 4.09 |
| cultivation_d3_faithful | dem | 5.1 ms | 2.5 ms | 2.03 |
| cultivation_d3_faithful | compile (cold) | 147.5 ms | 6.5 ms | 22.75 |
| ch_cultivation | parse | 0.2 ms | 0.0 ms | 6.65 |
| ch_cultivation | compile | 1.6 ms | 0.7 ms | 2.19 |
| ch_cultivation | sample_1e5 | 0.8 ms | 1.1 ms | 0.70 |
| ch_cultivation | sample_1e6 | 7.3 ms | 11.2 ms | 0.65 |
| ch_cultivation | dem | 1.6 ms | 0.4 ms | 4.22 |
| ch_cultivation | compile (cold) | 150.4 ms | 3.3 ms | 46.27 |
| example ch_cultivation | parse | 0.2 ms | 0.0 ms | 9.03 |
| example ch_cultivation | compile | 1.6 ms | 0.7 ms | 2.19 |
| example ch_cultivation | sample_1e5 | 0.8 ms | 1.1 ms | 0.71 |
| example ch_cultivation | sample_1e6 | 7.3 ms | 11.2 ms | 0.65 |
| example ch_cultivation | dem | 1.7 ms | 0.4 ms | 4.46 |
| example ch_cultivation | compile (cold) | 150.2 ms | 3.2 ms | 46.69 |
| example code_switching_faithful | all | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 411) is not supported by sdim.magic yet. | XtimDemError: not DEM-expressible: non-deterministic observable L0 (noiseless parity expectation 0.000000, not +-1) | - |
| example code_switching_rate | all | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 411) is not supported by sdim.magic yet. | XtimDemError: not DEM-expressible: non-deterministic observable L0 (noiseless parity expectation 0.000000, not +-1) | - |
| example color5_cultivation | parse | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 2599) is not supported by sdim.magic yet. | 0.5 ms | - |
| example color5_cultivation | compile | - | 32.4 ms | - |
| example color5_cultivation | sample_1e5 | - | 106.0 ms | - |
| example color5_cultivation | sample_1e6 | - | 1.38 s | - |
| example color5_cultivation | dem | - | 10.1 ms | - |
| example cube_ccz | parse | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 40) is not supported by sdim.magic yet. | 0.0 ms | - |
| example cube_ccz | compile | - | 0.7 ms | - |
| example cube_ccz | sample_1e5 | - | 0.7 ms | - |
| example cube_ccz | sample_1e6 | - | 6.5 ms | - |
| example cube_ccz | dem | - | 0.3 ms | - |
| example cultivation_d3_faithful | parse | 1.4 ms | 0.2 ms | 8.12 |
| example cultivation_d3_faithful | compile | 3.3 ms | 3.2 ms | 1.01 |
| example cultivation_d3_faithful | sample_1e5 | 15.5 ms | 3.8 ms | 4.14 |
| example cultivation_d3_faithful | sample_1e6 | 144.1 ms | 35.0 ms | 4.12 |
| example cultivation_d3_faithful | dem | 5.3 ms | 1.8 ms | 2.90 |
| example cultivation_d3_faithful | compile (cold) | 153.8 ms | 6.1 ms | 25.14 |
| example cultivation_d3_rate | parse | 1.4 ms | 0.2 ms | 8.67 |
| example cultivation_d3_rate | compile | 2.5 ms | 1.5 ms | 1.64 |
| example cultivation_d3_rate | sample_1e5 | 4.8 ms | 2.4 ms | 2.01 |
| example cultivation_d3_rate | sample_1e6 | 38.0 ms | 23.2 ms | 1.64 |
| example cultivation_d3_rate | dem | 4.4 ms | 1.2 ms | 3.66 |
| example cultivation_d3_rate | compile (cold) | 149.7 ms | 4.0 ms | 37.01 |
| example cultivation_d5 | parse | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 2653) is not supported by sdim.magic yet. | 0.5 ms | - |
| example cultivation_d5 | compile | - | 33.4 ms | - |
| example cultivation_d5 | sample_1e5 | - | 86.8 ms | - |
| example cultivation_d5 | sample_1e6 | - | 581.0 ms | - |
| example cultivation_d5 | dem | - | 10.7 ms | - |
| example distillation_15_1_3 | parse | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 106) is not supported by sdim.magic yet. | 0.0 ms | - |
| example distillation_15_1_3 | compile | - | 0.9 ms | - |
| example distillation_15_1_3 | sample_1e5 | - | 1.1 ms | - |
| example distillation_15_1_3 | sample_1e6 | - | 11.1 ms | - |
| example distillation_15_1_3 | dem | - | 0.6 ms | - |
| example miniature_oracle | parse | MagicCircuitError: UNSUPPORTED_GATE: FEEDBACK (instruction 63) is not supported by sdim.magic yet. | 0.1 ms | - |
| example miniature_oracle | compile | - | 0.8 ms | - |
| example miniature_oracle | sample_1e5 | - | 1.2 ms | - |
| example miniature_oracle | sample_1e6 | - | 11.6 ms | - |
| example miniature_oracle | dem | - | 0.4 ms | - |

## gates

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| cs_ccz x10 | parse | 0.7 ms | 0.1 ms | 12.12 |
| cs_ccz x10 | compile | 3.0 ms | 1.3 ms | 2.35 |
| cs_ccz x10 | sample_1e5 | 76.5 ms | 9.4 ms | 8.15 |
| cs_ccz x10 | sample_1e6 | 758.9 ms | 69.8 ms | 10.88 |
| cs_ccz x10 | dem | 3.8 ms | 0.8 ms | 4.85 |
| cs_ccz x10 | compile (cold) | 155.5 ms | 4.2 ms | 37.11 |
| cs_ccz x100 | parse | 5.8 ms | 0.4 ms | 13.23 |
| cs_ccz x100 | compile | 16.9 ms | 26.5 ms | 0.64 |
| cs_ccz x100 | sample_1e5 | 816.4 ms | 1.61 s | 0.51 |
| cs_ccz x100 | sample_1e6 | 8.37 s | 14.58 s | 0.57 |
| cs_ccz x100 | dem | 28.2 ms | 12.0 ms | 2.35 |
| cs_ccz x100 | compile (cold) | 213.2 ms | 41.1 ms | 5.19 |
| cs_ccz x1000 | parse | 60.7 ms | 4.6 ms | 13.07 |
| cs_ccz x1000 | compile | 166.0 ms | 9.52 s | 0.02 |
| cs_ccz x1000 | sample_1e5 | 38.15 s | 128.51 s | 0.30 |
| cs_ccz x1000 | sample_1e6 | skipped | skipped | - |
| cs_ccz x1000 | dem | 207.4 ms | 320.4 ms | 0.65 |
| cs_ccz x1000 | compile (cold) | 332.4 ms | 23.06 s | 0.01 |
| ch x10 | parse | 0.6 ms | 0.1 ms | 11.06 |
| ch x10 | compile | 2.0 ms | 1.0 ms | 1.94 |
| ch x10 | sample_1e5 | 28.5 ms | 7.1 ms | 4.02 |
| ch x10 | sample_1e6 | 275.2 ms | 65.5 ms | 4.20 |
| ch x10 | dem | 2.5 ms | 1.0 ms | 2.52 |
| ch x10 | compile (cold) | 141.8 ms | 3.4 ms | 41.63 |
| ch x100 | parse | 4.9 ms | 0.4 ms | 12.32 |
| ch x100 | compile | 6.7 ms | 25.8 ms | 0.26 |
| ch x100 | sample_1e5 | 151.4 ms | 951.5 ms | 0.16 |
| ch x100 | sample_1e6 | 1.52 s | 97.06 s | 0.02 |
| ch x100 | dem | 8.8 ms | 8.8 ms | 1.00 |
| ch x100 | compile (cold) | 148.1 ms | 28.9 ms | 5.12 |
| ch x1000 | parse | 65.2 ms | 4.3 ms | 15.31 |
| ch x1000 | compile | 56.0 ms | 6.68 s | 0.01 |
| ch x1000 | sample_1e5 | 1.09 s | 3.22 s | 0.34 |
| ch x1000 | sample_1e6 | skipped | skipped | - |
| ch x1000 | dem | 70.1 ms | 633.6 ms | 0.11 |
| ch x1000 | compile (cold) | 206.7 ms | 6.99 s | 0.03 |
| tpp x10 | parse | 0.6 ms | 0.1 ms | 7.39 |
| tpp x10 | compile | 2.1 ms | 1.0 ms | 2.14 |
| tpp x10 | sample_1e5 | 17.3 ms | 4.8 ms | 3.59 |
| tpp x10 | sample_1e6 | 167.6 ms | 47.9 ms | 3.50 |
| tpp x10 | dem | 2.5 ms | 0.6 ms | 4.01 |
| tpp x10 | compile (cold) | 141.1 ms | 3.6 ms | 38.88 |
| tpp x100 | parse | 4.7 ms | 0.7 ms | 7.16 |
| tpp x100 | compile | 7.9 ms | 7.0 ms | 1.12 |
| tpp x100 | sample_1e5 | 74.0 ms | 1.14 s | 0.07 |
| tpp x100 | sample_1e6 | 740.1 ms | 112.43 s | 0.01 |
| tpp x100 | dem | 9.0 ms | 4.3 ms | 2.10 |
| tpp x100 | compile (cold) | 150.4 ms | 12.2 ms | 12.36 |
| tpp x1000 | parse | 49.3 ms | 6.7 ms | 7.31 |
| tpp x1000 | compile | 76.7 ms | 104.8 ms | 0.73 |
| tpp x1000 | sample_1e5 | 751.8 ms | 1.44 s | 0.52 |
| tpp x1000 | sample_1e6 | skipped | skipped | - |
| tpp x1000 | dem | 87.8 ms | 58.5 ms | 1.50 |
| tpp x1000 | compile (cold) | 234.6 ms | 454.6 ms | 0.52 |
| spp x10 | parse | 0.6 ms | 0.1 ms | 11.44 |
| spp x10 | compile | 1.4 ms | 0.5 ms | 2.99 |
| spp x10 | sample_1e5 | 5.2 ms | 2.6 ms | 2.01 |
| spp x10 | sample_1e6 | 44.8 ms | 24.8 ms | 1.81 |
| spp x10 | dem | 1.7 ms | 0.4 ms | 4.68 |
| spp x10 | compile (cold) | 140.9 ms | 2.9 ms | 48.05 |
| spp x100 | parse | 5.7 ms | 0.5 ms | 12.09 |
| spp x100 | compile | 4.5 ms | 1.9 ms | 2.37 |
| spp x100 | sample_1e5 | 27.9 ms | 11.3 ms | 2.48 |
| spp x100 | sample_1e6 | 276.5 ms | 107.7 ms | 2.57 |
| spp x100 | dem | 5.1 ms | 2.5 ms | 2.04 |
| spp x100 | compile (cold) | 148.7 ms | 4.9 ms | 30.42 |
| spp x1000 | parse | 68.8 ms | 5.8 ms | 11.93 |
| spp x1000 | compile | 35.4 ms | 16.6 ms | 2.13 |
| spp x1000 | sample_1e5 | 274.5 ms | 101.5 ms | 2.70 |
| spp x1000 | sample_1e6 | skipped | skipped | - |
| spp x1000 | dem | 38.8 ms | 25.0 ms | 1.55 |
| spp x1000 | compile (cold) | 183.6 ms | 23.6 ms | 7.79 |

## Where the time goes

Where sdim is slower:

1. `parse` (6 to 15 times xtim). `sdim.stim_io.from_stim` is Python. It reads each Stim line and calls
   `Circuit.add_gate` once per gate instance: 8,896 calls for the d = 7, 10-round memory, about half
   of the 12.7 ms. xtim parses in C++. One `add_gate` call per Stim line with lists of targets
   would remove most of the calls.
2. `compile (cold)` (2 to 48 times on the small circuits). The first `sdim.magic` call in a process
   imports numba and llvmlite and loads the cached kernels, about 150 ms. xtim's extension is
   compiled ahead of time. The warm `compile` is 0.3 to 3 times xtim on circuits up to 100 copies,
   and sdim is faster from d = 5 with 5 rounds up and on every circuit with 1000 copies.
3. `sample` on small circuits (1.5 to 4 times). A shot runs the walk of `sdim.dem`'s sampler and,
   when a fired fault rotates an axis, the rotation terms of the chain form (terms per chain, binary
   searches, coin draws). sdim writes one byte per detector, xtim one bit. Without rotations the walk
   alone is close to xtim: on `cs_ccz x10` with its CS and CCZ gates removed, `sdim.magic` takes
   4.4 ms, `sdim.dem` 2.5 ms and xtim 2.5 ms per 10^5 shots. With them, sdim takes 75 ms and xtim
   5.7 ms.
4. `sample` on `cs_ccz x10`, `ch x10` and `tpp x10` (3.5 to 11 times) is the rotation path at q = 2:
   about 1.1 us per rotating fault per shot, against about 0.08 us in xtim's twirl sampler. The q = 2
   path also grows faster than linear with the number of odd terms in a shot: `_rotate_qubit` in
   `sdim/dem.py` hands all the odd terms of a shot to `_odd_term_flips`, three eliminations on one
   matrix. From 300 to 1000 copies of `cs_ccz` the cost per shot goes from 37 to 382 us at q = 2,
   while the same circuits at q = 3 go from 12.5 to 54 us. Splitting the odd terms into groups that
   share gauge columns before the elimination, as `ExactCorrector` does, would make it linear.
5. `sample` on the SPP circuits (1.8 to 2.7 times), which have no rotation at all. `MagicSampler`
   passes its axes to `sdim.dem._draw_blocks` even when no axis is live, so every shot runs the numba
   kernel `_sample_chunks_magic` and never the native walk of `sdim.dem`. On `spp x1000` the native
   walk takes 141 ms per 10^5 shots on the same arrays, against 287 ms for the magic kernel (xtim:
   102 ms). It draws other rows from the same seed, so switching to it would change seeded samples.
6. `dem` (1 to 7 times). Python string building in `MagicDetectorErrorModel._text` (one f-string
   per entry), one name per mechanism (`MagicModel.source`), and `_Sweep` making `CircuitInstruction`
   objects from the operation store. xtim writes the text in C++.

Where sdim is faster:

1. Sampling the larger memories (d = 5 with 10 rounds: 0.13 to 0.22, d = 7 with 10 rounds: 0.04 to
   0.06) and the circuits with 100 or 1000 copies of CS and CCZ, CH or TPP (0.07 to 0.57). xtim's
   twirl sampler costs more per shot than linear in the size of the circuit. Per shot on the tiled CS
   and CCZ circuit at 10, 30, 100, 300 and 1000 copies, xtim takes 0.14, 1.6, 15.6, 119 and 1355 us,
   and sdim 0.76, 2.05, 8.65, 37 and 382 us (10^4 shots, one core).
2. `sample_1e6` on `ch x100` and `tpp x100` (0.02 and 0.01). xtim's cost per shot grows with the
   number of shots one sampler has drawn on these circuits: on `ch x100`, successive calls of 10^5
   shots take 1.0, 3.4, 7.4 and 6.5 s, while the process grows by about 35 MB per call (the returned
   arrays are 2.5 MB). A fresh sampler is back at 1.0 s. `sample(10**6)` takes 97 to 112 s, against
   10 times the 10^5 time on the other circuits. sdim's cost per shot does not change between calls.
3. `compile` and `dem` with 1000 copies of CS and CCZ or CH: xtim compiles `cs_ccz x1000` in 9.5 s and
   `ch x1000` in 6.7 s, sdim in 0.17 and 0.06 s.
