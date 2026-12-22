# sdim.magic against xtim at q = 2

Made by `benchmarks/xtim_compare.py` with sdim 2.0.0 (native extension) and xtim 4.4.0 xtim-engine-19. sdim ran at commit 6c1ea14. There were 5 runs of each tool, alternating, every run pinned to core 3 with `taskset`, on Intel(R) Xeon(R) Processor. Each cell is the median of the warm runs. The ratio is sdim / xtim: above 1, sdim is slower. See the docstring of the script for what each step times. `compile (cold)` is the first compile in a fresh process, numba's on-disk cache and xtim's first allocations included.

## memory

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| surface d=3 rounds=2 | parse | 0.7 ms | 0.1 ms | 9.15 |
| surface d=3 rounds=2 | compile | 2.0 ms | 1.5 ms | 1.37 |
| surface d=3 rounds=2 | sample_1e5 | 3.2 ms | 1.8 ms | 1.78 |
| surface d=3 rounds=2 | sample_1e6 | 25.4 ms | 17.7 ms | 1.43 |
| surface d=3 rounds=2 | dem | 2.7 ms | 0.8 ms | 3.51 |
| surface d=3 rounds=2 | compile (cold) | 149.5 ms | 4.3 ms | 34.71 |
| surface d=3 rounds=5 | parse | 1.5 ms | 0.1 ms | 9.95 |
| surface d=3 rounds=5 | compile | 3.0 ms | 2.7 ms | 1.09 |
| surface d=3 rounds=5 | sample_1e5 | 7.7 ms | 4.2 ms | 1.84 |
| surface d=3 rounds=5 | sample_1e6 | 59.8 ms | 33.8 ms | 1.77 |
| surface d=3 rounds=5 | dem | 4.5 ms | 1.8 ms | 2.52 |
| surface d=3 rounds=5 | compile (cold) | 145.5 ms | 5.6 ms | 25.79 |
| surface d=3 rounds=10 | parse | 2.9 ms | 0.3 ms | 11.30 |
| surface d=3 rounds=10 | compile | 4.6 ms | 5.5 ms | 0.84 |
| surface d=3 rounds=10 | sample_1e5 | 12.2 ms | 17.5 ms | 0.70 |
| surface d=3 rounds=10 | sample_1e6 | 111.8 ms | 118.9 ms | 0.94 |
| surface d=3 rounds=10 | dem | 7.4 ms | 3.9 ms | 1.89 |
| surface d=3 rounds=10 | compile (cold) | 147.4 ms | 9.5 ms | 15.54 |
| surface d=5 rounds=2 | parse | 3.1 ms | 0.2 ms | 20.48 |
| surface d=5 rounds=2 | compile | 3.2 ms | 2.9 ms | 1.11 |
| surface d=5 rounds=2 | sample_1e5 | 6.7 ms | 3.5 ms | 1.92 |
| surface d=5 rounds=2 | sample_1e6 | 64.1 ms | 30.6 ms | 2.10 |
| surface d=5 rounds=2 | dem | 4.9 ms | 1.7 ms | 2.94 |
| surface d=5 rounds=2 | compile (cold) | 146.5 ms | 5.8 ms | 25.13 |
| surface d=5 rounds=5 | parse | 3.7 ms | 0.3 ms | 12.35 |
| surface d=5 rounds=5 | compile | 6.0 ms | 7.6 ms | 0.80 |
| surface d=5 rounds=5 | sample_1e5 | 16.5 ms | 25.1 ms | 0.66 |
| surface d=5 rounds=5 | sample_1e6 | 160.3 ms | 188.9 ms | 0.85 |
| surface d=5 rounds=5 | dem | 10.1 ms | 4.8 ms | 2.12 |
| surface d=5 rounds=5 | compile (cold) | 151.2 ms | 12.4 ms | 12.15 |
| surface d=5 rounds=10 | parse | 7.7 ms | 0.6 ms | 13.91 |
| surface d=5 rounds=10 | compile | 10.9 ms | 18.7 ms | 0.58 |
| surface d=5 rounds=10 | sample_1e5 | 30.7 ms | 241.7 ms | 0.13 |
| surface d=5 rounds=10 | sample_1e6 | 338.4 ms | 1.72 s | 0.20 |
| surface d=5 rounds=10 | dem | 19.0 ms | 15.2 ms | 1.25 |
| surface d=5 rounds=10 | compile (cold) | 170.7 ms | 29.6 ms | 5.76 |
| surface d=7 rounds=2 | parse | 2.9 ms | 0.3 ms | 11.59 |
| surface d=7 rounds=2 | compile | 4.9 ms | 5.7 ms | 0.86 |
| surface d=7 rounds=2 | sample_1e5 | 12.3 ms | 7.6 ms | 1.61 |
| surface d=7 rounds=2 | sample_1e6 | 118.7 ms | 60.4 ms | 1.97 |
| surface d=7 rounds=2 | dem | 8.1 ms | 2.8 ms | 2.88 |
| surface d=7 rounds=2 | compile (cold) | 150.9 ms | 9.6 ms | 15.64 |
| surface d=7 rounds=5 | parse | 7.3 ms | 0.6 ms | 11.38 |
| surface d=7 rounds=5 | compile | 10.4 ms | 16.9 ms | 0.61 |
| surface d=7 rounds=5 | sample_1e5 | 29.7 ms | 123.5 ms | 0.24 |
| surface d=7 rounds=5 | sample_1e6 | 330.4 ms | 1.06 s | 0.31 |
| surface d=7 rounds=5 | dem | 18.3 ms | 10.6 ms | 1.72 |
| surface d=7 rounds=5 | compile (cold) | 167.0 ms | 26.7 ms | 6.24 |
| surface d=7 rounds=10 | parse | 14.4 ms | 1.1 ms | 13.10 |
| surface d=7 rounds=10 | compile | 21.4 ms | 48.6 ms | 0.44 |
| surface d=7 rounds=10 | sample_1e5 | 52.5 ms | 1.26 s | 0.04 |
| surface d=7 rounds=10 | sample_1e6 | 628.7 ms | 10.33 s | 0.06 |
| surface d=7 rounds=10 | dem | 36.6 ms | 27.8 ms | 1.32 |
| surface d=7 rounds=10 | compile (cold) | 172.3 ms | 79.6 ms | 2.16 |

## xtim

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| worked_example | parse | 0.2 ms | 0.0 ms | 8.40 |
| worked_example | compile | 1.4 ms | 0.7 ms | 2.03 |
| worked_example | sample_1e5 | 1.7 ms | 1.8 ms | 0.98 |
| worked_example | sample_1e6 | 17.6 ms | 17.4 ms | 1.01 |
| worked_example | dem | 1.5 ms | 0.3 ms | 4.86 |
| worked_example | compile (cold) | 145.9 ms | 3.2 ms | 46.21 |
| magic_protocol | parse | 0.5 ms | 0.1 ms | 9.50 |
| magic_protocol | compile | 1.6 ms | 0.9 ms | 1.87 |
| magic_protocol | sample_1e5 | 8.2 ms | 3.8 ms | 2.18 |
| magic_protocol | sample_1e6 | 83.9 ms | 36.7 ms | 2.29 |
| magic_protocol | dem | 2.2 ms | 0.5 ms | 3.96 |
| magic_protocol | compile (cold) | 142.8 ms | 3.4 ms | 41.40 |
| hidden | parse | 0.3 ms | 0.0 ms | 7.89 |
| hidden | compile | 1.5 ms | 0.8 ms | 1.92 |
| hidden | sample_1e5 | 5.1 ms | 2.5 ms | 2.09 |
| hidden | sample_1e6 | 51.0 ms | 24.1 ms | 2.12 |
| hidden | dem | 1.9 ms | 0.4 ms | 4.27 |
| hidden | compile (cold) | 143.7 ms | 3.3 ms | 43.80 |
| shared_gauge | parse | 0.4 ms | 0.0 ms | 8.85 |
| shared_gauge | compile | 1.6 ms | 0.8 ms | 1.93 |
| shared_gauge | sample_1e5 | 8.4 ms | 3.3 ms | 2.58 |
| shared_gauge | sample_1e6 | 82.6 ms | 31.8 ms | 2.60 |
| shared_gauge | dem | 2.1 ms | 0.5 ms | 4.46 |
| shared_gauge | compile (cold) | 145.3 ms | 3.4 ms | 43.06 |
| mid_measure | parse | 0.6 ms | 0.1 ms | 8.69 |
| mid_measure | compile | 1.7 ms | 0.9 ms | 1.83 |
| mid_measure | sample_1e5 | 10.2 ms | 4.5 ms | 2.27 |
| mid_measure | sample_1e6 | 100.9 ms | 42.4 ms | 2.38 |
| mid_measure | dem | 2.2 ms | 0.7 ms | 3.05 |
| mid_measure | compile (cold) | 146.7 ms | 3.6 ms | 40.68 |
| reset_reuse | parse | 0.5 ms | 0.1 ms | 8.74 |
| reset_reuse | compile | 1.6 ms | 0.9 ms | 1.83 |
| reset_reuse | sample_1e5 | 10.5 ms | 4.3 ms | 2.43 |
| reset_reuse | sample_1e6 | 103.9 ms | 40.2 ms | 2.59 |
| reset_reuse | dem | 2.2 ms | 0.6 ms | 3.67 |
| reset_reuse | compile (cold) | 146.3 ms | 3.5 ms | 42.33 |
| x_repetition_gadget | parse | 1.1 ms | 0.1 ms | 7.99 |
| x_repetition_gadget | compile | 2.0 ms | 1.4 ms | 1.45 |
| x_repetition_gadget | sample_1e5 | 10.0 ms | 6.1 ms | 1.63 |
| x_repetition_gadget | sample_1e6 | 95.3 ms | 59.4 ms | 1.60 |
| x_repetition_gadget | dem | 2.6 ms | 1.1 ms | 2.28 |
| x_repetition_gadget | compile (cold) | 144.8 ms | 3.9 ms | 36.77 |
| ccz_twice | parse | 0.2 ms | 0.0 ms | 10.67 |
| ccz_twice | compile | 1.6 ms | 0.7 ms | 2.37 |
| ccz_twice | sample_1e5 | 3.2 ms | 1.6 ms | 2.01 |
| ccz_twice | sample_1e6 | 32.7 ms | 15.7 ms | 2.08 |
| ccz_twice | dem | 2.0 ms | 0.3 ms | 6.57 |
| ccz_twice | compile (cold) | 147.2 ms | 3.1 ms | 47.97 |
| cultivation_d3_faithful | parse | 4.3 ms | 0.4 ms | 11.37 |
| cultivation_d3_faithful | compile | 3.2 ms | 3.4 ms | 0.93 |
| cultivation_d3_faithful | sample_1e5 | 15.5 ms | 3.7 ms | 4.14 |
| cultivation_d3_faithful | sample_1e6 | 142.0 ms | 34.4 ms | 4.13 |
| cultivation_d3_faithful | dem | 5.0 ms | 2.6 ms | 1.91 |
| cultivation_d3_faithful | compile (cold) | 146.4 ms | 6.3 ms | 23.24 |
| ch_cultivation | parse | 0.2 ms | 0.0 ms | 8.53 |
| ch_cultivation | compile | 1.5 ms | 0.7 ms | 2.29 |
| ch_cultivation | sample_1e5 | 0.8 ms | 1.1 ms | 0.68 |
| ch_cultivation | sample_1e6 | 7.2 ms | 11.0 ms | 0.65 |
| ch_cultivation | dem | 1.6 ms | 0.4 ms | 4.23 |
| ch_cultivation | compile (cold) | 144.5 ms | 3.2 ms | 45.72 |
| example ch_cultivation | parse | 0.2 ms | 0.0 ms | 9.80 |
| example ch_cultivation | compile | 1.6 ms | 0.7 ms | 2.33 |
| example ch_cultivation | sample_1e5 | 0.9 ms | 1.1 ms | 0.77 |
| example ch_cultivation | sample_1e6 | 7.1 ms | 10.9 ms | 0.65 |
| example ch_cultivation | dem | 1.7 ms | 0.4 ms | 4.29 |
| example ch_cultivation | compile (cold) | 146.8 ms | 3.1 ms | 47.97 |
| example code_switching_faithful | all | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has no extended detector error model: L0. The test is on the c | XtimDemError: not DEM-expressible: non-deterministic observable L0 (noiseless parity expectation 0.000000, not +-1) | - |
| example code_switching_rate | all | MagicCircuitError: NONDETERMINISTIC_DETECTOR: These detectors / observables are random without noise, so the circuit has no extended detector error model: L0. The test is on the c | XtimDemError: not DEM-expressible: non-deterministic observable L0 (noiseless parity expectation 0.000000, not +-1) | - |
| example color5_cultivation | parse | 7.8 ms | 0.5 ms | 15.75 |
| example color5_cultivation | compile | 13.5 ms | 32.3 ms | 0.42 |
| example color5_cultivation | sample_1e5 | 224.1 ms | 104.5 ms | 2.14 |
| example color5_cultivation | sample_1e6 | 2.27 s | 1.36 s | 1.67 |
| example color5_cultivation | dem | 21.3 ms | 10.0 ms | 2.13 |
| example color5_cultivation | compile (cold) | 173.9 ms | 39.0 ms | 4.46 |
| example cube_ccz | parse | 0.3 ms | 0.0 ms | 13.88 |
| example cube_ccz | compile | 1.3 ms | 0.7 ms | 2.00 |
| example cube_ccz | sample_1e5 | 0.0 ms | 0.7 ms | 0.01 |
| example cube_ccz | sample_1e6 | 0.0 ms | 6.5 ms | 0.00 |
| example cube_ccz | dem | 1.3 ms | 0.3 ms | 4.06 |
| example cube_ccz | compile (cold) | 146.1 ms | 3.4 ms | 43.12 |
| example cultivation_d3_faithful | parse | 1.5 ms | 0.2 ms | 8.76 |
| example cultivation_d3_faithful | compile | 3.1 ms | 3.2 ms | 0.98 |
| example cultivation_d3_faithful | sample_1e5 | 15.5 ms | 3.7 ms | 4.16 |
| example cultivation_d3_faithful | sample_1e6 | 142.7 ms | 34.7 ms | 4.11 |
| example cultivation_d3_faithful | dem | 5.2 ms | 1.8 ms | 2.92 |
| example cultivation_d3_faithful | compile (cold) | 148.8 ms | 6.0 ms | 24.93 |
| example cultivation_d3_rate | parse | 1.5 ms | 0.2 ms | 9.38 |
| example cultivation_d3_rate | compile | 2.4 ms | 1.4 ms | 1.76 |
| example cultivation_d3_rate | sample_1e5 | 3.7 ms | 2.4 ms | 1.55 |
| example cultivation_d3_rate | sample_1e6 | 30.3 ms | 23.3 ms | 1.30 |
| example cultivation_d3_rate | dem | 4.3 ms | 1.3 ms | 3.44 |
| example cultivation_d3_rate | compile (cold) | 148.9 ms | 3.9 ms | 37.82 |
| example cultivation_d5 | parse | 7.7 ms | 0.6 ms | 12.96 |
| example cultivation_d5 | compile | 13.4 ms | 32.7 ms | 0.41 |
| example cultivation_d5 | sample_1e5 | 240.4 ms | 85.8 ms | 2.80 |
| example cultivation_d5 | sample_1e6 | 2.36 s | 576.0 ms | 4.10 |
| example cultivation_d5 | dem | 23.6 ms | 10.7 ms | 2.21 |
| example cultivation_d5 | compile (cold) | 164.0 ms | 39.5 ms | 4.15 |
| example distillation_15_1_3 | parse | 0.7 ms | 0.0 ms | 15.84 |
| example distillation_15_1_3 | compile | 1.9 ms | 0.9 ms | 2.05 |
| example distillation_15_1_3 | sample_1e5 | 0.4 ms | 1.1 ms | 0.34 |
| example distillation_15_1_3 | sample_1e6 | 2.4 ms | 11.4 ms | 0.21 |
| example distillation_15_1_3 | dem | 2.0 ms | 0.6 ms | 3.45 |
| example distillation_15_1_3 | compile (cold) | 148.1 ms | 3.7 ms | 39.82 |
| example miniature_oracle | parse | 0.3 ms | 0.0 ms | 8.90 |
| example miniature_oracle | compile | 1.6 ms | 0.8 ms | 2.00 |
| example miniature_oracle | sample_1e5 | 0.8 ms | 1.2 ms | 0.71 |
| example miniature_oracle | sample_1e6 | 8.6 ms | 11.6 ms | 0.74 |
| example miniature_oracle | dem | 1.7 ms | 0.4 ms | 4.26 |
| example miniature_oracle | compile (cold) | 147.6 ms | 3.4 ms | 43.79 |
| xdem ccz_toy | parse | 0.2 ms | 0.0 ms | 11.20 |
| xdem ccz_toy | compile | 1.6 ms | 0.7 ms | 2.29 |
| xdem ccz_toy | sample_1e5 | 6.6 ms | 1.4 ms | 4.80 |
| xdem ccz_toy | sample_1e6 | 63.5 ms | 13.2 ms | 4.81 |
| xdem ccz_toy | dem | 2.1 ms | 0.3 ms | 7.41 |
| xdem ccz_toy | compile (cold) | 146.8 ms | 3.2 ms | 45.24 |
| xdem ccz_toy_obs | parse | 0.2 ms | 0.0 ms | 10.60 |
| xdem ccz_toy_obs | compile | 1.6 ms | 0.7 ms | 2.41 |
| xdem ccz_toy_obs | sample_1e5 | 6.3 ms | 1.5 ms | 4.31 |
| xdem ccz_toy_obs | sample_1e6 | 63.1 ms | 14.3 ms | 4.42 |
| xdem ccz_toy_obs | dem | 2.0 ms | 0.3 ms | 7.69 |
| xdem ccz_toy_obs | compile (cold) | 145.0 ms | 3.2 ms | 45.88 |
| xdem ccz_toy_obs_p5 | parse | 0.2 ms | 0.0 ms | 12.60 |
| xdem ccz_toy_obs_p5 | compile | 1.6 ms | 0.7 ms | 2.32 |
| xdem ccz_toy_obs_p5 | sample_1e5 | 27.4 ms | 2.6 ms | 10.46 |
| xdem ccz_toy_obs_p5 | sample_1e6 | 274.5 ms | 25.5 ms | 10.77 |
| xdem ccz_toy_obs_p5 | dem | 2.0 ms | 0.3 ms | 6.20 |
| xdem ccz_toy_obs_p5 | compile (cold) | 146.3 ms | 3.2 ms | 45.28 |
| xdem code_switching_faithful_noobs | parse | 1.5 ms | 0.2 ms | 8.56 |
| xdem code_switching_faithful_noobs | compile | 2.7 ms | 2.6 ms | 1.04 |
| xdem code_switching_faithful_noobs | sample_1e5 | 6.7 ms | 2.2 ms | 3.03 |
| xdem code_switching_faithful_noobs | sample_1e6 | 53.1 ms | 20.6 ms | 2.57 |
| xdem code_switching_faithful_noobs | dem | 3.8 ms | 1.6 ms | 2.36 |
| xdem code_switching_faithful_noobs | compile (cold) | 150.9 ms | 5.4 ms | 27.89 |
| xdem code_switching_rate_noobs | parse | 1.5 ms | 0.2 ms | 9.09 |
| xdem code_switching_rate_noobs | compile | 2.4 ms | 2.1 ms | 1.15 |
| xdem code_switching_rate_noobs | sample_1e5 | 1.5 ms | 1.8 ms | 0.85 |
| xdem code_switching_rate_noobs | sample_1e6 | 9.7 ms | 17.5 ms | 0.55 |
| xdem code_switching_rate_noobs | dem | 3.2 ms | 1.3 ms | 2.49 |
| xdem code_switching_rate_noobs | compile (cold) | 149.8 ms | 5.0 ms | 29.92 |
| xdem distillation_15_1_3_gatenoise | parse | 0.8 ms | 0.1 ms | 13.59 |
| xdem distillation_15_1_3_gatenoise | compile | 2.3 ms | 1.3 ms | 1.79 |
| xdem distillation_15_1_3_gatenoise | sample_1e5 | 4.1 ms | 1.7 ms | 2.41 |
| xdem distillation_15_1_3_gatenoise | sample_1e6 | 39.4 ms | 16.2 ms | 2.43 |
| xdem distillation_15_1_3_gatenoise | dem | 2.9 ms | 0.8 ms | 3.78 |
| xdem distillation_15_1_3_gatenoise | compile (cold) | 150.1 ms | 4.2 ms | 35.88 |
| xdem ex422_obs | parse | 0.5 ms | 0.0 ms | 9.74 |
| xdem ex422_obs | compile | 1.6 ms | 0.8 ms | 2.16 |
| xdem ex422_obs | sample_1e5 | 0.8 ms | 1.2 ms | 0.66 |
| xdem ex422_obs | sample_1e6 | 8.4 ms | 13.0 ms | 0.65 |
| xdem ex422_obs | dem | 1.6 ms | 0.6 ms | 2.84 |
| xdem ex422_obs | compile (cold) | 149.2 ms | 3.4 ms | 43.85 |
| xdem rm15rep | parse | 0.9 ms | 0.1 ms | 12.99 |
| xdem rm15rep | compile | 2.4 ms | 1.2 ms | 2.02 |
| xdem rm15rep | sample_1e5 | 9.9 ms | 3.0 ms | 3.29 |
| xdem rm15rep | sample_1e6 | 91.0 ms | 28.1 ms | 3.23 |
| xdem rm15rep | dem | 2.9 ms | 0.9 ms | 3.37 |
| xdem rm15rep | compile (cold) | 148.2 ms | 4.1 ms | 35.72 |
| xdem tdag_cycle | parse | 0.1 ms | 0.0 ms | 9.58 |
| xdem tdag_cycle | compile | 1.4 ms | 0.6 ms | 2.25 |
| xdem tdag_cycle | sample_1e5 | 10.7 ms | 3.4 ms | 3.15 |
| xdem tdag_cycle | sample_1e6 | 106.6 ms | 34.2 ms | 3.12 |
| xdem tdag_cycle | dem | 1.8 ms | 0.3 ms | 5.53 |
| xdem tdag_cycle | compile (cold) | 150.3 ms | 3.2 ms | 46.46 |
| xdem toy2obs | parse | 0.5 ms | 0.0 ms | 11.12 |
| xdem toy2obs | compile | 1.7 ms | 0.8 ms | 2.01 |
| xdem toy2obs | sample_1e5 | 6.1 ms | 2.5 ms | 2.42 |
| xdem toy2obs | sample_1e6 | 55.2 ms | 25.1 ms | 2.19 |
| xdem toy2obs | dem | 2.1 ms | 0.5 ms | 4.52 |
| xdem toy2obs | compile (cold) | 147.6 ms | 4.2 ms | 35.16 |

## gates

| case | step | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| cs_ccz x10 | parse | 0.7 ms | 0.1 ms | 11.79 |
| cs_ccz x10 | compile | 3.1 ms | 1.3 ms | 2.44 |
| cs_ccz x10 | sample_1e5 | 77.2 ms | 8.9 ms | 8.65 |
| cs_ccz x10 | sample_1e6 | 756.3 ms | 68.1 ms | 11.11 |
| cs_ccz x10 | dem | 3.9 ms | 0.8 ms | 5.07 |
| cs_ccz x10 | compile (cold) | 150.0 ms | 4.2 ms | 35.43 |
| cs_ccz x100 | parse | 5.8 ms | 0.4 ms | 13.29 |
| cs_ccz x100 | compile | 17.2 ms | 21.2 ms | 0.81 |
| cs_ccz x100 | sample_1e5 | 540.9 ms | 1.55 s | 0.35 |
| cs_ccz x100 | sample_1e6 | 5.44 s | 14.17 s | 0.38 |
| cs_ccz x100 | dem | 23.9 ms | 8.0 ms | 3.00 |
| cs_ccz x100 | compile (cold) | 176.3 ms | 39.0 ms | 4.52 |
| cs_ccz x1000 | parse | 59.7 ms | 4.5 ms | 13.14 |
| cs_ccz x1000 | compile | 171.6 ms | 9.61 s | 0.02 |
| cs_ccz x1000 | sample_1e5 | 5.49 s | 128.14 s | 0.04 |
| cs_ccz x1000 | sample_1e6 | skipped | skipped | - |
| cs_ccz x1000 | dem | 223.1 ms | 341.8 ms | 0.65 |
| cs_ccz x1000 | compile (cold) | 349.5 ms | 23.29 s | 0.02 |
| ch x10 | parse | 0.6 ms | 0.1 ms | 11.81 |
| ch x10 | compile | 2.0 ms | 1.0 ms | 1.93 |
| ch x10 | sample_1e5 | 28.3 ms | 7.2 ms | 3.95 |
| ch x10 | sample_1e6 | 270.8 ms | 66.4 ms | 4.08 |
| ch x10 | dem | 2.5 ms | 1.0 ms | 2.45 |
| ch x10 | compile (cold) | 141.4 ms | 3.5 ms | 40.06 |
| ch x100 | parse | 3.7 ms | 0.4 ms | 9.06 |
| ch x100 | compile | 6.9 ms | 26.1 ms | 0.27 |
| ch x100 | sample_1e5 | 152.5 ms | 962.6 ms | 0.16 |
| ch x100 | sample_1e6 | 1.54 s | 89.94 s | 0.02 |
| ch x100 | dem | 9.8 ms | 10.5 ms | 0.93 |
| ch x100 | compile (cold) | 164.8 ms | 30.1 ms | 5.47 |
| ch x1000 | parse | 69.1 ms | 4.6 ms | 14.95 |
| ch x1000 | compile | 58.7 ms | 6.93 s | 0.01 |
| ch x1000 | sample_1e5 | 1.05 s | 3.32 s | 0.32 |
| ch x1000 | sample_1e6 | skipped | skipped | - |
| ch x1000 | dem | 73.5 ms | 689.7 ms | 0.11 |
| ch x1000 | compile (cold) | 227.4 ms | 6.97 s | 0.03 |
| tpp x10 | parse | 0.6 ms | 0.1 ms | 7.55 |
| tpp x10 | compile | 2.2 ms | 1.0 ms | 2.07 |
| tpp x10 | sample_1e5 | 17.9 ms | 4.9 ms | 3.66 |
| tpp x10 | sample_1e6 | 173.6 ms | 48.5 ms | 3.58 |
| tpp x10 | dem | 2.6 ms | 0.8 ms | 3.25 |
| tpp x10 | compile (cold) | 148.8 ms | 3.9 ms | 38.05 |
| tpp x100 | parse | 4.9 ms | 0.7 ms | 7.31 |
| tpp x100 | compile | 8.3 ms | 7.3 ms | 1.15 |
| tpp x100 | sample_1e5 | 77.0 ms | 1.15 s | 0.07 |
| tpp x100 | sample_1e6 | 763.9 ms | 112.62 s | 0.01 |
| tpp x100 | dem | 9.7 ms | 6.3 ms | 1.53 |
| tpp x100 | compile (cold) | 171.6 ms | 12.9 ms | 13.25 |
| tpp x1000 | parse | 54.9 ms | 7.4 ms | 7.39 |
| tpp x1000 | compile | 85.8 ms | 113.0 ms | 0.76 |
| tpp x1000 | sample_1e5 | 761.2 ms | 1.55 s | 0.49 |
| tpp x1000 | sample_1e6 | skipped | skipped | - |
| tpp x1000 | dem | 116.8 ms | 66.6 ms | 1.75 |
| tpp x1000 | compile (cold) | 271.6 ms | 464.8 ms | 0.58 |
| spp x10 | parse | 0.6 ms | 0.1 ms | 10.85 |
| spp x10 | compile | 1.5 ms | 0.4 ms | 3.25 |
| spp x10 | sample_1e5 | 2.2 ms | 2.5 ms | 0.88 |
| spp x10 | sample_1e6 | 17.6 ms | 25.3 ms | 0.70 |
| spp x10 | dem | 1.8 ms | 0.5 ms | 3.82 |
| spp x10 | compile (cold) | 162.3 ms | 3.1 ms | 53.12 |
| spp x100 | parse | 4.0 ms | 0.5 ms | 8.49 |
| spp x100 | compile | 4.7 ms | 2.0 ms | 2.39 |
| spp x100 | sample_1e5 | 17.2 ms | 11.4 ms | 1.51 |
| spp x100 | sample_1e6 | 164.1 ms | 108.2 ms | 1.52 |
| spp x100 | dem | 5.4 ms | 2.5 ms | 2.18 |
| spp x100 | compile (cold) | 156.6 ms | 5.1 ms | 30.87 |
| spp x1000 | parse | 45.5 ms | 6.3 ms | 7.21 |
| spp x1000 | compile | 37.1 ms | 18.1 ms | 2.05 |
| spp x1000 | sample_1e5 | 177.7 ms | 103.1 ms | 1.72 |
| spp x1000 | sample_1e6 | skipped | skipped | - |
| spp x1000 | dem | 44.0 ms | 26.1 ms | 1.68 |
| spp x1000 | compile (cold) | 220.3 ms | 25.3 ms | 8.72 |
| feedback x10 | parse | 0.6 ms | 0.0 ms | 12.50 |
| feedback x10 | compile | 1.3 ms | 0.5 ms | 2.79 |
| feedback x10 | sample_1e5 | 2.1 ms | 2.4 ms | 0.88 |
| feedback x10 | sample_1e6 | 15.0 ms | 23.1 ms | 0.65 |
| feedback x10 | dem | 1.6 ms | 0.5 ms | 3.43 |
| feedback x10 | compile (cold) | 158.8 ms | 3.2 ms | 50.11 |
| feedback x100 | parse | 4.2 ms | 0.3 ms | 12.94 |
| feedback x100 | compile | 3.1 ms | 1.6 ms | 1.92 |
| feedback x100 | sample_1e5 | 15.3 ms | 9.6 ms | 1.60 |
| feedback x100 | sample_1e6 | 158.7 ms | 90.0 ms | 1.76 |
| feedback x100 | dem | 4.0 ms | 2.0 ms | 2.00 |
| feedback x100 | compile (cold) | 172.4 ms | 5.0 ms | 34.59 |
| feedback x1000 | parse | 43.3 ms | 3.1 ms | 13.83 |
| feedback x1000 | compile | 19.9 ms | 12.0 ms | 1.66 |
| feedback x1000 | sample_1e5 | 159.6 ms | 86.2 ms | 1.85 |
| feedback x1000 | sample_1e6 | skipped | skipped | - |
| feedback x1000 | dem | 29.0 ms | 17.7 ms | 1.64 |
| feedback x1000 | compile (cold) | 187.7 ms | 20.6 ms | 9.12 |

## Where the time goes

Where sdim is slower:

1. `parse` (7 to 16 times xtim, 20 on one case). `sdim.stim_io.from_stim` is Python. It reads each
   Stim line and calls `Circuit.add_gate` once per gate instance: 8,896 calls for the d = 7, 10-round
   memory, about half of its time. xtim parses in C++. One `add_gate` call per Stim line with lists
   of targets would remove most of the calls.
2. `compile (cold)` (2 to 53 times on circuits up to 100 copies). The first `sdim.magic` call in a
   process imports numba and llvmlite and loads the cached kernels, about 150 ms. xtim's extension is
   compiled ahead of time.
3. `compile` on small circuits (1.8 to 3.3 times). A compile costs sdim about 1.3 to 1.5 ms of Python
   whatever the circuit (`xdem ccz_toy` 1.45 ms, `spp x10` 1.28 ms): `_Sweep.__init__` takes 25 to 35 %
   of it, and the rest is `_analyze` (`_build_chains`, `determinism`, `_gauge_shifts`,
   `_build_model`) with a few hundred small NumPy calls (`diff`, `cumsum`, `insert`). xtim compiles
   these circuits in about 0.5 ms. sdim compiles faster on every memory but d = 3 with 2 or 5 rounds
   and d = 5 with 2 rounds (0.44 to 0.86), on `cultivation_d5` and `color5_cultivation` (0.41 and
   0.42), on `cs_ccz x100` and `ch x100`, and on every circuit with 1000 copies of CS and CCZ, CH or
   TPP (0.01 to 0.81).
4. `sample` on small circuits with rotations (1.4 to 11 times: `xdem ccz_toy_obs_p5` 10.5,
   `cs_ccz x10` 8.7 to 11, `xdem ccz_toy` 4.8, `cultivation_d3_faithful` 4.1, `ch x10` 4,
   `tpp x10` 3.6, `xdem rm15rep` 3.3, `cultivation_d5` 2.8 to 4.1, the circuits of qubit_laws.json
   1.6 to 2.6, the memories with 2 rounds and d = 3 with 5 rounds 1.4 to 2.1).
   The rotations are what costs. With the CS, CCZ, T and T_DAG lines removed, sdim samples faster
   than xtim: per 10^5 shots, `cs_ccz x10` takes 1.6 ms in sdim and 2.6 ms in xtim,
   `xdem ccz_toy_obs_p5` 0.5 and 1.6 ms, `xdem rm15rep` 0.6 and 1.8 ms. The rotations add 76, 27 and
   8 ms to sdim and 3.3, 0.9 and 0.9 ms to xtim, 9 to 30 times more in sdim. That time is spent in
   the numba kernel `_sample_chunks_magic` and the rotation terms of the chain form (`_rotate_qubit`
   at q = 2). Since the per-component solve, the cost per shot is linear in the size of the circuit:
   on the tiled CS and CCZ circuit at 10, 30, 100, 300 and 1000 copies sdim takes 0.84, 1.98, 5.58,
   16.6 and 55.3 us per shot (it took 0.76, 2.05, 8.65, 37 and 382 us before).
5. `sample` on the Clifford circuits with 100 and 1000 copies of SPP or feedback (1.5 to 1.85).
   These models have no live axis and go through the native walk of `sdim.dem`. What remains is the
   output: sdim writes one byte per detector, xtim one bit. On `spp x1000` the walk takes 138 ms per
   10^5 shots writing bytes and 108 ms writing the bit-packed rows of `sdim.dem` (`bits` in
   `_draw_blocks`), against 103 ms for xtim. On `feedback x1000`, 122 and 79 ms against 86 ms. The
   200 MB of output at 1000 copies also costs its page faults.
6. `dem` (1.3 to 7.7 times, except at 1000 copies). Python string building in
   `MagicDetectorErrorModel._text` (one f-string per entry), one name per mechanism
   (`MagicModel.source`), and `_Sweep` making `CircuitInstruction` objects from the operation store.
   xtim writes the text in C++.

Where sdim is faster:

1. Sampling the larger memories (d = 5 with 10 rounds: 0.13 to 0.20, d = 7 with 10 rounds: 0.04 to
   0.06) and the circuits with 100 or 1000 copies of CS and CCZ, CH or TPP (0.04 to 0.49).
   `cs_ccz x1000` takes 5.5 s per 10^5 shots in sdim and 128 s in xtim. xtim's twirl sampler costs
   more per shot than linear in the size of the circuit: per shot on the tiled CS and CCZ circuit at
   10, 30, 100, 300 and 1000 copies, xtim takes 0.14, 1.6, 15.6, 119 and 1355 us (10^4 shots, one
   core), against sdim's 0.84 to 55.3 us above.
2. `sample_1e6` on `ch x100` and `tpp x100` (0.02 and 0.01). xtim's cost per shot grows with the
   number of shots one sampler has drawn on these circuits: on `ch x100`, successive calls of 10^5
   shots take 1.0, 3.4, 7.4 and 6.5 s, while the process grows by about 35 MB per call (the returned
   arrays are 2.5 MB). A fresh sampler is back at 1.0 s. `sample(10**6)` takes about 100 s there,
   against 10 times the 10^5 time on the other circuits. sdim's cost per shot does not change between
   calls.
3. `compile` and `dem` with 1000 copies of CS and CCZ or CH: xtim compiles `cs_ccz x1000` in 9.6 s and
   `ch x1000` in 6.9 s, sdim in 0.17 and 0.06 s.

`example cube_ccz` (0.01 and 0.00) is not a like-for-like case: the circuit has no detector and no
observable, so sdim returns empty rows without drawing. The two `code_switching` examples are refused
by both tools (their observable L0 is random without noise). `xdem code_switching_*_noobs` are the
same circuits without their observables, which both tools accept.
