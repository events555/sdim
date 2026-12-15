### wp7-probe timing-fix macos-intel

variants: 7 of 30 rounds in 424 s (CUT); A/B: 30 of 30 rounds in 158 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-intel n=20 failures=1 min=4.65 median=4.83 max=35.36 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 14 | 0.866475 | 0.981723 | 1.03623 | 1.14127 | 1.35 | 0/14 |
| expo_plain_seq_wall_N3_warm | 28 | 0.612375 | 0.99504 | 1.04682 | 1.0925 | 1.35 | 0/28 |
| expo_plain_seq_wall_N7 | 14 | 0.923523 | 1.00525 | 1.02744 | 1.07472 | 1.35 | 0/14 |
| expo_plain_seq_wall_N7_warm | 28 | 0.832002 | 0.996909 | 1.04925 | 1.07313 | 1.35 | 0/28 |
| expo_plain_seq_wall_N11 | 14 | 0.941723 | 1.00328 | 1.0293 | 1.04603 | 1.35 | 0/14 |
| expo_plain_seq_wall_N11_warm | 28 | 0.843385 | 0.996909 | 1.0388 | 1.08794 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N3 | 14 | 0.866841 | 0.982144 | 1.03656 | 1.04324 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N3_warm | 28 | 0.612749 | 0.992817 | 1.038 | 1.08882 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N7 | 14 | 0.923871 | 1.00568 | 1.02686 | 1.07517 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N7_warm | 28 | 0.832363 | 0.995338 | 1.04921 | 1.07093 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N11 | 14 | 0.942067 | 1.00368 | 1.02912 | 1.04643 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N11_warm | 28 | 0.851412 | 0.9973 | 1.03918 | 1.08668 | 1.35 | 0/28 |
| expo_plain_inter_wall_N7 | 14 | 0.951654 | 1.00212 | 1.04631 | 1.08752 | 1.35 | 0/14 |
| expo_plain_inter_wall_N7_warm | 28 | 0.865524 | 0.997609 | 1.04753 | 1.07765 | 1.35 | 0/28 |
| expo_plain_inter_wall_N11 | 14 | 0.972314 | 1.00231 | 1.06197 | 1.09237 | 1.35 | 0/14 |
| expo_plain_inter_wall_N11_warm | 28 | 0.956318 | 1.01435 | 1.0481 | 1.06963 | 1.35 | 0/28 |
| expo_plain_inter_wall_N15 | 14 | 0.980636 | 1.00256 | 1.05021 | 1.08286 | 1.35 | 0/14 |
| expo_plain_inter_wall_N15_warm | 28 | 0.967829 | 1.01545 | 1.05204 | 1.06963 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N7 | 14 | 0.951839 | 1.00254 | 1.0464 | 1.08777 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N7_warm | 28 | 0.865833 | 0.996446 | 1.04787 | 1.07768 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N11 | 14 | 0.971991 | 1.00266 | 1.06229 | 1.09261 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N11_warm | 28 | 0.956568 | 1.01467 | 1.04845 | 1.06496 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N15 | 14 | 0.980847 | 1.0029 | 1.05052 | 1.08312 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N15_warm | 28 | 0.967952 | 1.01479 | 1.05192 | 1.06904 | 1.35 | 0/28 |
| expo_tables_seq_wall_N3 | 4 | 0.889603 | 0.989168 | 1.11863 | 1.17201 | 1.35 | 0/4 |
| expo_tables_seq_wall_N3_warm | 8 | 0.871334 | 0.989361 | 1.07263 | 1.12347 | 1.35 | 0/8 |
| expo_tables_seq_wall_N7 | 4 | 0.980266 | 1.02178 | 1.13484 | 1.17201 | 1.35 | 0/4 |
| expo_tables_seq_wall_N7_warm | 8 | 0.891725 | 1.03285 | 1.08343 | 1.09962 | 1.35 | 0/8 |
| expo_tables_seq_wall_N11 | 4 | 0.988943 | 1.04826 | 1.11374 | 1.14173 | 1.35 | 0/4 |
| expo_tables_seq_wall_N11_warm | 8 | 0.951003 | 1.02682 | 1.06686 | 1.09962 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N3 | 4 | 0.889381 | 0.984311 | 1.11582 | 1.17216 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N3_warm | 8 | 0.881958 | 0.987584 | 1.06819 | 1.12347 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N7 | 4 | 0.975622 | 1.02183 | 1.13495 | 1.17216 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N7_warm | 8 | 0.891689 | 1.03002 | 1.08243 | 1.09953 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N11 | 4 | 0.988948 | 1.0483 | 1.1136 | 1.14152 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N11_warm | 8 | 0.950626 | 1.02517 | 1.0666 | 1.09953 | 1.35 | 0/8 |
| expo_tables_inter_wall_N7 | 4 | 0.980251 | 1.00121 | 1.019 | 1.02397 | 1.35 | 0/4 |
| expo_tables_inter_wall_N7_warm | 8 | 1.00416 | 1.02325 | 1.04518 | 1.04519 | 1.35 | 0/8 |
| expo_tables_inter_wall_N11 | 4 | 1.00317 | 1.01273 | 1.03005 | 1.0352 | 1.35 | 0/4 |
| expo_tables_inter_wall_N11_warm | 8 | 1.00416 | 1.01603 | 1.03433 | 1.04518 | 1.35 | 0/8 |
| expo_tables_inter_wall_N15 | 4 | 0.981463 | 1.01413 | 1.03005 | 1.0352 | 1.35 | 0/4 |
| expo_tables_inter_wall_N15_warm | 8 | 0.99059 | 1.01603 | 1.03321 | 1.04518 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N7 | 4 | 0.980788 | 0.999538 | 1.01687 | 1.02238 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N7_warm | 8 | 1.00424 | 1.02329 | 1.0443 | 1.04449 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N11 | 4 | 1.00321 | 1.01106 | 1.02895 | 1.03361 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N11_warm | 8 | 1.00424 | 1.01608 | 1.03409 | 1.04449 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N15 | 4 | 0.981485 | 1.01417 | 1.02895 | 1.03361 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N15_warm | 8 | 0.990508 | 1.01608 | 1.03303 | 1.04449 | 1.35 | 0/8 |
| law_wall_one | 7 | 0.329616 | 0.34606 | 0.486421 | 0.584437 | 1 | 0/7 |
| law_wall_best3 | 7 | 0.288181 | 0.30583 | 0.40218 | 0.427576 | 1 | 0/7 |
| law_wall_one_warm | 21 | 0.286121 | 0.33914 | 0.391494 | 0.733135 | 1 | 0/21 |
| law_wall_best3_warm | 7 | 0.286121 | 0.336814 | 0.367866 | 0.381088 | 1 | 0/7 |
| law_cpu_one | 7 | 0.329481 | 0.346048 | 0.485653 | 0.584327 | 1 | 0/7 |
| law_cpu_best3 | 7 | 0.288159 | 0.305825 | 0.401504 | 0.427222 | 1 | 0/7 |
| law_cpu_one_warm | 21 | 0.286113 | 0.338961 | 0.39016 | 0.732653 | 1 | 0/21 |
| law_cpu_best3_warm | 7 | 0.286113 | 0.336731 | 0.367307 | 0.38108 | 1 | 0/7 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 1.92 | 2.06 | 2.342 | 2.65 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 2.88 | 3.03 | 3.546 | 3.88 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
