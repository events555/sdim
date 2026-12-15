### wp7-probe timing-fix linux-x86_64

variants: 30 of 30 rounds in 428 s; A/B: 30 of 30 rounds in 127 s; 0 failed processes; Python 3.13.18 on linux

PROBE-FORK leg=linux-x86_64 n=20 failures=0 min=2.29 median=2.31 max=19.86 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.971055 | 0.988714 | 0.999424 | 1.0162 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.978479 | 0.997956 | 1.00659 | 1.03845 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.987582 | 0.999133 | 1.00754 | 1.0165 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.982502 | 1.00019 | 1.00788 | 1.01612 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.99042 | 1.00292 | 1.01016 | 1.01873 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.982502 | 1.00129 | 1.01124 | 1.01827 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.971318 | 0.988986 | 0.999608 | 1.01642 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.978719 | 0.998126 | 1.00685 | 1.03873 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.987771 | 0.999488 | 1.00772 | 1.01676 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.98271 | 1.00046 | 1.00812 | 1.01617 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.990584 | 1.00316 | 1.01039 | 1.01894 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.98271 | 1.00153 | 1.01136 | 1.01847 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.954421 | 0.968916 | 0.974192 | 0.979132 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.9533 | 0.964601 | 0.971287 | 0.985546 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.954421 | 0.969253 | 0.974192 | 0.979132 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.953502 | 0.96442 | 0.971287 | 0.977391 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.957869 | 0.969238 | 0.974192 | 0.979132 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.95206 | 0.964706 | 0.971477 | 0.975912 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.954831 | 0.9694 | 0.974409 | 0.979402 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.953377 | 0.964879 | 0.971715 | 0.985815 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.954831 | 0.969755 | 0.974409 | 0.979402 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.954036 | 0.964851 | 0.971715 | 0.977667 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.958099 | 0.969521 | 0.974409 | 0.979402 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.953361 | 0.964926 | 0.971732 | 0.976163 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 1.00039 | 1.00949 | 1.01229 | 1.01285 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.995481 | 1.00582 | 1.00905 | 1.01202 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 1.00279 | 1.01035 | 1.01249 | 1.01512 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 1.00168 | 1.00726 | 1.01096 | 1.01299 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 1.00279 | 1.00928 | 1.01176 | 1.01512 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 1.00476 | 1.00881 | 1.01122 | 1.01611 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 1.00078 | 1.00949 | 1.0123 | 1.01306 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.995455 | 1.00593 | 1.00909 | 1.01205 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 1.00283 | 1.0104 | 1.01255 | 1.01514 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 1.00168 | 1.00725 | 1.01102 | 1.01301 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 1.00283 | 1.0093 | 1.01181 | 1.01514 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 1.00494 | 1.00881 | 1.01152 | 1.01614 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.992658 | 0.994468 | 0.999163 | 0.999201 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.986462 | 0.990648 | 0.992792 | 0.99367 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.992658 | 0.994436 | 0.999163 | 0.999201 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.986462 | 0.990725 | 0.992351 | 0.99367 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.992658 | 0.994436 | 0.999163 | 0.999201 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.986462 | 0.990942 | 0.992443 | 0.99367 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.992662 | 0.994563 | 0.999167 | 0.999454 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.986454 | 0.990663 | 0.992805 | 0.993859 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.992785 | 0.994545 | 0.999167 | 0.999454 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.986454 | 0.990772 | 0.992347 | 0.993859 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.992785 | 0.994545 | 0.999167 | 0.999454 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.986454 | 0.990915 | 0.992489 | 0.993859 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.124103 | 0.125457 | 0.12692 | 0.1277 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.114464 | 0.115864 | 0.116948 | 0.117329 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.114201 | 0.116161 | 0.117241 | 0.119181 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.114201 | 0.115714 | 0.116646 | 0.117537 | 1 | 0/30 |
| law_cpu_one | 30 | 0.124084 | 0.125437 | 0.126898 | 0.127692 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.114451 | 0.115847 | 0.116933 | 0.117324 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.114188 | 0.116152 | 0.117188 | 0.119175 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.114188 | 0.115696 | 0.116638 | 0.117512 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.99 | 1.01 | 1.01 | 1.29 | - | - |
| ab_v1_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_v1_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_v1_seconds | 30 | 1.36 | 1.375 | 1.39 | 1.52 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.81 | 1.83 | 1.866 | 1.99 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
