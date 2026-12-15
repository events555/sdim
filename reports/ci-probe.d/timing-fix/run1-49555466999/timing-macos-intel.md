### wp7-probe timing-fix macos-intel

variants: 7 of 30 rounds in 386 s (CUT); A/B: 30 of 30 rounds in 146 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-intel n=20 failures=0 min=3.01 median=3.97 max=24.16 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 14 | 0.918906 | 1.01561 | 1.07538 | 1.08955 | 1.35 | 0/14 |
| expo_plain_seq_wall_N3_warm | 28 | 0.738973 | 1.00657 | 1.0371 | 1.04994 | 1.35 | 0/28 |
| expo_plain_seq_wall_N7 | 14 | 0.962852 | 1.01945 | 1.0726 | 1.10011 | 1.35 | 0/14 |
| expo_plain_seq_wall_N7_warm | 28 | 0.772905 | 1.00398 | 1.02154 | 1.04601 | 1.35 | 0/28 |
| expo_plain_seq_wall_N11 | 14 | 0.962852 | 1.02412 | 1.0445 | 1.08764 | 1.35 | 0/14 |
| expo_plain_seq_wall_N11_warm | 28 | 0.858873 | 1.00619 | 1.02154 | 1.04147 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N3 | 14 | 0.915926 | 1.01577 | 1.07549 | 1.08986 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N3_warm | 28 | 0.739254 | 1.00694 | 1.03745 | 1.05021 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N7 | 14 | 0.954855 | 1.0198 | 1.07266 | 1.10041 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N7_warm | 28 | 0.773292 | 1.0044 | 1.02196 | 1.04632 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N11 | 14 | 0.954855 | 1.02446 | 1.04482 | 1.08757 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N11_warm | 28 | 0.858274 | 1.00651 | 1.02033 | 1.04057 | 1.35 | 0/28 |
| expo_plain_inter_wall_N7 | 14 | 0.967249 | 1.00813 | 1.03326 | 1.10321 | 1.35 | 0/14 |
| expo_plain_inter_wall_N7_warm | 28 | 0.944796 | 0.998212 | 1.03035 | 1.08841 | 1.35 | 0/28 |
| expo_plain_inter_wall_N11 | 14 | 0.989486 | 1.00647 | 1.02723 | 1.10321 | 1.35 | 0/14 |
| expo_plain_inter_wall_N11_warm | 28 | 0.957626 | 1.00183 | 1.02427 | 1.08841 | 1.35 | 0/28 |
| expo_plain_inter_wall_N15 | 14 | 0.989486 | 1.00523 | 1.02688 | 1.10321 | 1.35 | 0/14 |
| expo_plain_inter_wall_N15_warm | 28 | 0.957626 | 0.999159 | 1.01958 | 1.06413 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N7 | 14 | 0.966307 | 1.00852 | 1.03342 | 1.08796 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N7_warm | 28 | 0.945159 | 0.998487 | 1.03058 | 1.08607 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N11 | 14 | 0.989865 | 1.00684 | 1.02752 | 1.08796 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N11_warm | 28 | 0.957832 | 1.002 | 1.02477 | 1.08607 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N15 | 14 | 0.989865 | 1.00499 | 1.0272 | 1.08796 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N15_warm | 28 | 0.957832 | 0.999482 | 1.01742 | 1.06451 | 1.35 | 0/28 |
| expo_tables_seq_wall_N3 | 4 | 1.00254 | 1.04832 | 1.06676 | 1.07453 | 1.35 | 0/4 |
| expo_tables_seq_wall_N3_warm | 8 | 0.806105 | 1.01869 | 1.09314 | 1.21725 | 1.35 | 0/8 |
| expo_tables_seq_wall_N7 | 4 | 1.01205 | 1.03297 | 1.06676 | 1.07453 | 1.35 | 0/4 |
| expo_tables_seq_wall_N7_warm | 8 | 0.863728 | 1.02397 | 1.03066 | 1.03277 | 1.35 | 0/8 |
| expo_tables_seq_wall_N11 | 4 | 1.01423 | 1.03589 | 1.06758 | 1.07453 | 1.35 | 0/4 |
| expo_tables_seq_wall_N11_warm | 8 | 0.863141 | 1.02451 | 1.05854 | 1.10705 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N3 | 4 | 0.993642 | 1.04832 | 1.06679 | 1.07457 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N3_warm | 8 | 0.862868 | 1.01841 | 1.0926 | 1.21528 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N7 | 4 | 1.01002 | 1.03028 | 1.06679 | 1.07457 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N7_warm | 8 | 0.870893 | 1.02332 | 1.03155 | 1.0359 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N11 | 4 | 1.0066 | 1.03583 | 1.06761 | 1.07457 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N11_warm | 8 | 0.862965 | 1.02445 | 1.05781 | 1.1059 | 1.35 | 0/8 |
| expo_tables_inter_wall_N7 | 4 | 0.982542 | 1.0173 | 1.03721 | 1.04034 | 1.35 | 0/4 |
| expo_tables_inter_wall_N7_warm | 8 | 0.998734 | 1.01918 | 1.0867 | 1.14746 | 1.35 | 0/8 |
| expo_tables_inter_wall_N11 | 4 | 0.982542 | 1.0162 | 1.03721 | 1.04034 | 1.35 | 0/4 |
| expo_tables_inter_wall_N11_warm | 8 | 0.998734 | 1.01626 | 1.06314 | 1.13331 | 1.35 | 0/8 |
| expo_tables_inter_wall_N15 | 4 | 0.987846 | 1.01353 | 1.03721 | 1.04034 | 1.35 | 0/4 |
| expo_tables_inter_wall_N15_warm | 8 | 0.993818 | 1.00674 | 1.02889 | 1.03306 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N7 | 4 | 0.982593 | 1.01736 | 1.03725 | 1.04038 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N7_warm | 8 | 0.998752 | 1.01914 | 1.08603 | 1.14658 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N11 | 4 | 0.982593 | 1.01624 | 1.03725 | 1.04038 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N11_warm | 8 | 0.998752 | 1.01615 | 1.06169 | 1.1289 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N15 | 4 | 0.987877 | 1.01356 | 1.03725 | 1.04038 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N15_warm | 8 | 0.993847 | 1.0067 | 1.02877 | 1.03288 | 1.35 | 0/8 |
| law_wall_one | 7 | 0.272361 | 0.305954 | 0.501807 | 0.709159 | 1 | 0/7 |
| law_wall_best3 | 7 | 0.247854 | 0.27778 | 0.312446 | 0.344931 | 1 | 0/7 |
| law_wall_one_warm | 21 | 0.242957 | 0.273647 | 0.441359 | 0.503908 | 1 | 0/21 |
| law_wall_best3_warm | 7 | 0.242957 | 0.270632 | 0.274821 | 0.276582 | 1 | 0/7 |
| law_cpu_one | 7 | 0.270641 | 0.305935 | 0.501253 | 0.707789 | 1 | 0/7 |
| law_cpu_best3 | 7 | 0.247575 | 0.277773 | 0.312299 | 0.344844 | 1 | 0/7 |
| law_cpu_one_warm | 21 | 0.24295 | 0.273546 | 0.441181 | 0.498441 | 1 | 0/21 |
| law_cpu_best3_warm | 7 | 0.24295 | 0.270544 | 0.274707 | 0.276449 | 1 | 0/7 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 1.47 | 1.91 | 2.613 | 3.19 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 2.28 | 2.935 | 3.346 | 4.17 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
