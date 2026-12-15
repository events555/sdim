### wp7-probe timing-fix macos-intel

variants: 7 of 30 rounds in 351 s (CUT); A/B: 30 of 30 rounds in 238 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-intel n=20 failures=0 min=3.31 median=3.92 max=25.32 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 14 | 0.830447 | 0.989549 | 1.10587 | 1.28071 | 1.35 | 0/14 |
| expo_plain_seq_wall_N3_warm | 28 | 0.891552 | 0.995834 | 1.06957 | 1.11908 | 1.35 | 0/28 |
| expo_plain_seq_wall_N7 | 14 | 0.815776 | 1.00681 | 1.0414 | 1.15035 | 1.35 | 0/14 |
| expo_plain_seq_wall_N7_warm | 28 | 0.912084 | 0.999653 | 1.02429 | 1.109 | 1.35 | 0/28 |
| expo_plain_seq_wall_N11 | 14 | 0.815004 | 1.00829 | 1.04548 | 1.12115 | 1.35 | 0/14 |
| expo_plain_seq_wall_N11_warm | 28 | 0.906878 | 0.997923 | 1.02914 | 1.07605 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N3 | 14 | 0.830636 | 0.989893 | 1.09853 | 1.28108 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N3_warm | 28 | 0.89181 | 0.996193 | 1.06949 | 1.11216 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N7 | 14 | 0.816098 | 1.00727 | 1.04177 | 1.15075 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N7_warm | 28 | 0.912437 | 0.99981 | 1.02461 | 1.10929 | 1.35 | 0/28 |
| expo_plain_seq_cpu_N11 | 14 | 0.815325 | 1.00883 | 1.04592 | 1.1215 | 1.35 | 0/14 |
| expo_plain_seq_cpu_N11_warm | 28 | 0.907185 | 0.998384 | 1.02942 | 1.07636 | 1.35 | 0/28 |
| expo_plain_inter_wall_N7 | 14 | 0.977373 | 0.994874 | 1.00578 | 1.03021 | 1.35 | 0/14 |
| expo_plain_inter_wall_N7_warm | 28 | 0.947457 | 0.990038 | 1.00333 | 1.01893 | 1.35 | 0/28 |
| expo_plain_inter_wall_N11 | 14 | 0.982459 | 0.99285 | 1.00232 | 1.00379 | 1.35 | 0/14 |
| expo_plain_inter_wall_N11_warm | 28 | 0.955031 | 0.989851 | 1.00521 | 1.01893 | 1.35 | 0/28 |
| expo_plain_inter_wall_N15 | 14 | 0.985323 | 0.994383 | 1.00924 | 1.01247 | 1.35 | 0/14 |
| expo_plain_inter_wall_N15_warm | 28 | 0.964272 | 0.989652 | 1.00333 | 1.01893 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N7 | 14 | 0.977638 | 0.995181 | 1.00596 | 1.03058 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N7_warm | 28 | 0.947824 | 0.989808 | 1.00334 | 1.0192 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N11 | 14 | 0.982748 | 0.993127 | 1.00263 | 1.00419 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N11_warm | 28 | 0.955426 | 0.99017 | 1.00544 | 1.0192 | 1.35 | 0/28 |
| expo_plain_inter_cpu_N15 | 14 | 0.985645 | 0.994665 | 1.00967 | 1.01265 | 1.35 | 0/14 |
| expo_plain_inter_cpu_N15_warm | 28 | 0.96463 | 0.989981 | 1.00289 | 1.0192 | 1.35 | 0/28 |
| expo_tables_seq_wall_N3 | 4 | 0.974237 | 1.02132 | 1.05116 | 1.06328 | 1.35 | 0/4 |
| expo_tables_seq_wall_N3_warm | 8 | 0.932 | 1.0228 | 1.10585 | 1.22298 | 1.35 | 0/8 |
| expo_tables_seq_wall_N7 | 4 | 0.985631 | 1.00739 | 1.06072 | 1.08299 | 1.35 | 0/4 |
| expo_tables_seq_wall_N7_warm | 8 | 0.932 | 1.00779 | 1.09374 | 1.22298 | 1.35 | 0/8 |
| expo_tables_seq_wall_N11 | 4 | 0.997965 | 1.00739 | 1.04346 | 1.05833 | 1.35 | 0/4 |
| expo_tables_seq_wall_N11_warm | 8 | 0.825086 | 1.006 | 1.08374 | 1.19098 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N3 | 4 | 0.974496 | 1.0045 | 1.05026 | 1.06333 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N3_warm | 8 | 0.933849 | 1.02276 | 1.10581 | 1.22302 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N7 | 4 | 0.9857 | 1.0074 | 1.04592 | 1.06184 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N7_warm | 8 | 0.933849 | 1.00784 | 1.09363 | 1.22302 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N11 | 4 | 0.997823 | 1.0074 | 1.04193 | 1.05614 | 1.35 | 0/4 |
| expo_tables_seq_cpu_N11_warm | 8 | 0.825498 | 1.00603 | 1.0836 | 1.19051 | 1.35 | 0/8 |
| expo_tables_inter_wall_N7 | 4 | 1.00221 | 1.00633 | 1.00832 | 1.00883 | 1.35 | 0/4 |
| expo_tables_inter_wall_N7_warm | 8 | 0.995228 | 1.01294 | 1.12627 | 1.19371 | 1.35 | 0/8 |
| expo_tables_inter_wall_N11 | 4 | 1.00221 | 1.00927 | 1.01536 | 1.01705 | 1.35 | 0/4 |
| expo_tables_inter_wall_N11_warm | 8 | 1.00253 | 1.00521 | 1.0472 | 1.09705 | 1.35 | 0/8 |
| expo_tables_inter_wall_N15 | 4 | 1.00221 | 1.00879 | 1.01536 | 1.01705 | 1.35 | 0/4 |
| expo_tables_inter_wall_N15_warm | 8 | 1.00253 | 1.00615 | 1.03076 | 1.04228 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N7 | 4 | 1.00226 | 1.00607 | 1.00832 | 1.00882 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N7_warm | 8 | 0.995265 | 1.01293 | 1.11113 | 1.14314 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N11 | 4 | 1.00226 | 1.00927 | 1.01537 | 1.01706 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N11_warm | 8 | 1.00239 | 1.00521 | 1.06099 | 1.14314 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N15 | 4 | 1.00226 | 1.0088 | 1.01537 | 1.01706 | 1.35 | 0/4 |
| expo_tables_inter_cpu_N15_warm | 8 | 1.00239 | 1.00612 | 1.06099 | 1.14314 | 1.35 | 0/8 |
| law_wall_one | 7 | 0.267428 | 0.292201 | 0.421421 | 0.553738 | 1 | 0/7 |
| law_wall_best3 | 7 | 0.242507 | 0.254144 | 0.279972 | 0.284025 | 1 | 0/7 |
| law_wall_one_warm | 21 | 0.238715 | 0.291006 | 0.419156 | 0.728003 | 1 | 0/21 |
| law_wall_best3_warm | 7 | 0.238715 | 0.264876 | 0.318815 | 0.360529 | 1 | 0/7 |
| law_cpu_one | 7 | 0.267349 | 0.292192 | 0.420891 | 0.55243 | 1 | 0/7 |
| law_cpu_best3 | 7 | 0.242498 | 0.254137 | 0.278667 | 0.28155 | 1 | 0/7 |
| law_cpu_one_warm | 21 | 0.238683 | 0.290906 | 0.359428 | 0.420075 | 1 | 0/21 |
| law_cpu_best3_warm | 7 | 0.238683 | 0.264456 | 0.318315 | 0.359428 | 1 | 0/7 |
| ab_old_expo | 60 | 0 | 0 | 0 | 1 | 0.5 | 1/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 1.35 | 1.635 | 2.062 | 2.39 | - | - |
| ab_v1_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_v1_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_v1_seconds | 30 | 2.08 | 2.47 | 2.921 | 3.67 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 2.99 | 3.575 | 4.191 | 4.87 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
