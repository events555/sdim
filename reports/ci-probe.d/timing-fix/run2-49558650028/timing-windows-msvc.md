### wp7-probe timing-fix windows-msvc

variants: 19 of 30 rounds in 402 s (CUT); A/B: 30 of 30 rounds in 89 s; 0 failed processes; Python 3.13.17 on win32

PROBE-FORK leg=windows-msvc skipped=yes (no os.fork on Windows)

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 38 | 0.961635 | 0.983832 | 1.00277 | 1.04392 | 1.35 | 0/38 |
| expo_plain_seq_wall_N3_warm | 76 | 0.812803 | 0.987217 | 1.00958 | 1.08998 | 1.35 | 0/76 |
| expo_plain_seq_wall_N7 | 38 | 0.969959 | 0.986056 | 1.00445 | 1.04268 | 1.35 | 0/38 |
| expo_plain_seq_wall_N7_warm | 76 | 0.881227 | 0.98503 | 1.00333 | 1.02021 | 1.35 | 0/76 |
| expo_plain_seq_wall_N11 | 38 | 0.969959 | 0.986056 | 0.999334 | 1.02198 | 1.35 | 0/38 |
| expo_plain_seq_wall_N11_warm | 76 | 0.938006 | 0.984486 | 0.99685 | 1.01373 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N3 | 38 | 0.96166 | 0.983855 | 1.0028 | 1.04394 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N3_warm | 76 | 0.812832 | 0.987257 | 1.00962 | 1.09001 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N7 | 38 | 0.969988 | 0.986075 | 1.00448 | 1.04272 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N7_warm | 76 | 0.881245 | 0.98506 | 1.00336 | 1.02024 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N11 | 38 | 0.969988 | 0.986075 | 0.999372 | 1.02201 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N11_warm | 76 | 0.938036 | 0.984516 | 0.996884 | 1.01377 | 1.35 | 0/76 |
| expo_plain_inter_wall_N7 | 38 | 0.920312 | 0.938981 | 0.947391 | 0.958491 | 1.35 | 0/38 |
| expo_plain_inter_wall_N7_warm | 76 | 0.921701 | 0.936566 | 0.950477 | 0.961799 | 1.35 | 0/76 |
| expo_plain_inter_wall_N11 | 38 | 0.920312 | 0.939402 | 0.947211 | 0.953948 | 1.35 | 0/38 |
| expo_plain_inter_wall_N11_warm | 76 | 0.923153 | 0.936566 | 0.947574 | 0.961799 | 1.35 | 0/76 |
| expo_plain_inter_wall_N15 | 38 | 0.920312 | 0.938636 | 0.946336 | 0.948355 | 1.35 | 0/38 |
| expo_plain_inter_wall_N15_warm | 76 | 0.920226 | 0.935801 | 0.945959 | 0.961799 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N7 | 38 | 0.920339 | 0.939017 | 0.947433 | 0.95854 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N7_warm | 76 | 0.921735 | 0.93661 | 0.950519 | 0.961856 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N11 | 38 | 0.920339 | 0.939434 | 0.947241 | 0.953982 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N11_warm | 76 | 0.923177 | 0.93661 | 0.947616 | 0.961856 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N15 | 38 | 0.920339 | 0.938663 | 0.946358 | 0.94839 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N15_warm | 76 | 0.920287 | 0.935833 | 0.946015 | 0.961856 | 1.35 | 0/76 |
| expo_tables_seq_wall_N3 | 8 | 0.973461 | 1.00704 | 1.01742 | 1.02174 | 1.35 | 0/8 |
| expo_tables_seq_wall_N3_warm | 16 | 0.992524 | 1.0091 | 1.02498 | 1.03004 | 1.35 | 0/16 |
| expo_tables_seq_wall_N7 | 8 | 1.0036 | 1.01266 | 1.01734 | 1.02045 | 1.35 | 0/8 |
| expo_tables_seq_wall_N7_warm | 16 | 0.989301 | 1.01746 | 1.02661 | 1.02902 | 1.35 | 0/16 |
| expo_tables_seq_wall_N11 | 8 | 1.00553 | 1.01266 | 1.01543 | 1.01592 | 1.35 | 0/8 |
| expo_tables_seq_wall_N11_warm | 16 | 1.00424 | 1.01594 | 1.02528 | 1.02673 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N3 | 8 | 0.973485 | 1.00705 | 1.01743 | 1.02175 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N3_warm | 16 | 0.992536 | 1.00911 | 1.02498 | 1.03004 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N7 | 8 | 1.00361 | 1.01268 | 1.01735 | 1.02045 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N7_warm | 16 | 0.989313 | 1.01746 | 1.02662 | 1.02903 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N11 | 8 | 1.00555 | 1.01268 | 1.01544 | 1.01593 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N11_warm | 16 | 1.00426 | 1.01595 | 1.02528 | 1.02674 | 1.35 | 0/16 |
| expo_tables_inter_wall_N7 | 8 | 0.998294 | 1.00179 | 1.00619 | 1.01318 | 1.35 | 0/8 |
| expo_tables_inter_wall_N7_warm | 16 | 0.978501 | 1.00334 | 1.00645 | 1.01026 | 1.35 | 0/16 |
| expo_tables_inter_wall_N11 | 8 | 1.00045 | 1.00212 | 1.00564 | 1.00594 | 1.35 | 0/8 |
| expo_tables_inter_wall_N11_warm | 16 | 0.978501 | 1.00144 | 1.00606 | 1.00676 | 1.35 | 0/16 |
| expo_tables_inter_wall_N15 | 8 | 1.00045 | 1.00245 | 1.00598 | 1.00608 | 1.35 | 0/8 |
| expo_tables_inter_wall_N15_warm | 16 | 0.98199 | 1.00191 | 1.00663 | 1.00999 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N7 | 8 | 0.9983 | 1.0018 | 1.0062 | 1.01319 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N7_warm | 16 | 0.978508 | 1.00335 | 1.00646 | 1.01026 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N11 | 8 | 1.00045 | 1.00213 | 1.00564 | 1.00595 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N11_warm | 16 | 0.978508 | 1.00145 | 1.00606 | 1.00678 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N15 | 8 | 1.00045 | 1.00245 | 1.00599 | 1.00609 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N15_warm | 16 | 0.982005 | 1.00192 | 1.00664 | 1.00999 | 1.35 | 0/16 |
| law_wall_one | 19 | 0.178113 | 0.181589 | 0.194515 | 0.268742 | 1 | 0/19 |
| law_wall_best3 | 19 | 0.160574 | 0.165129 | 0.170174 | 0.205313 | 1 | 0/19 |
| law_wall_one_warm | 57 | 0.159989 | 0.167033 | 0.188244 | 0.209265 | 1 | 0/57 |
| law_wall_best3_warm | 19 | 0.159989 | 0.16454 | 0.175121 | 0.18832 | 1 | 0/19 |
| law_cpu_one | 19 | 0.178111 | 0.181587 | 0.194513 | 0.26874 | 1 | 0/19 |
| law_cpu_best3 | 19 | 0.160573 | 0.165128 | 0.170173 | 0.205312 | 1 | 0/19 |
| law_cpu_one_warm | 57 | 0.159987 | 0.167032 | 0.188242 | 0.209264 | 1 | 0/57 |
| law_cpu_best3_warm | 19 | 0.159987 | 0.164539 | 0.17512 | 0.188319 | 1 | 0/19 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 1.2 | 1.22 | 1.24 | 1.55 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.71 | 1.74 | 1.76 | 1.93 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
