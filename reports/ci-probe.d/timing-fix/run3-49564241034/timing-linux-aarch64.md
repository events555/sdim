### wp7-probe timing-fix linux-aarch64

variants: 30 of 30 rounds in 422 s; A/B: 30 of 30 rounds in 121 s; 0 failed processes; Python 3.13.18 on linux

PROBE-FORK leg=linux-aarch64 n=20 failures=0 min=2.06 median=2.09 max=17.34 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.936851 | 0.965765 | 0.975938 | 0.978293 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.952157 | 0.97569 | 0.988337 | 1.00337 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.961591 | 0.973554 | 0.981851 | 0.990369 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.92096 | 0.980301 | 0.990509 | 1.00073 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.962643 | 0.97613 | 0.983405 | 0.990369 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.924232 | 0.981821 | 0.990862 | 1.00073 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.9371 | 0.966106 | 0.976426 | 0.978877 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.952502 | 0.976442 | 0.988867 | 1.00389 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.961743 | 0.973933 | 0.982207 | 0.990859 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.921269 | 0.980777 | 0.991244 | 1.00104 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.963137 | 0.976548 | 0.983941 | 0.990859 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.92447 | 0.982214 | 0.99132 | 1.00104 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.930769 | 0.940466 | 0.945571 | 0.963523 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.930098 | 0.945184 | 0.951349 | 0.969626 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.930769 | 0.940466 | 0.945571 | 0.967365 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.897763 | 0.94567 | 0.950744 | 0.969626 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.930769 | 0.940466 | 0.945571 | 0.975074 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.934271 | 0.945643 | 0.950918 | 0.969626 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.931154 | 0.941327 | 0.946117 | 0.963996 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.931566 | 0.945626 | 0.9519 | 0.970117 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.931154 | 0.941327 | 0.946117 | 0.967865 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.898291 | 0.946108 | 0.951305 | 0.970117 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.931154 | 0.941327 | 0.946117 | 0.975574 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.934714 | 0.946033 | 0.951521 | 0.970117 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.988475 | 0.992888 | 0.995952 | 0.996374 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.983296 | 0.991997 | 0.996137 | 0.998721 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.988475 | 0.994949 | 0.99665 | 0.99827 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.983296 | 0.992551 | 0.99712 | 0.997607 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.989388 | 0.995047 | 0.996617 | 0.99827 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.983296 | 0.992134 | 0.99712 | 0.997607 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.988546 | 0.992966 | 0.995996 | 0.996421 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.983348 | 0.992046 | 0.99642 | 0.998791 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.988546 | 0.994949 | 0.996696 | 0.998291 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.983348 | 0.99261 | 0.997248 | 0.997698 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.989761 | 0.995043 | 0.996696 | 0.998291 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.983348 | 0.992203 | 0.997248 | 0.997698 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.984198 | 0.987994 | 0.991034 | 0.99161 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.97998 | 0.983722 | 0.986668 | 0.989441 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.984198 | 0.987994 | 0.991034 | 0.99161 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.97998 | 0.983523 | 0.986622 | 0.989441 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.984198 | 0.987994 | 0.991034 | 0.99161 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.97998 | 0.983278 | 0.986627 | 0.989441 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.984238 | 0.988145 | 0.991101 | 0.991661 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.98007 | 0.983896 | 0.986693 | 0.989512 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.984238 | 0.988145 | 0.991101 | 0.991661 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.98007 | 0.983608 | 0.986653 | 0.989512 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.984238 | 0.988145 | 0.991101 | 0.991661 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.98007 | 0.983416 | 0.986687 | 0.989512 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.123109 | 0.124258 | 0.125307 | 0.125732 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.112252 | 0.113632 | 0.114287 | 0.114765 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.11248 | 0.114002 | 0.114812 | 0.116562 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.11248 | 0.113695 | 0.114474 | 0.114525 | 1 | 0/30 |
| law_cpu_one | 30 | 0.123103 | 0.124231 | 0.125279 | 0.125714 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.112229 | 0.113625 | 0.114277 | 0.114748 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.112481 | 0.113991 | 0.114805 | 0.115534 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.112481 | 0.113686 | 0.11446 | 0.114513 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.9 | 0.92 | 0.94 | 1.12 | - | - |
| ab_v1_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_v1_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_v1_seconds | 30 | 1.27 | 1.3 | 1.412 | 1.49 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.75 | 1.78 | 1.832 | 1.98 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
