### wp7-probe timing-fix macos-arm64

variants: 30 of 30 rounds in 256 s; A/B: 30 of 30 rounds in 80 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-arm64 n=20 failures=0 min=1.28 median=1.29 max=9.36 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.878379 | 0.990004 | 1.02189 | 1.08214 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.885805 | 0.997722 | 1.0428 | 1.10022 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.907944 | 0.99904 | 1.01505 | 1.08207 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.913678 | 1.00278 | 1.02548 | 1.05241 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.929202 | 1.00166 | 1.02014 | 1.08207 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.913678 | 1.00273 | 1.02242 | 1.05296 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.892375 | 0.991302 | 1.02198 | 1.08194 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.88613 | 0.997026 | 1.04202 | 1.10035 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.914465 | 0.999034 | 1.01499 | 1.08205 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.913772 | 1.00293 | 1.02502 | 1.05251 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.92849 | 1.00165 | 1.02025 | 1.08205 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.91773 | 1.00272 | 1.02257 | 1.05294 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.93654 | 0.956408 | 0.970304 | 0.98123 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.940558 | 0.959515 | 0.976621 | 0.994395 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.93654 | 0.95844 | 0.965718 | 0.988689 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.905089 | 0.959347 | 0.976415 | 0.99869 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.933544 | 0.95844 | 0.97145 | 0.988689 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.933773 | 0.960332 | 0.97529 | 0.99869 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.936555 | 0.956994 | 0.970717 | 0.979549 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.940756 | 0.959691 | 0.97651 | 0.994043 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.936761 | 0.958663 | 0.965815 | 0.988235 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.90758 | 0.959974 | 0.975861 | 0.993401 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.936953 | 0.958663 | 0.971202 | 0.988235 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.9339 | 0.960718 | 0.975338 | 0.993401 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.960174 | 1.01267 | 1.03554 | 1.0425 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.943974 | 1.00717 | 1.05661 | 1.06812 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.986749 | 1.01603 | 1.05138 | 1.06913 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.949911 | 1.00915 | 1.02815 | 1.04682 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.986749 | 1.01698 | 1.06069 | 1.06876 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.949911 | 1.00976 | 1.03336 | 1.04094 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.955259 | 1.01238 | 1.03057 | 1.03083 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.943789 | 1.00675 | 1.04753 | 1.06608 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.986659 | 1.01348 | 1.04282 | 1.0691 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.948206 | 1.0088 | 1.02797 | 1.0457 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.986659 | 1.01489 | 1.05145 | 1.06211 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.948206 | 1.00955 | 1.02959 | 1.04067 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.991285 | 0.99617 | 1.01825 | 1.0238 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.967667 | 0.997287 | 1.01987 | 1.02744 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.992467 | 0.995748 | 1.01825 | 1.0238 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.99265 | 0.997014 | 1.01597 | 1.02854 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.992467 | 0.995639 | 1.01825 | 1.0238 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.99267 | 0.99623 | 1.01597 | 1.02854 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.991911 | 0.995989 | 1.0177 | 1.02216 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.967636 | 0.997081 | 1.01693 | 1.02661 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.992646 | 0.995534 | 1.01768 | 1.02196 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.992586 | 0.996825 | 1.01381 | 1.02712 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.992646 | 0.995431 | 1.01768 | 1.02196 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.992645 | 0.996063 | 1.01381 | 1.02712 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.0705705 | 0.0754528 | 0.0888227 | 0.104932 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.0642202 | 0.0664386 | 0.0742955 | 0.0771163 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.0648129 | 0.069049 | 0.0749055 | 0.13281 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.0648129 | 0.0660034 | 0.0741002 | 0.0934945 | 1 | 0/30 |
| law_cpu_one | 30 | 0.070556 | 0.075311 | 0.0810012 | 0.08213 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.064214 | 0.066227 | 0.0740125 | 0.074533 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.064792 | 0.0689985 | 0.0744938 | 0.081116 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.064792 | 0.065947 | 0.0740603 | 0.076306 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.56 | 0.64 | 0.682 | 0.93 | - | - |
| ab_v1_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_v1_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_v1_seconds | 30 | 0.75 | 0.855 | 0.922 | 0.98 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.05 | 1.17 | 1.25 | 1.29 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
