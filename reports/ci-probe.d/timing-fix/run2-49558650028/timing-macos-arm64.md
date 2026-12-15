### wp7-probe timing-fix macos-arm64

variants: 30 of 30 rounds in 355 s; A/B: 30 of 30 rounds in 75 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-arm64 n=20 failures=0 min=1.63 median=2.17 max=19.11 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.822628 | 1.01917 | 1.09553 | 1.23236 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.61216 | 1.01999 | 1.11849 | 1.33305 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.868838 | 1.01957 | 1.07272 | 1.12679 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.890768 | 1.01768 | 1.07215 | 1.15317 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.880305 | 1.02204 | 1.06369 | 1.08453 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.929716 | 1.01771 | 1.06218 | 1.11153 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.823511 | 1.01989 | 1.09513 | 1.22771 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.612502 | 1.0206 | 1.11443 | 1.32217 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.874788 | 1.02011 | 1.06846 | 1.11979 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.89111 | 1.01709 | 1.07112 | 1.1429 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.881177 | 1.02126 | 1.05818 | 1.08535 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.933556 | 1.01709 | 1.06226 | 1.10731 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.947344 | 0.981733 | 1.02916 | 1.06991 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.95451 | 0.988303 | 1.06553 | 1.13908 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.939762 | 0.979276 | 1.01358 | 1.06991 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.901869 | 0.988601 | 1.02931 | 1.11124 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.942591 | 0.980696 | 1.01002 | 1.06374 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.952733 | 0.987007 | 1.01812 | 1.09332 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.947932 | 0.9824 | 1.02602 | 1.07033 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.954825 | 0.986512 | 1.06031 | 1.13967 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.940287 | 0.980066 | 1.01207 | 1.07033 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.902706 | 0.987003 | 1.02739 | 1.11146 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.943212 | 0.98111 | 1.0087 | 1.06432 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.953063 | 0.985985 | 1.01774 | 1.09326 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.982347 | 1.0097 | 1.04493 | 1.06337 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.888272 | 1.02056 | 1.11444 | 1.11954 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.983738 | 1.01269 | 1.02942 | 1.06337 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.932175 | 1.01053 | 1.03878 | 1.11019 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.983738 | 1.00728 | 1.03258 | 1.11672 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.871684 | 1.01458 | 1.04268 | 1.10973 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.978071 | 1.01025 | 1.04483 | 1.06058 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.874469 | 1.01998 | 1.0986 | 1.11943 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.983906 | 1.01221 | 1.02886 | 1.06058 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.924321 | 1.00925 | 1.03161 | 1.06816 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.983906 | 1.00752 | 1.03292 | 1.11913 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.88226 | 1.01428 | 1.03603 | 1.05254 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.989151 | 1.02582 | 1.098 | 1.17711 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.971032 | 1.01159 | 1.04854 | 1.15384 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.992459 | 1.03467 | 1.09656 | 1.17711 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.895388 | 1.00152 | 1.04854 | 1.14707 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.999353 | 1.03415 | 1.0979 | 1.17409 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.931371 | 1.00428 | 1.07431 | 1.14707 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.988732 | 1.02594 | 1.09542 | 1.17382 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.971205 | 1.01125 | 1.04651 | 1.15372 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.992496 | 1.03462 | 1.0954 | 1.17382 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.965034 | 1.00102 | 1.04651 | 1.14647 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.999193 | 1.03371 | 1.09644 | 1.16739 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.965034 | 1.0043 | 1.07305 | 1.14647 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.0768572 | 0.0898395 | 0.115142 | 0.131615 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.0690749 | 0.0849801 | 0.0987821 | 0.103108 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.0690708 | 0.0987816 | 0.120678 | 0.227089 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.0690708 | 0.0897083 | 0.106038 | 0.11657 | 1 | 0/30 |
| law_cpu_one | 30 | 0.076816 | 0.089816 | 0.113726 | 0.130189 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.069047 | 0.0847865 | 0.0986977 | 0.101263 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.069057 | 0.098336 | 0.116613 | 0.146456 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.069057 | 0.089563 | 0.105045 | 0.107416 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 1 | 0.5 | 5/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.73 | 1.015 | 1.246 | 1.94 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 1 | 0.5 | 2/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 0.96 | 1.395 | 1.97 | 2.46 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
