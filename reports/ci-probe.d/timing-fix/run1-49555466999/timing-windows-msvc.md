### wp7-probe timing-fix windows-msvc

variants: 30 of 30 rounds in 248 s; A/B: 30 of 30 rounds in 47 s; 0 failed processes; Python 3.13.17 on win32

PROBE-FORK leg=windows-msvc skipped=yes (no os.fork on Windows)

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.68095 | 0.987787 | 0.999899 | 1.06267 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.913002 | 0.992238 | 1.00642 | 1.0571 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.790081 | 0.998929 | 1.00723 | 1.02232 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.975415 | 0.99922 | 1.01083 | 1.02692 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.83555 | 1.00002 | 1.01018 | 1.01399 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.977916 | 1.00083 | 1.01125 | 1.01952 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.680985 | 0.98784 | 0.999925 | 1.0627 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.913047 | 0.992287 | 1.0065 | 1.05711 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.790116 | 0.998962 | 1.00726 | 1.02235 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.975438 | 0.99926 | 1.01085 | 1.02695 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.835575 | 1.00004 | 1.01024 | 1.01402 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.97796 | 1.00084 | 1.01128 | 1.01958 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.922221 | 0.935675 | 0.944918 | 0.993769 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.91948 | 0.931817 | 0.938674 | 0.961859 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.925516 | 0.935675 | 0.944615 | 1.00778 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.922179 | 0.932316 | 0.937991 | 0.961859 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.925516 | 0.935675 | 0.944615 | 1.00778 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.922826 | 0.932445 | 0.938154 | 0.961859 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.922273 | 0.935708 | 0.944929 | 0.993872 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.919522 | 0.931858 | 0.938718 | 0.961951 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.925543 | 0.935708 | 0.944646 | 1.0079 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.922233 | 0.932342 | 0.93802 | 0.961951 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.925543 | 0.935708 | 0.944646 | 1.0079 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.92286 | 0.932494 | 0.938154 | 0.961951 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.987966 | 1.00764 | 1.01066 | 1.01353 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.972158 | 1.004 | 1.00856 | 1.01341 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 1.00397 | 1.00847 | 1.01003 | 1.01059 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.996113 | 1.00614 | 1.0085 | 1.01037 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 1.00375 | 1.00799 | 1.01021 | 1.01088 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.999869 | 1.00624 | 1.00822 | 1.00899 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.987978 | 1.00765 | 1.01066 | 1.01353 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.972167 | 1.004 | 1.00856 | 1.01342 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 1.00397 | 1.00847 | 1.01003 | 1.01059 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.996115 | 1.00615 | 1.0085 | 1.01037 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 1.00376 | 1.00799 | 1.01022 | 1.01089 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.999875 | 1.00624 | 1.00822 | 1.00899 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.984947 | 0.990053 | 0.99241 | 0.994976 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.980103 | 0.985004 | 0.988402 | 0.993296 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.984947 | 0.989647 | 0.991621 | 0.994976 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.980103 | 0.985469 | 0.988562 | 0.990351 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.984947 | 0.989878 | 0.991621 | 0.994976 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.97912 | 0.986026 | 0.988328 | 0.988763 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.984974 | 0.99006 | 0.992409 | 0.99498 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.980123 | 0.985015 | 0.988408 | 0.993308 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.984974 | 0.989653 | 0.99163 | 0.99498 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.980123 | 0.985477 | 0.988572 | 0.990366 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.984974 | 0.989885 | 0.99163 | 0.99498 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.979138 | 0.986031 | 0.988327 | 0.988774 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.0723636 | 0.0733219 | 0.0761176 | 0.0793245 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.0660963 | 0.0670099 | 0.0674031 | 0.0699701 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.0656833 | 0.0669185 | 0.0693245 | 0.0883208 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.0656833 | 0.0666574 | 0.0674219 | 0.069279 | 1 | 0/30 |
| law_cpu_one | 30 | 0.0723628 | 0.0733209 | 0.0761164 | 0.0793234 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.066096 | 0.0670095 | 0.0674025 | 0.0699689 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.0656829 | 0.0669182 | 0.0693242 | 0.0883204 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.0656829 | 0.0666571 | 0.0674217 | 0.0692787 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.66 | 0.67 | 0.671 | 0.89 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 0.87 | 0.88 | 0.911 | 0.98 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
