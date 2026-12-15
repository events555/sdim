### wp7-probe timing-fix linux-x86_64

variants: 30 of 30 rounds in 321 s; A/B: 30 of 30 rounds in 55 s; 0 failed processes; Python 3.13.18 on linux

PROBE-FORK leg=linux-x86_64 n=20 failures=0 min=1.74 median=1.76 max=14.94 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.968419 | 0.980324 | 0.990789 | 0.999617 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.95926 | 0.974578 | 0.98322 | 0.994759 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.972002 | 0.986846 | 0.994376 | 1.00132 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.969968 | 0.98154 | 0.991158 | 0.996617 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.972002 | 0.987284 | 0.994196 | 1.0018 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.972277 | 0.982822 | 0.991441 | 1.00212 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.969168 | 0.980587 | 0.991009 | 0.999849 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.959506 | 0.974939 | 0.98351 | 0.995058 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.972264 | 0.986975 | 0.994681 | 1.00126 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.970243 | 0.98185 | 0.991283 | 0.996994 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.972264 | 0.98748 | 0.994458 | 1.00209 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.972376 | 0.983222 | 0.99171 | 1.00238 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.945858 | 0.96664 | 0.978515 | 0.984273 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.931073 | 0.962815 | 0.974787 | 0.980571 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.945858 | 0.968217 | 0.979249 | 0.984273 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.932129 | 0.963715 | 0.975904 | 0.980571 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.945858 | 0.968587 | 0.979361 | 0.984273 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.932129 | 0.963855 | 0.975884 | 0.980571 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.945973 | 0.96692 | 0.978897 | 0.98456 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.931402 | 0.963126 | 0.975178 | 0.98087 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.945973 | 0.968512 | 0.979571 | 0.98456 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.932426 | 0.96398 | 0.976204 | 0.98087 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.945973 | 0.968904 | 0.979665 | 0.98456 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.932426 | 0.964222 | 0.976178 | 0.98087 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.996115 | 1.00247 | 1.00582 | 1.00872 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.994395 | 1.0058 | 1.00913 | 1.01493 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 1.00263 | 1.00596 | 1.00834 | 1.00995 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.998192 | 1.00606 | 1.01202 | 1.01457 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 1.00264 | 1.00625 | 1.00854 | 1.01193 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 1.00001 | 1.00636 | 1.01188 | 1.01402 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.996195 | 1.00252 | 1.00589 | 1.00875 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.994429 | 1.00583 | 1.00918 | 1.01499 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 1.00265 | 1.00601 | 1.00839 | 1.00996 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.998272 | 1.00606 | 1.01207 | 1.01463 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 1.00267 | 1.0063 | 1.00859 | 1.01196 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 1.00003 | 1.00641 | 1.0119 | 1.01404 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.98854 | 0.991648 | 0.99494 | 0.996896 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.981719 | 0.989089 | 0.992452 | 0.995095 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.987189 | 0.991555 | 0.994916 | 0.996657 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.983525 | 0.988876 | 0.994222 | 0.99671 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.987189 | 0.991663 | 0.996837 | 0.998461 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.986549 | 0.989279 | 0.992742 | 0.99671 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.988811 | 0.991694 | 0.994981 | 0.996942 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.981793 | 0.989273 | 0.992483 | 0.995132 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.987261 | 0.991613 | 0.994959 | 0.996725 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.983586 | 0.988942 | 0.99422 | 0.996737 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.987261 | 0.991716 | 0.996906 | 0.998536 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.986601 | 0.989343 | 0.992803 | 0.996737 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.0942394 | 0.0958301 | 0.0966021 | 0.0981121 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.0865229 | 0.0881537 | 0.088917 | 0.0897256 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.0863987 | 0.0885308 | 0.0894615 | 0.089937 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.0863987 | 0.0882943 | 0.0889547 | 0.0893561 | 1 | 0/30 |
| law_cpu_one | 30 | 0.0942317 | 0.0958122 | 0.0965871 | 0.0980837 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.0865175 | 0.0881424 | 0.0889098 | 0.0897204 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.0863933 | 0.0885124 | 0.0894538 | 0.0899246 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.0863933 | 0.0882851 | 0.0889481 | 0.0893499 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.74 | 0.76 | 0.78 | 1.1 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.02 | 1.04 | 1.051 | 1.15 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
