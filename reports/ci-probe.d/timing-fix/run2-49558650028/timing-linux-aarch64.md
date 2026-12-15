### wp7-probe timing-fix linux-aarch64

variants: 30 of 30 rounds in 414 s; A/B: 30 of 30 rounds in 63 s; 0 failed processes; Python 3.13.18 on linux

PROBE-FORK leg=linux-aarch64 n=20 failures=0 min=1.91 median=1.93 max=16.31 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.932173 | 0.961833 | 0.971201 | 0.978663 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.942834 | 0.968074 | 0.982734 | 0.999098 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.948391 | 0.969145 | 0.979558 | 0.984712 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.948726 | 0.972614 | 0.986598 | 0.997042 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.948538 | 0.970378 | 0.979816 | 0.988648 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.915677 | 0.972716 | 0.985875 | 0.996093 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.934229 | 0.962276 | 0.971699 | 0.979092 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.943324 | 0.968499 | 0.982995 | 0.999438 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.948789 | 0.969487 | 0.980083 | 0.985251 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.949112 | 0.97288 | 0.987032 | 0.997549 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.948867 | 0.970809 | 0.98025 | 0.988774 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.916113 | 0.973098 | 0.985623 | 0.996571 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.93066 | 0.939562 | 0.944555 | 0.949536 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.923577 | 0.941001 | 0.947747 | 0.957219 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.931757 | 0.939562 | 0.945558 | 0.949536 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.932183 | 0.941502 | 0.947631 | 0.957219 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.931757 | 0.939562 | 0.945558 | 0.949536 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.93049 | 0.941599 | 0.947631 | 0.957219 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.931123 | 0.94015 | 0.945017 | 0.949817 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.923846 | 0.941366 | 0.94815 | 0.957737 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.9321 | 0.94015 | 0.94601 | 0.949817 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.932628 | 0.942025 | 0.948197 | 0.957737 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.9321 | 0.94015 | 0.94601 | 0.949817 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.93094 | 0.94208 | 0.94815 | 0.957737 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.989996 | 0.997207 | 1.00089 | 1.00127 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.986835 | 0.992287 | 0.99944 | 1.00301 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.991319 | 0.996739 | 1.00069 | 1.0022 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.988355 | 0.993747 | 1.00156 | 1.00317 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.991446 | 0.997296 | 1.00171 | 1.0022 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.989245 | 0.993639 | 1.00116 | 1.00425 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.989979 | 0.997253 | 1.00089 | 1.00138 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.986835 | 0.992599 | 0.999478 | 1.00307 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.991437 | 0.996817 | 1.00101 | 1.00231 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.988471 | 0.993757 | 1.00184 | 1.00324 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.991437 | 0.997377 | 1.00201 | 1.00231 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.989239 | 0.993997 | 1.00161 | 1.00429 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.982688 | 0.987515 | 0.989202 | 0.989577 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.981069 | 0.985201 | 0.98977 | 0.990891 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.982688 | 0.987515 | 0.989202 | 0.989577 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.981521 | 0.985098 | 0.989445 | 0.990891 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.982688 | 0.987515 | 0.989202 | 0.989577 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.980969 | 0.985007 | 0.989445 | 0.990891 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.98264 | 0.987583 | 0.98927 | 0.989683 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.981077 | 0.985223 | 0.989842 | 0.990913 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.98264 | 0.987583 | 0.98927 | 0.989683 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.981588 | 0.985153 | 0.989491 | 0.990913 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.98264 | 0.987583 | 0.98927 | 0.989683 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.981055 | 0.985009 | 0.989491 | 0.990913 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.123343 | 0.124207 | 0.125348 | 0.125613 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.11275 | 0.113815 | 0.114619 | 0.11502 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.112905 | 0.114203 | 0.115262 | 0.116383 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.112905 | 0.113881 | 0.11455 | 0.115086 | 1 | 0/30 |
| law_cpu_one | 30 | 0.123325 | 0.124191 | 0.125331 | 0.125528 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.112729 | 0.113801 | 0.114592 | 0.115011 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.112883 | 0.114172 | 0.115232 | 0.116342 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.112883 | 0.113871 | 0.114525 | 0.115072 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.83 | 0.85 | 0.902 | 1.17 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.21 | 1.225 | 1.291 | 1.47 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
