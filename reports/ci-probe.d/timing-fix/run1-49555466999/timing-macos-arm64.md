### wp7-probe timing-fix macos-arm64

variants: 30 of 30 rounds in 324 s; A/B: 30 of 30 rounds in 45 s; 0 failed processes; Python 3.13.17 on darwin

PROBE-FORK leg=macos-arm64 n=20 failures=0 min=1.28 median=1.38 max=9.52 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.878628 | 1.01108 | 1.06875 | 1.19298 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.655478 | 1.00526 | 1.05757 | 1.18203 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.893572 | 1.01481 | 1.04886 | 1.12775 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.864879 | 1.00865 | 1.04829 | 1.13599 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.893572 | 1.01812 | 1.0412 | 1.0933 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.840686 | 1.00699 | 1.04313 | 1.0948 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.879251 | 1.01068 | 1.06809 | 1.1615 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.662577 | 1.00347 | 1.05858 | 1.21935 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.894622 | 1.01519 | 1.04624 | 1.11931 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.86755 | 1.00825 | 1.04669 | 1.0807 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.894622 | 1.01588 | 1.04116 | 1.08981 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.84313 | 1.00697 | 1.04327 | 1.08082 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.92874 | 0.966471 | 1.00002 | 1.1229 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.912925 | 0.977829 | 1.00601 | 1.10494 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.934799 | 0.969898 | 0.995527 | 1.00975 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.912925 | 0.975829 | 1.00201 | 1.06949 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.934799 | 0.970276 | 0.993504 | 1.00975 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.922764 | 0.976316 | 0.995522 | 1.02238 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.928501 | 0.9669 | 0.99918 | 1.13423 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.913351 | 0.977802 | 1.00203 | 1.10501 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.932827 | 0.966858 | 0.992478 | 1.0101 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.913351 | 0.975461 | 0.998974 | 1.06937 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.932827 | 0.970298 | 0.990804 | 1.0101 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.921532 | 0.975461 | 0.995038 | 1.01566 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.972571 | 1.0129 | 1.05504 | 1.11408 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.601163 | 0.992681 | 1.08275 | 1.10635 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.967446 | 1.01352 | 1.04406 | 1.09899 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.87606 | 0.995141 | 1.04079 | 1.08216 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.903778 | 1.00074 | 1.0204 | 1.03796 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.883501 | 0.993797 | 1.04461 | 1.08216 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.975535 | 1.0124 | 1.05379 | 1.11343 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.735377 | 0.993105 | 1.07896 | 1.10601 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.982678 | 1.01008 | 1.04435 | 1.09536 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.898212 | 0.994676 | 1.04017 | 1.0742 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.914794 | 1.00003 | 1.0198 | 1.03869 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.898212 | 0.99393 | 1.04427 | 1.0742 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.967655 | 1.01441 | 1.04105 | 1.06698 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.952412 | 1.00101 | 1.0303 | 1.06817 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.967655 | 1.01 | 1.03628 | 1.03817 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.952871 | 1.00329 | 1.0351 | 1.04061 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.973138 | 1.01 | 1.03421 | 1.03817 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.960235 | 1.00574 | 1.0351 | 1.04061 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.967496 | 1.01384 | 1.03996 | 1.06594 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.950874 | 1.00131 | 1.02998 | 1.06736 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.969128 | 1.00886 | 1.03587 | 1.03707 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.952985 | 1.00285 | 1.03478 | 1.04011 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.973122 | 1.00886 | 1.03417 | 1.03707 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.96035 | 1.00344 | 1.03478 | 1.04011 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.0738517 | 0.0839625 | 0.0976551 | 0.119434 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.0664908 | 0.0762513 | 0.0852636 | 0.0889895 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.0674654 | 0.0783746 | 0.0973317 | 0.173402 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.0674654 | 0.0739877 | 0.0869337 | 0.114579 | 1 | 0/30 |
| law_cpu_one | 30 | 0.073812 | 0.0832445 | 0.0974621 | 0.117591 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.066489 | 0.0759965 | 0.0851836 | 0.088765 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.067438 | 0.0779015 | 0.0966158 | 0.112309 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.067438 | 0.073952 | 0.0866316 | 0.100027 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.55 | 0.635 | 0.72 | 1.08 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 0.76 | 0.84 | 1.011 | 1.12 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
