### wp7-probe timing-fix windows-msvc

variants: 19 of 30 rounds in 405 s (CUT); A/B: 30 of 30 rounds in 159 s; 0 failed processes; Python 3.13.17 on win32

PROBE-FORK leg=windows-msvc skipped=yes (no os.fork on Windows)

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 38 | 0.904229 | 0.979873 | 1.00841 | 1.02675 | 1.35 | 0/38 |
| expo_plain_seq_wall_N3_warm | 76 | 0.960211 | 0.992482 | 1.01024 | 1.05281 | 1.35 | 0/76 |
| expo_plain_seq_wall_N7 | 38 | 0.966116 | 0.984985 | 1.00202 | 1.02393 | 1.35 | 0/38 |
| expo_plain_seq_wall_N7_warm | 76 | 0.970004 | 0.988106 | 1.00664 | 1.04261 | 1.35 | 0/76 |
| expo_plain_seq_wall_N11 | 38 | 0.967942 | 0.985813 | 1.0003 | 1.02393 | 1.35 | 0/38 |
| expo_plain_seq_wall_N11_warm | 76 | 0.970004 | 0.987399 | 1.00111 | 1.02166 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N3 | 38 | 0.904241 | 0.979897 | 1.00845 | 1.02677 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N3_warm | 76 | 0.960247 | 0.992507 | 1.01026 | 1.05286 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N7 | 38 | 0.966129 | 0.985016 | 1.00204 | 1.02397 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N7_warm | 76 | 0.970041 | 0.988145 | 1.00666 | 1.04264 | 1.35 | 0/76 |
| expo_plain_seq_cpu_N11 | 38 | 0.967983 | 0.985833 | 1.00033 | 1.02397 | 1.35 | 0/38 |
| expo_plain_seq_cpu_N11_warm | 76 | 0.970041 | 0.987433 | 1.00115 | 1.02169 | 1.35 | 0/76 |
| expo_plain_inter_wall_N7 | 38 | 0.925202 | 0.937173 | 0.947645 | 0.965428 | 1.35 | 0/38 |
| expo_plain_inter_wall_N7_warm | 76 | 0.918127 | 0.933384 | 0.948911 | 0.961763 | 1.35 | 0/76 |
| expo_plain_inter_wall_N11 | 38 | 0.925735 | 0.936896 | 0.942605 | 0.957475 | 1.35 | 0/38 |
| expo_plain_inter_wall_N11_warm | 76 | 0.920782 | 0.934043 | 0.944276 | 0.963391 | 1.35 | 0/76 |
| expo_plain_inter_wall_N15 | 38 | 0.925735 | 0.936896 | 0.943258 | 0.952714 | 1.35 | 0/38 |
| expo_plain_inter_wall_N15_warm | 76 | 0.920782 | 0.934047 | 0.944276 | 0.963391 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N7 | 38 | 0.925296 | 0.937198 | 0.947704 | 0.965452 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N7_warm | 76 | 0.91815 | 0.933433 | 0.948943 | 0.961801 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N11 | 38 | 0.925767 | 0.936927 | 0.942657 | 0.957501 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N11_warm | 76 | 0.920794 | 0.934082 | 0.944342 | 0.963459 | 1.35 | 0/76 |
| expo_plain_inter_cpu_N15 | 38 | 0.925767 | 0.936927 | 0.943305 | 0.952757 | 1.35 | 0/38 |
| expo_plain_inter_cpu_N15_warm | 76 | 0.920794 | 0.934082 | 0.944342 | 0.963459 | 1.35 | 0/76 |
| expo_tables_seq_wall_N3 | 8 | 0.978694 | 1.01095 | 1.02815 | 1.04011 | 1.35 | 0/8 |
| expo_tables_seq_wall_N3_warm | 16 | 0.975882 | 1.01047 | 1.02308 | 1.02796 | 1.35 | 0/16 |
| expo_tables_seq_wall_N7 | 8 | 0.997004 | 1.01581 | 1.02389 | 1.0259 | 1.35 | 0/8 |
| expo_tables_seq_wall_N7_warm | 16 | 0.923904 | 1.0152 | 1.02129 | 1.02796 | 1.35 | 0/16 |
| expo_tables_seq_wall_N11 | 8 | 0.997004 | 1.01361 | 1.02107 | 1.02302 | 1.35 | 0/8 |
| expo_tables_seq_wall_N11_warm | 16 | 0.923904 | 1.01443 | 1.02246 | 1.02796 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N3 | 8 | 0.978704 | 1.01095 | 1.02816 | 1.04012 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N3_warm | 16 | 0.975891 | 1.01048 | 1.02309 | 1.02797 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N7 | 8 | 0.99701 | 1.01581 | 1.02389 | 1.02591 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N7_warm | 16 | 0.923912 | 1.01521 | 1.0213 | 1.02797 | 1.35 | 0/16 |
| expo_tables_seq_cpu_N11 | 8 | 0.99701 | 1.01362 | 1.02108 | 1.02303 | 1.35 | 0/8 |
| expo_tables_seq_cpu_N11_warm | 16 | 0.923912 | 1.01444 | 1.02247 | 1.02797 | 1.35 | 0/16 |
| expo_tables_inter_wall_N7 | 8 | 0.992356 | 1.00356 | 1.01336 | 1.01579 | 1.35 | 0/8 |
| expo_tables_inter_wall_N7_warm | 16 | 0.995442 | 1.00285 | 1.01701 | 1.0344 | 1.35 | 0/16 |
| expo_tables_inter_wall_N11 | 8 | 0.995825 | 1.00451 | 1.01342 | 1.01597 | 1.35 | 0/8 |
| expo_tables_inter_wall_N11_warm | 16 | 0.99753 | 1.00049 | 1.02208 | 1.03431 | 1.35 | 0/16 |
| expo_tables_inter_wall_N15 | 8 | 0.999022 | 1.00288 | 1.01342 | 1.01597 | 1.35 | 0/8 |
| expo_tables_inter_wall_N15_warm | 16 | 0.995824 | 1.00062 | 1.01453 | 1.02088 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N7 | 8 | 0.992369 | 1.00357 | 1.01337 | 1.01579 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N7_warm | 16 | 0.995456 | 1.00286 | 1.01702 | 1.03442 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N11 | 8 | 0.995835 | 1.00452 | 1.01343 | 1.01598 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N11_warm | 16 | 0.997538 | 1.0005 | 1.02209 | 1.03432 | 1.35 | 0/16 |
| expo_tables_inter_cpu_N15 | 8 | 0.999034 | 1.00289 | 1.01343 | 1.01598 | 1.35 | 0/8 |
| expo_tables_inter_cpu_N15_warm | 16 | 0.995832 | 1.00063 | 1.01453 | 1.02089 | 1.35 | 0/16 |
| law_wall_one | 19 | 0.180858 | 0.18469 | 0.193463 | 0.223779 | 1 | 0/19 |
| law_wall_best3 | 19 | 0.165516 | 0.169158 | 0.173877 | 0.201801 | 1 | 0/19 |
| law_wall_one_warm | 57 | 0.1643 | 0.169734 | 0.182016 | 0.213899 | 1 | 0/57 |
| law_wall_best3_warm | 19 | 0.1643 | 0.167581 | 0.17157 | 0.174977 | 1 | 0/19 |
| law_cpu_one | 19 | 0.180855 | 0.184687 | 0.193461 | 0.223776 | 1 | 0/19 |
| law_cpu_best3 | 19 | 0.165513 | 0.169156 | 0.173876 | 0.201799 | 1 | 0/19 |
| law_cpu_one_warm | 57 | 0.164299 | 0.169733 | 0.182015 | 0.213898 | 1 | 0/57 |
| law_cpu_best3_warm | 19 | 0.164299 | 0.16758 | 0.171568 | 0.174976 | 1 | 0/19 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 1.18 | 1.225 | 1.262 | 1.55 | - | - |
| ab_v1_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_v1_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_v1_seconds | 30 | 1.71 | 1.74 | 1.791 | 1.91 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 2.21 | 2.27 | 2.373 | 2.47 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
