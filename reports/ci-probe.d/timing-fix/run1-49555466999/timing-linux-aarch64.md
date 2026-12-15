### wp7-probe timing-fix linux-aarch64

variants: 30 of 30 rounds in 394 s; A/B: 30 of 30 rounds in 62 s; 0 failed processes; Python 3.13.18 on linux

PROBE-FORK leg=linux-aarch64 n=20 failures=0 min=1.87 median=1.89 max=16.05 cut=no

| quantity | n | min | median | p90 | max | limit | over limit |
|---|---|---|---|---|---|---|---|
| expo_plain_seq_wall_N3 | 60 | 0.93354 | 0.948399 | 0.955459 | 0.966514 | 1.35 | 0/60 |
| expo_plain_seq_wall_N3_warm | 120 | 0.937575 | 0.949944 | 0.958318 | 0.970076 | 1.35 | 0/120 |
| expo_plain_seq_wall_N7 | 60 | 0.935757 | 0.95064 | 0.959186 | 0.973654 | 1.35 | 0/60 |
| expo_plain_seq_wall_N7_warm | 120 | 0.937644 | 0.94926 | 0.960114 | 0.975707 | 1.35 | 0/120 |
| expo_plain_seq_wall_N11 | 60 | 0.935757 | 0.954792 | 0.960986 | 0.973654 | 1.35 | 0/60 |
| expo_plain_seq_wall_N11_warm | 120 | 0.937523 | 0.950633 | 0.960315 | 0.97178 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N3 | 60 | 0.933898 | 0.948831 | 0.955827 | 0.966927 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N3_warm | 120 | 0.938047 | 0.950421 | 0.958749 | 0.970455 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N7 | 60 | 0.936225 | 0.950816 | 0.959278 | 0.974064 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N7_warm | 120 | 0.937971 | 0.949662 | 0.960685 | 0.975316 | 1.35 | 0/120 |
| expo_plain_seq_cpu_N11 | 60 | 0.936225 | 0.955111 | 0.961289 | 0.974064 | 1.35 | 0/60 |
| expo_plain_seq_cpu_N11_warm | 120 | 0.937842 | 0.951013 | 0.960685 | 0.972102 | 1.35 | 0/120 |
| expo_plain_inter_wall_N7 | 60 | 0.936367 | 0.950911 | 0.956277 | 0.962712 | 1.35 | 0/60 |
| expo_plain_inter_wall_N7_warm | 120 | 0.933844 | 0.948032 | 0.955031 | 0.958211 | 1.35 | 0/120 |
| expo_plain_inter_wall_N11 | 60 | 0.942666 | 0.950947 | 0.956277 | 0.962712 | 1.35 | 0/60 |
| expo_plain_inter_wall_N11_warm | 120 | 0.933844 | 0.9482 | 0.955162 | 0.958211 | 1.35 | 0/120 |
| expo_plain_inter_wall_N15 | 60 | 0.942666 | 0.951092 | 0.956397 | 0.962712 | 1.35 | 0/60 |
| expo_plain_inter_wall_N15_warm | 120 | 0.933844 | 0.948432 | 0.955443 | 0.958211 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N7 | 60 | 0.936803 | 0.951265 | 0.956516 | 0.963047 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N7_warm | 120 | 0.934206 | 0.948327 | 0.955409 | 0.95857 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N11 | 60 | 0.942727 | 0.951265 | 0.956516 | 0.963047 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N11_warm | 120 | 0.934206 | 0.948534 | 0.955506 | 0.95857 | 1.35 | 0/120 |
| expo_plain_inter_cpu_N15 | 60 | 0.942727 | 0.951265 | 0.956758 | 0.963047 | 1.35 | 0/60 |
| expo_plain_inter_cpu_N15_warm | 120 | 0.934206 | 0.94874 | 0.955637 | 0.95857 | 1.35 | 0/120 |
| expo_tables_seq_wall_N3 | 10 | 0.989956 | 0.996778 | 0.999654 | 1.0005 | 1.35 | 0/10 |
| expo_tables_seq_wall_N3_warm | 20 | 0.98768 | 0.992926 | 1.00038 | 1.00363 | 1.35 | 0/20 |
| expo_tables_seq_wall_N7 | 10 | 0.992331 | 0.995416 | 0.999044 | 0.99956 | 1.35 | 0/10 |
| expo_tables_seq_wall_N7_warm | 20 | 0.987423 | 0.993897 | 0.997801 | 1.00078 | 1.35 | 0/20 |
| expo_tables_seq_wall_N11 | 10 | 0.992331 | 0.995356 | 0.99905 | 0.99956 | 1.35 | 0/10 |
| expo_tables_seq_wall_N11_warm | 20 | 0.988814 | 0.993887 | 0.997661 | 1.00184 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N3 | 10 | 0.989987 | 0.996845 | 0.99971 | 1.00035 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N3_warm | 20 | 0.987753 | 0.993008 | 1.00042 | 1.00367 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N7 | 10 | 0.992366 | 0.995404 | 0.999074 | 0.999638 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N7_warm | 20 | 0.987524 | 0.993934 | 0.997858 | 1.00106 | 1.35 | 0/20 |
| expo_tables_seq_cpu_N11 | 10 | 0.992366 | 0.995379 | 0.999074 | 0.999638 | 1.35 | 0/10 |
| expo_tables_seq_cpu_N11_warm | 20 | 0.988815 | 0.993927 | 0.997694 | 1.00188 | 1.35 | 0/20 |
| expo_tables_inter_wall_N7 | 10 | 0.988269 | 0.990873 | 0.995642 | 0.996225 | 1.35 | 0/10 |
| expo_tables_inter_wall_N7_warm | 20 | 0.980747 | 0.989119 | 0.990786 | 0.994614 | 1.35 | 0/20 |
| expo_tables_inter_wall_N11 | 10 | 0.988871 | 0.990873 | 0.995642 | 0.996225 | 1.35 | 0/10 |
| expo_tables_inter_wall_N11_warm | 20 | 0.98555 | 0.988363 | 0.990547 | 0.994614 | 1.35 | 0/20 |
| expo_tables_inter_wall_N15 | 10 | 0.988871 | 0.990873 | 0.993266 | 0.995578 | 1.35 | 0/10 |
| expo_tables_inter_wall_N15_warm | 20 | 0.98555 | 0.988926 | 0.990547 | 0.994314 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N7 | 10 | 0.988306 | 0.990911 | 0.995676 | 0.996293 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N7_warm | 20 | 0.980808 | 0.989199 | 0.990811 | 0.994669 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N11 | 10 | 0.988911 | 0.990911 | 0.995676 | 0.996293 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N11_warm | 20 | 0.985704 | 0.988365 | 0.99058 | 0.994669 | 1.35 | 0/20 |
| expo_tables_inter_cpu_N15 | 10 | 0.988911 | 0.990911 | 0.99331 | 0.995607 | 1.35 | 0/10 |
| expo_tables_inter_cpu_N15_warm | 20 | 0.985704 | 0.988963 | 0.99058 | 0.994368 | 1.35 | 0/20 |
| law_wall_one | 30 | 0.12136 | 0.122762 | 0.123894 | 0.124925 | 1 | 0/30 |
| law_wall_best3 | 30 | 0.111244 | 0.112502 | 0.113367 | 0.113769 | 1 | 0/30 |
| law_wall_one_warm | 90 | 0.111397 | 0.112847 | 0.114296 | 0.11532 | 1 | 0/90 |
| law_wall_best3_warm | 30 | 0.111397 | 0.112533 | 0.113604 | 0.114168 | 1 | 0/30 |
| law_cpu_one | 30 | 0.121319 | 0.122755 | 0.123873 | 0.124913 | 1 | 0/30 |
| law_cpu_best3 | 30 | 0.111247 | 0.112505 | 0.113367 | 0.113756 | 1 | 0/30 |
| law_cpu_one_warm | 90 | 0.1114 | 0.112831 | 0.114286 | 0.115321 | 1 | 0/90 |
| law_cpu_best3_warm | 30 | 0.1114 | 0.11253 | 0.1136 | 0.11415 | 1 | 0/30 |
| ab_old_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_old_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_old_seconds | 30 | 0.82 | 0.84 | 0.852 | 1.09 | - | - |
| ab_new_expo | 60 | 0 | 0 | 0 | 0 | 0.5 | 0/60 |
| ab_new_law | 30 | 0 | 0 | 0 | 0 | 0.5 | 0/30 |
| ab_new_seconds | 30 | 1.2 | 1.22 | 1.24 | 1.43 | - | - |

expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that did not pass (limit 0.5), ab_*_seconds the time of the invocation.
