# Under Wine, a rooted POSIX path resolves on the current drive; Z: maps to the Linux root.
# probe_proc.py <checkout>\benchmarks (Windows path)
import os, sys
sys.path.append(sys.argv[1])
for cwd in (r"Z:\tmp", "C:\\"):
    os.chdir(cwd)
    print("cwd", cwd, "| exists /proc/self/status:", os.path.exists("/proc/self/status"),
          "| reset_peak_rss:", __import__("bench_sampling").reset_peak_rss(), flush=True)
    try:
        print("   peak_rss_mb:", __import__("bench_sampling").peak_rss_mb(), flush=True)
    except Exception as e:
        print("   peak_rss_mb raised", type(e).__name__, e, flush=True)
