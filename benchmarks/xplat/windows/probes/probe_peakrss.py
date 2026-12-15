# bench_sampling's peak-RSS helpers with /proc absent, as on real Windows (Wine passes rooted Unix
# paths such as /proc/self/status through to the Linux host, which hides this).
import builtins, os, sys
sys.path.append(sys.argv[1])
import bench_sampling as bs
real_open = builtins.open
def windows_open(path, *a, **k):
    if str(path).startswith("/proc/"):
        raise FileNotFoundError(2, "No such file or directory", path)
    return real_open(path, *a, **k)
bs.open = windows_open
print("platform", sys.platform, "| reset_peak_rss:", bs.reset_peak_rss(), flush=True)
for name, call in (("peak_rss_mb()", bs.peak_rss_mb), ("_process_peak_rss_mb(own pid)", lambda: bs._process_peak_rss_mb(os.getpid()))):
    try:
        print(name, "->", call(), flush=True)
    except Exception as e:
        print(name, "raised", type(e).__name__ + ":", e, flush=True)
