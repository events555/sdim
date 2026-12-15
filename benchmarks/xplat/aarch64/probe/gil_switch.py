"""Minimal reproducer for the slow stress jobs: the same total pure-Python work, run by one thread
and by 8 threads at the default and at stress_cache.py's 1e-6 s GIL switch interval.  Under
emulation every GIL handoff is a futex syscall, which proot traps unless seccomp is enabled."""
import sys
import threading
import time


def work(n):
    x = 0
    for i in range(n):
        x += i
    return x


def run(threads, n, interval):
    sys.setswitchinterval(interval)
    barrier = threading.Barrier(threads)

    def body():
        barrier.wait()
        work(n // threads)

    ts = [threading.Thread(target=body) for _ in range(threads)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    cases = ((1, 5e-3), (8, 5e-3), (8, 1e-6))
    if len(sys.argv) > 2:  # e.g. "8:1e-6"
        cases = [(int(c.split(":")[0]), float(c.split(":")[1])) for c in sys.argv[2:]]
    for threads, interval in cases:
        dt = run(threads, n, interval)
        print(f"threads={threads} switchinterval={interval:g} iters={n} secs={dt:.3f}", flush=True)
