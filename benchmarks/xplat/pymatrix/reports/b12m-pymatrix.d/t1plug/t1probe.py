"""pytest plugin (-p t1probe): at test_bytecode_scan_is_a_small_part_of_the_symbolic_call, record the process's
threads and take extra samples of the test's statistic in the same process (after the test itself)."""
import os, threading, time
import pytest

OUT = os.environ.get("T1_OUT", "/tmp/sohan100/t1probe.txt")

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if item.name != "test_bytecode_scan_is_a_small_part_of_the_symbolic_call":
        yield
        return
    tasks = len(os.listdir("/proc/self/task"))
    names = [t.name for t in threading.enumerate()]
    outcome = yield
    import sdim.dem as dem_module
    mod = item.module
    n = 12000
    fn = mod._compile_detector(mod._balanced_sum([f"{j % 5 + 1}*rec[{j}]" for j in range(n)]), 1000003)
    rows = []
    for _ in range(40):
        scan_c = time.process_time(); scan_w = time.perf_counter(); dem_module._is_straight_line_arithmetic(fn)
        s_cpu, s_wall = time.process_time() - scan_c, time.perf_counter() - scan_w
        t_c = time.process_time(); t_w = time.perf_counter(); dem_module._symbolic_coefficients(fn, n, 1000003, {})
        rows.append((s_cpu, s_wall, time.process_time() - t_c, time.perf_counter() - t_w))
    mins = [min(r[i] for r in rows) for i in range(4)]
    worst = max(r[0] / r[2] for r in rows)
    with open(OUT, "a") as f:
        f.write(f"pid={os.getpid()} failed={outcome.excinfo is not None} tasks={tasks} threads={names} "
                f"min scan cpu/wall {mins[0]:.4f}/{mins[1]:.4f} min total cpu/wall {mins[2]:.4f}/{mins[3]:.4f} "
                f"ratio(min) {mins[0] / mins[2]:.3f} worst per-rep ratio {worst:.3f}\n")
