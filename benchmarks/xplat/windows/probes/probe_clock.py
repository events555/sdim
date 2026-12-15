import time, numpy as np
print("process_time info:", time.get_clock_info("process_time"))
print("perf_counter info:", time.get_clock_info("perf_counter"))
# measured granularity of process_time
vals = set(); t0 = time.process_time(); last = t0; steps = []
end = time.perf_counter() + 0.5
while time.perf_counter() < end:
    t = time.process_time()
    if t != last:
        steps.append(t - last); last = t
print("process_time distinct steps in 0.5s:", len(steps), "min step %.6f" % (min(steps) if steps else float('nan')))
