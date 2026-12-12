"""
The clock of the timing tests. Test support, not part of the sdim package.

The tests time single-threaded calls with CPU time, since under load a call longer than a
scheduler time slice also waits for a core. Windows counts CPU time in steps of about 16 ms,
longer than many of those calls, so there they use wall time.
"""

import time

cpu_clock = time.perf_counter if time.get_clock_info("process_time").resolution > 1e-3 else time.process_time
