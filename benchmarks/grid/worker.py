"""
Runs the cells of one tool and one circuit, in the tool's own Python environment.

    python worker.py TOOL_FILE      (the job is JSON on stdin)

It writes one JSON object per line: "hello", then "start" and "result" for each cell, then
"done". In mode "warm" each cell is called once before timing and then `repeats` samples are
taken. In mode "first" each cell is called once, in a process that has not run that step before,
so a job holds one cell.

On Linux a result also has the peak resident memory of the cell, with its input, in MiB, and how
much of it the cell added. In mode "warm" a process keeps memory of earlier cells, so only the
numbers of mode "first" compare tools.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "compare"))

from api import Args, NotSupported  # noqa: E402
from cells import GROWN, SHOT_STEPS  # noqa: E402

# A sample of a cheap call repeats it until it takes this long (seconds), so the timer's
# resolution and the cost of a call into Python stay small against the sample.
SAMPLE_SECONDS = 0.02
# A call slower than this is sampled once, and its record says so.
SLOW_SECONDS = 30.0


def load_tool(path):
    """The tool module in `path`, under a name of its own: a tool file is named like its package."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"grid_tool_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grown_batch(step: str, ir) -> int:
    """The batch `GROWN` stands for on the circuit `ir`."""
    if step == "decode":
        return int(max(1024, min(1 << 20, 2e8 // max(ir.num_detectors, 1))))
    width = max(ir.num_records, ir.num_detectors + ir.num_observables, 1)
    return min(1 << 20, max(4096, (1 << 28) // width))


def output_bytes(step: str, batch: int, output, ir) -> float:
    """
    The bytes a call hands back (decoding: the detectors it is handed), by which a cell is left
    out for every tool alike when it does not fit in the memory limit.
    """
    width = ir.num_records if step == "measure_sample" else ir.num_detectors + ir.num_observables
    return batch * width / (8 if output == "packed" else 1)


def reset_peak() -> float | None:
    """
    Sets the peak resident memory of this process back to what it holds now, and returns that
    in MiB. None where the system does not allow it, which is everywhere but Linux.
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        return None
    return _status_mb("VmRSS")


def _status_mb(field: str) -> float | None:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    return None


def _timed(run, args):
    t = time.perf_counter()
    run(*args)
    return time.perf_counter() - t


def _once(case):
    args = () if case.prepare is None else (case.prepare(),)
    return _timed(case.run, args)


def measure(case, repeats: int, first_only: bool):
    """
    Seconds per call, as a list of samples, and the calls in each.

    In warm mode the first call is thrown away and a second one sets how many calls a sample
    holds. With `prepare`, the preparation stays outside the timer and a sample holds at most 20.
    """
    if first_only:
        return [_once(case)], 1
    first = _once(case)
    if first > SLOW_SECONDS:
        return [first], 1
    second = _once(case)
    limit = 20 if case.prepare is not None else 10000
    calls = max(1, min(limit, math.ceil(SAMPLE_SECONDS / max(second, 1e-9))))
    values = []
    for _ in range(repeats):
        if case.prepare is None:
            run = case.run
            t = time.perf_counter()
            for _ in range(calls):
                run()
            values.append((time.perf_counter() - t) / calls)
        else:
            values.append(sum(_once(case) for _ in range(calls)) / calls)
    return values, calls


def main() -> None:
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    job = json.loads(sys.stdin.read())
    if hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        # The last CPUs: the first one takes most interrupts.
        os.sched_setaffinity(0, cpus[-job["threads"]:])
    tool = load_tool(sys.argv[1])
    args = Args(repo=job["repo"], seed=job["seed"], threads=job["threads"])
    try:
        versions = tool.versions(args)
    except Exception as e:
        emit({"event": "hello", "versions": {}, "error": f"{type(e).__name__}: {e}"})
        for step, batch, output in job["cells"]:
            emit({"event": "result", "step": step, "batch": batch, "output": output, "status": "error",
                  "reason": f"{type(e).__name__}: {e}"[:500]})
        emit({"event": "done"})
        return
    emit({"event": "hello", "versions": versions, "python": platform.python_version()})

    from circuits import Spec, build
    spec = Spec.from_dict(job["spec"])
    ir = build(spec)
    runner = refused = None
    for step, batch, output in job["cells"]:
        record = {"event": "result", "step": step, "batch": batch, "output": output}
        emit({"event": "start", "step": step, "batch": batch, "output": output})
        try:
            if runner is None and refused is None:
                try:
                    runner = tool.Runner(ir, spec, args)
                except NotSupported as e:
                    refused = e
            if refused is not None:
                raise refused
            method = getattr(runner, step, None)
            if method is None:
                raise NotSupported(f"{tool.NAME} has no equivalent of this step")
            size = None
            if step in SHOT_STEPS:
                size = grown_batch(step, ir) if batch == GROWN else int(batch)
                need = output_bytes(step, size, output, ir)
                if need > job["max_gb"] * 1e9:
                    record.update(status="too large", reason=f"{need / 1e9:.1f} GB, over {job['max_gb']} GB")
                    emit(record)
                    continue
                record["shots"] = size
            gc.collect()
            held = reset_peak()
            case = method(size, output)
            values, calls = measure(case, job["repeats"], job["mode"] == "first")
            del case
            if held is not None:
                peak = _status_mb("VmHWM")
                record.update(peaks=[peak], added=[peak - held])
            record.update(status="ok", values=[v / (size or 1) for v in values], calls=calls,
                          unit="s/shot" if size else "s/call")
        except NotSupported as e:
            record.update(status="not supported", reason=str(e))
        except MemoryError as e:
            record.update(status="memory", reason=repr(e))
        except Exception as e:
            record.update(status="error", reason=f"{type(e).__name__}: {e}"[:500],
                          traceback=traceback.format_exc().strip().splitlines()[-6:])
        emit(record)
    emit({"event": "done"})


if __name__ == "__main__":
    main()
