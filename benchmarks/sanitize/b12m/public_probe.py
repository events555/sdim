"""Public-API attempts to reach the round-4 private-API memory-safety findings (sdim._native is never
called directly). Each case runs hostile *public* inputs: callbacks through the documented `random`
draw source, str-subclass params keys with __eq__ side effects, a patched CircuitInstruction, and
threads racing circuit mutation against compilation. PASS = no sanitizer report and no crash; a
Python exception is fine. Usage: python -P public_probe.py <case>|all"""
import random, sys, threading
import numpy as np
import sdim
from sdim import Circuit, Program

def base(n=3, d=2, detectors=True):
    c = Circuit(n, d)
    c.add_gate("H", 0); c.add_gate("CNOT", 0, 1); c.add_gate("MEASURE", list(range(n)))
    c.add_gate("H", 0); c.add_gate("MEASURE", list(range(n)))
    if detectors:
        c.add_gate("DETECTOR", expr="rec[-1] + rec[-4]")
        c.add_gate("DETECTOR", expr="rec[-2] + rec[-5]")
    return c

def guarded(f):
    try:
        f()
    except Exception as e:  # a clean Python error is acceptable
        print("  raised", type(e).__name__, str(e)[:90])

# F6 (core): draw(d) callback mutating what the native tableau loop reads, via random.choice.
def f6_draw_mutates_circuit():
    for d in (2, 3):
        for how in ("append", "edit", "clear", "numq"):
            c = base(3, d)
            orig = random.choice
            calls = [0]
            def evil(seq, c=c, how=how):
                calls[0] += 1
                if calls[0] == 1:
                    ops = c.operations
                    if how == "append":
                        c.add_gate("H", 2); c.add_gate("MEASURE", 2)
                    elif how == "edit":
                        for op in ops:
                            if op.qudit_index is not None: op.qudit_index = 1 << 40
                    elif how == "clear":
                        ops.clear()
                    else:
                        c.num_qudits = 1
                return orig(seq)
            for api in ("simulate", "sample_tableau", "sample_tableau_ops"):
                cc = base(3, d)
                if api == "sample_tableau_ops":
                    cc.operations  # exposed list
                calls[0] = 0
                random.choice = lambda seq, cc=cc, how=how: (evil.__defaults__ and None) or _evil(cc, how, seq, orig, calls)
                try:
                    p = Program(cc)
                    if api == "simulate":
                        guarded(lambda: p.simulate(shots=3, force_tableau=True))
                    else:
                        guarded(lambda: p.sample_measurements(4, method="tableau"))
                finally:
                    random.choice = orig
            print(" f6", d, how, "ok")

def _evil(c, how, seq, orig, calls):
    calls[0] += 1
    if calls[0] == 1:
        if how == "append":
            c.add_gate("H", 2); c.add_gate("MEASURE", 2)
        elif how == "edit":
            for op in c.operations:
                if op.qudit_index is not None: op.qudit_index = 1 << 40
        elif how == "clear":
            c.operations.clear()
        else:
            c.num_qudits = 1
    return orig(seq)

# F4 (core): a DETECTOR params dict with a str-subclass key whose __eq__ mutates the circuit / params.
def f4_params_key_eq():
    for how in ("clear_ops", "del_expr", "append", "clear_params"):
        c = base(3, 2)
        ops = c.operations
        det = [op for op in ops if op.gate_id == 19][0]
        class K(str):
            def __hash__(self): return hash("expr")
            def __eq__(self, other, how=how):
                if how == "clear_ops": ops.clear()
                elif how == "del_expr": det.params.pop("expr", None)
                elif how == "append": c.add_gate("MEASURE", 0)
                else: [op.params.clear() for op in list(ops) if op.gate_id in (19, 20)]
                return False
        det.params[K("zz")] = 1
        guarded(lambda: Program(c).sample(3) if hasattr(Program(c), "sample") else None)
        guarded(lambda: Program(c).sample_measurements(3, method="tableau"))
        guarded(lambda: Program(c).simulate(shots=1, force_tableau=True))
        guarded(lambda: sdim.compile_detector_sampler(c).sample(5) if hasattr(sdim, "compile_detector_sampler") else None)
        print(" f4", how, "ok")
    # store (no list made): params kwargs with a str-subclass key
    for how in ("append", "noop"):
        c = Circuit(3, 2); c.add_gate("MEASURE", [0, 1, 2]); c.add_gate("MEASURE", [0, 1, 2])
        class K2(str):
            def __hash__(self): return hash("expr")
            def __eq__(self, other, how=how):
                if how == "append": c.add_gate("MEASURE", 0)
                return False
        guarded(lambda: c.add_gate("DETECTOR", **{K2("zz"): 1, "expr": "rec[-1]"}))
        guarded(lambda: Program(c).sample_measurements(3, method="tableau"))
        guarded(lambda: Program(c).simulate(shots=1))
        print(" f4-store", how, "ok")

# F1 (core): CircuitInstruction.__setattr__ patched to empty the controls list that add_gate was given.
def f1_patched_setattr():
    ctrl = list(range(40))
    CI = sdim.circuit.CircuitInstruction
    had = "__setattr__" in CI.__dict__
    old = CI.__dict__.get("__setattr__")
    def evil(self, k, v):
        ctrl.clear()
        object.__setattr__(self, k, v)
    CI.__setattr__ = evil
    try:
        c = Circuit(40, 2)
        guarded(lambda: c.add_gate("H", ctrl))
        ctrl.extend(range(40))
        guarded(lambda: c.add_gate("CNOT", ctrl[:20], ctrl[20:]))
        ctrl.extend(range(40))
        guarded(lambda: c.add_gates("X", ctrl) if hasattr(c, "add_gates") else None)
        guarded(lambda: len(c.operations))
    finally:
        if had: CI.__setattr__ = old
        else: del CI.__setattr__
    print(" f1 ok")

# F3 (core) and frame/dem: threads compiling/sampling one circuit while another mutates it.
def f3_threads():
    c = base(6, 2)
    for i in range(30):
        c.add_gate("X_ERROR", i % 6, p=0.01) if "X_ERROR" in str(c.gate_data.gateMap) else None
    stop = [False]
    def mut():
        k = 0
        while not stop[0]:
            c.add_gate("H", k % 6); c.add_gate("MEASURE", k % 6); k += 1
            if k % 50 == 0: c.operations[:] = c.operations[: len(c.operations) // 2]
    def use():
        for _ in range(20):
            guarded(lambda: Program(c).sample_measurements(8))
            guarded(lambda: Program(c).sample_measurements(8, method="tableau"))
    ts = [threading.Thread(target=mut)] + [threading.Thread(target=use) for _ in range(3)]
    for t in ts: t.start()
    for t in ts[1:]: t.join()
    stop[0] = True; ts[0].join()
    print(" f3/threads ok")

CASES = {"f6": f6_draw_mutates_circuit, "f4": f4_params_key_eq, "f1": f1_patched_setattr, "threads": f3_threads}
if __name__ == "__main__":
    import sdim._backend as b
    print("backend", b.backend())
    for name in (list(CASES) if sys.argv[1:] in ([], ["all"]) else sys.argv[1:]):
        print("case", name); CASES[name]()
    print("survived")
