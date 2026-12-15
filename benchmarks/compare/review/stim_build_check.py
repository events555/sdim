"""
Review script (stim env): what the stim `build` row times, and what a Stim user's direct API costs.

The adapter times  stim.Circuit(to_stim_text(ir))  =  IR -> instruction tuples -> text -> parse.
Here the same IR is built with  stim.Circuit.append  per instruction (the API sdim's add_gates row
mirrors), and by parsing prepared text only.  Correctness host: use the ratios, not absolutes.
"""
import statistics
import sys
import time

import stim

from circuits import Spec, build, stim_instructions, to_stim_text


def med(fn, reps=15):
    v = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        v.append(time.perf_counter() - t)
    return statistics.median(v)


def via_append(ir):
    c = stim.Circuit()
    for name, targets, args, looks in stim_instructions(ir):
        if looks:
            c.append(name, [stim.target_rec(k) for k in looks], list(args))
        else:
            c.append(name, list(targets), list(args))
    return c


def via_prepared(prepared):
    c = stim.Circuit()
    for name, targets, args, looks in prepared:
        if looks:
            c.append(name, [stim.target_rec(k) for k in looks], list(args))
        else:
            c.append(name, list(targets), list(args))
    return c


def main():
    for L in (3, 9, 17):
        ir = build(Spec("surface", L, d=2, rotated=True, noise="dep", p=0.001))
        text = to_stim_text(ir)
        prepared = stim_instructions(ir)
        assert via_append(ir) == stim.Circuit(text)
        a = med(lambda: stim.Circuit(to_stim_text(ir)))
        b = med(lambda: stim.Circuit(text))
        c = med(lambda: via_append(ir))
        d = med(lambda: via_prepared(prepared))
        e = med(lambda: stim_instructions(ir))
        print(f"rotated L={L}: adapter(text+parse) {a*1e6:8.1f} us | parse only {b*1e6:7.1f} | "
              f"append (incl. IR walk) {c*1e6:8.1f} | append of prepared tuples {d*1e6:8.1f} | IR walk alone {e*1e6:7.1f}")


if __name__ == "__main__":
    main()
