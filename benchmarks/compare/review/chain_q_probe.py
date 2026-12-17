"""Experimental benchmark only. Apply chain events directly to EventModelQ's columns.

In a native editable build, run `python benchmarks/compare/review/chain_q_probe.py`.
The probe compares the original qudit runner, the experimental chain and direct
column updates in one process. It requires identical chain and direct rows at
each seed; the original runner has a different stream. Timings are ns/shot.
This patches dispatch only inside the probe and deliberately excludes circuits
that cannot build a linear event model. Do not use this as production dispatch.
"""
import json
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.sdim_adapter import to_sdim  # noqa: E402
from circuits import Spec, build  # noqa: E402
from sdim import Program, _backend, frame_chain as chain, frame_events as events  # noqa: E402
from sdim.frame_chain import block_words, walk_block, PER_GROUP  # noqa: E402
from sdim._lazy_jit import _kernel  # noqa: E402


@_kernel
def apply_events(q, first, last, block, shots, seed, start, gate, mode, typ, coords, kind, lq,
                 toff, tsize, coff, table_cdf, exponents, cdf, cdf_len, visible,
                 offsets, columns, coeffs, constants, det, obs, cap):
    words = np.empty(4, dtype=np.uint64)
    gens = np.empty((PER_GROUP, 4), dtype=np.uint64)
    which = np.empty(cap, dtype=np.int64)
    shot = np.empty(cap, dtype=np.int64)
    vals = np.empty((cap, 4), dtype=np.int64)
    nd = det.shape[1]
    has_offset = np.any(constants)
    for col0 in range(first, last, block):
        width = min(block, shots - col0)
        block_words(seed, col0 // block, words)
        while True:
            n = walk_block(words, q, width, start, gate, mode, typ, coords, kind, lq,
                           toff, tsize, coff, table_cdf, exponents, cdf, cdf_len, visible,
                           gens, which, shot, vals)
            if n >= 0:
                break
            cap *= 2
            which = np.empty(cap, dtype=np.int64)
            shot = np.empty(cap, dtype=np.int64)
            vals = np.empty((cap, 4), dtype=np.int64)
        base = col0 - first
        if has_offset:
            for s in range(base, base + width):
                det[s, :] = constants[:nd]
                obs[s, :] = constants[nd:]
        else:
            det[base:base+width].fill(0)
            obs[base:base+width].fill(0)
        for i in range(n):
            s = base + shot[i]
            for k in range(4):
                v = vals[i, k]
                if v == 0:
                    continue
                axis = 4 * which[i] + k
                for j in range(offsets[axis], offsets[axis+1]):
                    c = columns[j]
                    a = coeffs[j]
                    delta = v if a == 1 else q-v if a == q-1 else (v*a) % q
                    if c < nd:
                        x = np.int64(det[s, c]) + delta
                        det[s, c] = x-q if x >= q else x
                    else:
                        x = np.int64(obs[s, c-nd]) + delta
                        obs[s, c-nd] = x-q if x >= q else x


class Direct(events.EventFrameShotsQ):
    calls = 0

    def compute(self, span, outs):
        Direct.calls += 1
        st, model = self.stream, self.model
        groups = chain.groups_of(st)
        cached = getattr(model, "_probe", None)
        if cached is None or cached[0] is not groups:
            visible = chain.visible_groups(groups, model.comp_off)
            cap = int(groups.expected_events(min(st.block, self.shots)) * 1.25) + 64
            model._probe = groups, visible, cap
        _, visible, cap = model._probe
        apply_events(model.dimension, *span, st.block, self.shots, np.uint64(st.seed), *groups.arrays,
                     st.table_cdf, st.table_exponents, st.cdf_data, st.cdf_len, visible, model.comp_off,
                     model.comp_cols, model.comp_coefs, model.consts, *outs, cap)


def direct(stream, program, widths, packed):
    assert not packed and chain.ENABLED
    cached = getattr(program, "_event_model", None)
    if cached is None or cached[0] is not stream.plan.op:
        model = events.EventModelQ.build(stream.plan, program.linear, widths, _backend._native())
        assert model is not None
        program._event_model = stream.plan.op, model
    src = Direct(stream, program._event_model[1], None)
    return src, src.compute


def run(spec, n, rounds):
    programs = {m: Program(to_sdim(build(spec))) for m in ("original", "chain", "direct")}
    times = {m: [] for m in programs}
    previous = events._event_frame_q
    for i in range(rounds + 2):
        rows = {}
        for name in list(programs)[::1 if i % 2 else -1]:
            chain.ENABLED = name != "original"
            random.seed(i + 47)
            np.random.seed(i + 47)
            calls = Direct.calls
            with patch.object(events, "_event_frame_q", direct if name == "direct" else previous):
                t = perf_counter_ns()
                rows[name] = programs[name].sample_detectors(n, dtype="auto")
                ns = (perf_counter_ns() - t) / n
                assert (Direct.calls > calls) == (name == "direct")
                if i >= 2:
                    times[name].append(ns)
        for x, y in zip(rows["chain"], rows["direct"], strict=True):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)
    report = {m: median(t) for m, t in times.items()}
    print(json.dumps(dict(case=spec.key(), q=spec.d, n=n, batches_checked=rounds+2,
                          ns=times, medians=report)), flush=True)


if __name__ == "__main__":
    assert _backend.backend() == "native"
    for q in (3, 5, 7, 65537, 1000003, 2147483629):
        for family, d in (("surface", 9), ("repetition", 27)):
            for p in (.001, .01):
                for noise in ("dep", "biased"):
                    run(Spec(family, d, d=q, noise=noise, p=p), 4097, 5)
