"""
Tests of the comparison harness that need no other simulator: the code layouts, the sdim writer
(op by op), the stim text writer, noiseless determinism, the statistics helpers, the summaries and
the report made from them.

    python -m pytest benchmarks/compare/test_compare.py
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adapters.sdim_adapter import GATE_NAMES, measurement_columns, to_sdim  # noqa: E402
from circuits import Spec, build, check_matrices, detector_values, record_expression, signed, to_stim_text  # noqa: E402
import harness  # noqa: E402
from harness import Settings, StatsAccumulator, compare_stats, fit_exponent, linear_coeffs, time_per_shot  # noqa: E402

CODES = [("repetition", True), ("surface", True), ("surface", False)]


def _dot(a: dict, b: dict) -> int:
    return sum(a[q] * b[q] for q in a if q in b)


@pytest.mark.parametrize("family,rotated", CODES)
@pytest.mark.parametrize("L", [2, 3, 4, 5])
def test_checks_commute_and_logical_is_valid(family, rotated, L):
    spec = Spec(family, L, rotated=rotated)
    z, x, lz = check_matrices(spec)
    for d in (2, 3, 5, 7, 65537):
        assert all(_dot(zc, xc) % d == 0 for zc in z for xc in x)
        assert all(_dot(lz, xc) % d == 0 for xc in x)
    if family == "repetition":
        data, checks = L, L - 1
    elif rotated:
        data, checks = L * L, L * L - 1
    else:
        data, checks = L * L + (L - 1) ** 2, 2 * L * (L - 1)
    assert build(spec).data == list(range(data))
    assert len(z) + len(x) == checks
    assert len(lz) == (1 if family == "repetition" else L)


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("family,rotated", CODES)
def test_detector_count_and_records(family, rotated, fresh):
    spec = Spec(family, 3, rounds=4, rotated=rotated, fresh_ancillas=fresh)
    ir = build(spec)
    z, x, _ = check_matrices(spec)
    assert ir.num_detectors == len(z) + 3 * (len(z) + len(x)) + len(z)
    assert ir.num_records == 4 * (len(z) + len(x)) + len(ir.data)
    for terms in ir.detectors() + ir.observables():
        assert all(0 <= rec < ir.num_records for rec, _ in terms)
    if fresh:
        # Every qudit is reset once, before anything else touches it, and measured at most once.
        seen, measured = set(), set()
        for op in ir.ops:
            for q in op.targets:
                if op.name == "R":
                    assert q not in seen
                assert q not in measured
                seen.add(q)
            if op.name == "M":
                measured.update(op.targets)


def test_record_expression():
    assert record_expression([(4, 1), (0, -1)], 5, 3) == "rec[-1] - rec[-5]"
    assert record_expression([(4, -1), (3, 2)], 5, 7) == "-rec[-1] + 2*rec[-2]"
    assert record_expression([(4, 3)], 5, 3) == "0"
    assert signed(65536, 65537) == -1


def _expected_sdim_ops(ir):
    """The (name, qudits, params) of each sdim instruction the writer should make."""
    out, records = [], 0
    for op in ir.ops:
        t = list(op.targets)
        if op.name in GATE_NAMES:
            if op.name in ("CX", "CX_INV"):
                out += [(GATE_NAMES[op.name], [c, q], {}) for c, q in zip(t[0::2], t[1::2])]
            else:
                out += [(GATE_NAMES[op.name], [q], {}) for q in t]
            if op.name == "M":
                records += len(t)
        elif op.name == "DEP1":
            out += [("N1", [q], {"noise_channel": "d", "prob": op.args[0]}) for q in t]
        elif op.name == "XERR":
            out += [("N1", [q], {"noise_channel": "f", "prob": op.args[0]}) for q in t]
        elif op.name == "PAULI1":
            out += [("N1", [q], {"pauli": op.args}) for q in t]
        elif op.name == "DEP2":
            out += [("N2", [c, q], {"prob": op.args[0]}) for c, q in zip(t[0::2], t[1::2])]
        elif op.name == "TICK":
            out.append(("TICK", [], {}))
        else:
            name = "DETECTOR" if op.name == "DETECTOR" else "LOGICAL_OBSERVABLE"
            out.append((name, [], {"expr": record_expression(op.terms, records, ir.d)}))
    return out


@pytest.mark.parametrize("noise", ["dep", "biased", "dep1"])
@pytest.mark.parametrize("family,rotated", CODES)
def test_sdim_writer_op_by_op(family, rotated, noise):
    ir = build(Spec(family, 3, d=5, rotated=rotated, noise=noise))
    circuit = to_sdim(ir)
    expected = _expected_sdim_ops(ir)
    assert len(circuit.operations) == len(expected)
    for inst, (name, qudits, params) in zip(circuit.operations, expected):
        assert inst.name == name
        got = [q for q in (inst.qudit_index, inst.target_index) if q is not None]
        assert got == qudits
        if "pauli" in params:
            px, py, pz = params["pauli"]
            assert inst.params["pauli_probs"] == {(0, "*"): pz, ("*", 0): px, ("*", "*"): py}
        else:
            for k, v in params.items():
                assert inst.params[k] == v


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("family,rotated", CODES)
@pytest.mark.parametrize("d", [2, 3, 65537])
def test_noiseless_circuits_are_deterministic(family, rotated, d, fresh):
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    ir = build(Spec(family, 3, d=d, rotated=rotated, noise="none", fresh_ancillas=fresh))
    circuit = to_sdim(ir)
    random.seed(1)
    np.random.seed(1)
    dets, obs = Program(circuit).sample_detectors(20)
    assert not dets.any() and not obs.any()
    noisy = to_sdim(build(Spec(family, 3, d=d, rotated=rotated, noise="dep", fresh_ancillas=fresh)))
    DetectorErrorModel.from_circuit(noisy)   # raises for a non-deterministic detector


@pytest.mark.parametrize("family,rotated", CODES)
def test_detector_values_match_sdim(family, rotated):
    """detector_values on sdim's measurement records gives sdim's own detectors, shot by shot."""
    from sdim import Program
    ir = build(Spec(family, 3, d=5, rotated=rotated, noise="dep", p=0.02))
    circuit = to_sdim(ir)
    random.seed(7)
    np.random.seed(7)
    dets, obs = Program(circuit).sample_detectors(200)
    random.seed(7)
    np.random.seed(7)
    m = Program(circuit).sample_measurements(200)[:, measurement_columns(circuit)]
    assert m.shape[1] == ir.num_records
    d2, o2 = detector_values(ir, m)
    assert dets.any()
    np.testing.assert_array_equal(d2, dets)
    np.testing.assert_array_equal(o2, obs)


@pytest.mark.parametrize("noise", ["dep", "biased", "none"])
def test_stim_text(noise):
    ir = build(Spec("surface", 3, rotated=False, noise=noise))
    text = to_stim_text(ir)
    lines = text.strip().splitlines()
    assert len(lines) == len(ir.ops)
    records = 0
    for line, op in zip(lines, ir.ops):
        head = line.split()[0]
        if op.name == "M":
            records += len(op.targets)
        if op.name in ("DETECTOR", "OBSERVABLE"):
            looks = [int(t[4:-1]) for t in line.split()[1:]]
            assert all(-records <= k < 0 for k in looks)
            assert sorted(records + k for k in looks) == sorted(r for r, c in op.terms if c % 2)
        elif op.targets:
            assert [int(t) for t in line.split()[1:]] == list(op.targets)
        if op.name == "PAULI1":
            assert head.startswith("PAULI_CHANNEL_1(")
    with pytest.raises(ValueError):
        to_stim_text(build(Spec("surface", 3, d=3)))


def test_biased_rates():
    spec = Spec("surface", 3, noise="biased", p=0.01, bias=10)
    px, py, pz = spec.pauli1_rates()
    assert px + py + pz == pytest.approx(0.01)
    assert pz / (px + py) == pytest.approx(10)


@pytest.mark.parametrize("q", [2, 257, 65537])
def test_sampler_report_names_actual_output_dtype(q):
    from adapters.sdim_adapter import _dem_sampler, _sampler_extra

    ctx = harness.Context(Spec("repetition", 3, d=q), Settings(options={"sampler_settings": {"dem_fast": True}}))
    det, _ = _dem_sampler(ctx).sample(2)
    assert _sampler_extra(ctx, "dem_sample")["output"] == f"{det.dtype} (dtype='auto')"


def test_compare_stats_agrees_and_differs():
    rng = np.random.default_rng(3)
    accs = []
    for p in (0.1, 0.1, 0.13):
        acc = StatsAccumulator(4, 1, 3)
        x = (rng.random((20000, 5)) < p) * rng.integers(1, 3, (20000, 5))
        acc.add(x[:, :4], x[:, 4:])
        accs.append(acc.to_dict())
    assert compare_stats(accs[0], accs[1])["verdict"] == "agree"
    assert compare_stats(accs[0], accs[2])["verdict"] == "differ"


@pytest.mark.parametrize("d", [3, 4, 65537])
def test_joint_value_counts(monkeypatch, d):
    monkeypatch.setattr(harness, "_PAIR_BLOCK", 7)   # many small blocks
    rng = np.random.default_rng(d)
    x = rng.integers(0, d, (500, 5)) * (rng.random((500, 5)) < 0.4)
    acc = StatsAccumulator(4, 1, d)
    acc.add(x[:300, :4], x[:300, 4:])
    acc.add(x[300:, :4], x[300:, 4:])
    out = acc.to_dict()
    assert out["coeffs"] == linear_coeffs(d)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for c, counts in zip(out["coeffs"], out["linear"]):
        assert counts == [int(((x[:, i] + c * x[:, j]) % d != 0).sum()) for i, j in pairs]


def test_d2_tests_each_rate_once():
    rng = np.random.default_rng(4)
    accs = []
    for _ in range(2):
        acc = StatsAccumulator(3, 1, 2)
        x = (rng.random((5000, 4)) < 0.2).astype(np.int64)
        x[:, 1] = 0   # a column that is zero on both sides is not tested
        acc.add(x[:, :3], x[:, 3:])
        accs.append(acc.to_dict())
    c = compare_stats(*accs)
    assert "linear" not in accs[0] and c["tests_by_kind"]["values"] == 0
    assert c["tests_by_kind"]["columns"] == 3 and c["tests"] == 3 + c["tests_by_kind"]["pairs"]


def test_negated_columns_are_caught():
    """Negating every other column of sdim's q = 3 samples keeps every rate, joint rate and value
    histogram (the noise is symmetric) but not the joint values."""
    from sdim import Program
    spec = Spec("repetition", 3, d=3, noise="dep1", p=0.01)
    program = Program(to_sdim(build(spec)))
    stats = []
    for seed in (1, 2):
        random.seed(seed)
        np.random.seed(seed)
        dets, obs = program.sample_detectors(100_000, dtype="auto")
        if seed == 2:
            dets = np.asarray(dets, dtype=np.int64).copy()
            dets[:, 1::2] = -dets[:, 1::2] % 3
        acc = StatsAccumulator(dets.shape[1], obs.shape[1], 3)
        acc.add(dets, obs)
        stats.append(acc.to_dict())
    caught = compare_stats(*stats)
    assert caught["verdict"] == "differ" and "*" in caught["where"]
    blind = [{k: v for k, v in s.items() if k not in ("coeffs", "linear")} for s in stats]
    assert compare_stats(*blind)["verdict"] == "agree"


@pytest.mark.parametrize("model", [False, True])
def test_compile_times_exclude_setup_and_separate_cache_hits(monkeypatch, model):
    from adapters import sdim_adapter
    from sdim.dem import DetectorErrorModel

    clock = 0
    seen = []

    def build_input(ir):
        nonlocal clock
        clock += 20
        return object()

    def run(obj):
        nonlocal clock
        clock += 1 if obj in seen else 3
        seen.append(obj)

    ctx = harness.Context(Spec("repetition", 3), Settings(repeats=3))
    monkeypatch.setattr(sdim_adapter, "to_sdim", build_input)
    monkeypatch.setattr(DetectorErrorModel, "from_circuit", staticmethod(build_input))
    monkeypatch.setattr(harness.time, "perf_counter", lambda: clock)
    row = sdim_adapter._compile_times(ctx, run, model=model)
    assert row["first"] == 3 and row["values"] == [3, 3, 3]
    assert row["extra"]["warm_cached"]["median"] == 1
    assert len(set(seen[:5])) == 5 and len(set(seen[5:])) == 1


def test_time_per_shot_batches():
    calls = []
    out = time_per_shot(calls.append, Settings(repeats=3, target=0.0, min_batch=64, max_shots=1024))
    assert out["shots"] >= 64 and len(out["values"]) == 3 and calls[0] == 16


def test_batches_capped_by_circuit_width():
    spec = Spec("repetition", 9, rotated=True)
    width = build(spec).num_records
    settings = Settings(min_batch=64, max_shots=1 << 20, max_values=1000 * width)
    assert harness.Context(spec, settings).settings.max_shots == 1000
    assert harness.Context(spec, Settings(min_batch=4096, max_values=width)).settings.max_shots == 4096
    assert harness.Context(spec, Settings(max_shots=512)).settings.max_shots == 512


def test_fit_exponent():
    assert fit_exponent([2, 4, 8], [3 * 2 ** 2.5, 3 * 4 ** 2.5, 3 * 8 ** 2.5]) == pytest.approx(2.5)


def test_missing_windows_metrics_do_not_stop_a_run(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    import run

    monkeypatch.delattr(os, "getloadavg", raising=False)
    monkeypatch.setattr(harness, "resource", None)
    suite = SimpleNamespace(__name__="suite_probe", jobs=lambda quick: [])
    monkeypatch.setattr(run, "load_suites", lambda names: [suite])
    assert run.main(["--quick", "--out", str(tmp_path)]) == 0
    raw = json.loads((tmp_path / "raw" / "probe.json").read_text())
    assert raw["machine"]["load"] is None
    assert raw["load"] == {"start": None, "end": None}
    assert harness.peak_rss_mb() is None


@pytest.mark.parametrize("platform,peak", [("darwin", 128 * 1024**2), ("linux", 128 * 1024)])
def test_peak_rss_units(monkeypatch, platform, peak):
    from types import SimpleNamespace

    usage = SimpleNamespace(ru_maxrss=peak)
    monkeypatch.setattr(harness, "resource", SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: usage))
    monkeypatch.setattr(sys, "platform", platform)
    assert harness.peak_rss_mb() == 128


def test_report_sections_and_links():
    from pathlib import Path

    from run import fill_sections, relink
    here = Path(HERE)
    body = "![plot](README.md) [missing](nope.png) [web](https://e.org/a.png)"
    assert relink(body, here, here.parent) == \
        "![plot](compare/README.md) [missing](nope.png) [web](https://e.org/a.png)"
    text = "intro\n<!-- BEGIN suite:x -->\nold\n<!-- END suite:x -->\nend\n"
    assert fill_sections(text, {"x": "\nnew\n", "y": "unused"}) == \
        ("intro\n<!-- BEGIN suite:x -->\nnew\n<!-- END suite:x -->\nend\n", True)
    assert fill_sections(text, {"y": "unused"}) == (text, False)


def test_summary_keeps_cells_and_drops_raw_data():
    import json

    from run import dump_summary, expand, summarize
    spec = Spec("surface", 3).to_dict()
    timing = {"tool": "stim", "key": "k", "step": "build", "group": "speed", "status": "ok", "unit": "s",
              "first": 0.5, "median": 0.123456789012345, "min": 0.1, "max": 0.2, "wall": 3.0, "rss_mb": 81.23456,
              "values": [0.1, 0.12, 0.2], "suite": "x", "threads": 1, "spec": spec,
              "extra": {"parse": {"median": 0.01, "min": 0.01, "max": 0.02, "values": [0.01, 0.02]},
                        "interval": [0.1, 0.2], "qubits": 17, "lines": [[0.1, "D0"]] * 9}}
    stats = {"tool": "stim", "key": "k", "step": "stats_frame", "group": "stats", "status": "ok", "shots": 100,
             "suite": "x", "threads": 1, "spec": spec, "extra": {"stats": {"nonzero": [1, 2, 3, 4, 5]}}}
    refused = {"tool": "stim", "key": "k", "step": "dem", "group": "speed", "status": "not supported",
               "reason": "r" * 400, "suite": "x", "threads": 1, "spec": spec}
    data = {"suite": "x", "title": "X", "threads": 1, "analysis": {"stats": [{"key": "k", "max_abs_z": 1.5}]},
            "records": [timing, stats, refused]}
    summary = summarize(data)
    text = dump_summary(summary)
    assert json.loads(text) == summary and "values" not in text and "nonzero" not in text and "D0" not in text
    back = expand(json.loads(text))["records"]
    assert back[0] == {**{k: v for k, v in timing.items() if k not in ("values", "wall")},
                       "median": 0.123456789, "rss_mb": 81.2,
                       "extra": {"parse": {"median": 0.01, "min": 0.01, "max": 0.02}, "interval": [0.1, 0.2],
                                 "qubits": 17}}
    assert back[1] == {k: v for k, v in stats.items() if k != "extra"}
    assert back[2] == {**refused, "reason": "r" * 300}
    assert expand(json.loads(text))["analysis"] == data["analysis"]


def test_stim_speed_report_keeps_default_decoder_as_the_comparison():
    import suite_stim

    spec = Spec("surface", 3)
    records = []
    for tool, group, seconds in (("sdim", "speed", 3), ("stim", "speed", 2),
                                 ("sdim", "speed_fast_decode", 1)):
        records.append(dict(tool=tool, group=group, step="decode", key=spec.key(), spec=spec.to_dict(),
                            status="ok", unit="s/shot", first=seconds, median=seconds, min=seconds, max=seconds))
    table = suite_stim._step_section(records, "decode")
    assert "| sdim | sdim fast | stim | sdim / stim |" in table
    assert "| 3 s (3 s - 3 s) | 1 s (1 s - 1 s) | 2 s (2 s - 2 s) | 1.5 |" in table
    assert "| sdim fast |" in suite_stim._first_section(records)
    assert "stim faster in 1 of 1" in suite_stim._who_is_faster(records)


def test_report_from_the_summaries(monkeypatch):
    """The suites' sections of benchmarks/COMPARISON.md are what the committed summaries give."""
    from pathlib import Path

    import report
    from run import REPORT, load_summary, load_suites, relink, suite_markdown
    monkeypatch.setattr(report, "WRITE_PLOTS", False)
    results = Path(HERE) / "results"
    text = REPORT.read_text()
    checked = []
    for suite in load_suites(None):
        name = suite.__name__[len("suite_"):]
        path = results / f"{name}.json"
        if not path.exists():
            continue
        section = suite_markdown(suite, load_summary(path), results).split("\n", 1)[1]
        begin, end = f"<!-- BEGIN suite:{name} -->\n", f"\n<!-- END suite:{name} -->"
        assert begin in text, name
        kept = text[text.index(begin) + len(begin):text.index(end)]
        assert relink(section, results, REPORT.parent).strip() == kept, name
        checked.append(name)
    assert checked


def test_headline_matches_independent_recount():
    from review.recount import headline
    from run import REPORT

    text = REPORT.read_text()
    assert text.split("<!-- BEGIN headline -->\n")[1].split("\n<!-- END headline -->")[0] == headline()


def _timing_job(spec, tool, seconds, *, packed=False):
    records = [dict(step=step, status="ok", unit="s/shot", median=seconds, values=[seconds] * 5,
                    shots=4096, repeats=5, extra={"output": "bit-packed uint8"} if packed else {})
               for step in ("frame_sample", "dem_sample", "measure_sample")]
    return dict(spec=spec.to_dict(), tool=tool, records=records)


def test_sampling_gate_checks_every_output_against_fastest_build():
    from review.sampling_gate import qubit_losses

    spec = Spec("surface", 3)
    key = spec.key()
    jobs = {(key, "sdim"): _timing_job(spec, "sdim", 1),
            (key, "xtim-a"): _timing_job(spec, "xtim", 3, packed=True),
            (key, "xtim-b"): _timing_job(spec, "xtim", 2, packed=True)}
    for step in ("frame_sample", "dem_sample"):
        jobs[key, "sdim-packed-" + step] = _timing_job(spec, "sdim", 1, packed=True)

    def losses():
        return list(qubit_losses(jobs, [spec], ["a", "b"]))

    assert not losses()
    jobs[key, "sdim"] = _timing_job(spec, "sdim", 2)
    assert len(losses()) == 2  # A tie with the faster build is not a win.
    jobs[key, "sdim-packed-dem_sample"]["records"][1]["shots"] = 2048
    with pytest.raises(ValueError, match="packed batch"):
        losses()
    del jobs[key, "sdim-packed-dem_sample"]
    with pytest.raises(ValueError, match="missing job"):
        losses()


def test_sampling_gate_rejects_failed_or_regressed_qudit_cells():
    from review.sampling_gate import qudit_regressions

    spec = Spec("surface", 5, d=2147483629)
    key = spec.key(), "sdim"
    before = {key: _timing_job(spec, "sdim", 1)}
    after = {key: _timing_job(spec, "sdim", 1.05)}
    assert not list(qudit_regressions(before, after, [spec]))
    after[key]["records"][2] = _timing_job(spec, "sdim", 1.06)["records"][2]
    problem, = qudit_regressions(before, after, [spec])
    assert "measure_sample" in problem
    after[key]["records"][1]["status"] = "timeout"
    with pytest.raises(ValueError, match="failed"):
        list(qudit_regressions(before, after, [spec]))


def test_all_steps_checks_fresh_setup_not_cached_or_packed_setup():
    from review.sampling_gate import qubit_losses

    spec = Spec("surface", 3)
    jobs = {}
    for name, seconds in (("sdim", 1), ("xtim-a", 3), ("xtim-b", 2)):
        row = _timing_job(spec, name.split("-")[0], seconds, packed=name != "sdim")
        jobs[spec.key(), name] = row
        for step in ("build", "dem", "frame_compile", "dem_compile"):
            time = 2 if name == "sdim" and step == "dem_compile" else seconds
            row["records"].append(dict(step=step, status="ok", unit="s", values=[time] * 5,
                                       repeats=5, median=time, extra={"fresh_object": True}))
    for step in ("frame_sample", "dem_sample"):
        jobs[spec.key(), "sdim-packed-" + step] = _timing_job(spec, "sdim", 1, packed=True)
    assert not list(qubit_losses(jobs, [spec], ["a", "b"]))
    problem, = qubit_losses(jobs, [spec], ["a", "b"], all_steps=True)
    assert "dem_compile" in problem
    jobs[spec.key(), "sdim"]["records"][-1]["extra"]["fresh_object"] = False
    with pytest.raises(ValueError, match="fresh"):
        list(qubit_losses(jobs, [spec], ["a", "b"], all_steps=True))


def test_all_steps_checks_default_decode_and_qudit_tableau():
    from pathlib import Path
    from review.sampling_gate import competitor_losses
    from run import load_summary

    for suite, step in (("stim", "decode"), ("quickqudits", "tableau_run")):
        records = load_summary(Path(HERE) / "results" / f"{suite}.json")["records"]
        row = next(r for r in records if r["step"] == step and r["tool"] == "sdim"
                   and r["group"] in ("speed", "speed-L"))
        row["median"] = 1e6
        assert any(row["key"] in s and step in s for s in list(competitor_losses(suite, records, all_steps=True)))
        assert not any(step in s for s in competitor_losses(suite, records))
        row["status"] = "timeout"
        with pytest.raises(ValueError, match=step):
            list(competitor_losses(suite, records, all_steps=True))


def test_sampling_gate_catches_partial_reruns_and_stale_builds(tmp_path):
    import json
    from review.sampling_gate import read_grid

    path = tmp_path / "grid.jsonl"
    row = dict(key="k", job="sdim", tool="sdim",
               hello=dict(threads=1, tool="sdim", versions={"sdim_commit": "abc1234"},
                          machine=dict(cpu="cpu", platform="linux", python="3.12")))
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="expected"):
        read_grid(path, "f" * 40)
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate job"):
        read_grid(path, "abc1234" + "0" * 33)


def test_sampling_gate_rejects_missing_or_failed_distributions():
    from pathlib import Path
    from review.sampling_gate import check_correctness
    from run import load_summary

    analysis = load_summary(Path(HERE) / "results" / "stim.json")["analysis"]
    check_correctness("stim", analysis)
    with pytest.raises(ValueError, match="distinct checks"):
        check_correctness("stim", {**analysis, "ler": analysis["ler"][:-1]})
    analysis["stats"][0]["DEM vs DEM"]["verdict"] = "differ"
    with pytest.raises(ValueError, match="failed check"):
        check_correctness("stim", analysis)
