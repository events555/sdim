"""Tests of sdim.reports: the sizes it gives are those of the objects, and nothing depends on q."""

from __future__ import annotations

import numpy as np
import pytest

from sdim.attempts import compile_attempts
from sdim.dem import DetectorErrorModel
from sdim.examples import example_stages, load_example
from sdim.magic import analyze, compile_sampler, model, to_dem
from sdim.port import Consume, compile_segment
from sdim.reports import engine_report, report


@pytest.mark.parametrize("d", [3, 5, 2147483629])
def test_sizes_of_a_magic_model(d):
    c = load_example("surface_memory_t_layer", d)
    m = model(c)
    r = report(m)
    assert r["dimension"] == d and r["num_detectors"] == 24 and r["num_observables"] == 1
    assert r["axes"]["num_axes"] == m.analysis.num_axes == 18
    assert r["axes"]["num_chains"] == 9 and r["axes"]["num_net_runs"] == 0
    assert r["faults"]["num_mechanisms"] == m.num_mechanisms and r["faults"]["num_rows"] == m.num_rows
    assert r["faults"]["tau_chain_entries"] == len(m.tau_axis)
    assert r["gauge"]["num_gauge_columns"] == m.analysis.num_gauge_columns
    assert r["engine"]["engine"] == "sdim.magic"
    for obj in (analyze(c), to_dem(m), compile_sampler(m, seed=1)):
        assert report(obj)["dimension"] == d
    assert report(compile_sampler(m, seed=1))["memory"]["sampler_bytes"] > 0
    # The sizes are counts of entries and do not depend on q.
    r3 = report(model(load_example("surface_memory_t_layer", 3)))
    assert {k: v for k, v in r["faults"].items()} == r3["faults"]


def test_dem_program_and_port_reports():
    c = load_example("encoded_magic_state_clifford", 2)
    dem = DetectorErrorModel.from_circuit(c)
    assert report(dem)["faults"]["num_mechanisms"] == len(dem.mechanisms)
    assert report(dem.compile_sampler(1))["engine"]["engine"] == "sdim.dem"
    prog = compile_attempts(c, example_stages(c))
    r = report(prog)
    assert r["attempts"]["num_checked"] == 6 and r["attempts"]["backend"] == "dem"
    assert prog.report()["attempts"] == r["attempts"]
    seg = compile_segment(load_example("encoded_magic_state", 5), Consume(groups=True))
    assert report(seg)["consume"]["groups"] is True and report(seg)["engine"]["engine"] == "sdim.magic"
    res = seg.run(200, seed=1)
    assert report(res)["counters"]["shots"] == 200
    assert set(engine_report()) == {"engine", "native", "numba_threads", "version"}
    with pytest.raises(TypeError):
        report(object())


def test_model_bytes_count_each_array_once():
    from sdim import Circuit
    c = Circuit(1, 3)
    c.add_gate("T", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    m = model(c)
    from sdim.reports import _nbytes
    own = sum(int(getattr(m, f).nbytes) for f in m.__dataclass_fields__ if isinstance(getattr(m, f), np.ndarray))
    assert report(m)["memory"]["model_bytes"] == own + _nbytes(m.analysis)
