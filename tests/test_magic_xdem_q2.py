"""
Tests of xtim's xdem files at q = 2 (section 23 of `sdim/tableau/MAGIC.md`, `sdim._magic_xdem`).

The files of xtim's 17 example circuits, xtim's laws of sets of their lines and its verdicts on bad files are
stored under `tests/testdata/xtim/` with the script that wrote them (`make_xdem.py`). sdim reads each file,
writes it back byte for byte, and computes the law of every stored set of lines from the file alone, by
Theorem 19.1 of the note, exactly as xtim's `XdemSampler.law` does. With SDIM_XTIM_PYTHON set, the same
runs live against xtim.
"""
from __future__ import annotations

import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import pytest

from sdim import _magic_xdem as mx

TESTDATA = Path(__file__).parent / "testdata" / "xtim"


def _laws():
    path = TESTDATA / "xdem_laws.json"
    return json.loads(path.read_text())["files"] if path.exists() else {}


LAWS = _laws()


def _bits(row) -> int:
    return sum(1 << j for j, b in enumerate(row) if b)


def _int(v) -> int:
    """A bitset from a 0/1 row or from the hex string of the stored data."""
    return int(v, 16) if isinstance(v, str) else _bits(v)


def canonical(offset, coins) -> tuple:
    """A law as (offset reduced modulo the coins, RREF basis), with lowest-bit pivots."""
    basis = mx._rref_bits([_int(c) for c in coins])
    return mx._reduce_into({c & -c: c for c in basis}, _int(offset)), basis


def _provenance():
    path = TESTDATA / "xdem_provenance.json"
    return json.loads(path.read_text())["files"] if path.exists() else {}


PROVENANCE = _provenance()


def _reader_cases():
    path = TESTDATA / "xdem_reader.json"
    return json.loads(path.read_text())["cases"] if path.exists() else []


@pytest.mark.parametrize("name", sorted(LAWS))
def test_files_read_back_byte_for_byte(name):
    """read_xdem then to_text gives xtim's file back, byte for byte."""
    text = (TESTDATA / "xdem" / f"{name}.xdem").read_text()
    model = mx.read_xdem(text)
    assert model.to_text() == text
    assert model.extended == text.startswith("xdem 1")


@pytest.mark.parametrize("name", sorted(LAWS))
def test_law_of_lines_is_xtims(name):
    """
    The law of every stored set of lines (single lines and sets of 2 to 6 with repeats, a random
    post-selection mask) is xtim's: the same coset, acceptance, observable marginals and
    probability that every observable is 0.
    """
    model = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    for case in LAWS[name]:
        law = model.law(case["lines"], postselect=np.array(case["mask"], dtype=bool))
        assert canonical(law.offset, law.coins) == canonical(case["offset"], case["coins"]), case["lines"]
        assert law.acceptance == case["acceptance"]
        if case["acceptance"] > 0:
            assert law.observable_marginals.tolist() == case["marginals"]
            assert law.p_observables_all_zero == case["all_zero"]
        else:
            assert np.isnan(law.p_observables_all_zero)


def test_repeated_lines_cancel_and_order_does_not_matter():
    """A hypothesis may list its lines in any order, and a line listed twice cancels, as in xtim."""
    model = mx.read_xdem((TESTDATA / "xdem" / "toy2obs.xdem").read_text())
    rng = random.Random(3)
    for _ in range(30):
        lines = [rng.randrange(model.num_lines) for _ in range(5)]
        a = model.law(lines)
        b = model.law(list(reversed(lines)) + [lines[0], lines[0]])
        assert canonical(a.offset, a.coins) == canonical(b.offset, b.coins)


def test_repeated_draws_mark_each_line_once_in_file_order():
    from sdim._magic_xdem_kernel import repeated_lines

    shots = np.array([4, 2, 4, 4, 2, 4, 2, 0, 1, 2, 1])
    lines = np.array([0, 0, 0, 0, 0, 1, 1, 4, 4, 4, 4])
    np.testing.assert_array_equal(repeated_lines(shots, lines, 5, 6), [0, 4])


def test_plain_dem_reads_as_lines():
    """A plain Stim DEM reads as its lines, with repeat blocks, shift_detectors, ^ and declarations."""
    text = ("error(0.1) D0 ^ D1 L0\nrepeat 2 {\n  error(0.2) D0\n  shift_detectors 1\n}\n"
            "detector(1, 2) D3\nlogical_observable L1\n")
    model = mx.read_xdem(text)
    assert not model.extended
    # As in Stim: the shift of the repeat block stays, so the declared detector is D5.
    assert (model.num_detectors, model.num_observables, model.num_lines) == (6, 2, 3)
    assert model.detector_coords == {5: "1, 2"}
    assert [sorted(line.targets) for line in model.lines] == [[0, 1, 6], [0], [1]]   # L0 is target 6
    law = model.law([1, 2])
    assert canonical(law.offset, law.coins) == (0b11, [])


@pytest.mark.parametrize("case", _reader_cases(), ids=lambda c: (c.get("refusal") or "accepted").split(": ")[-1][:40])
def test_reader_is_xtims(case, tmp_path):
    """
    On the texts of make_xdem.py's READER_CASES, sdim's reader gives xtim's verdict: the same refusal
    text, from the full loader and the `sampler_only` loader alike, or for a text xtim reads, the same
    numbers of detectors, observables and lines, and the law of each line and of all lines. The cases
    hold the header rank and the operator check, the canonical spellings, repeat blocks,
    shift_detectors, declarations and tags.
    """
    path = tmp_path / "case.xdem"
    path.write_text(case["text"])
    if "refusal" in case:
        for read in (lambda: mx.read_xdem(case["text"]), lambda: mx.XdemModel.from_file(path, sampler_only=True)):
            with pytest.raises(ValueError) as err:
                read()
            assert str(err.value) == case["refusal"]
        return
    for model in (mx.read_xdem(case["text"]), mx.XdemModel.from_file(path, sampler_only=True)):
        assert (model.num_detectors, model.num_observables, model.num_lines) == \
            (case["detectors"], case["observables"], case["lines"])
        for i, want in enumerate(case["laws"]):
            law = model.law([i])
            assert canonical(law.offset, law.coins) == canonical(want["offset"], want["coins"]), i
        law = model.law(list(range(model.num_lines)))
        assert canonical(law.offset, law.coins) == canonical(case["all"]["offset"], case["all"]["coins"])


def test_sdims_own_text_and_bad_arguments_are_refused(tmp_path):
    """sdim's qxdem text is refused by name, and a postselect with a repeated index as xtim refuses it."""
    with pytest.raises(ValueError, match="MagicDetectorErrorModel.from_text"):
        mx.read_xdem("# sdim\nDIMENSION 3\nDETECTORS 1\n")
    model = mx.read_xdem((TESTDATA / "xdem" / "ex422_obs.xdem").read_text())
    with pytest.raises(ValueError, match="postselect: duplicate detector index 0"):
        model.law([0], postselect=[0, 1, 0])
    with pytest.raises(ValueError, match="postselect: duplicate detector index 0"):
        model.sample(10, seed=1, postselect=[0, 0])
    with pytest.raises(ValueError, match=r"postselect: detector index 5 out of range \[0, 3\)"):
        model.law([0], postselect=[5])
    with pytest.raises(ValueError, match="a boolean mask needs 3 entries"):
        model.law([0], postselect=np.zeros(2, dtype=bool))


def test_tagged_dem_texts_read_as_stims_lines():
    """
    xtim's q = 2 DEM texts with Clifford records (tests/testdata/xtim/dem_lines.json, `error[clifford:f<id>]`
    lines included) read as plain DEMs with Stim's lines: the same targets and probabilities in order.
    """
    stim = pytest.importorskip("stim")
    data = json.loads((TESTDATA / "dem_lines.json").read_text())
    checked = tagged = 0
    for case in data["synthetic"] + data["circuits"]:
        for cut, text in case["texts"].items():
            if cut == "erasure":
                continue
            model = mx.read_xdem(text)
            dem = stim.DetectorErrorModel(text).flattened()
            want = [(inst.args_copy()[0], sorted(t.val if t.is_relative_detector_id() else dem.num_detectors + t.val
                                                 for t in inst.targets_copy() if not t.is_separator()))
                    for inst in dem if inst.type == "error"]
            assert [(line.p, sorted(line.targets)) for line in model.lines] == want, (case["name"], cut)
            checked += 1
            tagged += "error[clifford" in text
    assert checked >= 12 and tagged >= 6


def test_read_provenance_is_xtims():
    """On xtim's files with provenance=True, read_provenance gives xtim's dicts, and the files read as without it."""
    files = {name: case for name, case in PROVENANCE.items() if "provenance" in case}
    assert len(files) == 3
    for name, case in files.items():
        want = {k: [dict(loc, qubits=tuple(loc["qubits"])) for loc in v] for k, v in case["provenance"]}
        assert mx.read_provenance(case["text"]) == want, name
        plain = (TESTDATA / "xdem" / f"{name}.xdem").read_text()
        assert list(mx.read_xdem(case["text"]).lines) == list(mx.read_xdem(plain).lines)
    with pytest.raises(ValueError, match="bad provenance location"):
        mx.read_provenance("# provenance line 0: nonsense\n")


def test_plain_dem_coordinates_are_stims():
    """The coordinates of a plain DEM's detectors, with the coordinate shifts of shift_detectors, as Stim flattens them."""
    stim = pytest.importorskip("stim")
    text = ("error(0.1) D0\nshift_detectors(0, 1) 1\ndetector(1, 0) D0\nrepeat 2 {\n error(0.2) D0\n"
            " shift_detectors(0.5) 1\n detector(2, 2, 7) D0\n}\n")
    model = mx.read_xdem(text)
    want = {}
    for inst in stim.DetectorErrorModel(text).flattened():
        if inst.type == "detector":
            want[inst.targets_copy()[0].val] = ", ".join(mx._coordinate(c) for c in inst.args_copy())
    assert model.detector_coords == want == {1: "1, 1", 2: "2.5, 3, 7", 3: "3, 3, 7"}


@pytest.mark.parametrize("name", sorted(LAWS))
def test_sampler_only_load_gives_the_full_loads_bytes(name, tmp_path):
    """
    `from_file(..., sampler_only=True)` keeps the plain lines as arrays and gives the full load's
    lines, text, laws and seeded samples. A plain Stim DEM is read in full, as in xtim.
    """
    path = TESTDATA / "xdem" / f"{name}.xdem"
    full = mx.XdemModel.from_file(path)
    lean = mx.XdemModel.from_file(path, sampler_only=True)
    assert not full.sampler_only and lean.sampler_only == full.extended
    assert list(lean.lines) == list(full.lines) and lean.axes == full.axes
    assert (lean.num_detectors, lean.num_observables, lean.num_gauge, lean.num_hidden, lean.tc, lean.absorbed) == \
        (full.num_detectors, full.num_observables, full.num_gauge, full.num_hidden, full.tc, full.absorbed)
    assert (lean.num_rotating, lean.late_axes) == (full.num_rotating, full.late_axes)
    assert lean.to_text() == full.to_text() == path.read_text()
    for case in LAWS[name]:
        a, b = full.law(case["lines"]), lean.law(case["lines"])
        assert a.offset.tolist() == b.offset.tolist() and a.coins.tolist() == b.coins.tolist()
    for got, want in zip(lean.sample(500, seed=11), full.sample(500, seed=11)):
        assert np.array_equal(got, want)
    if full.extended:
        assert len(lean.lines.special) == sum(1 for line in full.lines if line.x or line.rot or line.late)


def test_loader_conveniences(tmp_path):
    """
    A Stim DEM object reads through its text, sdim's own model text is refused by name, and
    `sampler_only` must be a bool.
    """
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("error(0.125) D0 L0\nerror(0.25) D0 D1\ndetector(1, 0) D1\n")
    model = mx.read_xdem(dem)
    assert (model.num_detectors, model.num_observables) == (2, 1)
    assert [sorted(line.targets) for line in model.lines] == [[0, 2], [0, 1]]
    path = tmp_path / "plain.dem"
    path.write_text(str(dem))
    assert not mx.XdemModel.from_file(path, sampler_only=True).sampler_only
    with pytest.raises(ValueError, match="MagicDetectorErrorModel.from_text"):
        mx.read_xdem("# sdim\nDIMENSION 3\nDETECTORS 1\n")
    with pytest.raises(TypeError, match="sampler_only must be a bool"):
        mx.XdemModel.from_file(path, sampler_only=1)
    with pytest.raises(TypeError, match="stim.DetectorErrorModel"):
        mx.read_xdem(b"error(0.1) D0")


def _words(row) -> int:
    return sum(int(w) << (64 * i) for i, w in enumerate(row.tolist()))


def _kernel_matches_python(model, sets) -> None:
    from sdim._magic_xdem_kernel import block_laws

    ptr = np.zeros(len(sets) + 1, dtype=np.int64)
    np.cumsum([len(x) for x in sets], out=ptr[1:])
    lines = np.array([i for x in sets for i in x], dtype=np.int64)
    offsets, coin_ptr, coins = block_laws(ptr, lines, *model._kernel_tables())
    for s, key in enumerate(sets):
        offset, basis = model._law_bits(key)
        assert _words(offsets[s]) == offset, key
        assert [_words(coins[j]) for j in range(coin_ptr[s], coin_ptr[s + 1])] == list(basis), key


@pytest.mark.parametrize("name", sorted(LAWS))
def test_compiled_laws_are_the_python_laws(name):
    """
    The compiled law of the sampler (`_magic_xdem_kernel.block_laws`) is `_law_bits` word for word on
    random sets of lines of every stored file: the offset and the reduced coin basis in pivot
    order, so the sampler's bytes are those of the Python law.
    """
    model = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    if not model.num_lines:
        return
    rng = random.Random(name)
    _kernel_matches_python(model, [tuple(sorted({rng.randrange(model.num_lines) for _ in range(rng.randint(1, 8))}))
                                   for _ in range(200)])


def test_compiled_laws_with_many_odd_axes():
    """The compiled law on a random model whose shots rotate more than 64 axes, 70 gauge qubits and 130 readout bits."""
    rng = random.Random(23)
    n_axes, r, n = 150, 70, 130
    axes = [mx.XdemAxis(rng.randrange(2), frozenset(rng.sample(range(n), rng.randint(1, 6))),
                        frozenset(rng.sample(range(r), rng.randint(0, 4))), frozenset()) for _ in range(n_axes)]
    lines = [mx.XdemLine(0.01, frozenset(rng.sample(range(n), rng.randint(0, 5))),
                         frozenset(rng.sample(range(n_axes), rng.randint(0, 60))),
                         {a: rng.choice((1, -1)) for a in rng.sample(range(n_axes), rng.randint(60, 140))}, {})
             for _ in range(40)]
    model = mx.XdemModel(n, 0, r, 0, 40, axes, lines, extended=True)
    sets = [tuple(sorted({rng.randrange(40) for _ in range(rng.randint(1, 6))})) for _ in range(60)]
    assert max(sum(1 for a, e in model._composite(key)[2].items() if e % 2) for key in sets) > 64
    _kernel_matches_python(model, sets)


def test_subset_index_preserves_high_bits_and_declines_excess_distinct_laws():
    from sdim._magic_xdem_kernel import group_subsets

    for count in (2048, 2049):
        keys = np.arange(count, dtype=np.uint64) | (np.uint64(1) << np.uint64(63))
        keys = np.concatenate((keys, [np.uint64(0)], keys[::-1]))
        lines, hits = np.nonzero((keys[None, :] >> np.arange(64, dtype=np.uint64)[:, None]) & 1)
        first = np.r_[0, np.cumsum(np.bincount(lines, minlength=64))]
        grouped = group_subsets(hits, first, np.zeros_like(keys))
        if count == 2049:
            assert grouped is None
            continue
        rows, ids, cuts, line_ids = grouped
        np.testing.assert_array_equal(rows, np.flatnonzero(keys))
        stored = [sum(1 << int(i) for i in line_ids[a:b]) for a, b in zip(cuts, cuts[1:])]
        assert len(stored) == count
        assert [stored[i] for i in ids] == keys[rows].tolist()


def test_sparse_line_ids_keep_file_order_and_decline_an_overfull_shot():
    from sdim._magic_xdem_kernel import group_subsets

    active = [0, 64, 127, 256, 512, 1022]
    counts = np.zeros(1023, dtype=np.int64)
    counts[active] = 2
    counts[65] = 1
    first = np.r_[0, np.cumsum(counts)]
    hits = np.insert(np.tile([64, 0], len(active)), first[65], 1)
    rows, ids, cuts, lines = group_subsets(hits, first, np.zeros(65, dtype=np.uint64))
    assert rows.tolist() == [0, 1, 64]
    assert [lines[cuts[i]:cuts[i + 1]].tolist() for i in ids] == [active, [65], active]
    hits[first[65]] = 64
    assert group_subsets(hits, first, np.zeros(65, dtype=np.uint64)) is None


@pytest.mark.parametrize("name", ["tdag_cycle", "toy2obs", "rm15rep", "cultivation_d3_faithful"])
def test_repeated_subsets_keep_their_block_coins(monkeypatch, name):
    model = mx.XdemModel.from_file(TESTDATA / "xdem" / f"{name}.xdem", sampler_only=True)
    seed = np.random.SeedSequence(93, spawn_key=(5,))
    got = model.sample(16385, seed=seed, threads=2, bit_packed=True)
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_index_by_shot", lambda shots, hits: False)
        expected = model.sample(16385, seed=seed)
    for packed, raw in zip(got, expected):
        np.testing.assert_array_equal(packed, np.packbits(raw, axis=1, bitorder="little"))


def test_rows_do_not_depend_on_the_threads(tmp_path):
    """
    The same seed gives the same rows with 1, 2 or 4 threads and with None, on a file with
    rotating lines and on a plain one, and `threads` is checked as xtim checks it. `extended`
    is xtim's: True for a file with the xdem header, with or without axes.
    """
    for name in ("cultivation_d3_faithful", "cultivation_d3_rate"):
        model = mx.XdemModel.from_file(TESTDATA / "xdem" / f"{name}.xdem", sampler_only=True, threads=2)
        want = model.sample(3000, seed=17)
        for threads in (1, 2, 4):
            got = model.sample(3000, seed=17, threads=threads)
            assert all(np.array_equal(a, b) for a, b in zip(got, want)), (name, threads)
        assert model.extended == (name == "cultivation_d3_faithful")
    assert not all(np.array_equal(a, b) for a, b in zip(model.sample(3000, seed=18), want))
    with pytest.raises(ValueError, match="threads must be at least 1"):
        model.sample(10, threads=0)
    with pytest.raises(TypeError, match="threads must be None or a positive integer"):
        mx.XdemModel.from_file(TESTDATA / "xdem" / "tdag_cycle.xdem", threads=1.5)
    assert mx.read_xdem("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\nerror(0.1) D0\n").extended
    assert not mx.read_xdem("error(0.1) D0\n").extended


@pytest.mark.parametrize("nd,no", [(0, 0), (0, 9), (1, 0), (7, 10), (8, 9), (63, 1), (63, 9), (64, 1), (65, 65)])
def test_packed_samples_split_at_the_detector_boundary(nd, no):
    n = nd + no
    axes, lines = [], []
    if n:
        targets = frozenset({0, n - 1, max(0, nd - 1), min(nd, n - 1)})
        axes.append(mx.XdemAxis(0, targets, frozenset([0]), frozenset()))
        lines.append(mx.XdemLine(0.3, targets))
        lines.append(mx.XdemLine(0.4, frozenset(), frozenset([0]), {0: -1}))
    model = mx.XdemModel(nd, no, 1, 0, len(lines), axes, lines, extended=True)
    for shots, mask in [(0, None), (513, None), (513, [nd - 1] if nd else [])]:
        seed = np.random.SeedSequence(31, spawn_key=(5,))
        plain = model.sample(shots, seed=seed, postselect=mask)
        packed = model.sample(shots, seed=seed, postselect=mask, bit_packed=True, threads=2)
        for got, raw in zip(packed[:2], plain[:2]):
            assert got.dtype == np.uint8 and got.flags.c_contiguous
            np.testing.assert_array_equal(got, np.packbits(raw, axis=1, bitorder="little"))
        assert packed[2:] == plain[2:]


@pytest.mark.parametrize("shots", [0, 1, 257, 10000])
def test_plain_ranges_keep_firing_order_and_redraw_state(shots):
    p = np.array([0., .1, 1., 0., .5, 1., .001])
    a, b = np.random.default_rng(43), np.random.default_rng(43)
    fs, fl = mx._fired(a, shots, p)
    hits, first = mx._fired(b, shots, p, ranges=True)
    np.testing.assert_array_equal(hits, fs)
    np.testing.assert_array_equal(np.repeat(np.arange(len(p)), np.diff(first)), fl)
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("shots,lines,rate,slack", [(1, 32768, 1., 6), (4096, 65536, .05 / 4096, 2)])
def test_indexed_ranges_bound_temporary_counts(shots, lines, rate, slack):
    import tracemalloc

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    rng = np.random.default_rng(43)
    p = np.full(lines, rate)
    mx._fired(rng, shots, p, ranges=True)
    tracemalloc.start()
    try:
        hits, first = mx._fired(rng, shots, p, ranges=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(hits) == first[-1] and len(first) == lines + 1
    # Allow collision scratch and compact counts, not a full extra int64 vector.
    assert peak < hits.nbytes + first.nbytes + slack * lines


@pytest.mark.parametrize("shots", [255, 256])
def test_many_range_offsets_keep_draw_order_and_reject_invalid_rates_before_drawing(shots):
    p = np.zeros(65537)
    p[::13] = .01
    p[-1] = 1
    a, b = np.random.default_rng(43), np.random.default_rng(43)
    fs, fl = mx._fired(a, shots, p)
    hits, first = mx._fired(b, shots, p, ranges=True)
    np.testing.assert_array_equal(hits, fs)
    np.testing.assert_array_equal(np.repeat(np.arange(len(p)), np.diff(first)), fl)
    p[-1] = np.nan
    with pytest.raises(ValueError):
        mx._fired(b, shots, p, ranges=True)
    assert a.bit_generator.state == b.bit_generator.state


def test_sparse_ranges_skip_empty_lines_and_redraw_in_order():
    import tracemalloc

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    shots = 200000
    p = np.zeros(65537)
    p[[1, 8192, -1]] = [.005, .0055, .006]
    a, b = np.random.default_rng(43), np.random.default_rng(43)
    fs, fl = mx._fired(a, shots, p)
    mx._fired(np.random.default_rng(0), shots, p, ranges=True)
    tracemalloc.start()
    try:
        hits, first = mx._fired(b, shots, p, ranges=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(hits, fs)
    np.testing.assert_array_equal(np.repeat(np.arange(len(p)), np.diff(first)), fl)
    assert a.bit_generator.state == b.bit_generator.state
    # Counts and offsets, plus scratch per hit, not a third array per line.
    assert peak < 2 * first.nbytes + 128 * len(hits)


def test_sparse_ranges_bound_line_ids_when_repeating_byte_counts():
    import tracemalloc

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    shots = 1_000_000
    p = np.full(65537, .125 / shots)
    # The last line needs a redraw and its packed keys exceed 32 bits.
    p[-1] = 185 / shots
    a, b = np.random.default_rng(44), np.random.default_rng(44)
    fs, fl = mx._fired(a, shots, p)
    mx._fired(np.random.default_rng(0), shots, p, ranges=True)
    tracemalloc.start()
    try:
        hits, first = mx._fired(b, shots, p, ranges=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(hits, fs)
    np.testing.assert_array_equal(np.repeat(np.arange(len(p)), np.diff(first)), fl)
    assert a.bit_generator.state == b.bit_generator.state
    # Allow widened counts and temporary line IDs, not two int64 arrays alongside the offsets.
    assert peak < first.nbytes + 14 * len(p) + 2 * hits.nbytes


@pytest.mark.parametrize("expand", [False, True])
def test_native_range_counts_reject_overlapping_buffers_before_writing(expand):
    from sdim import _backend

    native = _backend._native()
    if native is None or not hasattr(native, "xdem_pack_counts"):
        pytest.skip("needs native XDEM count helpers")
    data = np.arange(1, 18, dtype=np.int64)
    original = data.copy()
    packed = data.view(np.uint8)[8:24]
    with pytest.raises(ValueError, match="overlap"):
        if expand:
            native.xdem_offsets(packed, data)
        else:
            native.xdem_pack_counts(data[:-1], packed)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("ranges", [False, True])
def test_sparse_firings_redraw_repeated_lines_once_in_file_order(ranges):
    import tracemalloc

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    shots = 131073
    p = np.tile([0., 1., 500., 0., 2., 950., 0., 1200.], 9) / shots
    a, b = np.random.default_rng(37), np.random.default_rng(37)
    counts = a.binomial(shots, p)
    first = np.r_[0, counts.cumsum()]
    expected = a.integers(0, shots, size=int(first[-1]), dtype=np.int64)
    for start, end in zip(first[:-1], first[1:]):
        if len(set(expected[start:end])) < end - start:
            expected[start:end] = a.choice(shots, size=int(end - start), replace=False)
    tracemalloc.start()
    try:
        actual, lines = mx._fired(b, shots, p, ranges=ranges)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(lines, first if ranges else np.repeat(np.arange(len(p)), counts))
    assert a.bit_generator.state == b.bit_generator.state
    # Shot IDs, line IDs, sorted keys and masks, without a separate permutation.
    assert peak < 4 * actual.nbytes


def test_short_range_filter_preserves_redraws_and_skips_custom_generators(monkeypatch):
    from types import SimpleNamespace

    from sdim import _backend
    from sdim._magic_xdem_kernel import repeated_ranges

    class Custom(np.random.Generator):
        pass

    native = _backend._native()
    calls = []

    def short(hits, offsets, shots):
        calls.append(len(hits))
        if native is not None:
            return native.xdem_short_repeats(hits, offsets, shots)
        return repeated_ranges(hits, offsets, shots)

    backend = SimpleNamespace(xdem_short_repeats=short, xdem_repeats=repeated_ranges)
    monkeypatch.setattr(_backend, "_native", lambda: backend)
    p = np.full(65536, 2 / 1024)
    a = np.random.Generator(np.random.PCG64(43))
    b = Custom(np.random.PCG64(43))
    hits, offsets = mx._fired(a, 1024, p, ranges=True)
    expected, first = mx._fired(b, 1024, p, ranges=True)
    assert calls == [len(hits)]
    np.testing.assert_array_equal(hits, expected)
    np.testing.assert_array_equal(offsets, first)
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("lines", [65535, 65536, 65537])
def test_repeated_ranges_stamp_boundary(lines):
    from sdim import _backend
    from sdim._magic_xdem_kernel import repeated_ranges

    first = np.full(lines + 1, 2, dtype=np.int64)
    first[0], first[-1] = 0, 5
    # Reusing a shot from line zero is fine, but repeating within the last line is not.
    checks = [repeated_ranges]
    if (native := _backend._native()) is not None:
        checks.append(native.xdem_repeats)
    for check in checks:
        np.testing.assert_array_equal(check(np.array([0, 1, 0, 2, 3], dtype=np.int64), first, 4), [])
        np.testing.assert_array_equal(check(np.array([0, 1, 0, 2, 2], dtype=np.int64), first, 4), [lines - 1])


def test_narrow_plain_masks_preserve_padding_and_live_targets():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    targets = [frozenset(), frozenset([0, 1, 8, 12, 13, 63])]
    masks = native.plain_xdem_masks(targets, 64)
    assert masks.tolist() == [0, (1 << 63) | (1 << 13) | (1 << 12) | (1 << 8) | 3]
    assert native.plain_xdem_masks(targets, 63) is None
    assert native.plain_xdem_masks([frozenset([-1])], 4) is None
    assert native.plain_xdem_masks([frozenset([0]), [0, 0]], 4) is None
    model = mx.XdemModel(13, 51, lines=[mx.XdemLine(0.33, row) for row in targets] * 40)
    for row in (targets[1], frozenset([12, 13, 16, 28])):
        model.lines[1].targets = row
        reference = model.sample(4097, seed=31)
        packed = model.sample(4097, seed=31, bit_packed=True)
        for got, raw in zip(packed, reference):
            np.testing.assert_array_equal(got, np.packbits(raw, axis=1, bitorder="little"))


def test_native_plain_packed_redraws_and_masks_without_jit(monkeypatch):
    from sdim import _backend, _magic_xdem_kernel as kernels

    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    lines = [mx.XdemLine(p, frozenset(targets)) for p, targets in
             [(1., [0, 16, 19, 20]), (0., [1]), (.8, [17, 20]), (.4, [0, 19])]]
    model = mx.XdemModel(20, 1, lines=lines)
    with _backend._without_native():
        expected = model.sample(1025, seed=17, bit_packed=True, postselect=[17])

    def unexpected_jit(*args):
        pytest.fail("plain packed draw entered the JIT")

    monkeypatch.setattr(kernels, "repeated_ranges", unexpected_jit)
    monkeypatch.setattr(kernels, "xor_plain_masks", unexpected_jit)
    actual = model.sample(1025, seed=17, bit_packed=True, postselect=[17])
    for got, want in zip(actual[:2], expected[:2]):
        np.testing.assert_array_equal(got, want)
    assert actual[2] == expected[2]


def test_native_plain_packed_csr_preserves_split_without_jit(tmp_path, monkeypatch):
    from sdim import _backend, _magic_xdem_kernel as kernels

    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    path = tmp_path / "wide.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 1\n"
                    "error(0.3) D0 D7 D9 D72\nerror(0) D72\nerror(0.7) D71 D72\n"
                    "error(0.4) D4 D72 L0 L1 L8\nerror(1) L8\n")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    assert model.sampler_only
    with _backend._without_native():
        expected = model.sample(1025, seed=31, postselect=[0])

    def unexpected_jit(*args):
        pytest.fail("compact packed draw entered the JIT")

    monkeypatch.setattr(kernels, "xor_plain_ranges", unexpected_jit)
    actual = model.sample(1025, seed=31, bit_packed=True, postselect=[0])
    for got, want in zip(actual[:2], expected[:2], strict=True):
        np.testing.assert_array_equal(got, np.packbits(want, axis=1, bitorder="little"))
    assert actual[2] == expected[2]


def test_native_plain_ranges_reject_invalid_indices():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    det = np.zeros((2, 3), dtype=np.uint8)
    obs = np.zeros((2, 0), dtype=np.uint8)
    masks = np.array([1], dtype=np.uint64)
    hits = np.array([2], dtype=np.int64)
    ptr = np.array([0, 1], dtype=np.int64)
    idx = np.array([1], dtype=np.int64)
    for end, error in [(1, IndexError), (2, ValueError), (-1, ValueError)]:
        offsets = np.array([0, end], dtype=np.int64)
        with pytest.raises(error):
            native.xdem_repeats(hits, offsets, 2)
        with pytest.raises(error):
            native.xor_xdem_masks(det, obs, 17, hits, offsets, masks)
        with pytest.raises(error):
            native.xor_xdem_ranges(det, obs, 17, hits, offsets, ptr, idx)
    hits[0] = 0
    for end, target, error in [(2, 1, ValueError), (1, 17, IndexError), (1, -1, IndexError)]:
        with pytest.raises(error):
            native.xor_xdem_ranges(det, obs, 17, hits, ptr, np.array([0, end], dtype=np.int64),
                                   np.array([target], dtype=np.int64))
    assert not det.any()


def test_native_sparse_ranges_keep_singleton_errors_in_line_order():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    ends = np.array([0, 1, 1, 3, 4] + [4] * 16, dtype=np.int64)
    hits = np.array([0, 1, 1, 1], dtype=np.int64)
    np.testing.assert_array_equal(native.xdem_repeats(hits, ends, 2), [2])
    hits[0] = 2
    ends[-1] = 5
    with pytest.raises(IndexError, match="shot out of bounds"):
        native.xdem_repeats(hits, ends, 2)
    ends[1] = 5
    with pytest.raises(ValueError, match="invalid XDEM range"):
        native.xdem_repeats(hits, ends, 2)


def test_plain_byte_ranges_xor_each_hit_across_empty_lines():
    from sdim._magic_xdem_kernel import xor_plain_ranges

    rows = np.zeros((3, 12), dtype=np.uint8)
    xor_plain_ranges(rows, None, 9, np.array([2, 1, 2]), np.array([0, 2, 2, 3]),
                     np.array([0, 3, 4, 6]), np.array([0, 8, 11, 3, 8, 9]))
    assert [np.flatnonzero(row).tolist() for row in rows] == [[], [0, 8, 11], [0, 9, 11]]


def test_compact_model_pickle_keeps_the_original_line_table_layout(monkeypatch):
    path = TESTDATA / "xdem" / "tdag_cycle.xdem"
    model = mx.XdemModel.from_file(path, sampler_only=True)
    old_table = type("_LineTable", (), {"__module__": mx.__name__, "__slots__": ("p", "ptr", "idx", "special")})
    current = pickle.dumps(model)
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_LineTable", old_table)
        saved = pickle.dumps(pickle.loads(current))

    restored = pickle.loads(saved)
    assert restored.to_text() == model.to_text()
    for got, expected in zip(restored.sample(128, seed=17), model.sample(128, seed=17)):
        np.testing.assert_array_equal(got, expected)


def test_compact_line_values_do_not_edit_the_sampler():
    path = TESTDATA / "xdem" / "tdag_cycle.xdem"
    model = mx.XdemModel.from_file(path, sampler_only=True)
    full = mx.XdemModel.from_file(path)
    model.sample(128, seed=17)

    model.lines[0].late[0] = 1
    model.lines[1:2][0].rot.clear()
    exported = list(model.lines)
    exported[0].p = 1.
    exported[0].targets = frozenset({0})
    special = model.lines.special
    special[0].late[0] = 1
    special[1].rot.clear()
    special.pop(0)
    model.lines.p[0] = 1.

    assert list(model.lines) == full.lines
    assert model.to_text() == full.to_text()
    for packed in (False, True):
        got = model.sample(128, seed=17, bit_packed=packed)
        expected = full.sample(128, seed=17, bit_packed=packed)
        for actual, want in zip(got, expected):
            np.testing.assert_array_equal(actual, want)


@pytest.mark.parametrize("column", ["idx", "ptr"])
def test_compact_target_columns_are_detached(tmp_path, column):
    path = tmp_path / "plain.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 0 hidden 0 tc 1\nerror(0.25) D1\n")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    full = mx.XdemModel.from_file(path)
    getattr(model.lines, column)[:] = 0
    assert list(model.lines) == full.lines
    assert model.to_text() == full.to_text()


@pytest.mark.parametrize("edit", ["targets", "rotation", "replace", "axis", "plain"])
def test_eager_edits_update_cached_law_and_samples(edit):
    model = mx.read_xdem("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 2\n"
                         "axis Q0 img D0 gauge g0\nerror(1) D0 x Q0 rot +Q0\nerror(1) D1\n")
    model.law([0, 1])
    model.sample(64, seed=2)
    if edit == "targets":
        model.lines[0].targets = frozenset({1})
    elif edit == "rotation":
        model.lines[0].rot.clear()
    elif edit == "replace":
        model.lines[0] = mx.XdemLine(1., frozenset(), late={0: -1})
    elif edit == "axis":
        model.axes[0].img = frozenset({1})
    else:
        model.lines[1].rot[0] = 1
    fresh = mx.read_xdem(model.to_text())
    for packed in (False, True):
        got = model.sample(64, seed=2, bit_packed=packed)
        expected = fresh.sample(64, seed=2, bit_packed=packed)
        for actual, want in zip(got, expected):
            np.testing.assert_array_equal(actual, want)
    for ids in ([0], [1], [0, 1]):
        actual, want = model.law(ids), fresh.law(ids)
        np.testing.assert_array_equal(actual.offset, want.offset)
        np.testing.assert_array_equal(actual.coins, want.coins)


def test_plain_lines_sample_the_exact_law():
    """The vectorized XOR of the plain lines against the exact law, with overlapping targets and p = 1."""
    model = mx.read_xdem("error(0.3) D0 D1\nerror(0.2) D1 D2 L0\nerror(0.4) D0 L0\nerror(1) D2\nerror(0) D0\n")
    exact = model.exact_law()
    shots = 60_000
    dets, obs = model.sample(shots, seed=9)
    kept = dets[:, 1] == 0
    packed_dets, packed_obs, tally = model.sample(shots, seed=9, bit_packed=True, postselect=[1])
    np.testing.assert_array_equal(packed_dets, np.packbits(dets[kept], axis=1, bitorder="little"))
    np.testing.assert_array_equal(packed_obs, np.packbits(obs[kept], axis=1, bitorder="little"))
    assert tally["passed"] == kept.sum()
    rows = np.concatenate([dets, obs], axis=1).astype(np.int64)
    keys = (rows << np.arange(rows.shape[1])).sum(axis=1)
    values, counts = np.unique(keys, return_counts=True)
    got = dict(zip(values.tolist(), counts.tolist()))
    assert set(got) <= set(exact)
    for x, p in exact.items():
        z = (got.get(x, 0) - shots * p) / np.sqrt(shots * p * (1 - p))
        assert abs(z) < 5, (x, p, got.get(x, 0))


def test_dense_firings_keep_the_file_order_of_each_rotating_shot():
    from sdim._magic_xdem_kernel import group_lines

    shots = np.array([3, 2, 1, 2, 3, 1, 0, 3])
    lines = np.array([0, 0, 1, 2, 2, 3, 4, 5])
    special = np.array([False, True, False, True])
    cuts, ordered = group_lines(shots, lines, special, np.flatnonzero(special))
    assert cuts.tolist() == [0, 2, 5]
    assert ordered.tolist() == [1, 3, 0, 2, 5]


def test_plain_flips_on_shots_with_and_without_rotations():
    # D0 can be a free coin. The plain flips on D1 and L0 must survive in either case.
    text = ("xdem 1 detectors 2 observables 1 gauge 1 hidden 0 tc 4\n"
            "axis Q0 img D0 gauge g0\n"
            "error(1) L0\nerror(.4) x Q0 rot -Q0\nerror(.3) x Q0\nerror(1) D1\n")
    model = mx.read_xdem(text)
    control = mx.read_xdem(text.replace("error(1) L0", "error(1)").replace("error(1) D1", "error(1)"))
    det, obs = model.sample(513, seed=31, threads=2)
    ref, _ = control.sample(513, seed=31)
    assert np.array_equal(det, ref ^ [0, 1])
    assert obs.all()


def test_sparse_blocks_keep_their_own_coins_across_empty_blocks(monkeypatch):
    model = mx.read_xdem("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 2\n"
                         "axis Q0 img D0 gauge g0\nerror(.5) x Q0 rot -Q0\nerror(.5) D0 x Q0\n")

    # Blocks 0, 2 and 4 draw coins. Block 1 has a fixed shift and block 3 has no hits.
    def fired(rng, shots, p):
        return np.array([0, 7, 512, 1025, 260]), np.array([0, 0, 0, 0, 1])

    monkeypatch.setattr(mx, "_fired", fired)
    expected = np.zeros(1026, dtype=np.uint8)
    expected[260] = 1
    for block, rows in [(0, [0, 7]), (2, [512]), (4, [1025])]:
        rng = np.random.default_rng(np.random.SeedSequence(43, spawn_key=(1, block)))
        expected[rows] = rng.integers(0, 2, size=len(rows), dtype=np.uint8)
    dets, _ = model.sample(len(expected), seed=43, threads=2)
    np.testing.assert_array_equal(dets[:, 0], expected)


def test_short_law_batches_keep_each_physical_blocks_coin_stream(monkeypatch):
    model = mx.read_xdem("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                         "axis Q0 img D0 gauge g0\nerror(.1) x Q0 rot -Q0\n")
    shots = 4099
    rows = np.arange(0, shots, 7, dtype=np.int64)
    monkeypatch.setattr(mx, "_fired", lambda rng, count, p: (rows, np.zeros_like(rows)))
    expected = np.zeros(shots, dtype=np.uint8)
    for block in np.unique(rows // 256):
        hits = rows[rows // 256 == block]
        rng = np.random.default_rng(np.random.SeedSequence(37, spawn_key=(1, int(block))))
        expected[hits] = rng.integers(0, 2, size=len(hits), dtype=np.uint8)
    for threads in (1, 3):
        det, _ = model.sample(shots, seed=37, bit_packed=True, threads=threads)
        np.testing.assert_array_equal(det[:, 0], expected)


def test_live_laws_are_xtims():
    """With SDIM_XTIM_PYTHON set: xtim writes the file of each stored circuit again, and the laws of new random sets agree."""
    from . import _xtim

    _xtim.require_xtim()
    for name in ("ccz_toy_obs", "toy2obs", "rm15rep"):
        circuit = (TESTDATA / "xdem" / f"{name}.stim").read_text()
        text = _xtim.xtim_xdem(circuit)
        model = mx.read_xdem(text)
        rng = random.Random(11)
        for _ in range(10):
            lines = [rng.randrange(model.num_lines) for _ in range(rng.randint(1, 5))]
            got = _xtim.xtim_law(text, lines)
            law = model.law(lines)
            assert canonical(law.offset, law.coins) == canonical(got["offset"], got["coins"])


@pytest.mark.parametrize("name", ["ccz_toy_obs", "ex422_obs", "ch_cultivation", "tdag_cycle"])
def test_sampler_draws_the_exact_law(name):
    """
    The sampler of a file against the file's exact law over every subset of its lines (each line's
    probability raised to 0.2 so that every outcome is seen): no outcome outside the support, and a
    z-test per outcome. With at most 32 outcomes per file and the bound |z| <= 5, the chance of a
    false alarm is below 32 * 5.8e-7 per file.
    """
    model = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    for line in model.lines:
        line.p = 0.2
    exact = model.exact_law()
    assert len(exact) <= 32
    shots = 60_000
    dets, obs = model.sample(shots, seed=5)
    rows = np.concatenate([dets, obs], axis=1).astype(np.int64)
    keys = (rows << np.arange(rows.shape[1])).sum(axis=1)
    values, counts = np.unique(keys, return_counts=True)
    got = dict(zip(values.tolist(), counts.tolist()))
    assert set(got) <= set(exact)
    for x, p in exact.items():
        z = (got.get(x, 0) - shots * p) / np.sqrt(shots * p * (1 - p))
        assert abs(z) < 5, (x, p, got.get(x, 0))
    kept_dets, kept_obs, counts = model.sample(1000, seed=6, postselect=range(model.num_detectors))
    assert counts["attempts"] == 1000 and counts["passed"] == len(kept_dets) and not kept_dets.any()


def _sdim_law(model, lines):
    """The law of sdim's model when the mechanisms of `lines` fire once each (repeats cancel)."""
    count: dict = {}
    for i in lines:
        count[i] = count.get(i, 0) ^ 1
    law = model.law([(i, (1,)) for i, c in count.items() if c])
    n = model.num_targets

    def bits(v):
        return [int(v.get(j, 0) % 2) for j in range(n)]

    return bits(law.offset), [bits(b) for b in law.basis]


@pytest.mark.parametrize("name", sorted(LAWS))
def test_file_as_sdims_model_has_the_same_law(name):
    """
    A file of xtim becomes sdim's model at q = 2 (one axis per gate, section 23.3), and every set of
    its lines has the file's law. Files whose lines rotate an axis they do not shift (the CZ residue
    between two CCZ gates) have no such form and are refused by name.
    """
    xdem = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    if name.startswith("ccz_toy"):
        with pytest.raises(ValueError, match="without shifting"):
            xdem.to_model()
        return
    model = xdem.to_model()
    rng = random.Random(9)
    sets = [[i] for i in range(xdem.num_lines)][:60]
    sets += [[rng.randrange(xdem.num_lines) for _ in range(rng.randint(2, 6))] for _ in range(60)]
    for lines in sets:
        law = xdem.law(lines)
        assert canonical(*_sdim_law(model, lines)) == canonical(law.offset, law.coins), lines


def test_virtual_gates_of_merged_axes():
    """
    xtim's tdag_cycle file has one axis for T, T_DAG, T, T_DAG on one qubit. The virtual gates read
    from its lines are those four gates, with weights +1, -1, +1, -1.
    """
    xdem = mx.read_xdem((TESTDATA / "xdem" / "tdag_cycle.xdem").read_text())
    gate_axis, gate_weight, after = xdem.virtual_gates()
    assert gate_axis == [0, 0, 0, 0] and gate_weight == [1, -1, 1, -1]
    assert after == [[0, 1, 2, 3], [1, 2, 3], [2, 3], [3]]


@pytest.mark.parametrize("name", sorted(LAWS))
def test_late_virtual_gates_are_the_late_axes(name):
    """
    `virtual_gate_late` marks the gates read from the field `late`: one flag per gate of
    `virtual_gates`, and the axes of the marked gates are the file's `late_axes`. tdag_cycle has none.
    """
    xdem = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    try:
        gate_axis, _, _ = xdem.virtual_gates()
    except ValueError:
        pytest.skip("a CZ residue: no virtual gates")
    late = xdem.virtual_gate_late()
    assert len(late) == len(gate_axis)
    assert sorted({a for a, is_late in zip(gate_axis, late) if is_late}) == xdem.late_axes
    if name == "tdag_cycle":
        assert late == [False] * 4


def test_plain_dem_to_sdim_lines():
    """A plain Stim DEM is sdim's lines at q = 2, each with probability 2 p."""
    model = mx.read_xdem("error(0.1) D0 L0\nerror(0.25) D0 D1\ndetector D2\n")
    dem = model.to_dem()
    assert (dem.dimension, dem.num_detectors, dem.num_observables) == (2, 3, 1)
    assert [(m.probability, m.generators) for m in dem.mechanisms] == [(0.2, [{0: 1, 3: 1}]), (0.5, [{0: 1, 1: 1}])]


# ------------------------------------------------------------------------------ writing
WRITTEN = ["tdag_cycle", "ex422_obs", "ch_cultivation", "ccz_toy", "ccz_toy_obs", "toy2obs"]


@pytest.mark.parametrize("name", WRITTEN)
def test_written_file_has_the_law_of_xtims_file(name):
    """
    sdim writes the xdem file of each stored circuit (section 23.2). It reads back byte for byte, and
    its complete law, over every subset of its lines, is the complete law of xtim's file of the same
    circuit. The two files differ in their lines (sdim has one axis per gate, and leaves out the
    faults that change no law), not in their law.
    """
    from sdim import magic
    from sdim.stim_io import from_stim

    circuit = from_stim((TESTDATA / "xdem" / f"{name}.stim").read_text())
    text = magic.detector_error_model_text(circuit, format="xdem")
    ours = mx.read_xdem(text)
    assert ours.extended and ours.to_text() == text
    theirs = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    assert (ours.num_detectors, ours.num_observables) == (theirs.num_detectors, theirs.num_observables)
    if ours.num_lines > 14 or theirs.num_lines > 14:
        pytest.skip("too many lines to enumerate the complete law")
    a, b = ours.exact_law(), theirs.exact_law()
    for x in set(a) | set(b):
        assert a.get(x, 0.0) == pytest.approx(b.get(x, 0.0), abs=1e-12)


def test_writer_options_and_refusals():
    """format='xdem' is a qubit format, its options are its own, and require_canonical refuses by name."""
    from sdim import magic
    from sdim.stim_io import from_stim

    odd = from_stim("RX 0\nT 0\nX_ERROR(0.01) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n", dimension=3)
    with pytest.raises(ValueError, match="qubit format"):
        magic.detector_error_model_text(odd, format="xdem")
    with pytest.raises(ValueError, match="format"):
        magic.detector_error_model_text(odd, format="qdem")
    with pytest.raises(ValueError, match='format="xdem" options'):
        magic.detector_error_model_text(odd, provenance=True)
    # Noise between t_c and the last T gate, which rotates: not canonical, and the file is extended.
    bad = from_stim("RX 0 1\nMX 0\nDETECTOR rec[-1]\nT 1\nX_ERROR(0.1) 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    with pytest.raises(ValueError, match="canonical"):
        magic.detector_error_model_text(bad, format="xdem", require_canonical=True)
    text = magic.detector_error_model_text(bad, format="xdem", provenance=True)
    prov = mx.read_provenance(text)
    model = mx.read_xdem(text)
    assert set(k for k in prov if k is not None) == set(range(model.num_lines))
    clifford = from_stim("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n")
    assert magic.detector_error_model_text(clifford, format="xdem") == magic.detector_error_model_text(clifford)


def _location(loc) -> tuple:
    """A provenance location without the names and lines of the instruction, which follow each tool's circuit."""
    return loc["kind"], tuple(loc["qubits"]), loc["pauli"], loc["record"], round(loc["p"], 15)


def _grouping(prov) -> tuple:
    """(the lines as sorted tuples of locations, sorted; the none list, sorted)."""
    lines = sorted(tuple(sorted(_location(loc) for loc in v)) for k, v in prov.items() if k is not None)
    return lines, sorted(_location(loc) for loc in prov.get(None, []))


@pytest.mark.parametrize("name", sorted(name for name in PROVENANCE if name != "rm15rep"))
def test_provenance_is_xtims(name):
    """
    sdim's provenance of each stored circuit against xtim's, location by location: the kind, the
    qubits, the Pauli word, the record of a readout flip and the probability (the names and lines
    of the instructions are each tool's). Each Pauli of each channel is listed once with its own
    probability, absorbed ones on the none list, and the flip of a noisy measurement as
    `M rec<k> flip`, and a Y_ERROR, which from_stim writes as an X flip between P_INV and P, as Y.
    The lines group the same locations and the none lists are equal, except on
    cultivation_d3_faithful, where sdim leaves out one more line with no target and no rotation,
    whose axes no later line rotates: its 3 locations are on sdim's none list.
    """
    from sdim import magic

    case = PROVENANCE[name]
    ours = mx.read_provenance(magic.detector_error_model_text(case["circuit"], format="xdem", provenance=True))
    theirs = mx.read_provenance(case["text"])
    lines, none = _grouping(ours)
    want_lines, want_none = _grouping(theirs)
    if name == "cultivation_d3_faithful":
        assert sorted(x for line in lines for x in line) + none == sorted(x for line in want_lines for x in line) + \
            want_none or sorted([x for line in lines for x in line] + none) == \
            sorted([x for line in want_lines for x in line] + want_none)
        assert len(none) == len(want_none) + 3 and set(want_none) <= set(none)
        return
    assert (lines, none) == (want_lines, want_none)


@pytest.mark.parametrize("name", sorted(name for name in PROVENANCE if name != "rm15rep"))
def test_none_list_is_the_absorbed_header(name):
    """
    The header's `# xdem absorbed faults=N mass=p` counts the alternatives the file leaves out, and
    these are the none list of the provenance (no alternative of these circuits is a product of
    several lines). On the circuit with every kind of channel, the header is xtim's.
    """
    from sdim import magic

    text = magic.detector_error_model_text(PROVENANCE[name]["circuit"], format="xdem", provenance=True)
    model = mx.read_xdem(text)
    if not model.extended:   # a plain file, as xtim writes it: no header and no provenance
        assert "# provenance" not in text and not PROVENANCE[name]["text"].startswith("xdem")
        return
    none = mx.read_provenance(text).get(None, [])
    assert model.absorbed[0] == len(none)
    assert model.absorbed[1] == pytest.approx(math.fsum(loc["p"] for loc in none), rel=1e-12)
    if name == "mixed_channels":
        assert model.absorbed == mx.read_xdem(PROVENANCE[name]["text"]).absorbed


def test_live_xtim_reads_sdims_files():
    """With SDIM_XTIM_PYTHON set: xtim's XdemSampler reads every file sdim writes, and its laws are sdim's."""
    from sdim import magic
    from sdim.stim_io import from_stim

    from . import _xtim

    _xtim.require_xtim()
    for name in WRITTEN:
        text = magic.detector_error_model_text(from_stim((TESTDATA / "xdem" / f"{name}.stim").read_text()),
                                               format="xdem")
        model = mx.read_xdem(text)
        rng = random.Random(13)
        for _ in range(8):
            lines = [rng.randrange(model.num_lines) for _ in range(rng.randint(1, 4))]
            got = _xtim.xtim_law(text, lines)
            law = model.law(lines)
            assert canonical(law.offset, law.coins) == canonical(got["offset"], got["coins"]), (name, lines)
