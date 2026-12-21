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
import os
import pickle
import random
import sys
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


def test_law_without_readout_columns():
    model = mx.read_xdem("xdem 1 detectors 0 observables 0 gauge 1 hidden 0 tc 1\n"
                         "axis Q0 gauge g0\nerror(1) rot +Q0\n")
    law = model.law([0])
    assert law.offset.shape == law.observable_marginals.shape == (0,)
    assert law.coins.shape == (0, 0)
    assert law.acceptance == law.p_observables_all_zero == 1


@pytest.mark.parametrize("nd, no", [(np.int64(65), 1), (65, np.uint64(1)),
                                    (np.int8(65), np.int8(65)), (np.int64(65), np.uint64(1))])
def test_rotating_law_with_numpy_readout_sizes(nd, no):
    model = mx.read_xdem(f"xdem 1 detectors {nd} observables {no} gauge 1 hidden 0 tc 1\n"
                         "axis Q0 img D64 L0 gauge g0\nerror(1) rot +Q0\n")
    model.num_detectors, model.num_observables = nd, no
    law = model.law([0])
    assert law.coins.shape == (1, 65 + int(no))
    assert law.observable_marginals[0] == law.p_observables_all_zero == 0.5
    assert model.law([0], postselect=[64]).p_observables_all_zero == 1


def test_numpy_readout_sizes_do_not_wrap_sample_width():
    model = mx.XdemModel(np.uint8(250), np.uint8(15))
    det, obs = model.sample(0, seed=17)
    assert det.shape == (0, 250)
    assert obs.shape == (0, 15)


def test_numpy_gauge_size_preserves_second_word():
    model = mx.read_xdem("xdem 1 detectors 1 observables 0 gauge 65 hidden 0 tc 1\n"
                         + "".join(f"axis Q{i} gauge g{i}\n" for i in range(64))
                         + "axis Q64 img D0 gauge g64\nerror(1) rot +Q64\n")
    model.num_gauge = np.int8(65)
    expected = mx.read_xdem(model.to_text()).sample(17, seed=87)
    np.testing.assert_equal(model.sample(17, seed=87), expected)


def test_numpy_readout_sizes_keep_integer_observable_names():
    model = mx.read_xdem("error(1) D64 L0\n")
    model.num_detectors = np.int64(65)
    model.lines[0].targets = frozenset({64, np.uint64(65)})
    assert model.to_text().splitlines()[0] == "error(1) D64 L0"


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


def test_compact_absorbed_before_header(tmp_path):
    path = tmp_path / "leading.xdem"
    text = ("\n# xdem absorbed faults=2 mass=0.125\n# comment\n"
            "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\n"
            "error(0.1) D0 # xdem absorbed faults=3 mass=0.25\n")
    path.write_text(text)
    lean = mx.XdemModel.from_file(path, sampler_only=True)
    assert lean.sampler_only and lean.absorbed == (2, 0.125)
    assert lean.to_text() == mx.read_xdem(text).to_text()
    path.write_text(text + "# xdem absorbed faults=4 mass=0.5\n")
    assert mx.XdemModel.from_file(path, sampler_only=True).absorbed == (4, 0.5)


def test_compact_rejects_bad_mass_before_header(tmp_path):
    path = tmp_path / "leading.xdem"
    path.write_text("# xdem absorbed faults=1 mass=bad\n# xdem absorbed faults=2 mass=0.5\n"
                    "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\nerror(0.1) D0\n")
    with pytest.raises(ValueError, match="could not convert string to float: 'bad'"):
        mx.XdemModel.from_file(path, sampler_only=True)


@pytest.mark.parametrize("extended", [False, True])
def test_bad_mass_before_header_keeps_utf8_error(tmp_path, extended):
    path = tmp_path / "invalid.xdem"
    header = b"xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\n" if extended else b""
    path.write_bytes(b"# xdem absorbed faults=1 mass=bad\n" + header
                     + b"error(0.1) D0\n#" + b" " * 13000 + b"\xff")
    with pytest.raises(UnicodeDecodeError) as original, open(path, encoding="utf-8") as fh:
        if extended:
            list(fh)
        else:
            fh.read()
    with pytest.raises(UnicodeDecodeError) as got:
        mx.XdemModel.from_file(path, sampler_only=True)
    assert got.value.args == original.value.args


@pytest.mark.parametrize("target", ["D0", "D01"])
def test_compact_metadata_keeps_late_utf8_error(tmp_path, target):
    path = tmp_path / "invalid.xdem"
    prefix = ("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\n"
              f"error(0.1) {target}\n# xdem absorbed faults=2 mass=bad\n")
    # Leave the bad byte beyond the first block and its line-ending read.
    path.write_bytes(prefix.encode() + (b"#" + b" " * 4094 + b"\n") * 264 + b"\xff")
    with pytest.raises(UnicodeDecodeError) as original, open(path, encoding="utf-8") as fh:
        list(fh)
    with pytest.raises(UnicodeDecodeError) as got:
        mx.XdemModel.from_file(path, sampler_only=True)
    assert got.value.args == original.value.args


@pytest.mark.parametrize("text", [
    "# plain\nerror(0.125) D0\n",
    "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\nrepeat 2 {\nerror(0.125) D0\n}\n",
])
def test_sampler_only_fallback_keeps_the_open_file(tmp_path, text):
    first = tmp_path / "first.dem"
    other = tmp_path / "other.dem"
    first.write_text(text)
    other.write_text("error(0.75) D1\n")

    class Path:
        paths = iter((first, other))

        def __fspath__(self):
            return str(next(self.paths))

    model = mx.XdemModel.from_file(Path(), sampler_only=True)
    assert model == mx.read_xdem(text)


@pytest.mark.parametrize("text", [
    "error(0.125) D0\n",
    "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\nrepeat 2 {\nerror(0.125) D0\n}\n",
])
def test_sampler_only_fallback_keeps_descriptor_position(tmp_path, text):
    path = tmp_path / "records.dem"
    prefix = b"error(0.5) D1\n"
    path.write_bytes(prefix + text.encode())
    with path.open("rb") as source:
        source.seek(len(prefix))
        model = mx.XdemModel.from_file(os.dup(source.fileno()), sampler_only=True)
    assert model == mx.read_xdem(text)


def test_compact_refusal_ignores_bytes_before_descriptor_position(tmp_path):
    path = tmp_path / "records.dem"
    path.write_bytes(b"\xff\nxdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\nerror(0.25) D01\n")
    with path.open("rb") as source:
        source.seek(2)
        with pytest.raises(mx.XdemError, match="line 2: non-canonical integer '01'"):
            mx.XdemModel.from_file(os.dup(source.fileno()), sampler_only=True)


@pytest.mark.parametrize("size", [8191, 8192, 8193])
def test_file_reader_preserves_newlines_at_buffer_boundary(tmp_path, size):
    path = tmp_path / "mixed.xdem"
    text = ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\r"
            "axis Q0 img D0 gauge g0\r\nerror(0.25) x Q0 rot +Q0\n#")
    path.write_bytes(text.encode().ljust(size, b"a"))
    full = mx.XdemModel.from_file(path)
    lean = mx.XdemModel.from_file(path, sampler_only=True)
    assert lean.sampler_only and list(lean.lines) == full.lines == [
        mx.XdemLine(0.25, frozenset(), frozenset({0}), {0: 1})]


@pytest.mark.parametrize("lean", [False, True])
def test_gauge_and_hidden_pivots_keep_refusal_order(tmp_path, lean):
    path = tmp_path / "checks.xdem"
    text = ("xdem 1 detectors 1 observables 0 gauge 1 hidden 1 tc 1\n"
            "axis Q0 img D0 gauge g0 hidden h0\naxis Q1 img D0 gauge g0\n"
            "axis Q2 hidden h0\nerror(0.1) x Q2\n")
    path.write_text(text)
    with pytest.raises(mx.XdemError) as err:
        mx.XdemModel.from_file(path, sampler_only=lean)
    assert str(err.value) == ("xdem: line 5: x field is not an operator (it anticommutes with an odd number "
                              "of the axes Q0 Q1 Q2, whose gauge and hidden-syndrome parts sum to 0)")
    path.write_text(text.replace("Q1 img D0", "Q1"))
    with pytest.raises(mx.XdemError) as err:
        mx.XdemModel.from_file(path, sampler_only=lean)
    assert str(err.value) == ("xdem: line 3: header: rank[img | kappa] != rank kappa "
                              "(axes Q0 Q1: kappa sums to 0, img does not)")


def test_native_axis_checks_keep_order_across_word_boundaries():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    axis = mx.XdemAxis(0, frozenset({127}), frozenset({63}), frozenset())
    hidden = mx.XdemAxis(0, axis.img, axis.gauge, frozenset({63}))
    axes = (axis,) * 64 + (hidden,) * 64
    kernel = native.xdem_axis_kernel(axes)
    assert kernel == [1 | 1 << j for j in range(1, 64)] + [
        (1 << 64) | (1 << j) for j in range(65, 128)]
    assert native.xdem_axis_kernel(axes + (axis,)) is None
    for image, gauge, hidden_bits in (({126}, {63}, set()), ({128}, {63}, set()),
                                      ({127}, {64}, set()), ({127}, {63}, {64})):
        other = mx.XdemAxis(0, frozenset(image), frozenset(gauge), frozenset(hidden_bits))
        assert native.xdem_axis_kernel((axis, other)) is None


@pytest.mark.parametrize("lean", [False, True])
def test_reused_error_tokens(tmp_path, lean):
    path = tmp_path / "tokens.xdem"
    text = ("xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 0\n"
            "error(.1) D0 L0\nerror(.1) L0 D0 D0\nshift_detectors 1\nerror(.1) D0 L0\n")
    path.write_text(text)
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    assert [line.targets for line in model.lines] == [{0, 2}, {2}, {1, 2}]
    path.write_text(text + "error(.1) D0 D01\n")
    with pytest.raises(ValueError, match="^xdem: line 6: non-canonical integer '01'$"):
        mx.XdemModel.from_file(path, sampler_only=lean)

    text = ("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n"
            "axis Q0 img D0\nerror(.1) rot +Q0\nerror(.1) x +Q0\n")
    path.write_text(text)
    with pytest.raises(ValueError, match=r"^xdem: line 4: x token '\+Q0'$"):
        mx.XdemModel.from_file(path, sampler_only=lean)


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


def _kernel_matches_python(model, sets, cache=None, *, masked=False) -> None:
    from sdim._magic_xdem_kernel import block_laws, line_masks

    ptr = np.zeros(len(sets) + 1, dtype=np.int64)
    np.cumsum([len(x) for x in sets], out=ptr[1:])
    lines = np.array([i for x in sets for i in x], dtype=np.int64)
    tables = model._kernel_tables()
    offsets, coin_ptr, coins = block_laws(ptr, lines, *tables, cache, line_masks(tables) if masked else None)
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


def test_readout_coordinates_keep_hidden_gauge_and_half_weight():
    from sdim._magic_xdem_kernel import _readout_coordinates, block_laws

    # The first two equal axes give a fixed flip. Replacing the second by
    # the third gives a coin instead, despite the identical readout column.
    axes = [mx.XdemAxis(0, frozenset([127]), frozenset(g), frozenset())
            for g in ([0], [0], [0, 1])]
    axes.append(mx.XdemAxis(0, frozenset([1, 65]), frozenset([2]), frozenset()))
    model = mx.XdemModel(127, 1, 3, 0, 0, axes, [], extended=True)
    tables = model._kernel_tables()
    keys = np.array([(i, 0) for i in range(16)], dtype=np.uint64)
    assert _readout_coordinates(keys, tables[7], tables[8])[:2] == (3, 4)
    empty = np.zeros(1, dtype=np.int64)
    offsets, ptr, coins = block_laws(empty, empty, *tables, odd_sets=keys)
    assert _words(offsets[3]) == 1 << 127 and ptr[3] == ptr[4]
    assert _words(offsets[5]) == 0 and ptr[6] == ptr[5] + 1
    assert _words(coins[ptr[5]]) == 1 << 127
    assert [_words(v) for v in coins[ptr[13]:ptr[14]]] == [(1 << 1) | (1 << 65), 1 << 127]

    # Equal gauges with inconsistent readouts do not admit this quotient.
    img = tables[7].copy()
    img[1, 0] = 1
    assert _readout_coordinates(keys, img, tables[8]) is None


def test_repeated_laws_include_plain_lines_and_preserve_the_basis():
    axes = [mx.XdemAxis(0, frozenset([i]), frozenset([i]), frozenset()) for i in (0, 1)]
    lines = [mx.XdemLine(0.1, frozenset([2])) for _ in range(258)]
    lines[0] = mx.XdemLine(0.1, frozenset(), frozenset([0]), {0: 1})
    lines[256] = mx.XdemLine(0.1, frozenset(), frozenset([1]), {1: -1})
    model = mx.XdemModel(2, 1, 2, 0, len(lines), axes, lines, extended=True)
    _kernel_matches_python(model, [(0,), (256,), (256,), (0, 257), (0,), (), (0, 256)] * 20)


@pytest.mark.parametrize("ids", [(0, 16, 77, 109), (62, 126, 63, 127)])
def test_odd_axis_cache_distinguishes_collisions_and_recomputes_offsets(ids):
    from sdim._magic_xdem_kernel import new_odd_cache

    # The singleton masks at 62 and 126 collide, as do 63 and 127.
    axes = [mx.XdemAxis(0, frozenset(), frozenset(), frozenset()) for _ in range(max(ids) + 1)]
    for axis, column, gauge in zip((*ids, 1), (0, 1, 64, 65, 0), (0, 1, 2, 3, 0)):
        axes[axis] = mx.XdemAxis(0, frozenset([column]), frozenset([gauge]), frozenset())
    lines = [mx.XdemLine(0.1, frozenset(), frozenset([a]), {a: 1}) for a in ids]
    lines += [mx.XdemLine(0.1, frozenset([66])), mx.XdemLine(0.1, frozenset(), rot={1: 1}),
              mx.XdemLine(0.1, frozenset(), late={1: -1})]
    model = mx.XdemModel(66, 1, 4, 0, len(lines), axes, lines, extended=True)
    cache = new_odd_cache()
    _kernel_matches_python(model, [(0,), (2,), (0, 5)], cache)
    _kernel_matches_python(model, [(1,), (3,), (1, 4), (3, 4), (0, 6), (0, 4, 5)], cache)


def test_cached_eighth_pivot_can_reduce_the_last_bit_of_the_second_word():
    from sdim._magic_xdem_kernel import new_odd_cache

    axes = [mx.XdemAxis(0, frozenset([i]), frozenset([j]), frozenset())
            for j, i in enumerate([0, 1, 2, 31, 63, 64, 65, 127, 126])]
    lines = [mx.XdemLine(0.1, frozenset(), rot={i: 1 for i in range(8)}),
             mx.XdemLine(0.1, frozenset([127])), mx.XdemLine(0.1, frozenset(), rot={8: 1})]
    model = mx.XdemModel(127, 1, 9, 0, len(lines), axes, lines, extended=True)
    cache = new_odd_cache()
    _kernel_matches_python(model, [(0,)], cache, masked=True)
    _kernel_matches_python(model, [(0, 1), (0, 2), (0,), (0, 1, 2)], cache, masked=True)


@pytest.mark.parametrize("size", [64, 128])
def test_line_masks_compose_signed_carries_and_prior_x(size):
    from sdim._magic_xdem_kernel import new_odd_cache

    axes = [mx.XdemAxis(i & 1, frozenset([i]), frozenset([i % 64]), frozenset()) for i in range(size)]
    lines = [mx.XdemLine(0.1, frozenset([0]), rot={i: 1}) for i in range(size)]
    last = size - 1
    lines += [mx.XdemLine(0.1, frozenset(), frozenset([0, last])),
              mx.XdemLine(0.1, frozenset(), late={0: 1, last: -1}),
              mx.XdemLine(0.1, frozenset(), rot={last: -1}, late={last: -1})]
    model = mx.XdemModel(size, 0, 64, 0, len(lines), axes, lines, extended=True)
    sets = [(), tuple(range(size)), (0, last), (last, size + 1), (0, size, size + 1),
            (size, size + 1), (size + 1,), (size + 2,), (0, last, size, size + 1, size + 2)]
    _kernel_matches_python(model, sets, new_odd_cache(), masked=True)


def test_compiled_laws_cross_the_single_word_boundary_in_one_block():
    axes = [mx.XdemAxis(i % 2, frozenset([i]), frozenset([i % 64]), frozenset()) for i in range(65)]
    lines = [mx.XdemLine(0.1, frozenset(), frozenset([i]), {i: 1}, {}) for i in range(65)]
    model = mx.XdemModel(65, 0, 64, 0, 65, axes, lines, extended=True)
    _kernel_matches_python(model, [tuple(range(64)), tuple(range(65)), (0, 64), (63,), (0, 1, 64)])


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


def test_grouped_subsets_keep_unmasked_laws_and_numpy_coin_order(monkeypatch):
    from sdim import _backend, _magic_xdem_kernel as kernel

    axes = [mx.XdemAxis(0, frozenset({i}), frozenset({i}), frozenset()) for i in range(10)]
    lines = [mx.XdemLine(0.5, frozenset(), frozenset(), {i: 1}, {}) for i in range(10)]
    model = mx.XdemModel(9, 1, 10, 0, 10, axes, lines, extended=True)
    with monkeypatch.context() as patch:
        patch.setattr(_backend, "_native", lambda: None)
        patch.setattr(mx, "_index_by_shot", lambda shots, hits: False)
        expected = model.sample(8193, seed=57)

    counts = []
    original = kernel.block_laws

    def unmasked(cuts, ids, *tables):
        assert len(tables) == 10
        counts.append(len(cuts) - 1)
        return original(cuts, ids, *tables)

    monkeypatch.setattr(kernel, "block_laws", unmasked)
    monkeypatch.setattr(kernel, "line_masks", lambda *_: pytest.fail("grouped subset masks"))
    monkeypatch.setattr(kernel, "new_odd_cache", lambda: pytest.fail("grouped subset cache"))
    for packed, raw in zip(model.sample(8193, seed=57, bit_packed=True, threads=2), expected):
        np.testing.assert_array_equal(packed, np.packbits(raw, axis=1, bitorder="little"))
    assert len(counts) == 1 and counts[0] > 512


@pytest.mark.parametrize("compact", [False, True])
def test_sparse_grouped_subset_laws_keep_signed_shifts(monkeypatch, compact):
    from sdim import _magic_xdem_kernel as kernel

    model = mx.XdemModel.from_file(TESTDATA / "xdem" / "code_switching_faithful_noobs.xdem",
                                   sampler_only=compact)
    original = kernel.block_laws
    calls = []

    def compare(cuts, ids, *tables):
        expected = original(cuts, ids, *tables[:10])
        calls.append((len(cuts) - 1, len(tables)))
        if len(tables) == 12:
            cache, masks = tables[10:]
            assert cache is not None and masks is not None
            actual = original(cuts, ids, *tables)
            for got, want in zip(actual, expected):
                np.testing.assert_array_equal(got, want)
            return actual
        return expected

    monkeypatch.setattr(kernel, "block_laws", compare)
    model.sample(100000, seed=1, bit_packed=True)
    assert len(calls) == 1 and calls[0][0] >= 512 and calls[0][1] == (12 if compact else 10)


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="immediate finalization")
@pytest.mark.parametrize("field", ["lines", "num_gauge", "columns"])
def test_subset_admission_releases_transient_values(monkeypatch, field):
    events = []

    class Lines(list):
        def __del__(self):
            events.append("drop")

    class Gauge(int):
        def __del__(self):
            events.append("drop")

    class Columns(tuple):
        def __del__(self):
            events.append("drop")

    class Model(mx.XdemModel):
        def __getattribute__(self, key):
            value = super().__getattribute__(key)
            if key == field:
                events.append("get")
                return Lines(value) if key == "lines" else Gauge(value)
            return value

        def _arrays(self, **kwargs):
            values = super()._arrays(**kwargs)
            if field == "columns":
                events.append("get")
                return Columns(values)
            return values

    original = mx._fired

    def draw(*args, **kwargs):
        assert events and events == ["get", "drop"] * (len(events) // 2)
        return original(*args, **kwargs)

    monkeypatch.setattr(mx, "_fired", draw)
    model = Model(1, 0, 1, 0, 1, [], [mx.XdemLine(0., frozenset(), x=frozenset({0}))], extended=True)
    model.sample(1, seed=1)


@pytest.mark.parametrize("compact", [False, True])
def test_sparse_subset_admission_does_not_revisit_axes(monkeypatch, compact):
    from sdim import _magic_xdem_kernel as kernel

    model = mx.XdemModel.from_file(TESTDATA / "xdem" / "code_switching_faithful_noobs.xdem",
                                   sampler_only=compact)
    built = False
    original = mx.XdemModel._kernel_tables

    class Axes(list):
        def __iter__(self):
            assert not built
            return super().__iter__()

        def __len__(self):
            assert not built
            return super().__len__()

    def observe(axis, key):
        if key in ("img", "gauge", "sign"):
            assert not built
        return object.__getattribute__(axis, key)

    def observe_model(self, key):
        if key in ("axes", "lines", "num_gauge"):
            assert not built, key
        return object.__getattribute__(self, key)

    def tables(self, targets):
        nonlocal built
        result = original(self, targets)
        built = True
        return result

    class ReachedSolve(Exception):
        pass

    def solve(cuts, ids, *args):
        assert len(cuts) > 512 and len(args) == (12 if compact else 10)
        raise ReachedSolve

    model.axes = Axes(model.axes)
    monkeypatch.setattr(mx.XdemAxis, "__getattribute__", observe)
    monkeypatch.setattr(mx.XdemModel, "__getattribute__", observe_model)
    monkeypatch.setattr(mx.XdemModel, "_kernel_tables", tables)
    monkeypatch.setattr(kernel, "block_laws", solve)
    for _ in range(2):
        built = False
        with pytest.raises(ReachedSolve):
            model.sample(100000, seed=1, bit_packed=True)


@pytest.mark.parametrize("edit", ["width", "zero", "axes", "sign", "image", "gauge"])
def test_sparse_subset_masks_decline_edited_indices(monkeypatch, edit):
    from sdim import _magic_xdem_kernel as kernel

    model = mx.XdemModel.from_file(TESTDATA / "xdem" / "code_switching_faithful_noobs.xdem",
                                   sampler_only=True)
    model._kernel_tables()
    if edit == "width":
        model.num_detectors = np.int64(25)
    elif edit == "zero":
        model.num_detectors = 0
    elif edit == "axes":
        model.axes.pop()
    elif edit == "sign":
        model.axes[0].sign = 2
    elif edit == "image":
        model.axes[0].img = frozenset({np.int64(26)})
    else:
        model.axes[0].gauge = frozenset({5})

    class OrdinarySolve(Exception):
        pass

    def ordinary(cuts, ids, *tables):
        assert len(tables) == 10 and len(cuts) > 512
        raise OrdinarySolve

    monkeypatch.setattr(kernel, "line_masks", lambda *_: pytest.fail("invalid subset masks"))
    monkeypatch.setattr(kernel, "block_laws", ordinary)
    with pytest.raises(OrdinarySolve):
        model.sample(100000, seed=1, bit_packed=True)


@pytest.mark.parametrize("name", ["color5_cultivation", "cultivation_d5"])
def test_shared_odd_sets_keep_shifts_and_block_coins(monkeypatch, name):
    from sdim import _magic_xdem_kernel as kernel

    model = mx.XdemModel.from_file(TESTDATA / "xdem" / f"{name}.xdem", sampler_only=True)
    original = kernel.distinct_masks
    counts = []

    def record(*args):
        result = original(*args)
        ids, _, keys = result
        counts.append((len(ids), len(keys)))
        return result

    for seed in (43, np.random.SeedSequence(27, spawn_key=(1, 4))):
        monkeypatch.setattr(kernel, "distinct_masks", record)
        got = model.sample(32771, seed=seed)
        monkeypatch.setattr(kernel, "distinct_masks", lambda *args: None)
        want = model.sample(32771, seed=seed)
        for actual, expected in zip(got, want):
            np.testing.assert_array_equal(actual, expected)
    assert len(counts) == 2 and all(unique < rows for rows, unique in counts)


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


@pytest.mark.parametrize("index", [np.uint32(32), np.int64(63), np.int64(65)])
def test_wide_integer_target_law_matches_samples(index):
    model = mx.read_xdem("xdem 1 detectors 66 observables 0 gauge 0 hidden 0 tc 1\nerror(1) D0\n")
    model.lines[0].targets = frozenset({index})
    expected = np.zeros(66, dtype=np.uint8)
    expected[index] = 1
    np.testing.assert_array_equal(model.law([0]).offset, expected)
    np.testing.assert_array_equal(model.sample(1, seed=0)[0][0], expected)


@pytest.mark.parametrize("compact", [False, True])
def test_constructed_operator_with_wide_integer_axis(monkeypatch, tmp_path, compact):
    path = tmp_path / "wide.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 64 hidden 0 tc 1\n"
                    + "".join(f"axis Q{i} gauge g{i % 64}\n" for i in range(65))
                    + "error(1) D0 x Q0 Q64\n")
    init = mx.XdemLine.__init__

    def edit(self, *args):
        init(self, *args)
        self.x = frozenset({np.int64(64)})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match="line 67: x field is not an operator"):
        mx.XdemModel.from_file(path, sampler_only=compact)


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


def test_native_block_coins_match_numpy():
    from sdim import _backend

    native = _backend._native()
    if native is None or not hasattr(native, "xdem_coin_bits"):
        pytest.skip("needs the native XDEM coin kernel")
    blocks = np.array([0, 0, 1, 2, 2, 3, 5, 100, 2 ** 32 - 1], dtype=np.int64)
    ptr = np.array([0, 3, 8, 8, 11, 17, 18, 25, 42, 301], dtype=np.int64)
    for seed in (0, 7, 2 ** 64, 2 ** 128 - 1):
        prefix = np.random.SeedSequence(seed, spawn_key=(1,))
        expected = []
        for block in np.unique(blocks):
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, int(block))))
            count = np.diff(ptr)[blocks == block].sum()
            expected.extend(rng.integers(0, 2, size=count, dtype=np.uint8))
        got = native.xdem_coin_bits(prefix.pool, blocks, ptr)
        np.testing.assert_array_equal(got, expected)
    with pytest.raises(ValueError, match="coin block or offset"):
        native.xdem_coin_bits(prefix.pool, blocks[:2], np.array([0, 5, 3], dtype=np.int64))
    with pytest.raises(ValueError, match="coin layout"):
        native.xdem_coin_bits(prefix.pool, blocks, ptr[:-1])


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


def test_sampler_only_plain_batches(tmp_path):
    path = tmp_path / "plain.xdem"
    header = "xdem 1 detectors 3 observables 1 gauge 0 hidden 0 tc 1\n"
    prefix = header + "error(6.66978e-05) D0 D2 L0\n" * 40000
    path.write_text(prefix + "error(0.25) D2 D1 D2")
    lines = mx.XdemModel.from_file(path, sampler_only=True).lines
    assert len(lines) == 40001
    assert lines[-2] == mx.XdemLine(6.66978e-05, frozenset({0, 2, 3}))
    assert lines[-1] == mx.XdemLine(0.25, frozenset({1}))
    path.write_text(prefix + "error(0.25) D01\n")
    with pytest.raises(mx.XdemError, match="line 40002: non-canonical integer '01'"):
        mx.XdemModel.from_file(path, sampler_only=True)


def test_plain_dem_numbers_logicals_after_all_detectors():
    prefix = "error(0.25) L1\nerror(0.125) D5 L0\n"
    model = mx.read_xdem(prefix)
    assert [line.targets for line in model.lines] == [{7}, {5, 6}]
    model = mx.read_xdem(prefix + "detector(2, 3) D8\nlogical_observable L3")
    assert not model.extended and not model.sampler_only
    assert (model.num_detectors, model.num_observables, model.tc) == (9, 4, 2)
    assert model.detector_coords == {8: "2, 3"}
    assert [line.targets for line in model.lines] == [{10}, {5, 9}]


def test_plain_dem_decline_replays_in_input_order():
    with pytest.raises(mx.XdemError, match="line 1: bad error target"):
        mx.read_xdem("error(0.5) Dbad\ndetector(abc) D1")
    with pytest.raises(mx.XdemError, match="line 2: 2147483648 readout columns"):
        mx.read_xdem("error(0.5) L0\ndetector D2147483646")
    model = mx.read_xdem("error(0.5) L0 D1 D1\nshift_detectors 2\nerror(0.25) D0")
    assert [line.targets for line in model.lines] == [{3}, {2}]


def test_full_plain_file_preserves_distinct_lines_and_final_target():
    text = ("xdem 1 detectors 3 observables 1 gauge 0 hidden 0 tc 2\n"
            "error(1e-20) D0 D2 L0\nerror(1e-20) D0 D2 L0")
    model = mx.read_xdem(text)
    assert not model.sampler_only
    model.lines[0].p = 0.5
    assert model.lines[1] == mx.XdemLine(1e-20, frozenset({0, 2, 3}))
    assert model.to_text().endswith(" D0 D2 L0\n")


def test_full_plain_block_constructs_independent_rows_without_row_strings(tmp_path, monkeypatch):
    from sdim import _backend

    native = _backend._native()
    if not hasattr(native, "compact_xdem"):
        pytest.skip("needs the native block reader")
    path = tmp_path / "plain.xdem"
    path.write_text("xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 2\n"
                    "error(0.125) D1 L0\nerror(0.125) D1 L0")
    calls = []

    class Line(mx.XdemLine):
        def __init__(self, p, targets):
            calls.append(self)
            super().__init__(p, targets)

    monkeypatch.setattr(mx, "XdemLine", Line)
    monkeypatch.setattr(native, "plain_xdem", lambda *_: pytest.fail("materialized row strings"))
    model = mx.XdemModel.from_file(path)
    assert len(calls) == 2 and all(model.lines[i] is line for i, line in enumerate(calls))
    a, b = calls
    assert a is not b and a.targets is not b.targets
    assert type(a.targets) is frozenset and a.targets == b.targets == {1, 2}
    a.rot[0] = 1
    a.late[1] = -1
    assert b.rot == b.late == {}


@pytest.mark.parametrize("header", ["", "xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 1\n"])
@pytest.mark.parametrize("mode", ["restore", "init", "raise"])
def test_eager_plain_resolves_constructor_per_row(monkeypatch, header, mode):
    text = header + "error(0.125) D1 L0\n" * 16
    constructor = mx.XdemLine
    init = constructor.__init__
    failure = mx.XdemError("later row")
    calls = []

    def later(p, targets, /):
        calls.append("later")
        if len(calls) == 3:
            raise failure
        return constructor(p, targets)

    def replace(p, targets, /):
        calls.append("first")
        monkeypatch.setattr(mx, "XdemLine", later if mode == "raise" else constructor)
        return constructor(p, targets)

    class Next(constructor):
        pass

    def swap(self, p, targets, /):
        calls.append("init")
        monkeypatch.setattr(mx, "XdemLine", Next)
        init(self, p, targets)

    if mode == "init":
        monkeypatch.setattr(Next, "__init__", init)
        monkeypatch.setattr(constructor, "__init__", swap)
    else:
        monkeypatch.setattr(mx, "XdemLine", replace)
    if mode == "raise":
        with pytest.raises(mx.XdemError) as exc:
            mx.read_xdem(text)
        assert exc.value is failure
        assert calls == ["first", "later", "later"]
    else:
        model = mx.read_xdem(text)
        assert calls == ["init" if mode == "init" else "first"]
        assert len(model.lines) == 16
        assert all(line.p == 0.125 and line.targets == {1, 2} for line in model.lines)
        if mode == "init":
            assert all(type(line) is Next for line in model.lines[1:])


def test_compact_block_preserves_offsets_and_rejects_partial_rows():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    prefix = "error(0.125) D0 D2 L0\n"
    p, ends, idx = native.compact_xdem(prefix + "error(0.125e-2) D1", 3, 1, 9)
    np.testing.assert_array_equal(np.frombuffer(p, dtype=np.float64), [0.125, 0.00125])
    np.testing.assert_array_equal(np.frombuffer(ends, dtype=np.int64), [12, 13])
    np.testing.assert_array_equal(np.frombuffer(idx, dtype=np.int64), [0, 2, 3, 1])
    for tail in ("D01", "L1", "D2 D2", "L0 D1", "D0\n D1", "D0\n\n", "D0\0"):
        assert native.compact_xdem(prefix + "error(0.5) " + tail, 3, 1, 9) is None
    _, _, idx = native.compact_xdem("error(0.5) D2147483646", 2**31 - 1, 0, 0)
    np.testing.assert_array_equal(np.frombuffer(idx, dtype=np.int64), [2147483646])
    for digits in ("2147483647", "4294967296", "9" * 100, "0" * 100):
        assert native.compact_xdem("error(0.5) D" + digits, 2**31 - 1, 0, 0) is None


@pytest.mark.parametrize("name", ["ccz_toy", "tdag_cycle"])
def test_compact_small_file_stops_at_first_eof(monkeypatch, name):
    from io import BytesIO, TextIOWrapper
    from sdim import _backend

    if not hasattr(_backend._native(), "compact_xdem"):
        pytest.skip("needs compact block reader")

    class Source(BytesIO):
        eof_reads = 0

        def read1(self, size=-1):
            data = super().read1(size)
            if not data:
                self.eof_reads += 1
            return data

    path = TESTDATA / "xdem" / f"{name}.xdem"
    data = path.read_bytes()
    source = Source(data)
    monkeypatch.setattr(mx, "open", lambda path, encoding: TextIOWrapper(source, encoding=encoding), raising=False)
    model = mx.XdemModel.from_file(path, sampler_only=True)
    assert model.sampler_only and list(model.lines) == mx.read_xdem(data.decode()).lines
    assert source.eof_reads == 1


@pytest.mark.parametrize("lean", [False, True])
def test_compact_block_preserves_utf8_error_position(tmp_path, lean):
    path = tmp_path / "invalid.xdem"
    header = b"xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n"
    path.write_bytes(header + b"# comment\n" + b"error(0.25) D0\n" * 71000 + b"\xff")
    with pytest.raises(UnicodeDecodeError) as original, open(path, encoding="utf-8") as fh:
        if lean:
            list(fh)
        else:
            fh.read()
    with pytest.raises(UnicodeDecodeError) as got:
        mx.XdemModel.from_file(path, sampler_only=lean)
    assert got.value.args == original.value.args


def test_plain_batch_keeps_complete_probability_tokens_and_validates_every_target():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    prefix = ("error(0.125) D0",) * 64
    lines = prefix + ("error(0.125e-2) D1", "error(0.12500000000000003) D1", "error(0.125) D1")
    probs, _, _ = native.plain_xdem(lines, 2, 0, 0)
    np.testing.assert_array_equal(np.frombuffer(probs, dtype=np.float64)[-3:], [0.00125, 0.12500000000000003, 0.125])
    for invalid in ("error(0.125e) D1", "error(0.125) D2", "error(0.125) D1 D1"):
        assert native.plain_xdem(prefix + (invalid,), 2, 0, 0) is None


def test_native_plain_lines_validate_ranges_and_keep_mutable_fields_independent():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    probs, ends, cols = native.plain_xdem(("error(0.25) D1 L0", "error(0.25) D1 L0"), 2, 1, 0)
    lines = native.plain_xdem_lines(probs, ends, cols, mx.XdemLine)
    lines[0].late[0] = 1
    lines[0].rot[0] = -1
    assert lines[1] == mx.XdemLine(0.25, frozenset({1, 2}))
    for bad in (ends[:-1], np.array([3, 1], dtype=np.int64).tobytes(),
                np.array([-1, 4], dtype=np.int64).tobytes(), np.array([5, 4], dtype=np.int64).tobytes()):
        with pytest.raises(ValueError, match="plain_xdem_lines"):
            native.plain_xdem_lines(probs, bad, cols, mx.XdemLine)


def test_full_plain_prefix_preserves_late_syntax_and_line_numbers():
    prefix = "xdem 1 detectors 3 observables 1 gauge 0 hidden 0 tc 1\nerror(0.5) D0 L0\n\n"
    model = mx.read_xdem(prefix + "repeat 2 {\n  error(0.25) D2 D1 D2\n}\n")
    assert [line.targets for line in model.lines] == [{0, 3}, {1}, {1}]
    with pytest.raises(mx.XdemError, match="line 4: non-canonical integer '01'"):
        mx.read_xdem(prefix + "error(0.25) D01")
    assert mx.read_xdem(prefix + "# xdem absorbed faults=2 mass=0.25\n").absorbed == (2, 0.25)


@pytest.mark.parametrize("axes", [False, True])
def test_eager_bad_suffix_constructs_only_the_valid_prefix_once(monkeypatch, axes):
    header = "xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
    if axes:
        header += "axis Q0 gauge g0\n"
    rows = ["error(0.5) D0", "error(0.25) D1"]
    if axes:
        rows = [row + " x Q0 rot +Q0" for row in rows] * 8
    text = header + "\n".join(rows) + "\nerror(0.25) D01"
    constructor = mx.XdemLine
    seen = []

    def record(*args):
        line = constructor(*args)
        seen.append((line.p, line.targets, line.rot.copy()))
        line.rot.clear()
        return line

    monkeypatch.setattr(mx, "XdemLine", record)
    with pytest.raises(mx.XdemError) as exc:
        mx.read_xdem(text)
    assert str(exc.value) == f"xdem: line {19 if axes else 4}: non-canonical integer '01'"
    rot = {0: 1} if axes else {}
    assert seen == [(0.5, {0}, rot), (0.25, {1}, rot)] * (8 if axes else 1)


@pytest.mark.parametrize("bad_metadata", [False, True])
def test_eager_bad_suffix_preserves_metadata_and_constructor_precedence(monkeypatch, bad_metadata):
    text = ("xdem 1 detectors 2 observables 0 gauge 0 hidden 0 tc 1\n"
            "error(0.5) D0\nerror(0.25) D1\nerror(0.25) D01\n")
    constructor = mx.XdemLine
    failure = mx.XdemError("constructor refused")
    seen = []

    def reject_second(*args):
        seen.append(args[0])
        if len(seen) == 2:
            raise failure
        return constructor(*args)

    monkeypatch.setattr(mx, "XdemLine", reject_second)
    if bad_metadata:
        with pytest.raises(ValueError, match="could not convert string to float"):
            mx.read_xdem(text + "# xdem absorbed faults=1 mass=bad\n")
        assert not seen
    else:
        with pytest.raises(mx.XdemError) as exc:
            mx.read_xdem(text)
        assert exc.value is failure
        assert seen == [0.5, 0.25]


def test_eager_bad_suffix_respects_first_handler_mutation(monkeypatch):
    header = "xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
    text = header + "error(0.5) D0 x Q0\n" * 16 + "error(0.25) D01"
    handle = mx._Reader.handle
    seen = []

    def restrict(reader, no, body):
        seen.append(no)
        if no == 3 and seen.count(3) == 1:
            reader.nd = 0
        return handle(reader, no, body)

    monkeypatch.setattr(mx._Reader, "handle", restrict)
    with pytest.raises(mx.XdemError, match="line 3: undeclared detector D0"):
        mx.read_xdem(text)
    assert seen == [2, 3]


@pytest.mark.parametrize("compact", [False, True])
def test_eager_batch_honors_constructor_replacement(monkeypatch, tmp_path, compact):
    text = ("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
            + "error(0.5) D0 x Q0\n" * 16)
    constructor = mx.XdemLine
    seen = []

    def replace(*args):
        line = constructor(*args)
        seen.append(line)
        monkeypatch.setattr(mx, "XdemLine", constructor)
        return line

    monkeypatch.setattr(mx, "XdemLine", replace)
    if compact:
        path = tmp_path / "replacement.xdem"
        path.write_text(text)
        model = mx.XdemModel.from_file(path, sampler_only=True)
        assert model.sampler_only
    else:
        model = mx.read_xdem(text)
    assert seen == [model.lines[0]]


@pytest.mark.parametrize("compact, body, rows", [
    (False, "D0 x Q0 Q1", 16), (True, "D0 x Q0 Q1", 16),
    (False, "D0 rot +Q0", 1), (True, "D0 rot +Q0", 1),
    (False, "D0 late -Q0", 16), (True, "D0 late -Q0", 16),
    (False, "D0", 1), (False, "D0", 16),
])
def test_eager_batch_checks_constructed_operator(monkeypatch, tmp_path, compact, body, rows):
    text = ("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
            "axis Q0 gauge g0\naxis Q1 gauge g0\n" + f"error(0.5) {body}\n" * rows)
    init = mx.XdemLine.__init__

    def change_operator(self, *args):
        init(self, *args)
        self.x = frozenset({1})

    monkeypatch.setattr(mx.XdemLine, "__init__", change_operator)
    with pytest.raises(mx.XdemError, match="line 4: x field is not an operator"):
        if compact:
            path = tmp_path / "operator.xdem"
            path.write_text(text)
            mx.XdemModel.from_file(path, sampler_only=True)
        else:
            mx.read_xdem(text)


@pytest.mark.parametrize("prefix, body, compact, no", [
    ("", "error(1) D0\n", False, 2),
    ("# lead\n", "# gap\nerror(1) D0\n", False, 4),
    ("", "repeat 2 {\nerror(1) D0\n}\n", True, 3),
])
def test_constructed_operator_without_axes(monkeypatch, tmp_path, prefix, body, compact, no):
    path = tmp_path / "no-axes.xdem"
    path.write_text(prefix + "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\n" + body)
    init = mx.XdemLine.__init__

    def insert(self, *args):
        init(self, *args)
        self.x = frozenset({0})

    monkeypatch.setattr(mx.XdemLine, "__init__", insert)
    with pytest.raises(mx.XdemError, match=f"line {no}: undeclared axis Q0"):
        mx.XdemModel.from_file(path, sampler_only=compact)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("field, axis", [("rot", 1), ("late", -1)])
def test_final_rotation_requires_declared_axis(monkeypatch, tmp_path, compact, field, axis):
    path = tmp_path / "rotations.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\n# gap\n" + "error(1) D0 x Q0\n" * 16)
    init = mx.XdemLine.__init__
    seen = []

    def edit(self, *args):
        init(self, *args)
        seen.append(self)
        if len(seen) == 16:
            getattr(seen[0], field)[axis] = 1

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match=f"line 4: undeclared axis Q{axis}"):
        mx.XdemModel.from_file(path, sampler_only=compact)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("rows, repair", [(2, False), (16, True), (4097, False)])
def test_reader_checks_final_operator_after_later_constructor(monkeypatch, tmp_path, compact, rows, repair):
    header = ("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
              "axis Q0 gauge g0\naxis Q1 gauge g0\n# gap\n")
    row = "error(0.5) D0 x Q0 Q1\n"
    text = header + "error(0.25) D1\n" + row * rows
    init = mx.XdemLine.__init__
    seen = []

    def edit(self, *args):
        init(self, *args)
        if self.x:
            seen.append(self)
            if repair and len(seen) == 1:
                self.x = frozenset({1})
            if len(seen) == rows:
                seen[0].x = frozenset({0, 1} if repair else {1})

    path = tmp_path / "edited.xdem"
    path.write_text(text)
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemLine, "__init__", edit)
        if repair:
            model = mx.XdemModel.from_file(path, sampler_only=compact)
        else:
            with pytest.raises(mx.XdemError, match="line 6: x field is not an operator"):
                mx.XdemModel.from_file(path, sampler_only=compact)
    assert len(seen) == rows
    if repair:
        assert model.lines[1].x == {0, 1}


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("count, axis", [(1, -1), (16, 6), (32, 7)])
def test_constructed_operator_requires_declared_axes(monkeypatch, tmp_path, compact, count, axis):
    text = "xdem 1 detectors 1 observables 0 gauge 6 hidden 0 tc 1\n"
    axes = range(7 if count == 32 else 6)
    text += "".join(f"axis Q{i} gauge g{i % 6}\n" for i in axes)
    for mask in range(1, count + 1):
        text += "error(0.25) x" + "".join(f" Q{i}" for i in axes if mask & (1 << (i % 6))) + "\n"
    text += "error(0.5) D0 x Q1\n"
    path = tmp_path / "axis.xdem"
    init = mx.XdemLine.__init__

    def change_operator(self, *args):
        init(self, *args)
        if self.p == 0.5:
            self.x = frozenset({axis})

    monkeypatch.setattr(mx.XdemLine, "__init__", change_operator)
    path.write_text(text)
    with pytest.raises(mx.XdemError, match=f"line {len(axes) + count + 2}: undeclared axis Q{axis}"):
        mx.XdemModel.from_file(path, sampler_only=compact)
    path.write_text(text + "error(0.5) D01\n")
    with pytest.raises(mx.XdemError, match="non-canonical integer"):
        mx.XdemModel.from_file(path, sampler_only=compact)


@pytest.mark.parametrize("padding", [0, 12])
def test_compact_sampling_uses_constructed_special_lines(monkeypatch, tmp_path, padding):
    path = tmp_path / "columns.xdem"
    path.write_text("xdem 1 detectors 4 observables 1 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
                    "error(0) D0 x Q0\nerror(1) D2\nerror(1) D1 x Q0\nerror(1) D0 x Q0\n"
                    + "error(0) D0\n" * padding)
    init = mx.XdemLine.__init__
    seen = []

    def edit(self, *args):
        init(self, *args)
        if self.x:
            seen.append(self)
            if len(seen) == 2:
                seen[0].p = 1.0
                seen[0].targets = frozenset({0, 4})
                self.targets = frozenset()
            elif len(seen) == 3:
                self.targets = frozenset({3})

    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemLine, "__init__", edit)
        compact = mx.XdemModel.from_file(path, sampler_only=True)
    assert compact.sampler_only and len(seen) == 3
    det, obs = compact.sample(5, seed=7)
    np.testing.assert_array_equal(det, [[1, 0, 1, 1]] * 5)
    np.testing.assert_array_equal(obs, [[1]] * 5)


@pytest.mark.parametrize("hook", ["constructor", "assignment", "mapping", "probability"])
def test_compact_load_detaches_retained_constructor_fields(monkeypatch, tmp_path, hook):
    path = tmp_path / "retained.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\nerror(1) D0 x Q0 rot +Q0\n")
    init = mx.XdemLine.__init__
    retained = []

    class Shared(dict):
        def copy(self):
            return self

    def capture(self, *args):
        init(self, *args)
        retained.append(self)
        if hook == "mapping":
            self.rot, self.late = Shared(self.rot), Shared(self.late)
        elif hook == "probability":
            self.p = np.array(self.p)

    def assign(self, name, value):
        if name == "p":
            retained.append(self)
        object.__setattr__(self, name, value)

    with monkeypatch.context() as patch:
        if hook == "assignment":
            patch.setattr(mx.XdemLine, "__setattr__", assign)
        else:
            patch.setattr(mx.XdemLine, "__init__", capture)
        compact = mx.XdemModel.from_file(path, sampler_only=True)
    line, = retained
    if hook == "probability":
        line.p[...] = 0.
    elif hook != "mapping":
        line.p = 0.
        line.targets = frozenset({1})
    line.rot.clear()
    line.late[0] = -1
    full = mx.XdemModel.from_file(path)
    assert list(compact.lines) == full.lines
    assert compact.to_text() == full.to_text()
    for actual, expected in zip(compact.sample(5, seed=7), full.sample(5, seed=7)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("field", ["rot", "late"])
def test_compact_snapshot_detaches_rotation_sign(monkeypatch, tmp_path, field):
    path = tmp_path / "sign.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
                    f"axis Q0 gauge g0\nerror(1) D0 x Q0 {field} +Q0\n")
    init = mx.XdemLine.__init__
    sign = np.array(-1)

    def capture(self, *args):
        init(self, *args)
        getattr(self, field)[0] = sign

    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemLine, "__init__", capture)
        compact = mx.XdemModel.from_file(path, sampler_only=True)
    sign[...] = 1
    assert getattr(compact.lines[0], field) == {0: -1}
    assert f"{field} -Q0" in compact.to_text()


def test_compact_rejects_constructed_target_outside_readout(monkeypatch, tmp_path):
    path = tmp_path / "target.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\nerror(1) D0 x Q0\n")
    init = mx.XdemLine.__init__

    def edit(self, *args):
        init(self, *args)
        self.targets = frozenset({1})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match="target outside the readout"):
        mx.XdemModel.from_file(path, sampler_only=True)


@pytest.mark.parametrize("tail", ["shift_detectors 1\nerror(0.5) D0 x Q0\n", "error(0.25) D01\n"])
def test_compact_batch_constructs_prefix_once(monkeypatch, tmp_path, tail):
    path = tmp_path / "prefix.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
                    + "error(0.5) D0 x Q0\n" * 15 + tail)
    init = mx.XdemLine.__init__
    seen = []

    def record(self, *args):
        init(self, *args)
        seen.append(self.targets)

    monkeypatch.setattr(mx.XdemLine, "__init__", record)
    if tail.startswith("shift"):
        model = mx.XdemModel.from_file(path, sampler_only=True)
        assert model.sampler_only and seen == [{0}] * 15 + [{1}]
    else:
        with pytest.raises(mx.XdemError, match="line 18: non-canonical integer '01'"):
            mx.XdemModel.from_file(path, sampler_only=True)
        assert seen == [{0}] * 15


def test_compact_batch_keeps_constructor_exception(monkeypatch, tmp_path):
    path = tmp_path / "exception.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
                    + "error(0.5) D0 x Q0\n" * 16)
    constructor = mx.XdemLine
    failure = mx.XdemError("constructor refused")
    calls = 0

    def reject_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise failure
        return constructor(*args)

    monkeypatch.setattr(mx, "XdemLine", reject_second)
    with pytest.raises(mx.XdemError) as exc:
        mx.XdemModel.from_file(path, sampler_only=True)
    assert exc.value is failure and calls == 2


@pytest.mark.parametrize("tail, message", [
    ("repeat 2 {\n", "line 3: repeat block not closed"),
    ("# xdem absorbed faults=1 mass=bad\n", "could not convert string to float"),
])
def test_compact_refusal_keeps_file_error_precedence(tmp_path, tail, message):
    path = tmp_path / "invalid.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\nerror(0.5) D01\n" + tail)
    with pytest.raises(ValueError, match=message):
        mx.XdemModel.from_file(path, sampler_only=True)


def test_rotating_fields_keep_both_signs_and_respect_detector_shifts():
    header = ("xdem 1 detectors 3 observables 1 gauge 2 hidden 0 tc 1\n"
              "axis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g1\n")
    line = "error(0.25) D0 L0 x Q0 Q1 rot -Q0 +Q1 late +Q0 -Q1"
    model = mx.read_xdem(header + line + "\nshift_detectors 1\n" + line)
    assert model.lines[0] == mx.XdemLine(0.25, frozenset([0, 3]), frozenset([0, 1]), {0: -1, 1: 1}, {0: 1, 1: -1})
    assert model.lines[1].targets == frozenset([1, 3])
    with pytest.raises(mx.XdemError, match="line 4: axis Q1 repeated in rot"):
        mx.read_xdem(header + line.replace("-Q0 +Q1", "-Q1 +Q1"))


def test_native_rotating_batch_validates_late_rows_and_keeps_first_operator():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    parse = native.XdemErrorReader().batch
    row = "error(0.25) D0 L0 x Q0 Q1 rot +Q0 late -Q1\n"
    rows = (row, "error(0.125) D1\n", row)
    lines, first, p, ends, idx = parse(rows, 2, 1, 2, mx.XdemLine, True, 7, 4)
    assert first == {frozenset({0, 1}): 0}
    assert list(lines) == [7, 9]
    assert np.frombuffer(p, dtype=np.float64).tolist() == [0.25, 0.125, 0.25]
    assert np.frombuffer(ends, dtype=np.int64).tolist() == [6, 7, 9]
    assert np.frombuffer(idx, dtype=np.int64).tolist() == [0, 2, 1, 0, 2]
    lines[7].rot.clear()
    lines[7].late.clear()
    assert lines[9].rot == {0: 1} and lines[9].late == {1: -1}
    for bad in ("error(0.25) D2", "shift_detectors 1", row.replace("Q1 rot", "Q2 rot")):
        assert parse(rows + (bad,), 2, 1, 2, mx.XdemLine, True, 0, 0) is None


@pytest.mark.parametrize("lean", [False, True])
def test_rotating_batch_preserves_line_numbers_and_replays_shift(tmp_path, lean):
    path = tmp_path / "batch.xdem"
    header = ("xdem 1 detectors 3 observables 0 gauge 1 hidden 0 tc 1\n"
              "axis Q0 gauge g0\naxis Q1 gauge g0\n")
    prefix = header + "error(0.5) D0 x Q0 Q1\n" * 4100
    path.write_text(prefix + "shift_detectors 1\nerror(0.5) D0 x Q0 Q1\n")
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    assert len(model.lines) == 4101 and model.lines[-1].targets == {1}
    path.write_text(prefix + "error(0.25) x Q1\nerror(0.5) x Q0\n")
    with pytest.raises(mx.XdemError, match="line 4104: x field is not an operator"):
        mx.XdemModel.from_file(path, sampler_only=lean)


@pytest.mark.parametrize("relations", [64, 65])
def test_many_distinct_operators_report_the_first_violated_relation(relations):
    header = "xdem 1 detectors 0 observables 0 gauge 6 hidden 0 tc 0\n"
    axes = range(6 + relations)
    text = header + "".join(f"axis Q{i} gauge g{i % 6}\n" for i in axes)
    for mask in range(1, 33):
        text += "error(0.25) x" + "".join(f" Q{i}" for i in axes if mask & (1 << (i % 6))) + "\n"
    text += f"error(0.5) x Q{axes[-1]}\nerror(0.5) x Q0\n"
    with pytest.raises(mx.XdemError, match=f"line {relations + 40}: x field is not an operator"):
        mx.read_xdem(text)
    with pytest.raises(mx.XdemError, match="outside \\[0, 1\\]"):
        mx.read_xdem(text + "error(2) D0\n")


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_many_operators_check_constructed_axis_once(monkeypatch, tmp_path, compact, alias):
    calls = []

    class Zero:
        def __index__(self):
            calls.append(0)
            return 0

    class Once(frozenset):
        def __iter__(self):
            assert not getattr(self, "visited", False)
            self.visited = True
            return super().__iter__()

    init = mx.XdemLine.__init__

    def edit(self, *args):
        init(self, *args)
        if self.p == 0.5:
            self.x = frozenset({0, Zero()}) if alias else Once({0})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    path = tmp_path / "operators.xdem"
    header = "xdem 1 detectors 0 observables 0 gauge 6 hidden 0 tc 0\n"
    axes = "".join(f"axis Q{i} gauge g{i % 6}\n" for i in range(7))
    prefix = "".join("error(0.25) x" + "".join(f" Q{i}" for i in range(1, 6) if mask & (1 << (i - 1))) + "\n"
                     for mask in range(1, 32))
    path.write_text(header + axes + prefix + "error(0.5) x Q0 Q6\n")
    with pytest.raises(mx.XdemError, match="line 40: x field is not an operator .*axes Q0 Q6,"):
        mx.XdemModel.from_file(path, sampler_only=compact)
    assert calls == ([0] if alias else [])


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("field", ["x", "late"])
def test_earlier_operator_precedes_later_index_callback(monkeypatch, tmp_path, compact, field):
    path = tmp_path / "priority.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\naxis Q1 gauge g0\nerror(0.5) x Q0\nerror(1) x Q0 Q1\n")
    init = mx.XdemLine.__init__

    class Later:
        def __index__(self):
            pytest.fail("earlier operator must be checked first")

    def edit(self, *args):
        init(self, *args)
        if self.p == 1:
            setattr(self, field, frozenset({Later()}) if field == "x" else {Later(): 1})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match="line 4: x field is not an operator"):
        mx.XdemModel.from_file(path, sampler_only=compact)


@pytest.mark.parametrize("compact", [False, True])
def test_constructed_axis_stops_at_first_undeclared_index(monkeypatch, tmp_path, compact):
    path = tmp_path / "first-axis.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\nerror(1) D0 x Q0\n")
    init = mx.XdemLine.__init__

    class Later:
        def __index__(self):
            pytest.fail("converted an index after the first refusal")

    advanced = []

    class Ordered:
        def __iter__(self):
            yield 1
            advanced.append(True)
            yield Later()

    def edit(self, *args):
        init(self, *args)
        self.x = Ordered()

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match="^xdem: line 3: undeclared axis Q1$"):
        mx.XdemModel.from_file(path, sampler_only=compact)
    assert not advanced


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("unfinished", [False, True])
def test_batch_does_not_read_x_before_repair(monkeypatch, tmp_path, compact, unfinished):
    path = tmp_path / "repair.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
                    + "error(1) D0 x Q0\n" * 4097)
    init = mx.XdemLine.__init__
    seen = []

    def edit(self, *args):
        init(self, *args)
        seen.append(self)
        if len(seen) == 1:
            del self.x
            # Deletion alone exposes the dataclass default, a valid empty operator.
            assert self.x == frozenset()
            if unfinished:
                self.x = None
        if len(seen) == 4097:
            seen[0].x = frozenset({0})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    model = mx.XdemModel.from_file(path, sampler_only=compact)
    assert len(seen) == 4097 and model.lines[0].x == {0}


@pytest.mark.parametrize("field", ["x", "rot", "late", "relation", "original"])
def test_compact_checks_axes_before_and_after_conversion(monkeypatch, tmp_path, field):
    path = tmp_path / "convert.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\naxis Q1 gauge g0\n# gap\nerror(1) D0 x Q0 Q1\n")
    init = mx.XdemLine.__init__

    class Rotations(dict):
        def items(self):
            return [(2, 1)]

    class Probability:
        def __float__(self):
            assert field != "original"
            self.line.x = frozenset({0 if field == "relation" else 2})
            return 1.0

    def edit(self, *args):
        init(self, *args)
        if field in ("rot", "late"):
            setattr(self, field, Rotations({0: 1}))
        else:
            self.p = Probability()
            self.p.line = self
            if field == "original":
                self.x = frozenset({0})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    reason = "x field is not an operator" if field in ("relation", "original") else "undeclared axis Q2"
    with pytest.raises(mx.XdemError, match=f"line 5: {reason}"):
        mx.XdemModel.from_file(path, sampler_only=True)


def test_compact_normalizes_constructed_indices_once(monkeypatch, tmp_path):
    path = tmp_path / "indices.xdem"
    text = "xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\nerror(1) D0 x Q0 rot +Q0\n"
    path.write_text(text)
    init = mx.XdemLine.__init__
    calls = []

    class Index:
        def __index__(self):
            calls.append(self)
            assert calls.count(self) == 1
            return 0

    def edit(self, *args):
        init(self, *args)
        self.x = frozenset({Index()})
        self.rot = {Index(): 1}
        self.targets = frozenset({Index()})

    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemLine, "__init__", edit)
        model = mx.XdemModel.from_file(path, sampler_only=True)
    assert len(calls) == 3
    assert list(model.lines) == mx.read_xdem(text).lines


def test_standalone_batches_index_constructed_operators():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    reader = native.XdemErrorReader()
    rows = ("error(1) rot +Q0", "error(0.5) x Q0", "error(1) x Q0", "error(0) x Q1")

    def construct(p, targets, x, rot, late):
        return mx.XdemLine(p, targets, frozenset({1}) if p else frozenset(), rot, late)

    args = (rows, 1, 0, 2, construct)
    for result in (reader.batch(*args, False, 0, 0), reader.eager_batch(*args),
                   reader.batch(*args, True, 5, 0), reader.compact_batch(*args, 5, 0)):
        assert result[1] == {frozenset({1}): 0}


@pytest.mark.parametrize("rows", [4, 15])
def test_short_compact_batch_numbers_only_special_rows(monkeypatch, tmp_path, rows):
    native = mx._native()
    if not hasattr(getattr(native, "XdemErrorReader", None), "model_batch"):
        pytest.skip("needs the native batch reader")
    calls = []
    reader = native.XdemErrorReader()

    class Reader:
        def model_batch(self, batch, *args):
            calls.append(len(batch))
            return reader.model_batch(batch, *args)

        def batch(self, *args):
            pytest.fail("legacy batch")

    path = tmp_path / "tail.xdem"
    path.write_text("# header\nxdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\n" + "error(1) D0\n" * (rows - 1) + "error(1) x Q0\n")
    constructor = mx.XdemLine

    def replace(*args):
        line = constructor(*args)
        line.x = frozenset({1})
        return line

    monkeypatch.setattr(native, "XdemErrorReader", Reader)
    monkeypatch.setattr(mx, "XdemLine", replace)
    with pytest.raises(mx.XdemError, match=f"line {rows + 3}: undeclared axis Q1"):
        mx.XdemModel.from_file(path, sampler_only=True)
    assert calls == [rows]


@pytest.mark.parametrize("compact", [False, True])
def test_reader_declines_legacy_batch_before_construction(monkeypatch, tmp_path, compact):
    native = mx._native()

    class LegacyReader:
        def __call__(self, *args):
            return None

        def eager_batch(self, *args):
            pytest.fail("legacy batch inspects unfinished operators")

        compact_batch = eager_batch

    class Legacy:
        XdemErrorReader = LegacyReader

        def __getattr__(self, name):
            return getattr(native, name)

    path = tmp_path / "legacy.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\n"
                    + "error(1) D0 x Q0\n" * 16)
    seen = []
    init = mx.XdemLine.__init__

    def edit(self, *args):
        init(self, *args)
        seen.append(self)
        if len(seen) == 1:
            del self.x
        if len(seen) == 16:
            seen[0].x = frozenset({0})

    monkeypatch.setattr(mx, "_native", Legacy)
    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    model = mx.XdemModel.from_file(path, sampler_only=compact)
    assert len(seen) == 16 and model.lines[0].x == {0}


@pytest.mark.parametrize("axis", [0, 1])
def test_compact_shared_indices_keep_axis_bounds(monkeypatch, tmp_path, axis):
    path = tmp_path / "shared.xdem"
    path.write_text("xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\nerror(1) D0 x Q0\n")
    init = mx.XdemLine.__init__

    class Once(set):
        def __iter__(self):
            assert not getattr(self, "visited", False)
            self.visited = True
            return super().__iter__()

    class Probability:
        def __float__(self):
            self.line.x = self.line.targets
            return 1.0

    def edit(self, *args):
        init(self, *args)
        self.targets = Once({axis})
        self.p = Probability()
        self.p.line = self

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    if axis:
        with pytest.raises(mx.XdemError, match="line 3: undeclared axis Q1"):
            mx.XdemModel.from_file(path, sampler_only=True)
    else:
        model = mx.XdemModel.from_file(path, sampler_only=True)
        assert model.lines[0].x == model.lines[0].targets == {0}


@pytest.mark.parametrize("field", ["rot", "late"])
def test_compact_rejects_conflicting_rotation_aliases(monkeypatch, tmp_path, field):
    path = tmp_path / "signs.xdem"
    path.write_text("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
                    "axis Q0 gauge g0\nerror(1) D0 x Q0\n")
    init = mx.XdemLine.__init__

    class Zero:
        def __index__(self):
            return 0

    def edit(self, *args):
        init(self, *args)
        setattr(self, field, {0: 1, Zero(): -1})

    monkeypatch.setattr(mx.XdemLine, "__init__", edit)
    with pytest.raises(mx.XdemError, match="conflicting.*Q0"):
        mx.XdemModel.from_file(path, sampler_only=True)


def test_repeated_native_suffix_validates_prefix_and_owns_rotations():
    from sdim import _backend

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    parse = native.XdemErrorReader()
    suffix = " x Q0 Q1 Q2 Q3 Q4 Q5 Q6 Q7 rot -Q0 +Q1 -Q2 +Q3 late +Q4 -Q5 +Q6 -Q7"
    first = parse("error(0.1) D0" + suffix, 2, 1, 8)
    first[3].clear()
    second = parse("error(0.2) D1 L0" + suffix, 2, 1, 8)
    second[4].clear()
    assert second[:2] == (0.2, [1, 2])
    assert second[3] == {0: -1, 1: 1, 2: -1, 3: 1}
    assert parse("error(0.3)" + suffix, 2, 1, 8)[4] == {4: 1, 5: -1, 6: 1, 7: -1}
    assert parse("error(0.2) D2" + suffix, 2, 1, 8) is None
    assert parse("error(0.2) D1" + suffix, 2, 1, 7) is None


def test_sample_takes_only_integer_shot_counts():
    model = mx.read_xdem("error(0.5) D0\n")
    for shots in (1.5, "3", 2.0, None):
        with pytest.raises(TypeError):
            model.sample(shots, seed=1)
    assert len(model.sample(np.int16(3), seed=1)[0]) == 3


def test_a_bad_mass_comment_is_refused_by_name():
    text = "# xdem absorbed faults=2 mass=x\nerror(0.5) D0\n"
    with pytest.raises(mx.XdemError, match="absorbed faults=2 mass=x"):
        mx.read_xdem(text)
