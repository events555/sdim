"""
Failing inputs found in a review of the command line, the Stim reader and the .chp reader.

Each test states the expected behaviour. The command line maps a circuit that cannot be read to
exit code 2, a refused circuit to 3, a circuit with no detector error model to 4 and anything else
to 1, and prints a one-line message instead of a traceback (sdim/__main__.py).
"""
import pytest

from sdim.__main__ import main
from sdim.stim_io import from_stim


def _run(capsys, argv):
    code = main(argv)
    err = capsys.readouterr().err
    return code, err


# --- the dimension of a Stim circuit ------------------------------------------------------------

@pytest.mark.parametrize("dimension", [0, 1, 4, 6, -3])
def test_from_stim_refuses_a_dimension_that_is_not_prime(dimension):
    # from_stim(text, 4) and from_stim(text, 6) return a circuit, from_stim(text, 0) raises
    # ZeroDivisionError on any X_ERROR line, and from_stim(text, 1) says the noise is above full mixing.
    with pytest.raises(ValueError, match="prime|greater than 1"):
        from_stim("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n", dimension)


@pytest.mark.parametrize("dimension", ["0", "1", "4"])
def test_cli_refuses_a_dimension_that_is_not_prime_as_a_usage_error(tmp_path, capsys, dimension):
    # --dimension 0 ends in a ZeroDivisionError traceback, --dimension 1 in exit 2 with a message about
    # full mixing, and --dimension 4 in exit 4 ("Compact qudit DEMs require a prime dimension").
    path = tmp_path / "c.stim"
    path.write_text("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n")
    code, err = _run(capsys, ["detect", "--in", str(path), "--shots", "2", "--dimension", dimension])
    assert code == 1
    assert "prime" in err


# --- a measurement record on a .chp gate line that takes none -----------------------------------

@pytest.mark.parametrize("line", ["M 0\nDETECTOR rec[-1]", "H rec[-1]", "M 0\nSWAP rec[-1] 0", "M rec[0]"])
def test_read_circuit_names_the_line_of_a_misplaced_record(tmp_path, line):
    # read_circuit raises a bare TypeError ("'str' object cannot be interpreted as an integer") with no
    # file name or line. Its docstring promises a ValueError for a gate line that add_gate rejects.
    from sdim.circuit_io import read_circuit

    path = tmp_path / "c.chp"
    path.write_text(f"#\nd 3\n{line}\n")
    with pytest.raises(ValueError, match="gate line"):
        read_circuit(str(path))


def test_cli_reports_a_misplaced_record_in_a_chp_file_as_a_parse_error(tmp_path, capsys):
    # The TypeError escapes main(): a traceback and exit code 1 instead of exit code 2.
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nM 0\nDETECTOR rec[-1]\n")
    code, err = _run(capsys, ["analyze_errors", "--in", str(path)])
    assert code == 2
    assert "rec[-1]" in err


# --- a Pauli controlled by a record that does not exist -----------------------------------------

def _feedback_before_any_record(q):
    from sdim import Circuit

    circuit = Circuit(1, q)
    circuit.add_gate("CNOT", "rec[-1]", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("q", [2, 3])
def test_feedback_on_a_missing_record_is_a_value_error(q):
    # A DETECTOR on a missing record raises ValueError ("no measurement comes before it"). The same
    # mistake in a FEEDBACK raises IndexError from sdim._magic_feedback, which no caller expects.
    import sdim.magic as magic

    with pytest.raises(ValueError, match="rec"):
        magic.to_dem(_feedback_before_any_record(q))


def test_cli_reports_feedback_on_a_missing_record_without_a_traceback(tmp_path, capsys):
    # The .chp line 'CNOT rec[-1] 0' before any measurement reads fine, then the IndexError escapes
    # main(): a traceback and exit code 1.
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nCNOT rec[-1] 0\nM 0\nDETECTOR expr=\"rec[-1]\"\n")
    code, err = _run(capsys, ["analyze_errors", "--in", str(path)])
    assert code in (2, 3)
    assert "rec[-1]" in err


# --- a flip probability above 1/2 at q = 2 ------------------------------------------------------

@pytest.mark.parametrize("text", ["R 0\nX_ERROR(0.7) 0\nM 0\nDETECTOR rec[-1]\n",
                                  "R 0\nM(0.6) 0\nDETECTOR rec[-1]\n",
                                  "R 0 1 2\nE(0.6) X0 X1 X2\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"])
def test_analyze_errors_reads_a_flip_above_one_half_as_stim_does(tmp_path, capsys, text):
    # from_stim keeps such a flip as a one-entry Pauli table, which `detect` samples with Stim's rate,
    # but analyze_errors exits 4 and asks for approximate_disjoint_errors=True, which the command line
    # cannot pass. Stim writes error(0.7) D0 for the first circuit.
    stim = pytest.importorskip("stim")
    path = tmp_path / "c.stim"
    path.write_text(text)
    out = tmp_path / "c.dem"
    code, err = _run(capsys, ["analyze_errors", "--in", str(path), "--out", str(out)])
    assert code == 0, err
    assert stim.DetectorErrorModel(out.read_text()).approx_equals(stim.Circuit(text).detector_error_model(),
                                                                   atol=1e-9)


# --- option errors of analyze_errors and detect --------------------------------------------------

def _q3_magic_file():
    from sdim.examples import example_path

    return example_path("magic_state_verification")


@pytest.mark.parametrize("extra", [["--format", "xdem"]])
def test_xdem_at_odd_q_is_a_usage_error(capsys, extra):
    # --format xdem on a q = 3 circuit exits 4 ("no detector error model"), while the matching
    # misuse of --format qxdem (with --erasure) exits 1. Exit 4 is documented for a circuit
    # without a model, not for an option the format does not take.
    code, err = _run(capsys, ["analyze_errors", "--in", _q3_magic_file(), *extra])
    assert code == 1, err


@pytest.mark.parametrize("extra", [["--erasure"], ["--clifford-cutoff", "3"]])
def test_xdem_options_are_usage_errors(tmp_path, capsys, extra):
    from sdim.circuit_io import write_circuit
    from sdim.examples import load_example

    write_circuit(load_example("magic_state_verification", dimension=2), "m.chp", directory=str(tmp_path))
    code, err = _run(capsys, ["analyze_errors", "--in", str(tmp_path / "m.chp"), "--format", "xdem", *extra])
    assert code == 1, err


def test_a_bit_format_at_odd_q_leaves_no_output_file(tmp_path, capsys):
    # The format is checked after the file is opened, so the refusal leaves an empty file behind
    # (and samples every shot first).
    out = tmp_path / "shots.01"
    code, _ = _run(capsys, ["detect", "--in", _q3_magic_file(), "--shots", "2", "--out_format", "01",
                            "--out", str(out)])
    assert code == 1
    assert not out.exists()


# --- load_example at a dimension that is not prime -----------------------------------------------

@pytest.mark.parametrize("name", ["magic_state_verification_clifford", "encoded_magic_state_clifford",
                                  "surface_memory_t_layer_clifford"])
def test_load_example_refuses_a_dimension_that_is_not_prime(name):
    # The docstring says ValueError "if the dimension is not a prime". The magic forms are refused at
    # q = 4 by their T gates, but the Clifford twins load as circuits of dimension 4.
    from sdim.examples import load_example

    with pytest.raises(ValueError, match="prime"):
        load_example(name, dimension=4)
