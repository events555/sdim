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
