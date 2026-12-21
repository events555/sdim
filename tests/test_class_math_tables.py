"""
sdim._class_math writes out its grid tables _LOG and _EXP instead of computing them at import; they
are the values its _twice_atanh and _exp_series give.
"""

from sdim import _class_math as C


def test_log_table_is_twice_atanh_on_the_grid():
    assert type(C._LOG) is tuple and len(C._LOG) == C._GRID + 1
    assert C._LOG == tuple(C._twice_atanh(j, 2 * C._GRID + j) for j in range(C._GRID + 1))


def test_exp_table_is_the_series_on_the_grid():
    assert type(C._EXP) is tuple and len(C._EXP) == C._GRID // 2 + 1
    assert C._EXP == tuple(C._exp_series(j * C._STEP) for j in range(C._GRID // 2 + 1))
