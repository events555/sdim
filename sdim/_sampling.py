"""Output checks shared by the frame, tableau and detector error model samplers."""

import numpy as np


_MAX_SAMPLE_DIMENSION = 2 ** 31 - 1
_AUTO_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32))
_SAMPLE_DTYPES: dict = {}


def _check_bit_packed(dimension) -> None:
    """Refuses bit_packed=True at a dimension other than 2."""
    if dimension != 2:
        raise ValueError(f"bit_packed=True needs qubits (dimension 2), not dimension {dimension}.")


def _bit_packed_rows(values) -> np.ndarray:
    """
    Rows of 0/1 values in the format of stim's bit_packed=True: n columns become uint8 rows of
    ceil(n / 8) bytes, with column c in bit c % 8 of byte c // 8 and the bits past the last column 0.
    """
    return np.packbits(values, axis=1, bitorder="little")


def _sample_dtype(dtype, d, cache=_SAMPLE_DTYPES) -> np.dtype:
    # The usual arguments (a dtype class or "auto", and an int d) give the same dtype every time.
    key = (dtype, d) if type(d) is int and (type(dtype) is type or type(dtype) is str) else None
    if key is not None:
        known = cache.get(key)
        if known is not None:
            return known
    dt = _check_sample_dtype(dtype, d)
    if key is not None and len(cache) < 256:
        cache[key] = dt
    return dt


def _check_sample_dtype(dtype, d) -> np.dtype:
    """_sample_dtype, worked out."""
    try:
        d = int(d)
    except (TypeError, ValueError, OverflowError):
        d = None
    if isinstance(dtype, str) and dtype == "auto":
        for dt in _AUTO_DTYPES:
            if d is not None and d - 1 <= np.iinfo(dt).max:
                return dt
        return np.dtype(np.int64)
    if dtype is None:
        raise ValueError('dtype must be "auto" or an integer dtype, such as np.int64 or np.uint8, not None')
    try:
        dt = np.dtype(dtype)
    except TypeError as error:
        raise ValueError(f'dtype must be "auto" or an integer dtype, such as np.int64 or np.uint8, '
                         f'not {dtype!r}') from error
    if dt.kind not in "iu":
        raise ValueError(f'dtype must be "auto" or an integer dtype, such as np.int64 or np.uint8, not {dt}')
    if not dt.isnative:
        raise ValueError(f"dtype must be in the machine's byte order, not {dt.str}")
    if d is not None and 1 <= d <= _MAX_SAMPLE_DIMENSION and d - 1 > np.iinfo(dt).max:
        raise ValueError(f"dtype {dt} cannot hold the residues mod {d}: its largest value is "
                         f"{np.iinfo(dt).max}, below {d - 1}")
    return dt
