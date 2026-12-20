"""Integer gate loop for tableau shots that do not use native or packed execution."""

from .._lazy_jit import _kernel
from .tableau_optimized import (
    _addmod, _canon, _det_measure_kernel, _hadamard_kernel, _mulmod, _multiply_kernel,
    _pauli_kernel, _phase_kernel, _submod,
)
from .tableau_runner import (
    _CNOT, _CNOT_INV, _CZ, _CZ_INV, _DONE, _H, _H_INV, _MEASURE, _MEASURE_X, _MULTIPLY,
    _NOISE, _NOISE_GATE, _P, _PAULI, _P_INV, _RANDOM, _RESET, _SKIP, _SWAP,
)


@_kernel
def _count_x_kernel(x, xcount):
    """xcount[i] = the number of qudits on which stabilizer i has a non-zero X power (x is reduced)."""
    xcount[:] = 0
    for r in range(x.shape[0]):
        row = x[r]
        for i in range(x.shape[1]):
            xcount[i] += row[i] != 0


@_kernel
def _narrow_rows(src, dst, m):
    """dst = src mod m, entry by entry, for C-contiguous arrays of one shape (dst may be narrower)."""
    a = src.reshape(src.size)
    b = dst.reshape(dst.size)
    for i in range(a.shape[0]):
        v = a[i]
        if v < 0 or v >= m:
            v = v % m
        b[i] = v


@_kernel
def _narrow_kernel(x, z, ph, dx, dz, dph, nx, nz, nph, ndx, ndz, ndph, d, order):
    """The narrow copy of a tableau, reduced as `ExtendedTableau.modulo` reduces it."""
    _narrow_rows(x, nx, d)
    _narrow_rows(z, nz, d)
    _narrow_rows(ph, nph, order)
    _narrow_rows(dx, ndx, d)
    _narrow_rows(dz, ndz, d)
    _narrow_rows(dph, ndph, order)


@_kernel
def _recount_x_kernel(x, xcount, cols):
    """Counts the non-zero X powers of the stabilizers in `cols` again."""
    for k in range(cols.shape[0]):
        i = cols[k]
        c = 0
        for r in range(x.shape[0]):
            c += x[r, i] != 0
        xcount[i] = c


@_kernel
def _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, inverse):
    """H (or H^-1) on qudit q.  The new X row is +-(old Z row), so xcount follows the Z row."""
    xr = x[q]
    zr = z[q]
    if d == 2:
        _hadamard_qubit_rows(xr, zr, ph, xcount)
        _hadamard_qubit_rows(dx[q], dz[q], dph, xcount[:0])
        return
    for i in range(xr.shape[0]):
        xcount[i] += (_canon(zr[i], d) != 0) - (_canon(xr[i], d) != 0)
    _hadamard_kernel(x, z, ph, dx, dz, dph, q, d, order, po, inverse)


@_kernel
def _hadamard_qubit_rows(xr, zr, ph, xcount):
    """
    H on rows of a reduced tableau at q = 2, where H and H^-1 agree: (x, z) -> (z, x), and the
    phase (mod 4) gains 2 x z, a flip of its bit 1.  This is what `_hadamard_rows` computes from
    reduced rows at q = 2 (q - v is v for v in {0, 1}), without its reduction passes, which change
    nothing on a reduced tableau.  xcount (empty for the destabilizers) follows the new X row.
    """
    count = xcount.shape[0] != 0
    for i in range(xr.shape[0]):
        xv = xr[i]
        zv = zr[i]
        xr[i] = zv
        zr[i] = xv
        ph[i] = ph[i] ^ ((xv & zv) << 1)
        if count:
            xcount[i] += zv - xv


@_kernel
def _any_nonzero(row):
    """Whether a row of a reduced array has a non-zero entry.  Branch-free, so it vectorizes."""
    acc = 0
    for i in range(row.shape[0]):
        acc |= row[i]
    return acc != 0


@_kernel
def _first_nonzero(row):
    """The index of the first non-zero entry of a row of a reduced array, or -1."""
    n = row.shape[0]
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        acc = 0
        for i in range(start, stop):
            acc |= row[i]
        if acc != 0:
            for i in range(start, stop):
                if row[i] != 0:
                    return i
    return -1


@_kernel
def _cnot_counted(x, z, ph, dx, dz, dph, xcount, c, t, d, order, inverse):
    """
    CNOT (or CNOT^-1) with control c and target t, on a reduced tableau.  Only the X row of t
    changes zero pattern, and xcount follows it.

    Same arithmetic as `_cnot_kernel`, without its reduction passes, which change nothing on a
    reduced tableau (the phases do not change at all).  Each of the four row updates adds a
    multiple of another row, and is skipped when that row is zero, since adding zero changes nothing.
    """
    xc = x[c]
    xt = x[t]
    zc = z[c]
    zt = z[t]
    if d == 2:
        # At q = 2 CNOT and its inverse agree, and each update is an XOR of reduced rows.
        if _any_nonzero(xc):
            for i in range(xt.shape[0]):
                old = xt[i]
                new = old ^ xc[i]
                xt[i] = new
                xcount[i] += new - old
        if _any_nonzero(zt):
            for i in range(zc.shape[0]):
                zc[i] = zc[i] ^ zt[i]
        dxc = dx[c]
        dxt = dx[t]
        if _any_nonzero(dxc):
            for i in range(dxt.shape[0]):
                dxt[i] = dxt[i] ^ dxc[i]
        dzc = dz[c]
        dzt = dz[t]
        if _any_nonzero(dzt):
            for i in range(dzc.shape[0]):
                dzc[i] = dzc[i] ^ dzt[i]
        return
    if _any_nonzero(xc):
        if inverse:
            for i in range(xt.shape[0]):
                old = xt[i]
                new = _submod(old, xc[i], d)    # x_t -= x_c
                xt[i] = new
                xcount[i] += (new != 0) - (old != 0)
        else:
            for i in range(xt.shape[0]):
                old = xt[i]
                new = _addmod(old, xc[i], d)    # x_t += x_c
                xt[i] = new
                xcount[i] += (new != 0) - (old != 0)
    if _any_nonzero(zt):
        if inverse:
            for i in range(zc.shape[0]):
                zc[i] = _addmod(zc[i], zt[i], d)    # z_c -= (q - 1) z_t
        else:
            for i in range(zc.shape[0]):
                zc[i] = _submod(zc[i], zt[i], d)    # z_c += (q - 1) z_t
    dxc = dx[c]
    dxt = dx[t]
    dzc = dz[c]
    dzt = dz[t]
    if _any_nonzero(dxc):
        if inverse:
            for i in range(dxt.shape[0]):
                dxt[i] = _submod(dxt[i], dxc[i], d)
        else:
            for i in range(dxt.shape[0]):
                dxt[i] = _addmod(dxt[i], dxc[i], d)
    if _any_nonzero(dzt):
        if inverse:
            for i in range(dzc.shape[0]):
                dzc[i] = _addmod(dzc[i], dzt[i], d)
        else:
            for i in range(dzc.shape[0]):
                dzc[i] = _submod(dzc[i], dzt[i], d)


@_kernel
def _det_phase_counted(x, z, ph, dx, xcount, q, d, order, po):
    """
    The phase that `_det_measure_kernel` returns, for a deterministic Z measurement of qudit q, on
    a reduced tableau.

    Stabilizer i enters the product with the power dx[q, i].  If none of those stabilizers has a
    non-zero X power, the commutation and exponentiation terms of `_det_measure_kernel` are zero and
    the phase is the sum of power times phase, mod the order.  Otherwise this calls that kernel.
    The row is read in blocks, and a block of zeros is skipped after one branch-free pass.
    """
    oinv = 1.0 / order
    row = dx[q]
    n = row.shape[0]
    phase = 0
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        acc = 0
        for i in range(start, stop):
            acc |= row[i]
        if acc == 0:
            continue
        for i in range(start, stop):
            fac = row[i]
            if fac != 0:
                if xcount[i] != 0:
                    return _det_measure_kernel(x, z, ph, dx, q, d, order, po)
                phase += _mulmod(fac, ph[i], order, oinv)
                if phase >= order:
                    phase -= order
    return phase


@_kernel
def _run_kernel(x, z, ph, dx, dz, dph, xcount, program, start, d, order, po, noise_on, out):
    """
    Runs the compiled operations from position `start` until the end, a random measurement, or a
    noise gate while `noise_on`.

    `program` holds one row (code, qudit, target, a, b) per operation.  The tableau must be reduced
    when it starts, and every kernel leaves it reduced.  The k-th deterministic measurement of this
    call writes (position, outcome) to out[k].  Returns (position, reason, k): the position is where
    it stopped (the number of operations when it reached the end), the reason is _DONE, _RANDOM or
    _NOISE_GATE, and k the number of outcomes written.  For _RANDOM the position is the measurement,
    and an M_X has already had its H^-1.
    """
    n_out = 0
    for i in range(start, program.shape[0]):
        code = program[i, 0]
        q = program[i, 1]
        if code == _SKIP:
            continue
        elif code == _CNOT:
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, program[i, 2], d, order, False)
        elif code == _CNOT_INV:
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, program[i, 2], d, order, True)
        elif code == _MEASURE or code == _RESET or code == _MEASURE_X:
            if code == _MEASURE_X:
                _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, True)
            if _first_nonzero(x[q]) >= 0:
                return i, _RANDOM, n_out
            phase = _det_phase_counted(x, z, ph, dx, xcount, q, d, order, po)
            value = (-phase // po) % d
            out[n_out, 0] = i
            out[n_out, 1] = value
            n_out += 1
            if code == _RESET and value != 0:
                _pauli_kernel(x, z, ph, dx, dz, dph, q, d - value, 0, d, order, po)
            elif code == _MEASURE_X:
                _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, False)
        elif code == _NOISE:
            if noise_on:
                return i, _NOISE_GATE, n_out
        elif code == _PAULI:
            _pauli_kernel(x, z, ph, dx, dz, dph, q, program[i, 3], program[i, 4], d, order, po)
        elif code == _H:
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, False)
        elif code == _H_INV:
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, True)
        elif code == _P:
            _phase_kernel(x, z, ph, dx, dz, dph, q, d, order, po, False)
        elif code == _P_INV:
            _phase_kernel(x, z, ph, dx, dz, dph, q, d, order, po, True)
        elif code == _CZ or code == _CZ_INV:
            # apply_CZ / apply_CZ_inv: H^-1 on the target, CNOT (or CNOT^-1), H on the target.
            t = program[i, 2]
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, True)
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, t, d, order, code == _CZ_INV)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, False)
        elif code == _SWAP:
            # apply_SWAP for ExtendedTableau, gate for gate.
            t = program[i, 2]
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, t, d, order, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, False)
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, t, d, order, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, False)
            _cnot_counted(x, z, ph, dx, dz, dph, xcount, q, t, d, order, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, False)
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, t, d, order, po, False)
        elif code == _MULTIPLY:
            # An invertible scalar keeps every X power non-zero or zero, so xcount stays.
            _multiply_kernel(x, z, dx, dz, q, program[i, 3], program[i, 4], d)
    return program.shape[0], _DONE, n_out
