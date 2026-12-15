"""
The compiled gate loop of `TableauRunner` at d = 2 on bit-packed rows, for shots without noise
gates (the reference shot of the frame sampler).

At d = 2 every entry of the X and Z blocks of `ExtendedTableau` is 0 or 1 and every phase is a
residue mod 4.  The kernels of `tableau_runner` and `tableau_optimized` then reduce to bitwise
operations on whole rows, which this module applies 64 stabilizers at a time:

* A row (one qudit's X or Z powers over the n stabilizers or destabilizers) is ceil(n / 64)
  uint64 words, stabilizer i at bit i % 64 of word i // 64.
* A phase vector is two bit planes, bit 0 and bit 1 of each phase.
* The number of qudits on which each stabilizer has an X power (`xcount` of `tableau_runner`) is
  kept in bit planes as well, as a counter per stabilizer that each change of an X row adds to or
  subtracts from.  A deterministic measurement needs it only to know which stabilizers have an X
  power at all.

Every operation gives, entry for entry, what the int64 kernels give on a reduced tableau at d = 2,
which is what makes the shots the same:

* H and H^-1 agree: (x, z) -> (z, x), and the phase gains 2 x z, a flip of its bit 1.
* P adds x to the phase and to z (mod 4 and mod 2), and P^-1 subtracts it from both.
* CNOT and CNOT^-1 agree: x_t ^= x_c and z_c ^= z_t, and the phases stay.
* The Pauli X^a Z^b adds 2 (b x XOR a z) to every phase.
* A deterministic measurement of qudit q reads the stabilizers M whose destabilizer has an X power
  on q.  Its phase is the sum of their phases plus 2 T, where T is the parity of the pairs (j < i)
  of stabilizers of M and rows r with z[r, j] = 1 and x[r, i] = 1: the commutation terms of
  `_det_measure_kernel` at d = 2, whose exponentiation terms vanish there (fac = 1).  When no
  stabilizer of M has an X power, T is 0 and nothing but the phases is read.
* A random measurement collapses as `_random_measure_kernel` does at d = 2 (the factor of every
  multiple is 1): each other stabilizer and destabilizer with an X power on q gains stabilizer f,
  the first with one, and its phase gains phase f plus 2 (its Z powers . the X powers of f).

Cost per shot, for n qudits, W = ceil(n / 64) words per row and G gates: O(n**2) to pack the
tableau and to unpack it at the end, O(W log n) per gate (the counters take log n bit planes), O(W)
per deterministic measurement whose stabilizers have no X power and O(n W) for the others, and
O(n W) per random measurement.  Memory is 4 n W words for the blocks and W log n for the counters.
"""

import numpy as np

from .._lazy_jit import _kernel

_ONE = np.uint64(1)
_ZERO = np.uint64(0)
_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)


@_kernel
def _pack_rows(a, bits):
    """bits[r] = the bits of row r of the reduced 0/1 matrix a, stabilizer i at bit i % 64 of word i // 64."""
    bits[:] = 0
    for r in range(a.shape[0]):
        for i in range(a.shape[1]):
            if a[r, i] & 1:
                bits[r, i >> 6] |= _ONE << np.uint64(i & 63)


@_kernel
def _pack_phases(ph, p0, p1):
    """The bit planes of the reduced phases ph (residues mod 4)."""
    p0[:] = 0
    p1[:] = 0
    for i in range(ph.shape[0]):
        v = ph[i]
        if v & 1:
            p0[i >> 6] |= _ONE << np.uint64(i & 63)
        if v & 2:
            p1[i >> 6] |= _ONE << np.uint64(i & 63)


@_kernel
def _unpack_rows(bits, a):
    """a[r, i] = bit i of row r of bits."""
    for r in range(a.shape[0]):
        for i in range(a.shape[1]):
            a[r, i] = (bits[r, i >> 6] >> np.uint64(i & 63)) & _ONE


@_kernel
def _unpack_phases(p0, p1, ph):
    """ph[i] = the phase whose bits are bit i of p0 and p1."""
    for i in range(ph.shape[0]):
        w = i >> 6
        s = np.uint64(i & 63)
        ph[i] = ((p0[w] >> s) & _ONE) | (((p1[w] >> s) & _ONE) << _ONE)


@_kernel(inline="always")
def _count_add(c, w, v):
    """Adds the 0/1 lanes of v to the counters of word w (bit planes c[k, w])."""
    carry = v
    k = 0
    while carry != _ZERO and k < c.shape[0]:
        t = c[k, w] & carry
        c[k, w] ^= carry
        carry = t
        k += 1


@_kernel(inline="always")
def _count_sub(c, w, v):
    """Subtracts the 0/1 lanes of v from the counters of word w."""
    borrow = v
    k = 0
    while borrow != _ZERO and k < c.shape[0]:
        t = ~c[k, w] & borrow
        c[k, w] ^= borrow
        borrow = t
        k += 1


@_kernel(inline="always")
def _x_change(c, w, old, new):
    """Updates the counters of word w for an X row word that changes from old to new."""
    gained = new & ~old
    lost = old & ~new
    if gained != _ZERO:
        _count_add(c, w, gained)
    if lost != _ZERO:
        _count_sub(c, w, lost)


@_kernel(inline="always")
def _has_x(c, w):
    """The stabilizers of word w with a non-zero X counter."""
    acc = _ZERO
    for k in range(c.shape[0]):
        acc |= c[k, w]
    return acc


@_kernel
def _count_rows(x, c):
    """The counters of the X rows x, from zero."""
    c[:] = 0
    for r in range(x.shape[0]):
        for w in range(x.shape[1]):
            v = x[r, w]
            if v != _ZERO:
                _count_add(c, w, v)


@_kernel
def _counts(c, n, out):
    """out[i] = counter i, for the stabilizers 0 .. n - 1."""
    for i in range(n):
        w = i >> 6
        s = np.uint64(i & 63)
        v = 0
        for k in range(c.shape[0]):
            v |= np.int64((c[k, w] >> s) & _ONE) << k
        out[i] = v


@_kernel(inline="always")
def _h(x, z, p1, dx, dz, dp1, c, q):
    """H (or H^-1) on qudit q."""
    for w in range(x.shape[1]):
        xv = x[q, w]
        zv = z[q, w]
        p1[w] ^= xv & zv
        x[q, w] = zv
        z[q, w] = xv
        _x_change(c, w, xv, zv)
        dxv = dx[q, w]
        dzv = dz[q, w]
        dp1[w] ^= dxv & dzv
        dx[q, w] = dzv
        dz[q, w] = dxv


@_kernel(inline="always")
def _p(x, z, p0, p1, dx, dz, dp0, dp1, q, inverse):
    """P (or P^-1) on qudit q: the phase and the Z row gain (lose) the X row."""
    for w in range(x.shape[1]):
        xv = x[q, w]
        if inverse:
            p1[w] ^= ~p0[w] & xv
        else:
            p1[w] ^= p0[w] & xv
        p0[w] ^= xv
        z[q, w] ^= xv
        dxv = dx[q, w]
        if inverse:
            dp1[w] ^= ~dp0[w] & dxv
        else:
            dp1[w] ^= dp0[w] & dxv
        dp0[w] ^= dxv
        dz[q, w] ^= dxv


@_kernel(inline="always")
def _cnot(x, z, dx, dz, c, a, b):
    """CNOT (or CNOT^-1) with control a and target b."""
    for w in range(x.shape[1]):
        old = x[b, w]
        new = old ^ x[a, w]
        if new != old:
            x[b, w] = new
            _x_change(c, w, old, new)
        z[a, w] ^= z[b, w]
        dx[b, w] ^= dx[a, w]
        dz[a, w] ^= dz[b, w]


@_kernel(inline="always")
def _pauli(x, z, p1, dx, dz, dp1, q, a, b):
    """X^a Z^b on qudit q (a, b in {0, 1}): every phase gains 2 (b x XOR a z)."""
    ma = _ALL if a else _ZERO
    mb = _ALL if b else _ZERO
    for w in range(x.shape[1]):
        p1[w] ^= (mb & x[q, w]) ^ (ma & z[q, w])
        dp1[w] ^= (mb & dx[q, w]) ^ (ma & dz[q, w])


@_kernel(inline="always")
def _popcount(v):
    """The number of set bits of a uint64."""
    v = v - ((v >> _ONE) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


@_kernel(inline="always")
def _prefix_xor(v):
    """Bit i of the result is the XOR of bits 0 .. i of v."""
    v ^= v << _ONE
    v ^= v << np.uint64(2)
    v ^= v << np.uint64(4)
    v ^= v << np.uint64(8)
    v ^= v << np.uint64(16)
    v ^= v << np.uint64(32)
    return v


@_kernel
def _det_phase(x, z, p0, p1, dx, c, q):
    """
    The phase (mod 4) of the product of stabilizers that equals Z_q, for a deterministic Z
    measurement of qudit q: the sum of the phases of the stabilizers M (those whose destabilizer
    has an X power on q), plus 2 T for the commutation parity T (see the module docstring), which
    is 0 unless a stabilizer of M has an X power.
    """
    nw = x.shape[1]
    phase = 0
    slow = False
    for w in range(nw):
        m = dx[q, w]
        phase += _popcount(p0[w] & m) + 2 * _popcount(p1[w] & m)
        if m & _has_x(c, w):
            slow = True
    if slow:
        parity = 0
        for r in range(x.shape[0]):
            hit = _ZERO
            for w in range(nw):
                hit |= x[r, w] & dx[q, w]
            if hit == _ZERO:
                continue
            carry = _ZERO
            for w in range(nw):
                m = dx[q, w]
                zr = z[r, w] & m
                before = (_prefix_xor(zr) << _ONE) ^ carry
                parity += _popcount(before & x[r, w] & m)
                if _popcount(zr) & 1:
                    carry = ~carry
        phase += 2 * (parity & 1)
    return phase & 3


@_kernel
def _collapse(x, z, p0, p1, dx, dz, dp0, dp1, c, q, smask, dmask, sdot, ddot, colx, colz):
    """
    The tableau update of a random Z measurement of qudit q (see the module docstring), leaving
    stabilizer f, the first with an X power on q, as Z_q with phase 0.  Returns f.  smask, dmask,
    sdot and ddot are scratch rows of the words of a row, colx and colz of the rows.
    """
    n_rows = x.shape[0]
    nw = x.shape[1]
    f = -1
    for w in range(nw):
        v = x[q, w]
        if v != _ZERO:
            low = v & (~v + _ONE)
            k = 0
            while (low >> np.uint64(k)) != _ONE:
                k += 1
            f = 64 * w + k
            break
    wf = f >> 6
    bf = np.uint64(f & 63)
    bit = _ONE << bf
    phf = np.int64((p0[wf] >> bf) & _ONE) | (np.int64((p1[wf] >> bf) & _ONE) << 1)
    for w in range(nw):
        smask[w] = x[q, w]
        dmask[w] = dx[q, w]
        sdot[w] = _ZERO
        ddot[w] = _ZERO
    smask[wf] &= ~bit
    dmask[wf] &= ~bit
    # Stabilizer f's column, and each other column's Z powers . its X powers, before any change.
    for r in range(n_rows):
        colx[r] = (x[r, wf] >> bf) & _ONE
        colz[r] = (z[r, wf] >> bf) & _ONE
        if colx[r]:
            for w in range(nw):
                sdot[w] ^= z[r, w]
                ddot[w] ^= dz[r, w]
    # Every column of the masks gains column f.
    for r in range(n_rows):
        if colx[r]:
            for w in range(nw):
                old = x[r, w]
                new = old ^ smask[w]
                if new != old:
                    x[r, w] = new
                    _x_change(c, w, old, new)
                dx[r, w] ^= dmask[w]
        if colz[r]:
            for w in range(nw):
                z[r, w] ^= smask[w]
                dz[r, w] ^= dmask[w]
    # The phases of those columns gain phase f plus 2 dot.
    lo = _ALL if phf & 1 else _ZERO
    hi = _ALL if phf & 2 else _ZERO
    for w in range(nw):
        m = smask[w]
        carry = p0[w] & m & lo
        p0[w] ^= m & lo
        p1[w] ^= carry ^ (m & hi) ^ (sdot[w] & m)
        m = dmask[w]
        carry = dp0[w] & m & lo
        dp0[w] ^= m & lo
        dp1[w] ^= carry ^ (m & hi) ^ (ddot[w] & m)
    # Destabilizer f becomes stabilizer f, and stabilizer f becomes Z_q.
    for r in range(n_rows):
        if colx[r]:
            dx[r, wf] |= bit
            old = x[r, wf]
            x[r, wf] = old & ~bit
            _x_change(c, wf, old, old & ~bit)
        else:
            dx[r, wf] &= ~bit
        if colz[r]:
            dz[r, wf] |= bit
        else:
            dz[r, wf] &= ~bit
        z[r, wf] &= ~bit
    z[q, wf] |= bit
    if phf & 1:
        dp0[wf] |= bit
    else:
        dp0[wf] &= ~bit
    if phf & 2:
        dp1[wf] |= bit
    else:
        dp1[wf] &= ~bit
    # Phase f keeps its value until the outcome is drawn (_after_random), as in
    # _random_measure_kernel, so a draw that raises leaves the gate loop's tableau.
    return f


@_kernel
def _run_bits(x, z, p0, p1, dx, dz, dp0, dp1, c, program, start, out, codes):
    """
    `tableau_runner._run_kernel` on bit-packed rows at d = 2 without noise: runs the compiled
    operations from `start` until the end or a random measurement, writing (position, outcome) of
    each deterministic measurement to out.  Returns (position, reason, k) as that kernel does.
    `codes` holds the operation codes of `tableau_runner` (_SKIP, _PAULI, ..., _MULTIPLY, and the
    reasons _DONE and _RANDOM) in that module's order, so the two cannot drift apart.
    """
    (SKIP, PAULI, H, H_INV, P, P_INV, CNOT, CNOT_INV, CZ, CZ_INV, SWAP, MEASURE, MEASURE_X, RESET, NOISE,
     MULTIPLY, DONE, RANDOM) = (codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7],
                                codes[8], codes[9], codes[10], codes[11], codes[12], codes[13], codes[14],
                                codes[15], codes[16], codes[17])
    n_out = 0
    nw = x.shape[1]
    for i in range(start, program.shape[0]):
        code = program[i, 0]
        q = program[i, 1]
        if code == SKIP or code == NOISE or code == MULTIPLY:
            # A noise gate is skipped with noise off, and the only scalar mod 2 is 1.
            continue
        elif code == CNOT or code == CNOT_INV:
            _cnot(x, z, dx, dz, c, q, program[i, 2])
        elif code == MEASURE or code == RESET or code == MEASURE_X:
            if code == MEASURE_X:
                _h(x, z, p1, dx, dz, dp1, c, q)
            random = False
            for w in range(nw):
                if x[q, w] != _ZERO:
                    random = True
                    break
            if random:
                return i, RANDOM, n_out
            phase = _det_phase(x, z, p0, p1, dx, c, q)
            value = (-phase // 2) % 2
            out[n_out, 0] = i
            out[n_out, 1] = value
            n_out += 1
            if code == RESET and value != 0:
                _pauli(x, z, p1, dx, dz, dp1, q, 1, 0)
            elif code == MEASURE_X:
                _h(x, z, p1, dx, dz, dp1, c, q)
        elif code == PAULI:
            _pauli(x, z, p1, dx, dz, dp1, q, program[i, 3], program[i, 4])
        elif code == H or code == H_INV:
            _h(x, z, p1, dx, dz, dp1, c, q)
        elif code == P:
            _p(x, z, p0, p1, dx, dz, dp0, dp1, q, False)
        elif code == P_INV:
            _p(x, z, p0, p1, dx, dz, dp0, dp1, q, True)
        elif code == CZ or code == CZ_INV:
            t = program[i, 2]
            _h(x, z, p1, dx, dz, dp1, c, t)
            _cnot(x, z, dx, dz, c, q, t)
            _h(x, z, p1, dx, dz, dp1, c, t)
        elif code == SWAP:
            t = program[i, 2]
            _cnot(x, z, dx, dz, c, q, t)
            _h(x, z, p1, dx, dz, dp1, c, q)
            _h(x, z, p1, dx, dz, dp1, c, t)
            _cnot(x, z, dx, dz, c, q, t)
            _h(x, z, p1, dx, dz, dp1, c, q)
            _h(x, z, p1, dx, dz, dp1, c, t)
            _cnot(x, z, dx, dz, c, q, t)
            _h(x, z, p1, dx, dz, dp1, c, t)
            _h(x, z, p1, dx, dz, dp1, c, t)
    return program.shape[0], DONE, n_out


@_kernel
def _after_random(x, z, p0, p1, dx, dz, dp0, dp1, c, q, f, outcome, code_reset, code_measure_x, code):
    """
    The rest of a random measurement once its outcome is drawn: stabilizer f gets the phase
    2 * outcome (in place of the one it kept through _collapse), then a RESET with outcome 1 applies X to qudit q, and an M_X its closing H.
    """
    wf = f >> 6
    bit = _ONE << np.uint64(f & 63)
    p0[wf] &= ~bit
    if outcome & 1:
        p1[wf] |= bit
    else:
        p1[wf] &= ~bit
    if code == code_reset:
        if outcome & 1:
            _pauli(x, z, p1, dx, dz, dp1, q, 1, 0)
    elif code == code_measure_x:
        _h(x, z, p1, dx, dz, dp1, c, q)


class BitTableau:
    """
    The six arrays of a reduced `ExtendedTableau` at d = 2 as bit rows and phase planes, with the
    X counters, for `TableauRunner`.  `store` writes them back into the tableau's arrays.
    """

    def __init__(self, arrays, n: int):
        x, z, ph, dx, dz, dph = arrays
        nw = max((n + 63) // 64, 1)
        self.n = n
        self.x = np.zeros((n, nw), dtype=np.uint64)
        self.z = np.zeros((n, nw), dtype=np.uint64)
        self.dx = np.zeros((n, nw), dtype=np.uint64)
        self.dz = np.zeros((n, nw), dtype=np.uint64)
        self.p0 = np.zeros(nw, dtype=np.uint64)
        self.p1 = np.zeros(nw, dtype=np.uint64)
        self.dp0 = np.zeros(nw, dtype=np.uint64)
        self.dp1 = np.zeros(nw, dtype=np.uint64)
        _pack_rows(x, self.x)
        _pack_rows(z, self.z)
        _pack_rows(dx, self.dx)
        _pack_rows(dz, self.dz)
        _pack_phases(ph, self.p0, self.p1)
        _pack_phases(dph, self.dp0, self.dp1)
        self.counts = np.zeros((max(n.bit_length(), 1), nw), dtype=np.uint64)
        _count_rows(self.x, self.counts)
        self.scratch = (np.zeros(nw, dtype=np.uint64), np.zeros(nw, dtype=np.uint64),
                        np.zeros(nw, dtype=np.uint64), np.zeros(nw, dtype=np.uint64),
                        np.zeros(n, dtype=np.uint64), np.zeros(n, dtype=np.uint64))

    @property
    def state(self) -> tuple:
        """The arguments of the kernels: blocks, phase planes and counters."""
        return (self.x, self.z, self.p0, self.p1, self.dx, self.dz, self.dp0, self.dp1, self.counts)

    def store(self, arrays) -> None:
        """Writes the tableau back into the six arrays (reduced values, of any integer dtype)."""
        x, z, ph, dx, dz, dph = arrays
        _unpack_rows(self.x, x)
        _unpack_rows(self.z, z)
        _unpack_rows(self.dx, dx)
        _unpack_rows(self.dz, dz)
        _unpack_phases(self.p0, self.p1, ph)
        _unpack_phases(self.dp0, self.dp1, dph)

    def xcount(self) -> np.ndarray:
        """The X counts of the stabilizers, as `tableau_runner` keeps them."""
        out = np.zeros(self.n, dtype=np.int64)
        _counts(self.counts, self.n, out)
        return out

    def collapse(self, q: int) -> int:
        """The update of a random measurement of qudit q before its outcome; returns the stabilizer f."""
        return int(_collapse(*self.state, q, *self.scratch))
