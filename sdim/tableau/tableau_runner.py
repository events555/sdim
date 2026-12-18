"""
A compiled gate loop for the tableau shots of `Program`, on the prime-dimension `ExtendedTableau`.

`Program._simulate_tableau` used to apply one gate at a time from Python and reduce the whole
tableau mod q every 64 gates.  On a surface code memory circuit with n qudits and G gates that
reduction costs about G * n**2 / 64, and it dominated the reference shot of the frame sampler:
4.5 s of 5.4 s at distance 21 (n = 1261, G = 150468).  The numba gate kernels in
`tableau_optimized` already leave every entry they touch reduced, so after one reduction at the
start of a shot the periodic one never changes anything.

`TableauRunner` compiles the operations of a program into integer arrays once, and runs them in
one numba loop per stretch of gates.  It calls the same gate kernels as `ExtendedTableau`, in the
same order, except for CNOT, whose kernel here does the same arithmetic without the reduction
passes that change nothing on a reduced tableau.  So the tableau and the measurement record are
exactly those of the gate-by-gate loop.  It returns to Python only where Python must act:

* a random measurement, which draws its outcome with `random.choice(range(d))` through
  `ExtendedTableau.measure`, exactly as before, so the draws from Python's `random` module keep
  their number and order;
* a noise gate while the tableau's noise is on, which `Program.apply_gate` applies as before.

Deterministic measurements need the phase of the product of stabilizers that equals Z_q.  The
gate-by-gate code reads every qudit row of those stabilizer columns.  The runner keeps the number
of qudits on which each stabilizer has a non-zero X power (`xcount`).  A stabilizer without X
powers contributes only its own phase times its power to the product, since both the commutation
and the exponentiation terms carry an X power as a factor.  When every stabilizer of the product
has `xcount == 0` the phase is that sum, in O(n) time instead of O(n * k) strided reads.  Otherwise
the runner calls the same kernel as `ExtendedTableau.measure`.

Without noise gates to apply (the reference shot of the frame sampler), a shot of at least 2 n
operations works on a copy of the tableau in the narrowest of int8, int16 and int32 that holds
every residue mod the phase order, and writes it back at the end.  All arithmetic is still exact in int64; only the storage is
narrower, so a gate moves 2 to 8 times fewer bytes.  Noise gates go through `Program.apply_gate`,
which needs the tableau's own int64 arrays, so with noise on the loop works on those.

Cost per shot, for n qudits, G gates, M measurements and a dimension q below 2**31: O(n**2) to copy
and reduce the tableau and to count the X powers, O(n) per gate, O(n) per deterministic measurement
whose stabilizers have no X power, and O(n * k) per other measurement, where k is the number of
stabilizers involved.  Nothing depends on q except the width of the copy (1 byte per entry below
q = 127, 2 below 32767, 4 above).  Memory is the tableau's 4 n**2 + 2 n entries, the narrow copy,
and O(G) for the compiled operations.
"""

import bisect
import itertools
import math
import operator
import random

import numpy as np
from .._primes import isprime

from .._lazy_jit import _kernel
from ._draws import measurement_outcome, stock_getrandbits
from .dataclasses import MeasurementResult
from .tableau_prime import ExtendedTableau, PendingIdentity, plain_copies
from .. import _backend
from .._backend import compile_operations, instruction_fields, is_store
from ..circuit import CircuitInstruction, _OperationStore
from .tableau_optimized import (
    JIT_ENABLED, _addmod, _canon, _det_measure_kernel, _exponentiate_kernel, _first_x_kernel,
    _hadamard_kernel, _mulmod, _multiply_kernel, _pauli_kernel, _phase_kernel,
    _random_measure_kernel, _submod,
)

# Operation codes of the compiled program.  Gate ids are those of `sdim.gatedata` and
# `Program`'s GATE_FUNCTIONS; the codes only have to be distinct.
_SKIP = 0          # I, DETECTOR, LOGICAL_OBSERVABLE, TICK
_PAULI = 1         # X, X_INV, Z, Z_INV: X^a Z^b with (a, b) in the argument arrays
_H = 2
_H_INV = 3
_P = 4
_P_INV = 5
_CNOT = 6
_CNOT_INV = 7
_CZ = 8
_CZ_INV = 9
_SWAP = 10
_MEASURE = 11
_MEASURE_X = 12
_RESET = 13
_NOISE = 14        # N1, N2: skipped while noise is off, applied by Python while it is on
_MULTIPLY = 15     # MUL: scalar and its inverse in the argument arrays

# Why `_run_kernel` stopped.
_DONE = 0
_RANDOM = 1        # a random measurement at the returned position, rotated into the Z basis
_NOISE_GATE = 2    # a noise gate at the returned position, while noise is on

# Whether shots at q = 2 without noise run on bit-packed rows (tableau_bits), which give the same
# results as the int64 loop faster; False keeps the int64 loop.
_BIT_ROWS = True
# The codes in the order `tableau_bits._run_bits` reads them.
_BIT_CODES = np.array([_SKIP, _PAULI, _H, _H_INV, _P, _P_INV, _CNOT, _CNOT_INV, _CZ, _CZ_INV, _SWAP, _MEASURE,
                       _MEASURE_X, _RESET, _NOISE, _MULTIPLY, _DONE, _RANDOM], dtype=np.int64)
# Whether `run_records` runs its shot in sdim._native's `tableau_run` when the extension is there
# (the same shot, see `_native_records`); False keeps the numba loops.
_NATIVE_RUN = True

_ONE_QUDIT = {0: _SKIP, 5: _H, 6: _H_INV, 7: _P, 8: _P_INV, 14: _MEASURE, 15: _MEASURE_X,
              16: _RESET, 17: _NOISE, 22: _MULTIPLY}
_TWO_QUDIT = {9: _CNOT, 10: _CNOT_INV, 11: _CZ, 12: _CZ_INV, 13: _SWAP, 18: _NOISE}
_PAULI_POWERS = {1: (1, 0), 2: (-1, 0), 3: (0, 1), 4: (0, -1)}
_ANNOTATIONS = (19, 20, 21)
_MEASUREMENTS = (_MEASURE, _MEASURE_X, _RESET)


def _code_table(gates: dict) -> np.ndarray:
    """A lookup table from gate id to code, -1 where the id is not in `gates`."""
    table = np.full(max(max(_ONE_QUDIT), max(_TWO_QUDIT), max(_ANNOTATIONS)) + 1, -1, dtype=np.int64)
    for gate_id, code in gates.items():
        table[gate_id] = code
    return table


# The gates `compile` takes all at once: one-qudit gates without parameters, the Paulis, two-qudit
# gates, and the annotations.  MUL (a parameter) goes one at a time.
_ONE_QUDIT_TABLE = _code_table({**{g: c for g, c in _ONE_QUDIT.items() if c != _MULTIPLY},
                                **{g: _PAULI for g in _PAULI_POWERS}})
_TWO_QUDIT_TABLE = _code_table(_TWO_QUDIT)
_ANNOTATION_TABLE = _code_table({g: _SKIP for g in _ANNOTATIONS}) >= 0
# _PAULI_POWERS by gate id, for sdim._native's runner_codes.
_PAULI_TABLE = np.zeros(_ONE_QUDIT_TABLE.shape[0], dtype=np.bool_)
_PAULI_A_TABLE = np.zeros(_ONE_QUDIT_TABLE.shape[0], dtype=np.int64)
_PAULI_B_TABLE = np.zeros(_ONE_QUDIT_TABLE.shape[0], dtype=np.int64)
for _gate_id, (_a, _b) in _PAULI_POWERS.items():
    _PAULI_TABLE[_gate_id], _PAULI_A_TABLE[_gate_id], _PAULI_B_TABLE[_gate_id] = True, _a, _b
del _gate_id, _a, _b
_PLAIN = {int, type(None)}
_QUDIT_INDEX = operator.attrgetter("qudit_index")
# Below these numbers of operations times shots the gate-by-gate loop is as fast or faster, measured
# on random circuits and surface code circuits of 2 to 30 qudits (see `TableauRunner.compile`).
_MIN_WORK = 64
# What `run_lazy_shot` and `run_lazy_results` take for `bits` when the caller did not read it.
_UNREAD = object()
_MIN_WORK_NOISY = 512
# Each shot also sets up its own arrays: the gate-by-gate loop stays below 16 operations per shot,
# or below n**2 / 8192 for n qudits (the X counts read n**2 entries).
_MIN_PER_SHOT = 16
_QUDITS_SQUARED_PER_OPERATION = 8192
# The narrow copy costs a few passes over 4 n**2 entries and saves 4 to 7 bytes per entry of each
# of the 8 rows a gate touches, so a shot uses it from 2 n operations on.
_NARROW_OPERATIONS_PER_QUDIT = 2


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


class TableauRunner:
    """
    The operations of a program, compiled for `ExtendedTableau` shots with the numba kernels.

    Build one with `TableauRunner.compile`, which returns None when the compiled loop does not
    apply, and run a shot with `run`.

    A shot costs O(G n) time for G operations on n qudits, because a gate on the dense tableau
    touches the n entries of each row it changes, plus O(n**2) to set up the shot.  The time does
    not depend on q.  The reference shot of the Pauli frame sampler is one such shot, run once per
    call to `Program.simulate`, whatever the number of shots.

    Attributes:
        dimension (int): The prime qudit dimension q.
        num_qudits (int): The number of qudits n.
    """

    def __init__(self, instructions, codes, qs, ts, args_a, args_b, measured, dimension, num_qudits,
                 program=None, has_noise=None):
        self._instructions = instructions
        self._codes = codes
        self._qs = qs
        # One row (code, qudit, target, a, b) per operation, for _run_kernel, unless the columns
        # are views of such rows already.
        if program is None:
            program = np.ascontiguousarray(np.stack((codes, qs, ts, args_a, args_b), axis=1))
        self._program = program
        self._measured = measured
        self._num_measurements = len(measured)
        self.dimension = dimension
        self.num_qudits = num_qudits
        self._stretches = None
        self._measured_table = None
        self._has_noise = bool((codes == _NOISE).any()) if has_noise is None else has_noise
        # Every stored value is a residue mod the phase order (q, or 4 for q = 2).
        order = 4 if dimension == 2 else dimension
        self._narrow_dtype = np.int8 if order <= 128 else np.int16 if order <= 32768 else np.int32

    @staticmethod
    def supports(tableau) -> bool:
        """
        Whether shots on this kind of tableau can use the compiled loop.

        It needs an `ExtendedTableau` itself (not a subclass, whose gates may differ), numba's JIT
        and a prime dimension below 2**31.  `accepts` also checks the arrays of one tableau.

        Args:
            tableau: The tableau the shots start from.

        Returns:
            bool: True if `compile` may be used for this tableau.
        """
        # A PendingIdentity becomes an ExtendedTableau of its size when it is made.
        if (type(tableau) is not ExtendedTableau and type(tableau) is not PendingIdentity) or not JIT_ENABLED:
            return False
        d = tableau.dimension
        if type(d) is not int or not 2 <= d < 2**31 or type(tableau.num_qudits) is not int:
            return False
        return bool(isprime(d))

    def accepts(self, tableau) -> bool:
        """
        Whether `run` can run a shot on this tableau: one of the dimension and size compiled for,
        whose arrays the numba kernels take (C-contiguous, writeable int64 of the right shapes).

        Args:
            tableau: The tableau of the shot.

        Returns:
            bool: True if `run` accepts the tableau.
        """
        # The dimension compiled for is a prime below 2**31 and JIT_ENABLED was checked then, so an
        # equal dimension needs no primality test, which matters for many shots of a small circuit.
        return (type(tableau) is ExtendedTableau and type(tableau.dimension) is int
                and tableau.dimension == self.dimension and tableau.num_qudits == self.num_qudits
                and tableau._fast_params() is not None and tableau._writeable())

    @classmethod
    def kept_runner(cls, circuits, tableau, noise_on=False, shots=1):
        """
        What `compile` returns when an earlier call kept a runner for these circuits (one circuit
        whose operations are still in its store), without compiling: (True, the runner or None as
        compile returns it), else (False, None).
        """
        return cls._kept(circuits, tableau, noise_on, shots, max(int(shots), 1))

    @classmethod
    def _kept(cls, circuits, tableau, noise_on, shots, shot_work):
        """
        The runner an earlier `compile` kept for this store, n and d (see its cache_key), found
        before the calls of compile whose results it already depends on: a tableau of that n and
        d passed `supports`, and the store's arrays and the tables are checked to be the same
        objects.  The checks whose answers can change between calls run as in compile.  Returns
        (True, compile's result) on a kept runner, else (False, None).
        """
        if (type(circuits) is not list or len(circuits) != 1 or not JIT_ENABLED
                or (type(tableau) is not ExtendedTableau and type(tableau) is not PendingIdentity)):
            return False, None
        n, d = tableau.num_qudits, tableau.dimension
        store = getattr(circuits[0], "__dict__", {}).get("operations")
        if type(n) is not int or type(d) is not int or type(store) is not _OperationStore or _backend._native() is None:
            return False, None
        arrays = store.block_arrays()   # first: an append since drops what _derived kept
        kept = None if arrays is None else store._derived.get(("tableau_runner", cls, n, d))
        if kept is None or kept[0] is not arrays or not arrays[4]:
            return False, None
        per_shot = arrays[4]
        work = per_shot * shot_work
        if per_shot * _QUDITS_SQUARED_PER_OPERATION < n ** 2:
            return True, None
        if work < _MIN_WORK or per_shot < _MIN_PER_SHOT:
            if int(shots) != 1 or not _NATIVE_RUN or stock_getrandbits(measurement_outcome) is None:
                return True, None
        if not all(map(operator.is_, kept[1], (*_runner_tables(), _QUDIT_INDEX))):
            return False, None
        runner = kept[2]
        if work < _MIN_WORK_NOISY and noise_on and runner._has_noise:
            return True, None
        return True, runner

    @classmethod
    def compile(cls, circuits, tableau, qudit_positions, noise_on=False, shots=1):
        """
        Compiles the operations of a list of circuits for shots that start from `tableau`.

        The compiled loop must behave exactly like `Program.apply_gate` called gate by gate.  Any
        operation whose effect there is unusual (an unknown gate, a qudit index that is out of
        range, not an integer, or None where the gate needs one, the same qudit twice in a
        two-qudit gate, a MUL whose scalar is missing or not invertible) makes this return None,
        so the caller keeps the gate-by-gate loop, which raises the same error at the same gate.

        Both loops give the same results, so this also returns None where the gate-by-gate loop is
        the faster one: for fewer than 64 operations times shots (except a single native shot),
        and for fewer than 512 when noise gates apply (each one returns to Python).

        Args:
            circuits (list[Circuit]): The circuits, whose operations run one after the other.
            tableau (ExtendedTableau): The tableau the shots start from.  Only its type, dimension
                and number of qudits are read.
            qudit_positions (Callable): `Program._qudit_positions`, which turns negative qudit
                indices into positions and raises on bad ones.
            noise_on (bool): Whether the shots apply noise gates.  Defaults to False.
            shots (int): The number of shots that will run.  Defaults to 1.

        Returns:
            TableauRunner | None: The compiled operations, or None if the gate-by-gate loop runs.
        """
        # As at daa2041, convert shots first: a NaN or infinite count raises ValueError or
        # OverflowError whatever the tableau and the circuits are.
        shot_work = max(int(shots), 1)
        found, runner = cls._kept(circuits, tableau, noise_on, shots, shot_work)
        if found:
            return runner
        if not cls.supports(tableau):
            return None
        d = tableau.dimension
        n = tableau.num_qudits
        parts = [compile_operations(circuit) for circuit in circuits]
        store = parts[0] if len(parts) == 1 and is_store(parts[0]) else None
        arrays = store.block_arrays() if store is not None else None
        per_shot = arrays[4] if arrays is not None else sum(map(len, parts))
        work = per_shot * shot_work
        # Each shot counts the X powers of n**2 entries, which a few operations do not pay back.
        if per_shot * _QUDITS_SQUARED_PER_OPERATION < n ** 2:
            return None
        if work < _MIN_WORK or per_shot < _MIN_PER_SHOT:
            # compile_operations has already checked native availability for a store. A generator
            # that is not stock runs its one shot in the gate loop (see _native_records).
            if (int(shots) != 1 or len(parts) != 1 or not _NATIVE_RUN or not per_shot
                    or stock_getrandbits(measurement_outcome) is None):
                return None
            if store is None and (_backend._native() is None or type(parts[0]) is not list
                                  or not all(type(op) is CircuitInstruction for op in parts[0])):
                return None
        cache_key = None
        if arrays is not None and per_shot:
            # Only store rows that compiled without consulting a mutable instruction are cached.
            cache_key = ("tableau_runner", cls, n, d)
            tables = (*_runner_tables(), _QUDIT_INDEX)
            kept = store._derived.get(cache_key)
            if kept is not None and kept[0] is arrays and all(map(operator.is_, kept[1], tables)):
                runner = kept[2]
                if work < _MIN_WORK_NOISY and noise_on and runner._has_noise:
                    return None
                return runner
        if work < _MIN_WORK_NOISY and noise_on and any(map(_has_noise_gate, parts)):
            return None
        if store is not None:
            operations = store
        elif len(parts) == 1 and type(parts[0]) is list:
            operations = parts[0].copy()
            native = _backend._native()
            if native is not None and operations:
                prepared = native.list_runner_program(operations, CircuitInstruction, n, d, *_runner_tables())
                if prepared is not None:
                    program, measured, has_noise = prepared
                    return _construct(cls, operations, *program.T, measured, d, n, program, has_noise)
        elif not any(map(is_store, parts)):
            operations = list(itertools.chain.from_iterable(parts))
        else:
            operations = _Chain(parts)
        count = len(operations)
        program = None
        if cache_key is not None:
            # A store's blocks straight to the rows of the common case below, in one native pass.
            native = _backend._native()
            if native is not None:
                program = native.store_runner_program(
                    arrays[0], arrays[1], arrays[2], arrays[5], arrays[6], n, d, _ONE_QUDIT_TABLE,
                    _TWO_QUDIT_TABLE, _ANNOTATION_TABLE, _PAULI_TABLE, _PAULI_A_TABLE, _PAULI_B_TABLE, _SKIP)
        if program is not None:
            fields = (None, arrays[5])
            common = True
        else:
            cache_key = None
            # The fields in one pass through sdim._native, as int64 with None masks; else as lists.
            fields = _circuit_fields(parts) if count else None
            common = fields is not None
        if fields is None:
            gate_ids = [instruction.gate_id for instruction in operations]
            qudits = [instruction.qudit_index for instruction in operations]
            targets = [instruction.target_index for instruction in operations]
            common = bool(count and set(map(type, qudits)) <= _PLAIN and set(map(type, targets)) <= _PLAIN
                          and set(map(type, gate_ids)) <= {int})
        if common and fields is not None and program is None:
            native = _backend._native()
            if native is not None:
                # The loop of the masks below, in one pass.
                gid, q, t, q_none, no_target = fields
                program = native.runner_codes(
                    np.ascontiguousarray(gid, dtype=np.int64), np.ascontiguousarray(q, dtype=np.int64),
                    np.ascontiguousarray(t, dtype=np.int64), np.ascontiguousarray(q_none, dtype=np.bool_),
                    np.ascontiguousarray(no_target, dtype=np.bool_), n, d, _ONE_QUDIT_TABLE, _TWO_QUDIT_TABLE,
                    _ANNOTATION_TABLE, _PAULI_TABLE, _PAULI_A_TABLE, _PAULI_B_TABLE, _SKIP)
        if program is not None:
            # Views of the rows, so what the loop below sets is in the program too.
            codes, qs, ts, args_a, args_b = program.T
        else:
            codes = np.full(count, -1, dtype=np.int64)
            qs = np.zeros(count, dtype=np.int64)
            ts = np.zeros(count, dtype=np.int64)
            args_a = np.zeros(count, dtype=np.int64)
            args_b = np.zeros(count, dtype=np.int64)
        if common and program is None:
            # The common case, at once: gates without parameters on plain int indices in range,
            # which Program.apply_gate passes to the gate as they are.  Without the extension None
            # becomes NaN, and an int beyond 2**53 is out of range either way.
            if fields is not None:
                gid, q, t, q_none, no_target = fields
                q_in = ~q_none & (q >= 0) & (q < n)
                t_in = ~no_target & (t >= 0) & (t < n)
            else:
                gid = np.array(gate_ids, dtype=np.int64)
                q = np.array(qudits, dtype=np.float64)
                t = np.array(targets, dtype=np.float64)
                q_none = np.isnan(q)
                no_target = np.isnan(t)
                q_in = (q >= 0) & (q < n)
                t_in = (t >= 0) & (t < n)
            known = (gid >= 0) & (gid < _ONE_QUDIT_TABLE.shape[0])
            gid_known = np.where(known, gid, 0)
            one = known & (_ONE_QUDIT_TABLE[gid_known] >= 0) & q_in & no_target
            two = known & (_TWO_QUDIT_TABLE[gid_known] >= 0) & q_in & t_in & (q != t)
            skip = known & _ANNOTATION_TABLE[gid_known] & q_none & no_target
            codes[one] = _ONE_QUDIT_TABLE[gid[one]]
            for gate_id, (a, b) in _PAULI_POWERS.items():
                pauli = one & (gid == gate_id)
                args_a[pauli] = a % d
                args_b[pauli] = b % d
            codes[two] = _TWO_QUDIT_TABLE[gid[two]]
            codes[skip] = _SKIP
            qs[one | two] = q[one | two]
            ts[two] = t[two]
        measured = {}
        pending = (codes < 0).nonzero()[0].tolist()
        if pending:
            cache_key = None
        for i in pending:
            # Everything else, one at a time.
            try:
                compiled = _compile_operation(operations[i], d, n, qudit_positions)
            except Exception:
                # Whatever Program.apply_gate makes of it, the gate-by-gate loop does the same.
                return None
            if compiled is None:
                return None
            codes[i], qs[i], ts[i], args_a[i], args_b[i], measured_index = compiled
            if measured_index is not None:
                measured[i] = measured_index
        # The index MeasurementResult gets from Program.apply_gate for the other measurements: the
        # instruction's own.
        rest = ((codes == _MEASURE) | (codes == _MEASURE_X) | (codes == _RESET)).nonzero()[0].tolist()
        if measured:
            rest = [i for i in rest if i not in measured]
        if type(operations) is list and not measured:
            measured = {i: operations[i].qudit_index for i in rest}
        elif type(operations) is list or fields is None:
            measured.update(zip(rest, map(_QUDIT_INDEX, map(operations.__getitem__, rest))))
        else:
            # The common case gave these their qudit as it is in the operation, a plain int.
            measured.update(zip(rest, fields[1][rest].tolist()))
        instructions = operations
        if cache_key is not None:
            # Keep only the compiled blocks, not a back edge to the store caching this runner
            # (which would also retain any list later made by Circuit.operations).
            blocks = len(arrays[0])
            instructions = _OperationStore(operations.blocks[:blocks])
            instructions._cache = (blocks, arrays)
        runner = _construct(cls, instructions, codes, qs, ts, args_a, args_b, measured, d, n, program)
        if cache_key is not None and program is not None:
            operations._derived[cache_key] = (arrays, tables, runner)
        return runner

    def run(self, tableau, apply_gate, noise_on):
        """
        Runs one shot on `tableau` and yields its measurement results in circuit order.

        The tableau is reduced first, as the gate-by-gate loop does at its first gate.  A RESET is
        followed by its correction, a single power of X that takes the outcome back to 0, as in
        `Program._simulate_tableau`.

        Args:
            tableau (ExtendedTableau): The tableau to run on, of the dimension, size and layout this
                runner was compiled for.  It is changed in place.
            apply_gate (Callable): `Program.apply_gate`, used for noise gates while noise is on.
            noise_on (bool): Whether noise gates apply.  If False they are skipped.

        Yields:
            tuple[CircuitInstruction, MeasurementResult]: Each measurement (M, M_X and RESET) with
                its result, in the order of the operations.

        Raises:
            ValueError: If the tableau does not match the compiled dimension or size, or does not
                allow the numba kernels.  Also anything a noise gate raises in `apply_gate`.
        """
        instructions = self._instructions
        measured = self._measured
        chunks = self._chunks(tableau, apply_gate, noise_on)
        try:
            for first, second in chunks:
                if second is None:
                    for op, value in first.tolist():
                        yield instructions[op], MeasurementResult(measured[op], True, value)
                else:
                    yield instructions[first], MeasurementResult(measured[first], False, second)
        finally:
            chunks.close()

    def run_records(self, tableau, apply_gate, noise_on):
        """
        Runs one shot as `run` does, with the same draws and the same final tableau, and returns
        its measurements as arrays instead of result objects.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: The operation index (int64), the outcome
                (int64) and whether it was deterministic (bool) of each measurement (M, M_X and
                RESET), in the order of the operations.  `MeasurementResult(self.measured_index(op),
                deterministic, outcome)` is the result `run` yields for it.

        Raises:
            ValueError: As `run`.
        """
        native = self._native_records(tableau, noise_on)
        if native is not None:
            return native
        count = self._num_measurements
        ops = np.empty(count, dtype=np.int64)
        values = np.empty(count, dtype=np.int64)
        deterministic = np.ones(count, dtype=np.bool_)
        k = 0
        for first, second in self._chunks(tableau, apply_gate, noise_on):
            if second is None:
                m = first.shape[0]
                ops[k:k + m] = first[:, 0]
                values[k:k + m] = first[:, 1]
                k += m
            else:
                ops[k] = first
                values[k] = second
                deterministic[k] = False
                k += 1
        return ops[:k], values[:k], deterministic[:k]

    def measured_index(self, op: int):
        """The qudit index that the result of the measurement at operation `op` holds (see `run`)."""
        return self._measured[op]

    def _native_records(self, tableau, noise_on, arrays=None, *, fresh=False):
        """
        `run_records` in one call to sdim._native's `tableau_run`, which runs the loop of `_chunks`
        with the noise off, kernel for kernel, and draws each random outcome with the same
        `measurement_outcome(d)` call in the same order.  None (nothing run) without the extension,
        with noise to apply, or for a tableau that `_chunks` refuses (it raises the error then).
        The records go into `arrays` (of `record_arrays`) if given, in order: if a draw raises,
        those before it are there. With arrays, also finish the shot's reduction. A fresh
        identity and stock draws need neither reduction: the native loop preserves reduced
        entries and the generator cannot run user code on the tableau. None too for a generator
        that is not stock: the native loop keeps each outcome as an int64, and `_chunks` keeps
        whatever the draw returns.
        """
        if ((bool(noise_on) and self._has_noise) or not _NATIVE_RUN
                or stock_getrandbits(measurement_outcome) is None):
            return None
        native = _backend._native()
        if native is None or not self.accepts(tableau):
            return None
        draw = measurement_outcome
        bits = stock_getrandbits(draw) if fresh else None
        if bits is None:
            tableau.modulo()
        d, order, po = tableau._fast_params()
        ops, values, deterministic = self.record_arrays() if arrays is None else arrays
        xcount = np.zeros(self.num_qudits, dtype=np.int64)
        try:
            k = native.tableau_run(self._program, _BIT_CODES, tableau.x_block, tableau.z_block, tableau.phase_vector,
                                   tableau.destab_x_block, tableau.destab_z_block, tableau.destab_phase_vector,
                                   d, order, po, self.dimension == 2 and _BIT_ROWS, ops, values, deterministic,
                                   xcount, draw, bits)
        finally:
            self._last_xcount = xcount
        if arrays is not None and bits is None:
            tableau.modulo()
        return ops[:k], values[:k], deterministic[:k]

    def lazy_shot(self, initial, noise_on):
        """
        Starts one noiseless shot in private native storage. For qubits the shot runs on
        bit-packed rows; for odd primes only use a default identity and a bounded dense buffer.
        Both need stock draws (see `_native_records`). Returns None where the shot needs the
        ordinary copy of `initial`.
        """
        return self.lazy_shot_draws(initial, noise_on)[0]

    def lazy_shot_draws(self, initial, noise_on):
        """
        `lazy_shot`, and the `stock_getrandbits(measurement_outcome)` it read: (lazy, bits), lazy
        None as there.  A caller that runs no Python code of others before the shot can pass bits
        to `run_lazy_shot` or `run_lazy_results`, which would read the same.
        """
        if not _NATIVE_RUN or (bool(noise_on) and self._has_noise):
            return None, None
        bits = stock_getrandbits(measurement_outcome)
        if (bits is None or (type(initial) is not ExtendedTableau and type(initial) is not PendingIdentity)
                or type(initial.dimension) is not int or initial.dimension != self.dimension
                or initial.num_qudits != self.num_qudits):
            return None, bits
        if self.dimension == 2:
            if not _BIT_ROWS:
                return None, bits
        elif type(initial) is not PendingIdentity or not 1 <= self.num_qudits <= 1024:
            return None, bits
        native = _backend._native()
        if native is None:
            return None, bits
        if type(initial) is PendingIdentity:
            return LazyTableau.identity(initial, native), bits
        # A deep copy's arrays are C-contiguous, writeable int64 ones that `accepts`; these are the
        # same when the initial ones are (else the shot runs as before).
        if initial._check_fast_params(initial._arrays()) is None:
            return None, bits
        return LazyTableau.of(initial, native), bits

    def record_arrays(self):
        """Empty arrays for the records of one shot: operation (int64), outcome (int64), deterministic (bool)."""
        count = self._num_measurements
        return np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64), np.empty(count, dtype=np.bool_)

    def run_lazy_shot(self, lazy, ops, values, deterministic, bits=_UNREAD):
        """
        Runs the shot of `lazy_shot` with the same draws as `run`, writing the records of
        `run_records` into the arrays of `record_arrays`: `lazy.shot.count` of them, also when
        something raises (a draw), with the tableau where the shot stopped, as `run` leaves them.
        `bits` is what `lazy_shot_draws` read, when no other code ran since.
        """
        draw = measurement_outcome
        if bits is _UNREAD:
            bits = stock_getrandbits(draw)
        lazy.shot.run(self._program, _BIT_CODES, ops, values, deterministic, draw, bits)

    def run_lazy_results(self, lazy, cls, fast, results, *, defer_rounds=False, bits=_UNREAD):
        """
        `run_lazy_shot`, then Program's _fill_results of its records (`cls` and `fast` as there),
        in one call of sdim._native: returns the flat list of results.  The records before a draw
        that raises are made into results too, and `lazy.shot.count` counts them.
        """
        table = self._measured_table
        if table is None:
            table = [None] * self._program.shape[0]
            # Keys are program row numbers from compile, not user-provided qudit indices.
            for op, qudit in self._measured.items():
                table[op] = qudit
            self._measured_table = table
        draw = measurement_outcome
        if bits is _UNREAD:
            bits = stock_getrandbits(draw)
        if defer_rounds and fast and bits is not None:
            groups = [[] for _ in range(self.num_qudits)]
            flat = lazy.shot.run_results(self._program, _BIT_CODES, draw, bits, cls, fast,
                                         self._measured, table, results, self._num_measurements, groups)
            return flat, groups
        return lazy.shot.run_results(self._program, _BIT_CODES, draw, bits, cls, fast,
                                     self._measured, table, results, self._num_measurements)

    def _chunks(self, tableau, apply_gate, noise_on):
        """
        The loop of `run`, which yields its measurements in pieces: (rows, None) for a run of
        deterministic ones, rows being an (n, 2) array of (operation, outcome) that is only valid
        until the next piece is asked for, and (operation, outcome) for a random one.
        """
        if not self.accepts(tableau):
            raise ValueError("The tableau does not match the compiled operations: it needs the "
                             f"int64 ExtendedTableau of {self.num_qudits} qudits of dimension {self.dimension}.")
        arrays = (tableau.x_block, tableau.z_block, tableau.phase_vector,
                  tableau.destab_x_block, tableau.destab_z_block, tableau.destab_phase_vector)
        noise_on = bool(noise_on) and self._has_noise
        if self.dimension == 2 and not noise_on and _BIT_ROWS:
            # At q = 2 without noise, the loop runs on bit-packed rows (see tableau_bits), which
            # give the same results and tableau.  The arrays get the reduced values back at the end.
            tableau.modulo()
            yield from self._run_bits(arrays)
            return
        if noise_on or self._codes.shape[0] < _NARROW_OPERATIONS_PER_QUDIT * self.num_qudits:
            # Program.apply_gate applies the noise to the tableau's own arrays, and a short shot
            # does not pay for the narrow copy.
            tableau.modulo()
            yield from self._run(arrays, tableau._fast_params(), apply_gate, noise_on)
            return
        # One pass reduces and narrows the arrays.  The tableau's own arrays get the reduced values
        # back at the end, so they end as `modulo` would leave them.
        d, order, _ = tableau._fast_params()
        work = tuple(np.empty(array.shape, dtype=self._narrow_dtype) for array in arrays)
        _narrow_kernel(*arrays, *work, d, order)
        try:
            yield from self._run(work, tableau._fast_params(), apply_gate, False)
        finally:
            # Also when the caller stops early or something raises, as the gate loop leaves the
            # tableau where it stopped.
            for array, narrow in zip(arrays, work):
                array[...] = narrow

    def _run(self, arrays, params, apply_gate, noise_on):
        """The loop of `_chunks` on six reduced arrays, int64 or narrower, with (d, order, po)."""
        d, order, po = params
        x, z, ph, dx, dz, dph = arrays
        xcount = np.zeros(self.num_qudits, dtype=np.int64)
        _count_x_kernel(x, xcount)
        self._last_xcount = xcount  # for the tests: the counts of the last shot
        out = np.empty((max(self._num_measurements, 1), 2), dtype=np.int64)
        program = self._program
        instructions = self._instructions
        is_noise = python_until = None
        position = 0
        total = self._codes.shape[0]
        while position < total:
            position, reason, n_out = _run_kernel(x, z, ph, dx, dz, dph, xcount, program, position,
                                                  d, order, po, noise_on, out)
            if n_out:
                yield out[:n_out], None
            if reason == _RANDOM:
                yield position, self._random_outcome(arrays, params, position, xcount)
            elif reason == _NOISE_GATE:
                # Noise gates often alternate with gates that do nothing (I, TICK, DETECTOR).  Python
                # takes the whole stretch, which saves a kernel call per noise gate.
                if python_until is None:
                    is_noise, python_until = self._noise_stretches()
                stop = python_until[position]
                for i in range(position, stop):
                    if is_noise[i]:
                        apply_gate(instructions[i])
                position = stop
                continue
            else:
                break
            position += 1

    def _run_bits(self, arrays):
        """
        The loop of `_chunks` at q = 2 without noise, on the bit-packed tableau of `tableau_bits`: the
        same kernel stops, the same random measurement draws in the same order, and the six
        arrays written back at the end, also when the caller stops early or something raises.
        """
        from .tableau_bits import BitTableau, _after_random, _run_bits
        bits = BitTableau(arrays, self.num_qudits)
        state = bits.state
        out = np.empty((max(self._num_measurements, 1), 2), dtype=np.int64)
        program = self._program
        position = 0
        total = self._codes.shape[0]
        try:
            while position < total:
                position, reason, n_out = _run_bits(*state, program, position, out, _BIT_CODES)
                if n_out:
                    yield out[:n_out], None
                if reason != _RANDOM:
                    break
                q = int(self._qs[position])
                first = bits.collapse(q)
                outcome = measurement_outcome(2)
                # The phase (-outcome * po) % order of the gate loop (po = 2, order = 4), in Python as
                # there, whatever the draw returns; the kernel reads only its bit.
                _after_random(*state, q, first, int((-outcome * 2) % 4) >> 1, _RESET, _MEASURE_X,
                              int(self._codes[position]))
                yield position, outcome
                position += 1
        finally:
            bits.store(arrays)
            self._last_xcount = bits.xcount()

    def _noise_stretches(self):
        """
        Whether each operation is a noise gate, and for each position the end of the stretch of
        noise gates and gates that do nothing that starts there.  Computed once per runner.
        """
        if self._stretches is None:
            codes = self._codes
            in_python = (codes == _NOISE) | (codes == _SKIP)
            # The first operation at or after each position that the kernel runs.
            kernel_at = np.where(in_python, len(codes), np.arange(len(codes)))
            python_until = np.minimum.accumulate(kernel_at[::-1])[::-1]
            self._stretches = ((codes == _NOISE).tolist(), python_until.tolist())
        return self._stretches

    def _random_outcome(self, arrays, params, position, xcount):
        """
        A random measurement at `position`: the fast branch of `ExtendedTableau.measure`, kernel for
        kernel, with the outcome drawn by `random.choice(range(d))` as there.  Then the RESET
        correction or the H of an M_X, and xcount again for the stabilizers that the collapse
        changed (those with an X power on the qudit).  Returns the outcome.
        """
        d, order, po = params
        x, z, ph, dx, dz, dph = arrays
        q = int(self._qs[position])
        code = self._codes[position]
        changed = np.flatnonzero(x[q])
        first, xpow = _first_x_kernel(x, q, d)
        if xpow != 1:
            _exponentiate_kernel(x, z, ph, first, pow(int(xpow), -1, d), d, order, po)
        _random_measure_kernel(x, z, ph, dx, dz, dph, q, first, d, order, po)
        outcome = measurement_outcome(d)
        ph[first] = (-outcome * po) % order
        _recount_x_kernel(x, xcount, changed)
        if code == _RESET:
            value = outcome % d
            if value:
                _pauli_kernel(x, z, ph, dx, dz, dph, q, d - value, 0, d, order, po)
        elif code == _MEASURE_X:
            _hadamard_counted(x, z, ph, dx, dz, dph, xcount, q, d, order, po, False)
        return outcome


_TABLEAU_ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")


def _runner_tables():
    """Tables and codes shared by the store and list compilers."""
    return (_ONE_QUDIT_TABLE, _TWO_QUDIT_TABLE, _ANNOTATION_TABLE, _PAULI_TABLE, _PAULI_A_TABLE, _PAULI_B_TABLE,
            _SKIP, _MEASURE, _MEASURE_X, _RESET, _NOISE)


class LazyTableau:
    """
    The tableau that `Program._run_tableau` keeps after a shot of `TableauRunner.lazy_shot`: the
    deep copy of the initial tableau that the shot ran on, with the shot's final state, made when
    it is first read. Until then the state is in sdim._native's BitsShot or DenseShot, so a
    program whose tableau is not read never creates the n x n NumPy arrays.

    The copy's other entries are taken when the shot starts, so later changes to the initial
    tableau do not reach it.  `of` only makes one for a tableau whose entries besides the six
    arrays are ints or bools (which a deep copy keeps), so the made tableau is the deep copy.
    """

    __slots__ = ("shot", "items", "num_qudits", "dimension")

    @classmethod
    def of(cls, initial, native):
        """A LazyTableau for a qubit shot from `initial` (see TableauRunner.lazy_shot), or None."""
        if not plain_copies():
            return None
        items = []
        for key, value in initial.__getstate__().items():
            if key in _TABLEAU_ARRAYS:
                value = None
            elif type(value) is not int and type(value) is not bool:
                return None
            items.append((key, value))
        if len(items) != len(initial.__getstate__()):
            return None
        lazy = object.__new__(cls)
        lazy.items = items
        lazy.num_qudits = initial.num_qudits
        lazy.dimension = initial.dimension
        lazy.shot = native.BitsShot(*initial._arrays())
        return lazy

    @classmethod
    def identity(cls, initial, native):
        """A LazyTableau for a shot from a PendingIdentity, whose deep copy is ExtendedTableau(n, d)."""
        if not plain_copies():
            return None
        if _fresh_keys() is None:
            return None
        lazy = object.__new__(cls)
        n = lazy.num_qudits = initial.num_qudits
        lazy.dimension = initial.dimension
        lazy.items = None
        lazy.shot = native.BitsShot(n) if initial.dimension == 2 else native.DenseShot(n, initial.dimension)
        return lazy

    def materialize(self):
        """The deep copy of the initial tableau after the shot (a new one at each call)."""
        n = self.num_qudits
        arrays = dict(zip(_TABLEAU_ARRAYS, (np.empty((n, n), dtype=np.int64), np.empty((n, n), dtype=np.int64),
                                            np.empty(n, dtype=np.int64), np.empty((n, n), dtype=np.int64),
                                            np.empty((n, n), dtype=np.int64), np.empty(n, dtype=np.int64))))
        self.shot.store(*arrays.values())
        tableau = object.__new__(ExtendedTableau)
        if self.items is None:
            arrays.update(num_qudits=n, dimension=self.dimension)
            tableau.__dict__.update({key: arrays[key] for key in _fresh_keys()})
        else:
            tableau.__dict__.update({key: arrays[key] if key in arrays else value for key, value in self.items})
        # The shot's run and its reduction checked these arrays (see TableauRunner.accepts).
        tableau._fast_params()
        return tableau


_FRESH_KEYS = None


def _fresh_keys():
    """The keys of a default ExtendedTableau in insertion order, if sizes and arrays suffice."""
    global _FRESH_KEYS
    kept = _FRESH_KEYS
    if kept is None:
        keys = tuple(ExtendedTableau(0, 2).__getstate__())
        # The keys, and whether each one other than the two sizes is an array; published whole.
        kept = _FRESH_KEYS = (keys, all(key in ("num_qudits", "dimension") or key in _TABLEAU_ARRAYS
                                        for key in keys))
    keys, fits = kept
    return keys if fits else None


def _construct(cls, instructions, codes, qs, ts, args_a, args_b, measured, d, n, program, has_noise=None):
    """
    The runner `TableauRunner.compile` returns.  A subclass with its own constructor gets the nine
    arguments of daa2041, with or without sdim._native, and the stock constructor derives the rows
    and the noise flag from them.
    """
    if cls.__init__ is TableauRunner.__init__:
        return cls(instructions, codes, qs, ts, args_a, args_b, measured, d, n, program, has_noise)
    return cls(instructions, codes, qs, ts, args_a, args_b, measured, d, n)


class _Chain:
    """The operations of several circuits one after the other, read by index (see compile)."""

    def __init__(self, parts):
        self._parts = parts
        self._starts = list(itertools.accumulate(map(len, parts), initial=0))

    def __len__(self):
        return self._starts[-1]

    def __getitem__(self, index):
        part = bisect.bisect_right(self._starts, index) - 1
        return self._parts[part][index - self._starts[part]]

    def __iter__(self):
        return itertools.chain.from_iterable(self._parts)


def _has_noise_gate(operations) -> bool:
    """Whether the operations (a list or an _OperationStore) hold an N1 or N2 gate."""
    if is_store(operations):
        arrays = operations.block_arrays()
        # Kept with the store's arrays, which its next append replaces.
        kept = operations._derived.get("has_noise_gate")
        if kept is not None and kept[0] is arrays:
            return kept[1]
        gate_ids = arrays[1]
        found = bool(((gate_ids == 17) | (gate_ids == 18)).any())
        operations._derived["has_noise_gate"] = (arrays, found)
        return found
    return any(instruction.gate_id in (17, 18) for instruction in operations)


def _circuit_fields(parts):
    """`instruction_fields` of the circuits' operations one after the other, read circuit by circuit."""
    fields_list = []
    for operations in parts:
        fields = instruction_fields(operations)
        if fields is None:
            return None
        fields_list.append(fields)
    if len(fields_list) == 1:
        return fields_list[0]
    return tuple(np.concatenate(column) for column in zip(*fields_list))


def _compile_operation(instruction, d: int, n: int, qudit_positions):
    """
    One operation for the compiled loop: (code, qudit, target, a, b, measured index), or None if
    the gate-by-gate loop must run it.  The measured index is the qudit index that
    `Program.apply_gate` hands to the measurement, so MeasurementResult gets the same object.
    """
    gate_id = instruction.gate_id
    qudit_index, target_index = instruction.qudit_index, instruction.target_index
    two_qudit = gate_id in _TWO_QUDIT
    if gate_id in _ANNOTATIONS:
        # Program.apply_gate compares the indices with the number of qudits and ignores them.
        if not (qudit_index is None or _is_index(qudit_index)) or not (target_index is None or _is_index(target_index)):
            return None
        return _SKIP, 0, 0, 0, 0, None
    if two_qudit:
        code = _TWO_QUDIT[gate_id]
    elif gate_id in _ONE_QUDIT:
        code = _ONE_QUDIT[gate_id]
    elif gate_id in _PAULI_POWERS:
        code = _PAULI
    else:
        return None
    if not _is_index(qudit_index):
        return None
    if two_qudit and not _is_index(target_index):
        return None
    if not two_qudit and not (target_index is None or _is_index(target_index)):
        return None
    # Program.apply_gate passes indices in range to the gate as they are, and the others through
    # _qudit_positions, which counts negative ones from the end and raises on bad ones.
    if not (0 <= qudit_index < n) or not (target_index is None or 0 <= target_index < n):
        try:
            qudit_index, target_index = qudit_positions(instruction, n)
        except (IndexError, ValueError):
            return None
    q = operator.index(qudit_index)
    t = operator.index(target_index) if two_qudit else 0
    if not 0 <= q < n or not 0 <= t < n or (two_qudit and q == t):
        return None
    a = b = 0
    measured_index = None
    if code == _PAULI:
        a, b = _PAULI_POWERS[gate_id]
        a %= d
        b %= d
    elif code == _MULTIPLY:
        a = _multiplication_scalar(instruction.params, d)
        if a is None:
            return None
        b = pow(a, -1, d)
    elif code in _MEASUREMENTS:
        measured_index = qudit_index
    return code, q, t, a, b, measured_index


def _is_index(value) -> bool:
    """Whether value is an integer qudit index the kernels take (not a bool, not None)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        operator.index(value)
    except TypeError:
        return False
    return True


def _multiplication_scalar(params, d: int):
    """
    The scalar of a MUL gate reduced mod q, as `apply_multiplication` and `ExtendedTableau.multiply`
    read it, or None where those raise (no scalar, or one that is not invertible mod q).
    """
    if params is None:
        return None
    scalar = params.get('a', params.get('scalar'))
    if scalar is None:
        return None
    try:
        scalar = int(scalar) % d
    except (TypeError, ValueError):
        return None
    if math.gcd(scalar, d) != 1:
        return None
    return scalar
