"""
The exact law of the fired lines of xtim's xdem files, compiled with numba (section 23.5 of `sdim/tableau/MAGIC.md`).

`XdemModel.sample` computes, for each shot with a rotating line, the law of its fired lines by
Theorem 19.1: the composite (F, eta) of the lines in file order, the odd axes, the coin space and
the offset with its half-weight solution. `block_laws` does this for every shot of a block on
bit sets of 64-bit words, with the same algorithm as `XdemModel._law_bits`, and returns the
coin space in reduced row echelon form (pivot the lowest set bit) and the offset reduced by it.
Both are unique, so the result is that of `_law_bits`, word for word. `apply_coins` adds to each
offset the coins whose bits the caller drew.
"""

from __future__ import annotations

import numpy as np
from ._lazy_jit import _kernel, njit
from .dem_fast import _clz64


@_kernel(nogil=True, boundscheck=True)
def xor_plain(out, fs, fl, special, ptr, idx, nd=0, obs=None):
    """XOR plain shots into dense or packed rows. Without a special mask, every shot is plain."""
    for i in range(len(fs)):
        shot = fs[i]
        if special is None or not special[shot]:
            line = fl[i]
            for j in range(ptr[line], ptr[line + 1]):
                t = idx[j]
                if obs is None:
                    out[shot, t] ^= 1
                elif t < nd:
                    out[shot, t >> 3] ^= np.uint8(1 << (t & 7))
                else:
                    t -= nd
                    obs[shot, t >> 3] ^= np.uint8(1 << (t & 7))


@njit(inline="always")
def _subset_bit(x):
    return 63 - np.int64(_clz64(x & (~x + np.uint64(1))))


@_kernel(nogil=True, boundscheck=True)
def group_subsets(fs, first, masks):
    """Index the fired line sets in shot order, keeping at most one batch of distinct laws."""
    shots = len(masks)
    active = np.zeros((shots + 63) >> 6, dtype=np.uint64)
    one = np.uint64(1)
    n = len(first) - 1
    if n > 1023:
        return None
    if n > 64:
        # Six nonzero 10-bit IDs fit in a word. Push the last line first
        # so reading from the low end recovers the original file order.
        for line in range(n - 1, -1, -1):
            for j in range(first[line], first[line + 1]):
                shot = fs[j]
                key = np.uint64(masks[shot])
                if key >> np.uint64(50):
                    return None
                masks[shot] = (key << np.uint64(10)) | np.uint64(line + 1)
                active[shot >> 6] |= one << np.uint64(shot & 63)
    else:
        for line in range(n):
            bit = one << np.uint64(line)
            for j in range(first[line], first[line + 1]):
                shot = fs[j]
                masks[shot] |= bit
                active[shot >> 6] |= one << np.uint64(shot & 63)
    rows = np.empty(min(shots, len(fs)), dtype=np.int64)
    ids = np.empty(len(rows), dtype=np.uint16)
    # Zero is never an active subset. Keep this table at most half full.
    bits = 14 if n > 64 else 12
    size = 1 << bits
    seen = np.zeros(size, dtype=np.uint64)
    lookup = np.empty(size, dtype=np.uint16)
    cuts = np.empty(size // 2 + 1, dtype=np.int64)
    lines = np.empty(min(len(fs), (size // 2) * (6 if n > 64 else 64)), dtype=np.int64)
    cuts[0] = 0
    total = count = end = 0
    for group, mask in enumerate(active):
        while mask:
            shot = (group << 6) + _subset_bit(mask)
            mask &= mask - one
            key = np.uint64(masks[shot])
            slot = np.int64((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - bits))
            while seen[slot] and seen[slot] != key:
                slot = (slot + 1) & (size - 1)
            if not seen[slot]:
                if count == size // 2:
                    return None
                seen[slot] = key
                lookup[slot] = count
                while key:
                    if n > 64:
                        lines[end] = (key & np.uint64(1023)) - one
                        key >>= np.uint64(10)
                    else:
                        lines[end] = _subset_bit(key)
                        key &= key - one
                    end += 1
                count += 1
                cuts[count] = end
            rows[total] = shot
            ids[total] = lookup[slot]
            total += 1
    return rows[:total], ids[:total], cuts[:count + 1], lines[:end]


@_kernel(nogil=True, boundscheck=True)
def subset_counts(ids, ptr):
    """The independent coin ranges of the shots, in shot order."""
    cuts = np.empty(len(ids) + 1, dtype=np.int64)
    cuts[0] = 0
    for i in range(len(ids)):
        key = int(ids[i])
        cuts[i + 1] = cuts[i] + (ptr[key + 1] - ptr[key])
    return cuts


@_kernel(nogil=True, boundscheck=True)
def draw_subsets(ids, offsets, ptr, coins, pool, rows, nd, dets, obs, packed):
    """Apply each shared one-word basis to fresh coins, writing the selected rows in place."""
    at = 0
    stride = 8 if packed else 1
    mask = np.uint64(255 if packed else 1)
    for i in range(len(ids)):
        key = int(ids[i])
        value = offsets[key, 0]
        for j in range(ptr[key], ptr[key + 1]):
            value ^= coins[j, 0] & (~np.uint64(0) if pool[at] else np.uint64(0))
            at += 1
        shot = rows[i]
        for k in range(dets.shape[1]):
            dets[shot, k] = (value >> np.uint64(k * stride)) & mask
        if packed and nd & 7:
            dets[shot, -1] &= (1 << (nd & 7)) - 1
        for k in range(obs.shape[1]):
            obs[shot, k] = (value >> np.uint64(nd + k * stride)) & mask


@_kernel(nogil=True, boundscheck=True)
def repeated_ranges(fs, first, shots):
    """Find one redraw per line with repeated shots, in the original file order."""
    # Zero means unseen; every one-based line stamp must fit without wrapping.
    if len(first) <= 1 << 16:
        return _repeated_stamps(fs, first, np.zeros(shots, dtype=np.uint16))
    return _repeated_stamps(fs, first, np.zeros(shots, dtype=np.int64))


@njit(inline="always")
def _repeated_stamps(fs, first, last):
    bad = np.empty(min(len(first) - 1, len(fs) // 2), dtype=np.int64)
    n = 0
    for line in range(len(first) - 1):
        stamp = line + 1
        for j in range(first[line], first[line + 1]):
            s = fs[j]
            if last[s] == stamp:
                bad[n] = line
                n += 1
                break
            last[s] = stamp
    return bad[:n]


@_kernel(nogil=True, boundscheck=True)
def xor_plain_masks(dets, obs, nd, fs, first, masks):
    """Flip each affected output byte once per firing, including at an unaligned split."""
    for line in range(len(masks)):
        a, b = first[line], first[line + 1]
        if a == b:
            continue
        mask = masks[line]
        if dets.shape[1] == 3:
            # Three-byte rows have no aligned integer view. Gather each shot only once.
            lo = np.uint8(mask)
            mid = np.uint8(mask >> np.uint64(8))
            hi = np.uint8(mask >> np.uint64(16)) & np.uint8((1 << (nd - 16)) - 1)
            for k in range(a, b):
                s = fs[k]
                dets[s, 0] ^= lo
                dets[s, 1] ^= mid
                dets[s, 2] ^= hi
        else:
            for i in range(dets.shape[1]):
                byte = np.uint8(mask >> np.uint64(i * 8))
                if nd & 7 and i == dets.shape[1] - 1:
                    byte &= np.uint8((1 << (nd & 7)) - 1)
                if byte:
                    for k in range(a, b):
                        dets[fs[k], i] ^= byte
        for i in range(obs.shape[1]):
            byte = np.uint8(mask >> np.uint64(nd + i * 8))
            if byte:
                for k in range(a, b):
                    obs[fs[k], i] ^= byte


@_kernel(nogil=True, boundscheck=True)
def xor_plain_ranges(dets, obs, nd, fs, first, ptr, idx):
    """Apply each line's range of hits to separate packed arrays or one combined byte array."""
    for line in range(len(first) - 1):
        a, b = first[line], first[line + 1]
        if a == b:
            continue
        lo, hi = ptr[line], ptr[line + 1]
        if obs is None:
            for k in range(a, b):
                s = fs[k]
                for j in range(lo, hi):
                    dets[s, idx[j]] ^= 1
            continue
        # For common detector-only lines, visit each shot row just once.
        if hi - lo == 2:
            x, y = idx[lo], idx[lo + 1]
            if x < nd and y < nd:
                mx, my = np.uint8(1 << (x & 7)), np.uint8(1 << (y & 7))
                for k in range(a, b):
                    s = fs[k]
                    dets[s, x >> 3] ^= mx
                    dets[s, y >> 3] ^= my
                continue
        elif hi - lo == 4:
            x, y, z, w = idx[lo], idx[lo + 1], idx[lo + 2], idx[lo + 3]
            if x < nd and y < nd and z < nd and w < nd:
                mx, my = np.uint8(1 << (x & 7)), np.uint8(1 << (y & 7))
                mz, mw = np.uint8(1 << (z & 7)), np.uint8(1 << (w & 7))
                for k in range(a, b):
                    s = fs[k]
                    dets[s, x >> 3] ^= mx
                    dets[s, y >> 3] ^= my
                    dets[s, z >> 3] ^= mz
                    dets[s, w >> 3] ^= mw
                continue
        for j in range(lo, hi):
            t = idx[j]
            if t < nd:
                mask = np.uint8(1 << (t & 7))
                for k in range(a, b):
                    dets[fs[k], t >> 3] ^= mask
            else:
                t -= nd
                mask = np.uint8(1 << (t & 7))
                for k in range(a, b):
                    obs[fs[k], t >> 3] ^= mask


@_kernel(nogil=True, boundscheck=True)
def split_packed(data, rows, nd, dets, obs):
    """Scatter law rows while splitting the shared byte at the detector boundary."""
    start, shift = divmod(nd, 8)
    for i, shot in enumerate(rows):
        for j in range(start):
            dets[shot, j] = data[i, j]
        if shift:
            dets[shot, start] = data[i, start] & ((1 << shift) - 1)
        for j in range(obs.shape[1]):
            value = int(data[i, start + j]) >> shift
            if shift and start + j + 1 < data.shape[1]:
                value |= int(data[i, start + j + 1]) << (8 - shift)
            obs[shot, j] = value & 255


@_kernel(nogil=True, boundscheck=True)
def group_lines(fs, fl, special, rows):
    """CSR of all hits on rotating shots, scattered in file order."""
    cursor = np.zeros(len(special), dtype=np.int64)
    for shot in fs:
        cursor[shot] += 1
    cuts = np.empty(len(rows) + 1, dtype=np.int64)
    cuts[0] = 0
    for i, shot in enumerate(rows):
        cuts[i + 1] = cuts[i] + cursor[shot]
        cursor[shot] = cuts[i]
    lines = np.empty(cuts[-1], dtype=np.int64)
    for i, shot in enumerate(fs):
        if special[shot]:
            lines[cursor[shot]] = fl[i]
            cursor[shot] += 1
    return cuts, lines


@njit(inline="always")
def _lowest(v) -> int:
    """The index of the lowest set bit of a multiword bit set, or -1 when it is zero."""
    for w in range(v.shape[0]):
        x = v[w]
        if x:
            b = 0
            while not (x >> np.uint64(b)) & np.uint64(1):
                b += 1
            return w * 64 + b
    return -1


@njit(inline="always")
def _bit(v, i) -> bool:
    return (v[i >> 6] >> np.uint64(i & 63)) & np.uint64(1) != 0


@njit(inline="always")
def _popcount(v) -> int:
    c = 0
    for w in range(v.shape[0]):
        x = v[w]
        while x:
            x &= x - np.uint64(1)
            c += 1
    return c


@_kernel(nogil=True)
def _rref(rows, n_rows):
    """
    The reduced row echelon form of the first n_rows rows (pivot the lowest set bit, each pivot in its
    own row only), sorted by pivot: (basis, pivots), as `_rref_bits` builds it with `_insert`.
    """
    words = rows.shape[1]
    basis = np.zeros((n_rows, words), dtype=np.uint64)
    pivots = np.empty(n_rows, dtype=np.int64)
    k = 0
    v = np.empty(words, dtype=np.uint64)
    for r in range(n_rows):
        v[:] = rows[r]
        for j in range(k):
            if _bit(v, pivots[j]):
                v ^= basis[j]
        low = _lowest(v)
        if low < 0:
            continue
        for j in range(k):
            if _bit(basis[j], low):
                basis[j] ^= v
        basis[k] = v
        pivots[k] = low
        k += 1
    order = np.argsort(pivots[:k])
    return basis[:k][order].copy(), pivots[:k][order].copy()


@_kernel(nogil=True)
def _half_weight(kappa, k):
    """
    `_half_weight_solution` on the k rows of kappa: a vector y over the rows, as bits of a word array,
    with y . s = |s| / 2 mod 2 for every s in the radical of the relations among the rows.
    """
    kw = (k + 63) // 64
    gw = kappa.shape[1]
    # the relations among the rows, by elimination with tracked combinations (pivot the lowest bit)
    rows = np.zeros((k, gw), dtype=np.uint64)
    combs = np.zeros((k, kw), dtype=np.uint64)
    piv = np.full(gw * 64, -1, dtype=np.int64)
    n_rows = 0
    kernel = np.zeros((k, kw), dtype=np.uint64)
    n_kernel = 0
    v = np.empty(gw, dtype=np.uint64)
    comb = np.empty(kw, dtype=np.uint64)
    for i in range(k):
        v[:] = kappa[i]
        comb[:] = 0
        comb[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        while True:
            low = _lowest(v)
            if low < 0:
                break
            r = piv[low]
            if r < 0:
                break
            v ^= rows[r]
            comb ^= combs[r]
        low = _lowest(v)
        if low >= 0:
            rows[n_rows] = v
            combs[n_rows] = comb
            piv[low] = n_rows
            n_rows += 1
        else:
            kernel[n_kernel] = comb
            n_kernel += 1
    y = np.zeros(kw, dtype=np.uint64)
    if n_kernel == 0:
        return y
    # the radical: the combinations of the kernel vectors orthogonal to every kernel vector
    nk = n_kernel
    nkw = (nk + 63) // 64
    gram = np.zeros((nk, nkw), dtype=np.uint64)
    for i in range(nk):
        for j in range(nk):
            if _popcount(kernel[i] & kernel[j]) & 1:
                gram[i, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
    grows = np.zeros((nk, nkw), dtype=np.uint64)
    gcombs = np.zeros((nk, nkw), dtype=np.uint64)
    gpiv = np.full(nkw * 64, -1, dtype=np.int64)
    n_grows = 0
    radical = np.zeros((nk, kw), dtype=np.uint64)
    n_radical = 0
    gv = np.empty(nkw, dtype=np.uint64)
    gc = np.empty(nkw, dtype=np.uint64)
    for i in range(nk):
        gv[:] = gram[i]
        gc[:] = 0
        gc[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        while True:
            low = _lowest(gv)
            if low < 0:
                break
            r = gpiv[low]
            if r < 0:
                break
            gv ^= grows[r]
            gc ^= gcombs[r]
        low = _lowest(gv)
        if low >= 0:
            grows[n_grows] = gv
            gcombs[n_grows] = gc
            gpiv[low] = n_grows
            n_grows += 1
        else:
            for j in range(nk):
                if _bit(gc, j):
                    radical[n_radical] ^= kernel[j]
            n_radical += 1
    red, pivots = _rref(radical, n_radical)
    for j in range(red.shape[0]):
        if (_popcount(red[j]) // 2) & 1:
            p = pivots[j]
            y[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
    return y


@_kernel(nogil=True)
def block_laws(shot_ptr, shot_lines, t_ptr, t_idx, e_ptr, e_axis, e_val, x_ptr, x_axis, img, gauge, sign):
    """
    The law of the fired lines of each shot, as `XdemModel._law_bits` computes it.

    Args:
        shot_ptr, shot_lines: The lines of each shot, in increasing order, as CSR.
        t_ptr, t_idx: The targets of each line, as CSR.
        e_ptr, e_axis, e_val: The non-zero exponents E = rot + late mod 4 of each line, as CSR.
        x_ptr, x_axis: The axes of the field `x` of each line, as CSR.
        img (uint64[A, W]): The readout bits of each axis. gauge (uint64[A, G]): its gauge bits.
        sign (int64[A]): The sign bit of each axis.

    Returns:
        tuple: (offsets uint64[m, W], coin_ptr int64[m + 1], coins uint64[c, W]): the offset of each
            shot, reduced by its coins, and its coins in reduced row echelon form, sorted by pivot.
    """
    m = shot_ptr.shape[0] - 1
    n_axes, words = img.shape
    offsets = np.zeros((m, words), dtype=np.uint64)
    coin_ptr = np.zeros(m + 1, dtype=np.int64)
    cap = 16
    coins = np.zeros((cap, words), dtype=np.uint64)
    eta = np.zeros(n_axes, dtype=np.int64)
    tau = np.zeros(n_axes, dtype=np.bool_)
    touched = np.empty(n_axes, dtype=np.int64)
    in_touched = np.zeros(n_axes, dtype=np.bool_)
    flipped = np.empty(n_axes, dtype=np.int64)
    in_flipped = np.zeros(n_axes, dtype=np.bool_)
    gw = gauge.shape[1]
    order = np.empty(n_axes, dtype=np.int64)
    odd = np.empty(n_axes, dtype=np.int64)
    rows = np.zeros((gw * 64, words), dtype=np.uint64)
    used = np.zeros(gw * 64, dtype=np.bool_)
    for s in range(m):
        F = offsets[s]
        n_touched = 0
        n_flipped = 0
        # the composite in file order: F, the exponents eta, the shift tau
        for q in range(shot_ptr[s], shot_ptr[s + 1]):
            line = shot_lines[q]
            for t in range(t_ptr[line], t_ptr[line + 1]):
                j = t_idx[t]
                F[j >> 6] ^= np.uint64(1) << np.uint64(j & 63)
            for t in range(e_ptr[line], e_ptr[line + 1]):
                a = e_axis[t]
                e = e_val[t]
                if tau[a]:
                    e = (-e) % 4
                if not in_touched[a]:
                    in_touched[a] = True
                    touched[n_touched] = a
                    n_touched += 1
                eta[a] = (eta[a] + e) % 4
            for t in range(x_ptr[line], x_ptr[line + 1]):
                a = x_axis[t]
                tau[a] = not tau[a]
                if not in_flipped[a]:
                    in_flipped[a] = True
                    flipped[n_flipped] = a
                    n_flipped += 1
        # the odd axes in increasing order, and the even ones with exponent 2
        order[:n_touched] = touched[:n_touched]
        order[:n_touched].sort()
        n_odd = 0
        for i in range(n_touched):
            a = order[i]
            e = eta[a]
            if e == 0:
                continue
            nonzero = False
            for w in range(words):
                if img[a, w]:
                    nonzero = True
                    break
            if not nonzero:
                continue
            if e == 2:
                F ^= img[a]
            else:
                odd[n_odd] = a
                n_odd += 1
        if n_odd:
            # coins: per gauge column k, the sum of img over the odd axes with kappa_ak = 1
            for i in range(n_odd):
                a = odd[i]
                for w in range(gw):
                    x = gauge[a, w]
                    while x:
                        b = 0
                        while not (x >> np.uint64(b)) & np.uint64(1):
                            b += 1
                        k = w * 64 + b
                        rows[k] ^= img[a]
                        used[k] = True
                        x &= x - np.uint64(1)
            n_rows = 0
            for k in range(gw * 64):
                if used[k]:
                    rows[n_rows] = rows[k]
                    if n_rows != k:
                        rows[k] = 0
                    used[k] = False
                    n_rows += 1
            basis, pivots = _rref(rows, n_rows)
            rows[:n_rows] = 0
            kappa = np.empty((n_odd, gw), dtype=np.uint64)
            for i in range(n_odd):
                kappa[i] = gauge[odd[i]]
            y = _half_weight(kappa, n_odd)
            for i in range(n_odd):
                a = odd[i]
                h = ((-eta[a]) % 4) >> 1
                yi = 1 if _bit(y, i) else 0
                if (h + sign[a] + yi) & 1:
                    F ^= img[a]
            for j in range(basis.shape[0]):
                if _bit(F, pivots[j]):
                    F ^= basis[j]
            k = basis.shape[0]
            start = coin_ptr[s]
            while start + k > cap:
                cap *= 2
                grown = np.zeros((cap, words), dtype=np.uint64)
                grown[:start] = coins[:start]
                coins = grown
            coins[start:start + k] = basis
            coin_ptr[s + 1] = start + k
        else:
            coin_ptr[s + 1] = coin_ptr[s]
        for i in range(n_touched):
            a = touched[i]
            eta[a] = 0
            in_touched[a] = False
        for i in range(n_flipped):
            a = flipped[i]
            tau[a] = False
            in_flipped[a] = False
    return offsets, coin_ptr, coins[:coin_ptr[m]].copy()


@_kernel(nogil=True)
def apply_coins(offsets, coin_ptr, coins, pool):
    """Each offset plus the coins whose bits of `pool` are 1, the bits taken in shot order, then coin order."""
    out = offsets.copy()
    for s in range(offsets.shape[0]):
        for c in range(coin_ptr[s], coin_ptr[s + 1]):
            if pool[c]:
                out[s] ^= coins[c]
    return out


@_kernel(nogil=True, boundscheck=True)
def repeated_lines(fs, fl, shots, n_lines):
    """Lines to redraw, once each in file order, since fl is already grouped by line."""
    last = np.full(shots, -1, dtype=np.int64)
    bad = np.empty(min(n_lines, len(fl) // 2), dtype=np.int64)
    n = 0
    for i in range(len(fl)):
        shot, line = fs[i], fl[i]
        if last[shot] == line and (not n or bad[n - 1] != line):
            bad[n] = line
            n += 1
        last[shot] = line
    return bad[:n]
