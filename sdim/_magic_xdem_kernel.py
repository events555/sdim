"""
The exact law of the fired lines of xtim's xdem files, compiled with numba (section 23.5 of `sdim/tableau/MAGIC.md`).

`XdemModel.sample` computes, for each shot with a rotating line, the law of its fired lines by
Theorem 19.1: the composite (F, eta) of the lines in file order, the odd axes, the coin space and
the offset with its half-weight solution. `block_laws` does this for every shot of a block on
bit sets of 64-bit words, with the same algorithm as `XdemModel._law_bits`, and returns the
coin space in reduced row echelon form (pivot the lowest set bit) and the offset reduced by it.
Both are unique, so the result is that of `_law_bits`, word for word. `apply_coins` adds to each
offset the coins whose bits the caller drew. For up to 64 odd axes and 64 gauge columns the
half-weight solve eliminates the gauge Gram matrix and reuses space per block.
"""

from __future__ import annotations

import numpy as np
from ._lazy_jit import _kernel, njit
from .dem import _low_bit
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
            return w * 64 + _low_bit(x)
    return -1


@njit(inline="always")
def _bit(v, i) -> bool:
    return (v[i >> 6] >> np.uint64(i & 63)) & np.uint64(1) != 0


@njit(inline="always")
def _weight(x) -> int:
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit(inline="always")
def _popcount(v) -> int:
    c = 0
    for w in range(v.shape[0]):
        c += _weight(v[w])
    return c


@njit(inline="always")
def _gauge_half_weight(word, active):
    """Solve on the radical using columns of kappa instead of a basis of its left kernel."""
    gram, columns = word[0], word[1]
    rows, images = word[2], word[3]
    radical, order = word[4], word[5]
    zero, one = np.uint64(0), np.uint64(1)
    used, pivots = zero, zero
    n = 0
    while active:
        j = _low_bit(active)
        active &= active - one
        x, s = gram[j], columns[j]
        gram[j], columns[j] = zero, zero
        # Track s = kappa u as we eliminate x = kappa.T s. The images
        # of dependencies span im(kappa) intersect ker(kappa.T), the radical.
        # Test the low bit directly before indexing the pivot table.
        while x and (x & (~x + one) & used):
            p = _low_bit(x)
            x ^= rows[p]
            s ^= images[p]
        if x:
            p = _low_bit(x)
            used |= one << np.uint64(p)
            rows[p], images[p] = x, s
            continue
        # Remove every prior pivot. In reverse insertion order each equation
        # then has just one unknown pivot; non-pivot coordinates stay zero.
        while s & pivots:
            s ^= radical[_low_bit(s & pivots)]
        if s:
            p = _low_bit(s)
            pivots |= one << np.uint64(p)
            radical[p] = s
            order[n] = np.uint64(p)
            n += 1
    y = zero
    for i in range(n - 1, -1, -1):
        p = order[i]
        s = radical[p]
        if ((_weight(s) >> 1) ^ _weight(s & y)) & 1:
            y |= one << p
    return y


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


@njit(inline="always")
def _xor_image(dst, img, a):
    """Avoid array expressions for the common one- and two-word readouts."""
    words = img.shape[1]
    if words == 1:
        dst[0] ^= img[a, 0]
    elif words == 2:
        dst[0] ^= img[a, 0]
        dst[1] ^= img[a, 1]
    else:
        for w in range(words):
            dst[w] ^= img[a, w]


@njit(inline="always")
def _previous_shot(s, ptr, lines, seen):
    """A prior shot with exactly these lines, or -1. A collision only loses a reuse."""
    lo, hi = ptr[s], ptr[s + 1]
    key = hi - lo
    for i in range(lo, hi):
        key = (key * 31 + lines[i]) & 255
    other = seen[key]
    seen[key] = s
    if other < 0 or ptr[other + 1] - ptr[other] != hi - lo:
        return -1
    for i in range(hi - lo):
        if lines[lo + i] != lines[ptr[other] + i]:
            return -1
    return other


_ODD_BITS = 13
_ODD_SLOTS = 1 << _ODD_BITS
_MAX_CACHED_RANK = 8
# The rank and eight 7-bit pivots fit in one word for at most 128 readouts.
_ODD_WIDTH = 5 + 2 * _MAX_CACHED_RANK


def new_odd_cache():
    """One private table per worker and call. The empty key never needs a solve."""
    return np.zeros((_ODD_SLOTS, _ODD_WIDTH), dtype=np.uint64)


@njit(inline="always")
def _odd_slot(lo, hi):
    # Mix before folding: masks with the same pattern in different 16-bit
    # lanes otherwise evict each other. Hits still compare both full words.
    x = np.multiply(lo, np.uint64(0x9E3779B97F4A7C15)) ^ np.multiply(hi, np.uint64(0xBF58476D1CE4E5B9))
    return np.int64(x >> np.uint64(64 - _ODD_BITS))


@_kernel(nogil=True, boundscheck=True)
def line_masks(tables):
    """Two words each of output shift, odd axes, and x XOR odd axes per line."""
    t_ptr, t_idx, e_ptr, e_axis, e_val, x_ptr, x_axis, img, _, sign = tables
    if img.shape[0] > 128 or img.shape[1] > 2:
        raise ValueError("line masks need at most 128 axes and 128 readouts")
    masks = np.zeros((len(t_ptr) - 1, 6), dtype=np.uint64)
    for i in range(len(masks)):
        for j in range(t_ptr[i], t_ptr[i + 1]):
            t = t_idx[j]
            masks[i, t >> 6] ^= np.uint64(1) << np.uint64(t & 63)
        for j in range(e_ptr[i], e_ptr[i + 1]):
            a = e_axis[j]
            if not (img[a, 0] or (img.shape[1] == 2 and img[a, 1])):
                continue
            e = e_val[j]
            if e == 2 or (((-e) % 4 >> 1) + sign[a]) & 1:
                _xor_image(masks[i], img, a)
            if e & 1:
                masks[i, 2 + (a >> 6)] |= np.uint64(1) << np.uint64(a & 63)
        masks[i, 4] = masks[i, 2]
        masks[i, 5] = masks[i, 3]
        for j in range(x_ptr[i], x_ptr[i + 1]):
            a = x_axis[j]
            masks[i, 4 + (a >> 6)] ^= np.uint64(1) << np.uint64(a & 63)
    return masks


@njit(inline="always")
def _compose_masks(F, lines, first, end, masks, img):
    # Adding an odd exponent toggles the high bit for a previous odd
    # exponent (carry), and negating it toggles that bit for a previous X.
    lo = hi = prev0 = prev1 = flip0 = flip1 = a = b = np.uint64(0)
    for j in range(first, end):
        i = lines[j]
        a ^= masks[i, 0]
        b ^= masks[i, 1]
        flip0 ^= prev0 & masks[i, 2]
        flip1 ^= prev1 & masks[i, 3]
        lo ^= masks[i, 2]
        hi ^= masks[i, 3]
        prev0 ^= masks[i, 4]
        prev1 ^= masks[i, 5]
    F[0] ^= a
    if img.shape[1] == 2:
        F[1] ^= b
    for w in range(2):
        flips = flip0 if w == 0 else flip1
        while flips:
            _xor_image(F, img, 64 * w + _low_bit(flips))
            flips &= flips - np.uint64(1)
    return lo, hi


@_kernel(nogil=True)
def distinct_masks(cuts, lines, masks, img):
    """Keep signed shifts per shot. Decline excessive distinct sets or probe lengths."""
    n = len(cuts) - 1
    size = 1 << 16
    slots = np.full(size, -1, dtype=np.int32)
    ids = np.empty(n, dtype=np.int32)
    shifts = np.zeros((n, 2), dtype=np.uint64)
    keys = np.empty((min(n, size // 2), 2), dtype=np.uint64)
    count = 0
    for i in range(n):
        lo, hi = _compose_masks(shifts[i], lines, cuts[i], cuts[i + 1], masks, img)
        h = np.multiply(lo, np.uint64(0x9E3779B97F4A7C15)) ^ np.multiply(hi, np.uint64(0xBF58476D1CE4E5B9))
        h = np.multiply(h ^ (h >> np.uint64(32)), np.uint64(0x94D049BB133111EB))
        pos = np.int64(h >> np.uint64(48))
        for _ in range(64):
            key = slots[pos]
            if key < 0:
                if count == len(keys):
                    return None
                keys[count, 0], keys[count, 1] = lo, hi
                slots[pos] = count
                count += 1
                break
            if keys[key, 0] == lo and keys[key, 1] == hi:
                break
            pos = (pos + 1) & (size - 1)
        else:
            return None
        ids[i] = slots[pos]
    return ids, shifts, keys[:count]


@_kernel(nogil=True)
def draw_masks(ids, shifts, offsets, ptr, coins, pool):
    """Reduce the shot shift by the shared RREF and add fresh coins in pivot order."""
    at = 0
    for i in range(len(ids)):
        key = ids[i]
        s0, s1 = shifts[i, 0], shifts[i, 1]
        lo = s0 ^ offsets[key, 0]
        hi = s1 ^ offsets[key, 1]
        for j in range(ptr[key], ptr[key + 1]):
            a, b = coins[j, 0], coins[j, 1]
            pivot = a if a else b
            # Each pivot occurs in exactly one basis row. The shared offset
            # is already reduced, so only the original shift controls reduction.
            value = s0 if a else s1
            reduce = (value & (pivot & (~pivot + np.uint64(1)))) != 0
            mask = ~np.uint64(0) if reduce != (pool[at] != 0) else np.uint64(0)
            lo ^= a & mask
            hi ^= b & mask
            at += 1
        shifts[i, 0], shifts[i, 1] = lo, hi


@_kernel
def _readout_coordinates(sets, img, gauge):
    """Keep occupied readouts first, then enough gauge columns to span all gauges.

    On the union of odd axes, compare rank(gauge) with rank([img | gauge]).
    If equal, the readouts and the additional pivot columns span exactly the
    gauge column space. Restricting to any one odd set preserves this equality.
    """
    one = np.uint64(1)
    n = len(img)
    active = np.zeros(2, dtype=np.uint64)
    for s in range(len(sets)):
        active[0] |= sets[s, 0]
        active[1] |= sets[s, 1]
    occupied = np.zeros(2, dtype=np.uint64)
    for i in range(n):
        if _bit(active, i):
            occupied[0] |= img[i, 0]
            occupied[1] |= img[i, 1]
    visible = _weight(occupied[0]) + _weight(occupied[1])
    if visible > 16:
        return None
    coords = np.zeros(n, dtype=np.uint64)
    pivots = np.zeros((2, 64), dtype=np.uint64)
    ranks = np.zeros(2, dtype=np.int64)
    extra = np.uint64(0)
    for i in range(n):
        if not _bit(active, i):
            continue
        compact = np.uint64(0)
        bit = one
        for w in range(2):
            mask = occupied[w]
            while mask:
                if img[i, w] & (mask & (~mask + one)):
                    compact |= bit
                bit <<= one
                mask &= mask - one
        g = gauge[i, 0]
        if g >> np.uint64(32):
            return None
        coords[i] = compact
        for t in range(2):
            x = g if t == 0 else compact | (g << np.uint64(16))
            while x:
                j = _low_bit(x)
                if not pivots[t, j]:
                    pivots[t, j] = x
                    ranks[t] += 1
                    if t == 1 and j >= 16:
                        extra |= one << np.uint64(j - 16)
                    break
                x ^= pivots[t, j]
    width = visible + _weight(extra)
    if ranks[0] != ranks[1] or width > 16:
        return None

    # Four packed 16-bit Gram rows per word. The transpose is used to
    # evaluate half weights on dependencies, including the hidden coordinates.
    outer = np.zeros((n, 4), dtype=np.uint64)
    cols = np.zeros((16, 2), dtype=np.uint64)
    expand = np.zeros((2, 256, 2), dtype=np.uint64)
    j = 0
    for w in range(2):
        x = occupied[w]
        while x:
            bit = x & (~x + one)
            for v in range(256):
                if v & (1 << (j & 7)):
                    expand[j >> 3, v, w] |= bit
            j += 1
            x &= x - one
    for i in range(n):
        if not _bit(active, i):
            continue
        a = coords[i]
        j = visible
        x = extra
        while x:
            if gauge[i, 0] & (x & (~x + one)):
                a |= one << np.uint64(j)
            j += 1
            x &= x - one
        x = a
        while x:
            j = _low_bit(x)
            cols[j, i >> 6] |= one << np.uint64(i & 63)
            outer[i, j >> 2] |= a << np.uint64(16 * (j & 3))
            x &= x - one
    return visible, width, outer, cols, expand


@_kernel
def _readout_laws(sets, visible, width, outer, cols, expand):
    """For compact columns K on the odd axes, eliminate G = K.T K once.

    The coin space is the row space of G projected onto its readout prefix.
    Symmetry makes the earliest independent input rows exactly the pivot
    columns. Hence setting their offset bits to zero gives the reduced
    representative. Dependencies z give the radical vectors K z and determine
    the remaining bits by offset.z = weight(K z)/2 mod 2.
    """
    one = np.uint64(1)
    low = (one << np.uint64(visible)) - one
    offsets = np.empty((len(sets), 2), dtype=np.uint64)
    ptr = np.zeros(len(sets) + 1, dtype=np.int64)
    coins = np.empty((len(sets) * visible, 2), dtype=np.uint64)
    gram = np.empty(4, dtype=np.uint64)
    basis = np.empty(16, dtype=np.uint64)
    images = np.empty((16, 2), dtype=np.uint64)
    count = 0
    for s in range(len(sets)):
        lo, hi = sets[s, 0], sets[s, 1]
        a = b = c = d = np.uint64(0)
        for w in range(2):
            x = sets[s, w]
            while x:
                i = 64 * w + _low_bit(x)
                a ^= outer[i, 0]
                b ^= outer[i, 1]
                c ^= outer[i, 2]
                d ^= outer[i, 3]
                x &= x - one
        gram[0], gram[1], gram[2], gram[3] = a, b, c, d
        used = np.uint64(0)
        offset = np.uint64(0)
        for i in range(width):
            v = (gram[i >> 2] >> np.uint64(16 * (i & 3))) & np.uint64(65535)
            u0, u1 = cols[i, 0], cols[i, 1]
            while v and (v & (~v + one) & used):
                p = _low_bit(v)
                v ^= basis[p]
                u0 ^= images[p, 0]
                u1 ^= images[p, 1]
            if v:
                p = _low_bit(v)
                basis[p] = v
                images[p, 0], images[p, 1] = u0, u1
                used |= one << np.uint64(p)
            elif (_weight(u0 & lo) + _weight(u1 & hi)) & 2:
                # The eliminated relation has this coordinate plus only earlier
                # independent inputs, whose offset bits we chose to be zero.
                offset |= one << np.uint64(i)
        x = used
        while x:
            p = _low_bit(x)
            x &= x - one
            v = basis[p]
            while v & x:
                v ^= basis[_low_bit(v & x)]
            basis[p] = v
        # Dropping trailing gauge coordinates preserves all visible RREF pivots.
        for w in range(2):
            offsets[s, w] = expand[0, offset & np.uint64(255), w] ^ expand[1, offset >> np.uint64(8), w]
        x = used & low
        while x:
            row = basis[_low_bit(x)]
            for w in range(2):
                coins[count, w] = expand[0, row & np.uint64(255), w] ^ expand[1, row >> np.uint64(8), w]
            count += 1
            x &= x - one
        ptr[s + 1] = count
    return offsets, ptr, coins[:count]


@_kernel(nogil=True)
def block_laws(shot_ptr, shot_lines, t_ptr, t_idx, e_ptr, e_axis, e_val, x_ptr, x_axis, img, gauge, sign,
               cache=None, masks=None, odd_sets=None):
    """
    The law of the fired lines of each shot, as `XdemModel._law_bits` computes it.

    Args:
        shot_ptr, shot_lines: The lines of each shot, in increasing order, as CSR.
        t_ptr, t_idx: The targets of each line, as CSR.
        e_ptr, e_axis, e_val: The non-zero exponents E = rot + late mod 4 of each line, as CSR.
        x_ptr, x_axis: The axes of the field `x` of each line, as CSR.
        img (uint64[A, W]): The readout bits of each axis. gauge (uint64[A, G]): its gauge bits.
        sign (int64[A]): The sign bit of each axis.
        cache: Optional worker-local rows: two exact odd-ID words, two half-weight image
            words, packed rank/pivots and up to eight two-word basis rows.
        masks: Optional shared output and axis masks from `line_masks`.
        odd_sets: Instead of CSR, solve these distinct two-word sets with zero initial shift.

    Returns:
        tuple: (offsets uint64[m, W], coin_ptr int64[m + 1], coins uint64[c, W]): the offset of each
            shot, reduced by its coins, and its coins in reduced row echelon form, sorted by pivot.
    """
    m = len(odd_sets) if odd_sets is not None else shot_ptr.shape[0] - 1
    n_axes, words = img.shape
    if odd_sets is not None and words == 2 and n_axes <= 128 and gauge.shape[1] == 1:
        coords = _readout_coordinates(odd_sets, img, gauge)
        if coords is not None:
            return _readout_laws(odd_sets, *coords)
    offsets = np.zeros((m, words), dtype=np.uint64)
    coin_ptr = np.zeros(m + 1, dtype=np.int64)
    # A cache hit that runs out of room must repeat the solve. Reserve
    # several short basis rows per shot in masked batches, then grow as needed.
    cap = max(16, 4 * m) if masks is not None or odd_sets is not None else 16
    coins = np.empty((cap, words), dtype=np.uint64)
    eta = np.zeros(n_axes, dtype=np.int64)
    tau = np.zeros(n_axes, dtype=np.bool_)
    touched = np.empty(n_axes, dtype=np.int64)
    in_touched = np.zeros(n_axes, dtype=np.bool_)
    flipped = np.empty(n_axes, dtype=np.int64)
    in_flipped = np.zeros(n_axes, dtype=np.bool_)
    gw = gauge.shape[1]
    odd = np.empty(n_axes, dtype=np.int64)
    rows = np.zeros((gw * 64, words), dtype=np.uint64)
    active = np.zeros(gw, dtype=np.uint64)
    basis = np.empty(gw * 64, dtype=np.int64)
    pivots = np.empty(gw * 64, dtype=np.int64)
    pivot_row = np.empty(128, dtype=np.int64)
    word = np.zeros((6, 64), dtype=np.uint64)
    short_y = np.empty(1, dtype=np.uint64)
    seen = np.full(256, -1, dtype=np.int64)
    use_cache = (cache is not None and cache.shape == (_ODD_SLOTS, _ODD_WIDTH)
                 and n_axes <= 128 and words <= 2 and gw == 1)
    correction = np.empty(2, dtype=np.uint64)
    for s in range(m):
        F = offsets[s]
        other = -1 if odd_sets is not None else _previous_shot(s, shot_ptr, shot_lines, seen)
        if other >= 0:
            first = coin_ptr[other]
            size = coin_ptr[other + 1] - first
            start = coin_ptr[s]
            # Reuse the law, never the drawn coins. Let the ordinary path grow the workspace.
            if start + size <= cap:
                for w in range(words):
                    F[w] = offsets[other, w]
                for j in range(size):
                    for w in range(words):
                        coins[start + j, w] = coins[first + j, w]
                coin_ptr[s + 1] = start + size
                continue
        if odd_sets is not None:
            lo, hi = odd_sets[s, 0], odd_sets[s, 1]
            n_odd = _weight(lo) + _weight(hi)
        elif masks is not None:
            lo, hi = _compose_masks(F, shot_lines, shot_ptr[s], shot_ptr[s + 1], masks, img)
            n_odd = _weight(lo) + _weight(hi)
        else:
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
            for i in range(n_flipped):
                a = flipped[i]
                tau[a] = False
                in_flipped[a] = False
            lo = hi = np.uint64(0)
            n_odd = 0
            for i in range(n_touched):
                a = touched[i]
                e = eta[a]
                eta[a] = 0
                in_touched[a] = False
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
                    _xor_image(F, img, a)
                else:
                    if (((-e) % 4 >> 1) + sign[a]) & 1:
                        _xor_image(F, img, a)
                    odd[n_odd] = a
                    n_odd += 1
                    if use_cache:
                        bit = np.uint64(1) << np.uint64(a & 63)
                        if a < 64:
                            lo |= bit
                        else:
                            hi |= bit
        if n_odd:
            slot = -1
            if cache is not None and use_cache and n_odd <= 64:
                slot = _odd_slot(lo, hi)
                if cache[slot, 0] == lo and cache[slot, 1] == hi:
                    meta = cache[slot, 4]
                    k = np.int64(meta & np.uint64(255))
                    start = coin_ptr[s]
                    if start + k <= cap:
                        for w in range(words):
                            F[w] ^= cache[slot, 2 + w]
                        for j in range(k):
                            p = 5 + 2 * j
                            pivot = np.int64((meta >> np.uint64(8 + 7 * j)) & np.uint64(127))
                            reduce_f = _bit(F, pivot)
                            for w in range(words):
                                v_word = cache[slot, p + w]
                                coins[start + j, w] = v_word
                                if reduce_f:
                                    F[w] ^= v_word
                        coin_ptr[s + 1] = start + k
                        continue
            if masks is not None or odd_sets is not None:
                # Enumerate in axis order only on a cache miss.
                j = 0
                for w in range(2):
                    bits = lo if w == 0 else hi
                    while bits:
                        odd[j] = 64 * w + _low_bit(bits)
                        j += 1
                        bits &= bits - np.uint64(1)
            elif n_odd > 16:
                odd[:n_odd].sort()
            else:
                # Avoid allocating sort workspace for small, often sorted lists.
                for i in range(1, n_odd):
                    a = odd[i]
                    j = i
                    while j and odd[j - 1] > a:
                        odd[j] = odd[j - 1]
                        j -= 1
                    odd[j] = a
            short = gw == 1 and n_odd <= 64
            # coins: per gauge column k, the sum of img over the odd axes with kappa_ak = 1
            if short and words == 2:
                # Hoist the axis data out of the set-bit loop. Accumulate both
                # readout words and the two solver columns in the same pass.
                used = np.uint64(0)
                for i in range(n_odd):
                    a = odd[i]
                    x = g = gauge[a, 0]
                    used |= g
                    v0, v1 = img[a, 0], img[a, 1]
                    bit = np.uint64(1) << np.uint64(i)
                    while x:
                        k = _low_bit(x)
                        rows[k, 0] ^= v0
                        rows[k, 1] ^= v1
                        word[0, k] ^= g
                        word[1, k] |= bit
                        x &= x - np.uint64(1)
                active[0] = used
            else:
                for i in range(n_odd):
                    a = odd[i]
                    for w in range(gw):
                        x = gauge[a, w]
                        active[w] |= x
                        while x:
                            k = w * 64 + _low_bit(x)
                            _xor_image(rows[k], img, a)
                            if short:
                                # Accumulate kappa.T kappa and kappa by column.
                                word[0, k] ^= gauge[a, 0]
                                word[1, k] |= np.uint64(1) << np.uint64(i)
                            x &= x - np.uint64(1)
            if short:
                short_y[0] = _gauge_half_weight(word, active[0])
                y = short_y
            else:
                kappa = np.empty((n_odd, gw), dtype=np.uint64)
                for i in range(n_odd):
                    kappa[i] = gauge[odd[i]]
                y = _half_weight(kappa, n_odd)
            # Reduce in place. Keep only row indices in pivot order; dependent rows
            # are already zero and the independent ones are cleared as we emit them.
            k = 0
            used0 = used1 = np.uint64(0)
            for group in range(gw):
                x = active[group]
                active[group] = np.uint64(0)
                while x:
                    r = group * 64 + _low_bit(x)
                    x &= x - np.uint64(1)
                    if words == 2:
                        # Each prior pivot occurs in exactly one row. Visit only
                        # the pivots present in the input, keeping both words local.
                        a0, a1 = rows[r, 0], rows[r, 1]
                        while a0 & used0:
                            b = pivot_row[_low_bit(a0 & used0)]
                            a0 ^= rows[b, 0]
                            a1 ^= rows[b, 1]
                        while a1 & used1:
                            b = pivot_row[64 + _low_bit(a1 & used1)]
                            a1 ^= rows[b, 1]
                        rows[r, 0], rows[r, 1] = a0, a1
                        if a0:
                            low = _low_bit(a0)
                            used0 |= np.uint64(1) << np.uint64(low)
                        elif a1:
                            low = 64 + _low_bit(a1)
                            used1 |= np.uint64(1) << np.uint64(low - 64)
                        else:
                            continue
                        pivot_row[low] = r
                        mask = np.uint64(1) << np.uint64(low & 63)
                        for j in range(k):
                            b = basis[j]
                            if rows[b, low >> 6] & mask:
                                rows[b, 0] ^= a0
                                rows[b, 1] ^= a1
                    else:
                        v = rows[r]
                        for j in range(k):
                            if _bit(v, pivots[j]):
                                for w in range(words):
                                    v[w] ^= rows[basis[j], w]
                        low = _lowest(v)
                        if low < 0:
                            continue
                        for j in range(k):
                            if _bit(rows[basis[j]], low):
                                for w in range(words):
                                    rows[basis[j], w] ^= v[w]
                    pos = k
                    while pos and pivots[pos - 1] > low:
                        pivots[pos] = pivots[pos - 1]
                        basis[pos] = basis[pos - 1]
                        pos -= 1
                    pivots[pos] = low
                    basis[pos] = r
                    k += 1
            if cache is not None and slot >= 0 and k <= _MAX_CACHED_RANK:
                correction[0] = correction[1] = 0
                bits = y[0]
                while bits:
                    _xor_image(correction, img, odd[_low_bit(bits)])
                    bits &= bits - np.uint64(1)
                cache[slot, 0] = lo
                cache[slot, 1] = hi
                for w in range(words):
                    cache[slot, 2 + w] = correction[w]
                    F[w] ^= correction[w]
                meta = np.uint64(k)
                for j in range(k):
                    p = 5 + 2 * j
                    meta |= np.uint64(pivots[j]) << np.uint64(8 + 7 * j)
                    for w in range(words):
                        cache[slot, p + w] = rows[basis[j], w]
                cache[slot, 4] = meta
            else:
                for i in range(n_odd):
                    if _bit(y, i):
                        _xor_image(F, img, odd[i])
            start = coin_ptr[s]
            while start + k > cap:
                cap *= 2
                grown = np.empty((cap, words), dtype=np.uint64)
                grown[:start] = coins[:start]
                coins = grown
            for j in range(k):
                r = basis[j]
                reduce_f = _bit(F, pivots[j])
                for w in range(words):
                    if reduce_f:
                        F[w] ^= rows[r, w]
                    coins[start + j, w] = rows[r, w]
                    rows[r, w] = 0
            coin_ptr[s + 1] = start + k
        else:
            coin_ptr[s + 1] = coin_ptr[s]
    return offsets, coin_ptr, coins[:coin_ptr[m]].copy()


@_kernel(nogil=True)
def apply_coins(offsets, coin_ptr, coins, pool):
    """Each offset plus the coins whose bits of `pool` are 1, the bits taken in shot order, then coin order."""
    words = offsets.shape[1]
    if 0 < words <= 2:
        # Accumulate short rows in registers, masking instead of branching on each random bit.
        out = np.empty(offsets.shape, dtype=offsets.dtype)
        for s in range(offsets.shape[0]):
            lo = offsets[s, 0]
            hi = offsets[s, 1] if words == 2 else np.uint64(0)
            for c in range(coin_ptr[s], coin_ptr[s + 1]):
                mask = ~np.uint64(0) if pool[c] else np.uint64(0)
                lo ^= coins[c, 0] & mask
                if words == 2:
                    hi ^= coins[c, 1] & mask
            out[s, 0] = lo
            if words == 2:
                out[s, 1] = hi
        return out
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
