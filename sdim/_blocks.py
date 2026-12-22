"""
The blocks of the DEM sampler's chain stream (`sdim.dem_chain`): block 0 holds shot 0, block b in
1 .. 8 holds the 2**(b - 1) shots from 2**(b - 1), and block b >= 9 the 256 shots from 256 (b - 8).
A module of its own, so that sdim.dem reads the block sizes without importing the walk.
"""

from __future__ import annotations

# The shots of a whole block, and its log2.
BLOCK = 256
BLOCK_SHIFT = 8
# The blocks before the first whole one (block b < 9 holds 2**(b - 1) shots, block 0 one).
SMALL_BLOCKS = 9


def block_shift(b: int) -> int:
    """log2 of the number of shots of block b of a stream."""
    return 0 if b <= 0 else min(b - 1, BLOCK_SHIFT)


def block_start(b: int) -> int:
    """The first shot of block b of a stream (the shots of the blocks before it)."""
    if b <= 0:
        return 0
    return 1 << (b - 1) if b < SMALL_BLOCKS else (b - SMALL_BLOCKS + 1) << BLOCK_SHIFT


def block_rows(b: int) -> int:
    """The number of shots of block b of a stream."""
    return 1 << block_shift(b)


def blocks_for(first: int, shots: int) -> int:
    """The number of blocks from block `first` on that hold the next `shots` shots (the last one may hold more)."""
    if shots <= 0:
        return 0
    if first >= SMALL_BLOCKS:
        return (shots + BLOCK - 1) >> BLOCK_SHIFT
    at = block_start(first) + shots
    # The block holding shot at - 1 is the last one.
    last = at - 1
    b = 0 if last == 0 else (last.bit_length() if last < BLOCK else (last >> BLOCK_SHIFT) + SMALL_BLOCKS - 1)
    return b + 1 - first


def whole_rows(first: int, shots: int) -> int:
    """The shots of the most whole blocks from block `first` on that `shots` shots hold."""
    if first >= SMALL_BLOCKS:
        return shots >> BLOCK_SHIFT << BLOCK_SHIFT
    n = blocks_for(first, shots)
    if n and block_start(first + n) - block_start(first) > shots:
        n -= 1
    return block_start(first + n) - block_start(first)
