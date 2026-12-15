# fuzz-dem: differential fuzz of sdim._class_math (correctly rounded binary64 log1p / log / one_minus_exp on
# the class-split domains) against mpmath at 320 bits rounded once to binary64.
#   python -P benchmarks/compat/fuzz_dem/classmath_fuzz.py SECONDS SEED [libm]   (needs mpmath; any sdim >= b12a)
# `libm` is the negative control: the C library's log1p / log / -expm1(-x), which are not correctly rounded.
import math, random, struct, sys, time
import mpmath
from sdim import _class_math as cm

mpmath.mp.prec = 320
secs, seed = float(sys.argv[1]), int(sys.argv[2])
rng = random.Random(seed)
b2f = lambda b: struct.unpack("<d", struct.pack("<Q", b))[0]  # noqa: E731
f2b = lambda f: struct.unpack("<Q", struct.pack("<d", f))[0]  # noqa: E731


def ref(op, x):
    m = mpmath.mpf(x)
    v = mpmath.log1p(m) if op == "log1p" else mpmath.log(m) if op == "log" else -mpmath.expm1(-m)
    f = float(v)  # nearest binary64 of the 320-bit value
    lo, hi = math.nextafter(f, -math.inf), math.nextafter(f, math.inf)
    for g in (lo, hi):  # tie guard: v within 2**-250 relative of a midpoint -> undecidable here
        mid = (mpmath.mpf(f) + mpmath.mpf(g)) / 2
        if mid != 0 and abs(v - mid) <= abs(mid) * mpmath.mpf(2) ** -250:
            return None
    return f


def draw(op):
    k = rng.random()
    if op == "log1p":  # -1/2 <= x <= 0
        if k < 0.4: x = -b2f(rng.randrange(0, f2b(0.5) + 1))
        elif k < 0.6: x = -rng.uniform(0, 0.5)
        elif k < 0.8: x = -(2.0 ** rng.uniform(-60, -1))
        elif k < 0.9: x = -b2f(f2b(2.0 ** -54) + rng.randrange(-4096, 4097))
        else: x = -b2f(f2b(0.5) - rng.randrange(0, 1 << 20))
        return max(-0.5, min(0.0, x))
    if op == "log":  # 0 < x <= 1/2
        if k < 0.5: x = b2f(rng.randrange(1, f2b(0.5) + 1))
        elif k < 0.7: x = rng.uniform(0, 0.5)
        elif k < 0.85: x = b2f(max(1, f2b(2.0 ** rng.randrange(-1074, -1)) + rng.randrange(-64, 65)))
        else: x = b2f(f2b(0.5) - rng.randrange(0, 1 << 20))
        return x if 0 < x <= 0.5 else 0.25
    # one_minus_exp: rate >= 0
    if k < 0.35: x = b2f(rng.randrange(0, f2b(40.0)))
    elif k < 0.55: x = rng.uniform(0, 3)
    elif k < 0.7: x = 2.0 ** rng.uniform(-60, 5.3)
    elif k < 0.8: x = b2f(f2b(2.0 ** -54) + rng.randrange(-4096, 4097))
    elif k < 0.9: x = b2f(f2b(2.0 ** rng.randrange(-3, 6)) + rng.randrange(-4096, 4097))
    else: x = b2f(f2b(38.0) + rng.randrange(-1 << 20, 1 << 20))
    return abs(x)


fns = {"log1p": cm.log1p, "log": cm.log, "one_minus_exp": cm.one_minus_exp}
if sys.argv[3:] == ["libm"]:
    fns = {"log1p": math.log1p, "log": math.log, "one_minus_exp": lambda r: -math.expm1(-r)}
n = {k: 0 for k in fns}; bad = {k: 0 for k in fns}; undec = {k: 0 for k in fns}; slow = {k: 0.0 for k in fns}
t_end = time.time() + secs
while time.time() < t_end:
    for op, fn in fns.items():
        x = draw(op)
        t = time.perf_counter(); got = fn(x); dt = time.perf_counter() - t
        slow[op] = max(slow[op], dt)
        want = ref(op, x)
        n[op] += 1
        if want is None:
            undec[op] += 1
        elif got != want and not (got == 0 == want):
            bad[op] += 1
            if bad[op] <= 5:
                print(f"MISMATCH {op}({x!r} = {x.hex()}): got {got!r} want {want!r}", flush=True)
for op in fns:
    print(f"{op:14s} n={n[op]:,} mismatches={bad[op]} undecidable={undec[op]} slowest_call={slow[op]*1e3:.2f} ms")
