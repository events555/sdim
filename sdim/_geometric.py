"""
Geometric skips that do not depend on the platform's math library.

The samplers jump from one firing to the next by a geometric skip, floor(ln(u) / ln(1 - p)) for a
uniform u in (0, 1].  sdim draws it as floor(fl(fl(ln u) / lk)) with lk = fl(ln(1 - p)), where each
logarithm is the *correctly rounded* one (the binary64 number nearest the real logarithm).  glibc's
`log` returns that number for almost every input, so the skips are those sdim drew with glibc on
Linux.  But the C library's log is not the same everywhere: glibc's FMA and non-FMA builds, other
C libraries and NumPy's SIMD logarithm (which sdim's kernels ran without the JIT) differ in the last
bit for some inputs, and a skip whose quotient lies near an integer then changes, and with it every
later draw.  Here no step calls the platform's log:

* lk is rounded correctly once per probability, by `log_keep` (`sdim._class_math`: integer
  arithmetic, with `decimal` for the rare close cases).

* A skip is decided by `_skip`.  It computes ln(u) with `_ln_fast`, sdim.dem_fast's logarithm
  (a table of 256 logarithms and a polynomial of degree 5), within 4e-16 * max(1, |ln u|), and
  the quotient x = ln(u) * (1 / lk).  The correctly rounded quotient is within
  delta = 2**-47 * (x + |1 / lk|) of x (with a margin of 8 over the error of the steps).  When no
  integer is within delta of x, the floor of x is the skip; when x - delta is already past the
  caller's limit, the skip only needs to be past it.  Otherwise (with probability about 2 * delta
  per draw, below 1e-11 for p > 1e-4) `_skip_exact` computes ln(u) as a double-double within
  2**-95 * |ln u|, rounds it to the nearest binary64 number and divides by lk.

Every step is an IEEE addition, subtraction, multiplication or division of binary64 numbers, or an
integer operation, in a fixed order, so numba (which emits no fused multiply-adds without fastmath)
and plain Python give the same bits on every platform.  The double-double rounds to the correctly
rounded logarithm unless ln(u) lies within 2**-95 * |ln u| of a midpoint of two binary64 numbers
(no u is known to, and the chance is below 2**-40 per exact step), and even then the skip changes
only when the two candidates give different floors.
"""

from __future__ import annotations

import math

import numpy as np

from . import _class_math
from ._lazy_jit import _kernel
from .dem_fast import _INV_C, _LN2, _LN_C, _clz64

# ln(1 + (2 i + 1) / 512) - _LN_C[i], rounded: the low parts of the double-double logarithms of the
# centres of the intervals of _ln_fast (computed with `decimal` at 60 digits).
_LN_C_LO = np.array([float.fromhex(h) for h in (
    "0x1.e29e3a153e3b2p-64", "-0x1.61e96e2fc5d90p-62", "-0x1.ff29a11443a06p-65", "-0x1.f6842688f499ap-62",
    "-0x1.d41fe63d2dbf9p-61", "-0x1.b10b6c3ec21b4p-60", "0x1.3409c1df8167fp-60", "-0x1.d34e608cbdaabp-62",
    "0x1.da43f761f4dc4p-59", "0x1.8856e9c01e6ddp-61", "0x1.e295bf491ccc5p-59", "0x1.f3e7e4ed6b2d6p-60",
    "-0x1.d09a5634943dbp-61", "-0x1.28100a49366b4p-62", "-0x1.9b2a03e3be3a7p-60", "-0x1.19918a7a17dc1p-59",
    "0x1.ba13162a9c446p-60", "0x1.7256ea8988a68p-61", "0x1.3d7a7a2605718p-58", "-0x1.d359a8fde8adep-60",
    "-0x1.594aca31297a3p-61", "0x1.ecf768c1dd57bp-61", "0x1.3d5c8aaea76d2p-58", "-0x1.b692c214ddbecp-58",
    "0x1.0ff28ef6a592fp-58", "0x1.96dcb441b9227p-59", "-0x1.e463f9e4dd920p-59", "0x1.76df97bcb177fp-60",
    "0x1.160c7c252f298p-58", "-0x1.e2db7c7d5a130p-58", "0x1.36d4375d0c271p-58", "0x1.e15ab8607d2acp-58",
    "0x1.d227143a5a998p-58", "-0x1.87e897ed01783p-59", "-0x1.f4b9c01cb92c6p-59", "0x1.f51d505cb0b76p-58",
    "0x1.8f798d39f1b7dp-58", "-0x1.4bdb0dc8fdffap-63", "-0x1.4e47b44db8540p-57", "-0x1.eac3a26edd19cp-58",
    "-0x1.e3235fe23f016p-57", "0x1.9945fce5491eap-57", "-0x1.220a8abf098f4p-60", "-0x1.1c207e127261bp-59",
    "0x1.29391fb1b4b22p-57", "0x1.a0a02a1b24794p-61", "-0x1.ac8966e060839p-58", "0x1.adccb73379cc5p-58",
    "-0x1.3f547e9c51633p-57", "-0x1.eedcbac2a7f18p-62", "0x1.93daa56fbafd6p-58", "0x1.240d1e78f44cep-57",
    "-0x1.83e270efcc373p-58", "0x1.5482c750b9638p-58", "0x1.f2102dd7c92ecp-58", "0x1.aaf77bfd17182p-58",
    "-0x1.2a6c8af000189p-58", "-0x1.6f67f39bff3a5p-58", "-0x1.b9af132a24e39p-59", "-0x1.ea72be27390f0p-57",
    "-0x1.1520da0151cf7p-57", "-0x1.999bd0ee3fe88p-57", "-0x1.56b83c874aaf4p-57", "-0x1.62134bab038d8p-57",
    "0x1.039a653793a85p-57", "-0x1.c04a2aa97ac8ep-58", "-0x1.7f0d931e0e2cap-60", "0x1.05616f20722e7p-57",
    "-0x1.a5e78f4c50659p-58", "-0x1.4cc3f7293285cp-59", "0x1.61d7d037c1899p-57", "0x1.4ad6c8812d31ap-63",
    "0x1.6e32d5e8c707fp-57", "0x1.e89cf835c2780p-57", "-0x1.9af348dab5c3cp-58", "0x1.d40c5a328e6c6p-60",
    "-0x1.a667446409480p-57", "0x1.c56bd2abfe82ap-56", "0x1.dc0cc6917022bp-63", "0x1.66880da1b13e4p-58",
    "0x1.7458b5d97ba9dp-56", "-0x1.466dc55e2d052p-56", "0x1.e55361a93fe61p-57", "-0x1.8745d6af3c50bp-56",
    "-0x1.9bae06a5c872dp-65", "0x1.e3ec2ac9676b8p-57", "0x1.02b831548f4a6p-58", "0x1.87dc220d4d94cp-58",
    "-0x1.52e91406a8a04p-57", "0x1.7dc2a3e08aa16p-56", "0x1.0d8af2d5b0557p-59", "-0x1.3e8cc159afd10p-56",
    "0x1.2da3c6449a7d0p-58", "-0x1.4313e09807affp-58", "0x1.6fec1bc0376f6p-56", "-0x1.d70c8309edcfcp-56",
    "0x1.37e191a12fb48p-58", "0x1.cb140cabb6bdbp-56", "0x1.267fd06868642p-57", "-0x1.91e2df36b99dep-58",
    "0x1.dbec98a8071bdp-59", "-0x1.91de37d2989eep-56", "0x1.f30a795214b66p-57", "0x1.17078c05bf27dp-56",
    "-0x1.738446382fc51p-59", "0x1.f2a42f012c6e2p-56", "-0x1.fd85fe2820ce4p-56", "-0x1.6e48461de6e7ap-56",
    "0x1.bdbf97ffa5fbep-56", "0x1.a1718922cb960p-56", "0x1.63f7c20dd8efcp-59", "-0x1.56a11bc13b2b0p-58",
    "0x1.748662fc416f9p-60", "0x1.f35e3fd90208bp-59", "0x1.f5a893f9fecddp-58", "-0x1.8f8f27d8e90e9p-61",
    "-0x1.80c911baecf07p-59", "-0x1.308b32ff78826p-57", "-0x1.49aa64bf702e6p-56", "-0x1.620cdb09632dcp-60",
    "-0x1.71606bb50af49p-58", "-0x1.61ec4c14526a6p-56", "-0x1.867169d3f3f53p-56", "-0x1.79388fab22c12p-56",
    "0x1.f878088718eabp-58", "0x1.95c272a317184p-59", "0x1.cbd273d9fdcebp-58", "-0x1.9035c1ed94976p-56",
    "0x1.8847a1dd2d8acp-59", "0x1.cd2a793471dbbp-56", "0x1.41e28f0b5afbcp-58", "0x1.e22f0903864a9p-58",
    "-0x1.598127c837f68p-56", "0x1.5724a1d8fad7ep-57", "0x1.5939bf09692c7p-56", "0x1.06a75f35b232cp-56",
    "0x1.8ab9d39edb329p-56", "-0x1.0cafe295ea7d7p-57", "0x1.c9cf4f479324cp-56", "0x1.6a2a76d475b21p-58",
    "0x1.32e6254debd1ap-56", "-0x1.4f02cabff70cep-58", "0x1.e615815805b57p-60", "-0x1.f8a53943079a1p-56",
    "-0x1.eef0827cdf55ap-56", "0x1.82b99fa69cee5p-57", "-0x1.f09234f627969p-56", "0x1.898e52da61193p-56",
    "-0x1.d5ada35481ab5p-56", "0x1.c8ceac2a0ca8ap-58", "0x1.a79830e5d1ffep-57", "-0x1.c1498cd5f8145p-63",
    "-0x1.fe651781dd9d5p-56", "0x1.f5eb00806b197p-57", "-0x1.d2180135bc9eap-57", "-0x1.17a84fdeedcf6p-58",
    "-0x1.3c2a607f4211fp-56", "0x1.3a8c72437300dp-57", "0x1.427800800e76ep-56", "0x1.a535401c0bb6cp-62",
    "0x1.63ba1b645dae1p-56", "-0x1.14d734539cd06p-58", "-0x1.068dc0c296d8cp-57", "-0x1.31d4ac924a114p-56",
    "0x1.3e3c99aef9a6ap-58", "0x1.3c7ada895ff22p-58", "-0x1.71342bda3239ap-57", "-0x1.ea059e632f811p-55",
    "-0x1.ac9c832f39cdfp-55", "0x1.0b94ea31ef3dbp-56", "-0x1.4aa91ca93bbdap-55", "0x1.a63bf8a3ac80bp-57",
    "0x1.bddaed102795ap-55", "0x1.9fd455d3580dbp-59", "-0x1.6b7129e8e65d6p-55", "-0x1.2109a6edf5fedp-58",
    "-0x1.4e9eb28262d05p-56", "-0x1.d3a900b4d4138p-56", "-0x1.68d54bbb0dd12p-58", "0x1.e119102a87320p-57",
    "-0x1.f07a1c15b0b63p-55", "0x1.263dfd1adc8c5p-55", "0x1.6ff450ac429f5p-55", "0x1.383c7f9721f30p-57",
    "-0x1.3b9f213c70c9dp-55", "-0x1.84577d407552dp-56", "-0x1.3a81ea9a3e0a7p-56", "-0x1.df03893447eebp-55",
    "0x1.e5249a3d4c954p-55", "-0x1.1bfe8190b7888p-55", "0x1.33c2130c27995p-55", "-0x1.aaa4ba4cf1cfep-55",
    "0x1.b005c91d2e607p-55", "-0x1.3a5f192b3f357p-56", "0x1.65a1afa4aeb59p-56", "0x1.3f9321dfec1e0p-55",
    "0x1.6092cc87e069cp-60", "-0x1.73a2437885c68p-56", "0x1.b8b2d597c8d10p-55", "0x1.f816249c1906ap-57",
    "-0x1.1c046941a29c0p-57", "0x1.8899fca1425e8p-56", "0x1.3359950576f25p-57", "-0x1.56006b586d0e9p-55",
    "0x1.5e41344f1bcdep-56", "-0x1.cd821f1117518p-56", "-0x1.5bae735118099p-55", "-0x1.440f7521958a2p-55",
    "0x1.48a917af6d3e8p-56", "0x1.c3e37abfb47acp-56", "0x1.1f8b734c91c5dp-56", "0x1.f4e00755a99b6p-58",
    "0x1.e218e9476129dp-55", "-0x1.8976b12e410e5p-56", "-0x1.e46a43a33ff37p-55", "-0x1.c731075e961a7p-58",
    "0x1.50a957938c19ap-56", "0x1.74ba5183dc051p-55", "-0x1.32af872399036p-55", "0x1.4fdc6975181c9p-57",
    "0x1.b245a1411d419p-59", "-0x1.790f9410fbf42p-56", "0x1.10eac4149d25fp-56", "0x1.6be294a36e78bp-55",
    "-0x1.6226ac611e6a5p-55", "0x1.729ce711aad7dp-58", "-0x1.fbe0da72ef967p-55", "0x1.047a06b7b7394p-55",
    "0x1.46402f53415c9p-55", "0x1.9b798a2f04e07p-55", "0x1.588a5b98094dcp-56", "-0x1.8b98fa670a3fbp-58",
    "-0x1.258de71a462ffp-57", "-0x1.e4ad1d9df4627p-56", "-0x1.137b0993e11c5p-55", "0x1.2a22c0d3a8dcep-55",
    "0x1.7d14eaf813776p-57", "0x1.7287c0ad0285fp-55", "-0x1.8de1d5230047fp-55", "-0x1.8d05830ea2cf0p-55",
    "-0x1.e064d52029c26p-55", "0x1.271ab56bd0693p-56", "0x1.3addbe1cefecdp-59", "-0x1.d997c4a22e891p-55",
    "-0x1.7d638d706fc01p-55", "0x1.fb81dee9b9b97p-58", "0x1.46405f689a25ep-56", "-0x1.1d1a787ffd3eep-55",
    "0x1.a36deedd8fa66p-59", "-0x1.4bf4578bfaf52p-55", "0x1.d569b93d169fep-57", "-0x1.b337709b33d7cp-55",
    "0x1.006e1e1c7c287p-55", "0x1.c7a910f9cbd0dp-55", "0x1.d43f4816c8ee0p-55", "-0x1.e40dee0981e4cp-58",
)])
# ln 2 - _LN2, rounded.
_LN2_LO = float.fromhex("0x1.abc9e3b39803fp-56")
# Veltkamp's splitting constant 2**27 + 1.
_SPLIT = 134217729.0
# The terms of the series of ln(1 + t) for |t| <= 1/512, and 1 / k as double-doubles.
_TERMS = 12
_INV_K_HI = np.array([float.fromhex(h) for h in (
    "0x1.0000000000000p+0", "0x1.0000000000000p-1", "0x1.5555555555555p-2", "0x1.0000000000000p-2",
    "0x1.999999999999ap-3", "0x1.5555555555555p-3", "0x1.2492492492492p-3", "0x1.0000000000000p-3",
    "0x1.c71c71c71c71cp-4", "0x1.999999999999ap-4", "0x1.745d1745d1746p-4", "0x1.5555555555555p-4",
)])
_INV_K_LO = np.array([float.fromhex(h) for h in (
    "0x0.0p+0", "0x0.0p+0", "0x1.5555555555555p-56", "0x0.0p+0",
    "-0x1.999999999999ap-57", "0x1.5555555555555p-57", "0x1.2492492492492p-57", "0x0.0p+0",
    "0x1.c71c71c71c71cp-58", "-0x1.999999999999ap-58", "-0x1.745d1745d1746p-59", "0x1.5555555555555p-58",
)])
# u = n * 2**-54 is 1 for n = 2**54, and within 2**-9 of 1 from _NEAR_ONE on.
_ONE_N = np.uint64(1 << 54)
_NEAR_ONE = np.uint64((1 << 54) - (1 << 45))
# The relative margin of _skip (see the module docstring).
_MARGIN = 2.0 ** -47


def log_keep(p) -> float:
    """
    ln(1 - p) for 0 <= p <= 1, correctly rounded (minus infinity for p = 1).  The same on every
    platform: `math.log1p(-p)` with a correctly rounded log1p.

    Raises:
        ValueError: If p is not in [0, 1].
    """
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"log_keep needs 0 <= p <= 1, not {p!r}")
    if p <= 0.5:
        return _class_math.log1p(-p)
    return log_unit(1.0 - p)  # exact for p >= 1/2 (Sterbenz)


def log_unit(x) -> float:
    """
    ln(x) for 0 <= x <= 1, correctly rounded (minus infinity for x = 0).  The same on every
    platform: `math.log(x)` with a correctly rounded log.

    Raises:
        ValueError: If x is not in [0, 1].
    """
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"log_unit needs 0 <= x <= 1, not {x!r}")
    if x == 0.0:
        return -math.inf
    if x <= 0.5:
        return _class_math.log(x)
    return _class_math.log1p(x - 1.0)  # x - 1 is exact for x >= 1/2 (Sterbenz)


@_kernel(inline="always")
def _ln_fast(n):
    """
    ln(u) for u = n * 2**-54, n a uint64 in [1, 2**54), within 4e-16 * max(1, |ln u|): the steps
    of sdim.dem_fast._log_unit, for any n.  With x the top-aligned n, ln(u) = (9 - clz(n)) ln 2 +
    ln(c_i) + ln(1 + t), c_i the centre of the interval of x / 2**63 that its next 8 bits pick and
    t = (x / 2**63 - c_i) / c_i, |t| < 1 / 513.  x - c_i * 2**63 has at most 45 significant bits,
    so it converts exactly.
    """
    lz = _clz64(n)
    x = n << lz
    i = np.int64((x >> np.uint64(55)) & np.uint64(255))
    centre = np.uint64(0x8000000000000000) + (np.uint64(i) << np.uint64(55)) + np.uint64(0x40000000000000)
    t = np.float64(np.int64(x - centre)) * _INV_C[i]
    t2 = t * t
    lo = t + t2 * -0.5
    hi = 0.3333333333333333 + t * -0.25 + t2 * 0.2
    p = lo + (t2 * t) * hi
    return np.float64(np.int64(9) - np.int64(lz)) * _LN2 + (_LN_C[i] + p)


@_kernel(inline="always")
def _fast_two_sum(a, b):
    """s + e = a + b exactly, s = fl(a + b), for |a| >= |b| or a = 0."""
    s = a + b
    return s, b - (s - a)


@_kernel(inline="always")
def _two_sum(a, b):
    """s + e = a + b exactly, s = fl(a + b) (Knuth)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@_kernel(inline="always")
def _two_prod(a, b):
    """p + e = a * b exactly, p = fl(a * b) (Dekker, without a fused multiply-add)."""
    p = a * b
    c = _SPLIT * a
    ah = c - (c - a)
    al = a - ah
    c = _SPLIT * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@_kernel(inline="always")
def _mul_dd(ah, al, bh, bl):
    """The product of two double-doubles, within about 2**-104 of it, relatively."""
    p, e = _two_prod(ah, bh)
    e += ah * bl + al * bh
    return _fast_two_sum(p, e)


@_kernel(inline="always")
def _add_dd(ah, al, bh, bl):
    """The sum of two double-doubles, within about 2**-104 of the larger, also when they cancel."""
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    e += t
    s, e = _fast_two_sum(s, e)
    e += f
    return _fast_two_sum(s, e)


@_kernel(inline="always")
def _ln1p_dd(th, tl):
    """ln(1 + t) for the double-double t, |t| <= 1/512: its series up to t**12, by Horner's rule."""
    rh = _INV_K_HI[_TERMS - 1]
    rl = _INV_K_LO[_TERMS - 1]
    for k in range(_TERMS - 1, 0, -1):
        mh, ml = _mul_dd(th, tl, rh, rl)
        rh, rl = _add_dd(_INV_K_HI[k - 1], _INV_K_LO[k - 1], -mh, -ml)
    return _mul_dd(th, tl, rh, rl)


@_kernel(inline="always")
def _ln_dd(n):
    """
    ln(u) for u = n * 2**-54, n a uint64 in [1, 2**54), as a double-double within about 2**-97 *
    |ln u|.  Within 2**-9 of 1, from the series of ln(1 - v), v = 1 - u (exact), so that nothing
    cancels; elsewhere |ln u| > 2**-9 and ln(u) = e ln 2 + ln(c_i) + ln(1 + t) as in `_ln_fast`,
    each part as a double-double.
    """
    if n >= _NEAR_ONE:
        v = np.float64(_ONE_N - n) * (1.0 / 18014398509481984.0)
        return _ln1p_dd(-v, 0.0)
    lz = _clz64(n)
    x = n << lz
    i = np.int64((x >> np.uint64(55)) & np.uint64(255))
    centre = np.uint64(0x8000000000000000) + (np.uint64(i) << np.uint64(55)) + np.uint64(0x40000000000000)
    d = np.float64(np.int64(x - centre))
    c = np.float64(513 + 2 * i) * 18014398509481984.0
    th = d / c
    p, e = _two_prod(th, c)
    tl = ((d - p) - e) / c
    sh, sl = _ln1p_dd(th, tl)
    k = np.float64(np.int64(9) - np.int64(lz))
    kh, kl = _two_prod(k, _LN2)
    kl += k * _LN2_LO
    kh, kl = _add_dd(kh, kl, _LN_C[i], _LN_C_LO[i])
    return _add_dd(kh, kl, sh, sl)


@_kernel(inline="always")
def _skip_exact(n, lk):
    """floor(fl(ln(u) / lk)) for u = n * 2**-54, with ln(u) rounded to the nearest binary64 number."""
    if n >= _ONE_N:
        return 0.0
    h, l = _ln_dd(n)
    return np.floor((h + l) / lk)


@_kernel(inline="always")
def _skip(n, lk, limit):
    """
    The geometric skip floor(fl(ln(u) / lk)) for u = n * 2**-54, n a uint64 in [1, 2**54] such
    that u is a binary64 number, and
    lk = ln(1 - p) < 0, with the correctly rounded ln(u) (see the module docstring).  When the skip
    is limit or more, any value >= limit may come back instead.
    """
    inv = 1.0 / lk
    x = _ln_fast(n) * inv
    delta = (x + abs(inv)) * _MARGIN
    if x - delta >= limit:
        return x
    f = np.floor(x)
    if x - f > delta and (f + 1.0) - x > delta:
        return f
    return _skip_exact(n, lk)


@_kernel(inline="always")
def _skip_unit(u, lk, limit):
    """`_skip` for the binary64 u in (0, 1], a multiple of 2**-54 (as sdim.dem._open_unit and the
    frame sampler's 1 - U draw them)."""
    return _skip(np.uint64(u * 18014398509481984.0), lk, limit)
