# Checks of the Wine libm perturbation. Without SDIM_WINE_LIBM_PERTURB: msvcr120 references must equal
# ucrtbase bit for bit and must not route into ucrtbase. With it: which callers see perturbed results.
import ctypes, math, os, random, struct, sys
from ctypes import wintypes
k32 = ctypes.WinDLL("kernel32")
k32.GetProcAddress.restype = ctypes.c_void_p; k32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
k32.LoadLibraryW.restype = ctypes.c_void_p; k32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
k32.GetModuleHandleExW.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wintypes.DWORD]
def owner(a):
    h = ctypes.c_void_p(); k32.GetModuleHandleExW(6, ctypes.c_void_p(a), ctypes.byref(h))
    b = ctypes.create_unicode_buffer(260); k32.GetModuleFileNameW(h, b, 260); return b.value.split("\\")[-1].lower()
ucrt, m120 = k32.LoadLibraryW("ucrtbase.dll"), k32.LoadLibraryW("msvcr120.dll")
F1 = "log log1p log2 log10 exp exp2 expm1 sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh cbrt erf erfc".split()
F2 = "pow atan2 hypot".split()
rng = random.Random(7)
def inputs(n):
    if n in ("asin", "acos", "atanh", "erf", "erfc", "tan", "sin", "cos", "atan", "tanh", "sinh", "cosh", "asinh", "expm1", "exp", "exp2", "cbrt"):
        return [rng.uniform(-0.999, 0.999) * (1 if n in ("asin", "acos", "atanh") else 30) for _ in range(20000)]
    if n == "acosh":
        return [1 + math.ldexp(rng.random(), rng.randrange(-30, 10)) for _ in range(20000)]
    if n == "log1p":
        return [-math.ldexp(rng.random(), -rng.randrange(1, 40)) for _ in range(20000)]
    return [math.ldexp(rng.random() or 0.5, rng.randrange(-60, 60)) for _ in range(20000)]
bits = lambda x: struct.unpack("<q", struct.pack("<d", x))[0]
if not os.environ.get("SDIM_WINE_LIBM_PERTURB"):
    bad = 0
    for n in F1 + F2:
        a, b = k32.GetProcAddress(ucrt, n.encode()), k32.GetProcAddress(m120, n.encode()) or k32.GetProcAddress(m120, b"_" + n.encode())
        proto = ctypes.CFUNCTYPE(ctypes.c_double, *([ctypes.c_double] * (1 if n in F1 else 2)))
        fu, fr = proto(a), proto(b)
        xs = inputs(n if n in F1 else "log")
        if n in F1:
            d = sum(bits(fu(x)) != bits(fr(x)) for x in xs)
        else:
            zs = [rng.uniform(-3, 3) for _ in xs]
            d = sum(bits(fu(x, z)) != bits(fr(x, z)) for x, z in zip(xs, zs))
        bad += d
        print(f"{n:6s} ref in {owner(b)} ucrt in {owner(a)}: {d} of {len(xs)} differ")
    print("REFERENCE CHECK", "OK" if bad == 0 else "FAILED")
else:
    import _wine_ucrt_perturb as P
    print("patched:", len(P.patched), "functions")
    xs = [math.ldexp(rng.random() or 0.5, rng.randrange(-60, 60)) for _ in range(100000)]
    m120log = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(k32.GetProcAddress(m120, b"log"))
    ref = [m120log(x) for x in xs]
    got = [math.log(x) for x in xs]
    d = [abs(bits(g) - bits(r)) for g, r in zip(got, ref) if g != r]
    print(f"math.log: {len(d)} of {len(xs)} moved, max ulp {max(d) if d else 0}")
    import numpy as np
    arr = np.array(xs[:20000]); g = np.log(arr)
    print("numpy log moved:", int((g != np.array(ref[:20000])).sum()), "of 20000")
    import numba
    @numba.njit
    def jl(a):
        out = np.empty_like(a)
        for i in range(a.size): out[i] = math.log(a[i])
        return out
    print("numba log moved:", int((jl(arr) != np.array(ref[:20000])).sum()), "of 20000")
    exact = {"2.0**63": 2.0 ** float(sys.argv[1] if len(sys.argv) > 1 else 63), "3.0**2": math.pow(3.0, 2.0),
             "log10(1000)": math.log10(1000.0), "log2(8)": math.log2(8.0), "exp(0)": math.exp(0.0),
             "cbrt(27)": math.cbrt(27.0), "atan2(0,-1)": math.atan2(0.0, -1.0), "hypot(3,4)": math.hypot(3.0, 4.0),
             "pow(0.5,3)": math.pow(0.5, 3.0), "log(1)": math.log(1.0), "pow(10,-2)": math.pow(10.0, -2.0)}
    print("exact cases:", {k: v for k, v in exact.items()})
    print("pi ok:", math.atan2(0.0, -1.0) == math.pi, "| 10**-2 == 0.01:", math.pow(10.0, -2.0) == 0.01)
