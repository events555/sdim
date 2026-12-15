# Patchable room at each perturbed ucrtbase export (next export or .pdata boundary, plus padding).
import ctypes, sys
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else r"C:\venv\Lib\site-packages")
import _wine_ucrt_perturb as P   # env unset: no install
from ctypes import wintypes
k32 = ctypes.WinDLL("kernel32")
k32.GetProcAddress.restype = ctypes.c_void_p; k32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
k32.LoadLibraryW.restype = ctypes.c_void_p; k32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
u = k32.LoadLibraryW("ucrtbase.dll"); starts, ends = P._extents(u)
for n in "log log1p log2 log10 exp exp2 expm1 sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh cbrt erf erfc pow atan2 hypot".split():
    a = k32.GetProcAddress(u, n.encode()); nxt = min(s for s in starts if s > a)
    print(f"{n:6s} room {P._room(a, starts, ends):5d} next+{nxt - a} pdata_end {ends.get(a, 0) - a if a in ends else None} bytes {ctypes.string_at(a, 16).hex()}")
