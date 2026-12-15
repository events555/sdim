"""
Wine test-harness aid, not part of sdim and never shipped: Wine 11.0's ucrtbase.dll only stubs the
C99 complex functions (cpow, cabsf, clog, csqrt, complex trig, ...), and calling a stub aborts the
process. NumPy and SciPy import them for complex ufuncs. This module overwrites each of those stub
entry points with an absolute jump to the implementation in wineucrtshim.dll. It does nothing on
real Windows (no ntdll.wine_get_version) or when SDIM_WINE_UCRT_SHIM=0.
"""
import ctypes
import os
from ctypes import wintypes

NAMES = ("cabs cabsf cabsl cargl creall cimagl cexpl cexpf clog clogf csqrt csqrtf cpow cpowf cpowl catan "
         "csin csinf csinl ccos ccosf ccosl ctan ctanf ctanl csinh csinhf csinhl ccosh ccoshf ccoshl "
         "ctanh ctanhf ctanhl").split()
JUMP = 14   # jmp qword ptr [rip+0]; .quad target
patched = []


def _install():
    if os.environ.get("SDIM_WINE_UCRT_SHIM", "1") == "0":
        return
    ntdll = ctypes.WinDLL("ntdll")
    if not hasattr(ntdll, "wine_get_version"):
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryW.restype = wintypes.HMODULE
    k32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
    k32.GetProcAddress.restype = ctypes.c_void_p
    k32.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes.c_char_p]
    k32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    k32.FlushInstructionCache.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_size_t]
    ucrt = k32.LoadLibraryW("ucrtbase.dll")
    shim = k32.LoadLibraryW(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wineucrtshim.dll"))
    if not ucrt or not shim:
        raise OSError("wine ucrt shim: cannot load ucrtbase.dll or wineucrtshim.dll")
    stubs = {n: k32.GetProcAddress(ucrt, n.encode()) for n in _all_stub_names()}
    stubs = {n: a for n, a in stubs.items() if a}
    order = sorted(stubs.values())
    gap = {a: b - a for a, b in zip(order, order[1:])}
    for name in NAMES:
        at = stubs.get(name)
        if at is None:
            continue   # implemented by this Wine, or absent
        if gap.get(at, JUMP) < JUMP:
            raise OSError("wine ucrt shim: stub %s is only %d bytes" % (name, gap[at]))
        target = k32.GetProcAddress(shim, ("shim_" + name).encode())
        if not target:
            raise OSError("wine ucrt shim: no shim_" + name)
        code = b"\xff\x25\x00\x00\x00\x00" + target.to_bytes(8, "little")
        old = wintypes.DWORD()
        if not k32.VirtualProtect(at, JUMP, 0x40, ctypes.byref(old)):
            raise ctypes.WinError(ctypes.get_last_error())
        ctypes.memmove(at, code, JUMP)
        k32.VirtualProtect(at, JUMP, old.value, ctypes.byref(old))
        k32.FlushInstructionCache(k32.GetCurrentProcess(), at, JUMP)
        patched.append(name)


def _all_stub_names():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ucrtbase-stubs.txt")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


_install()
