"""
Wine test-harness aid, not part of sdim and never shipped: a deliberately perturbed libm for Windows
processes under Wine. With SDIM_WINE_LIBM_PERTURB=<salt> (a nonzero integer) set, this module jumps
the entry points of ucrtbase.dll's double-precision math functions (log, log1p, exp, expm1, pow, ...)
to wineucrtperturb.dll, which returns the msvcr120.dll result moved by one ulp for a deterministic
pseudo-random 1/(mask+1) of inexact results. Every caller that links ucrtbase is affected: CPython's
math module, NumPy, numba's JIT code (through numba's _helperlib thunks) and sdim's _native extension. It does
nothing on real Windows, or when the variable is unset or 0. SDIM_WINE_LIBM_PERTURB_MASK sets the mask
(default 3: a quarter of inexact results move); SDIM_WINE_LIBM_PERTURB_STATS=<file> appends per-process
call and perturbation counts at exit.
"""
import ctypes
import os
import struct
from ctypes import wintypes

JUMP = 14   # jmp qword ptr [rip+0]; .quad target
patched = []


def _extents(base):
    """Sorted start addresses of every export and every .pdata function of the module at `base`."""
    rd = lambda off, n: ctypes.string_at(base + off, n)
    pe = struct.unpack("<I", rd(0x3C, 4))[0]
    opt = pe + 24
    if struct.unpack("<H", rd(opt, 2))[0] != 0x20B:
        raise OSError("wine libm perturbation: ucrtbase is not PE32+")
    dirs = opt + 112
    exp_rva, exp_size = struct.unpack("<II", rd(dirs, 8))
    pdata_rva, pdata_size = struct.unpack("<II", rd(dirs + 3 * 8, 8))
    n_funcs, = struct.unpack("<I", rd(exp_rva + 20, 4))
    funcs_rva, = struct.unpack("<I", rd(exp_rva + 28, 4))
    starts = set()
    for rva in struct.unpack("<%dI" % n_funcs, rd(funcs_rva, 4 * n_funcs)):
        if rva and not exp_rva <= rva < exp_rva + exp_size:
            starts.add(base + rva)
    ends = {}
    for i in range(pdata_size // 12):
        begin, end, _ = struct.unpack("<III", rd(pdata_rva + 12 * i, 12))
        starts.add(base + begin)
        ends[base + begin] = base + end
    return sorted(starts), ends


def _room(at, starts, ends):
    """Bytes that may be overwritten at `at`: the function, plus nop/int3 alignment padding after it."""
    nxt = min((s for s in starts if s > at), default=at + 4096)
    end = min(nxt, ends.get(at, nxt))
    if end < nxt and set(ctypes.string_at(end, nxt - end)) <= {0x90, 0xCC}:
        end = nxt
    return end - at


def _install():
    salt = int(os.environ.get("SDIM_WINE_LIBM_PERTURB", "0") or "0", 0)
    if not salt:
        return
    ntdll = ctypes.WinDLL("ntdll")
    if not hasattr(ntdll, "wine_get_version"):
        return
    mask = int(os.environ.get("SDIM_WINE_LIBM_PERTURB_MASK", "3"), 0)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryW.restype = ctypes.c_void_p
    k32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
    k32.GetProcAddress.restype = ctypes.c_void_p
    k32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    k32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    k32.FlushInstructionCache.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_size_t]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    ucrt = k32.LoadLibraryW("ucrtbase.dll")
    dll = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wineucrtperturb.dll"))
    dll.pt_init.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    dll.pt_name.restype = ctypes.c_char_p
    dll.pt_calls.restype = dll.pt_bumps.restype = ctypes.c_int64
    if dll.pt_init(salt & (2 ** 64 - 1), mask):
        raise OSError("wine libm perturbation: msvcr120.dll lacks a reference function")
    starts, ends = _extents(ucrt)
    for i in range(dll.pt_count()):
        name = dll.pt_name(i).decode()
        at = k32.GetProcAddress(ucrt, name.encode())
        if not at:
            continue
        if _room(at, starts, ends) < JUMP:
            raise OSError("wine libm perturbation: ucrtbase %s has under %d bytes" % (name, JUMP))
        target = k32.GetProcAddress(dll._handle, ("pt_" + name).encode())
        code = b"\xff\x25\x00\x00\x00\x00" + target.to_bytes(8, "little")
        old = wintypes.DWORD()
        if not k32.VirtualProtect(at, JUMP, 0x40, ctypes.byref(old)):
            raise ctypes.WinError(ctypes.get_last_error())
        ctypes.memmove(at, code, JUMP)
        k32.VirtualProtect(at, JUMP, old.value, ctypes.byref(old))
        k32.FlushInstructionCache(k32.GetCurrentProcess(), at, JUMP)
        patched.append((i, name))
    stats = os.environ.get("SDIM_WINE_LIBM_PERTURB_STATS")
    if stats:
        import atexit

        def dump():
            rows = ["%d %s %d %d" % (os.getpid(), n, dll.pt_calls(i), dll.pt_bumps(i)) for i, n in patched
                    if dll.pt_calls(i)]
            with open(stats, "a") as f:
                f.write("".join(r + "\n" for r in rows))
        atexit.register(dump)


_install()
