# Which DLL's math functions does numba's JIT call on Windows? Compare llvmlite's symbol resolution with
# GetProcAddress in each loaded module that exports the name; also call through an njit kernel.
import ctypes, ctypes.wintypes as wt, math, numba, numpy as np
import llvmlite.binding as llb
k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
k32.GetProcAddress.restype = ctypes.c_void_p; k32.GetProcAddress.argtypes = [wt.HMODULE, ctypes.c_char_p]
k32.GetCurrentProcess.restype = wt.HANDLE
psapi.EnumProcessModules.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
k32.GetModuleFileNameW.argtypes = [wt.HMODULE, ctypes.c_wchar_p, wt.DWORD]
mods = (ctypes.c_void_p * 1024)(); need = wt.DWORD()
psapi.EnumProcessModules(k32.GetCurrentProcess(), mods, ctypes.sizeof(mods), ctypes.byref(need))
names = []
for h in mods[: need.value // ctypes.sizeof(ctypes.c_void_p)]:
    buf = ctypes.create_unicode_buffer(260); k32.GetModuleFileNameW(wt.HMODULE(h), buf, 260); names.append((h, buf.value))
@numba.njit(cache=False)
def f(x):
    return math.log(x) + math.exp(-x) + math.pow(x, 0.3)
f(0.5)
for sym in ("log", "exp", "pow", "log1p", "expm1"):
    addr = llb.address_of_symbol(sym)
    owners = [n.split("\\")[-1] for h, n in names if k32.GetProcAddress(wt.HMODULE(h), sym.encode()) == addr]
    exporters = [n.split("\\")[-1] for h, n in names if k32.GetProcAddress(wt.HMODULE(h), sym.encode())]
    print(f"{sym:6s} llvmlite -> {owners or hex(addr or 0)}; exported by {exporters}")
print("module order:", [n.split("\\")[-1] for h, n in names][:8])
k32.GetModuleHandleExW.argtypes = [wt.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
def owner(addr):
    h = ctypes.c_void_p(); k32.GetModuleHandleExW(0x4 | 0x2, ctypes.c_void_p(addr), ctypes.byref(h))
    buf = ctypes.create_unicode_buffer(260); k32.GetModuleFileNameW(h.value, buf, 260); return buf.value.split("\\")[-1]
for sym in ("log", "exp", "pow", "log1p", "expm1"):
    addr = llb.address_of_symbol(sym); code = ctypes.string_at(addr, 16)
    line = f"{sym:6s} {hex(addr)} in {owner(addr)} bytes {code[:8].hex()}"
    if code[:2] == b"\xff\x25":  # jmp [rip+disp32]: an import thunk
        target = ctypes.c_void_p.from_address(addr + 6 + int.from_bytes(code[2:6], "little", signed=True)).value
        hits = [n.split("\\")[-1] for h, n in names if k32.GetProcAddress(wt.HMODULE(h), sym.encode()) == target]
        line += f" -> thunk to {hex(target)} in {owner(target)} (= export of {hits})"
    print(line)
print("--- follow")
def follow(addr, depth=0):
    code = ctypes.string_at(addr, 24); o = owner(addr)
    if code[0] == 0xE9:
        t = addr + 5 + int.from_bytes(code[1:5], "little", signed=True); return f"{hex(addr)}[{o}] jmp -> " + follow(t, depth + 1)
    if code[:2] == b"\xff\x25" or code[:3] == b"\x48\xff\x25":
        k = 1 if code[0] == 0x48 else 0
        t = ctypes.c_void_p.from_address(addr + 6 + k + int.from_bytes(code[2 + k:6 + k], "little", signed=True)).value
        return f"{hex(addr)}[{o}] jmp* -> " + follow(t, depth + 1)
    return f"{hex(addr)}[{o}] code {code.hex()}"
for sym in ("log", "exp", "pow", "log1p", "expm1"):
    print(sym, follow(llb.address_of_symbol(sym)))
    for h, n in names:
        a = k32.GetProcAddress(wt.HMODULE(h), sym.encode())
        if a and n.lower().endswith("ucrtbase.dll"):
            print("   ucrtbase export", hex(a))
