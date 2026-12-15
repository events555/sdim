"""Prints the facts that tell the likely failures of a first macOS run apart (see the triage table
in the WP7 macOS report). Run it on the Mac, in the environment that built or installed sdim, and
paste the output back:

    python benchmarks/xplat/macos/mac_probe.py                 # installed sdim, host, toolchain, libm
    python benchmarks/xplat/macos/mac_probe.py dist/*.whl      # also the Mach-O of built wheels

Under Rosetta, run it with the x86_64 Python (`arch -x86_64 /path/to/python3 ...`).

It needs only the standard library; NumPy, numba and sdim are probed when they import. Mach-O
files are read by this script itself (no otool needed), so it also runs on Linux, where it checks
zig-linked bundles (`--macho FILE`). Lines start with a section name, so two outputs diff well.
"""
import argparse
import decimal
import hashlib
import importlib
import os
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import zipfile

CPU_TYPES = {0x01000007: "x86_64", 0x0100000C: "arm64"}
# The wheels' deployment targets (pyproject.toml [tool.cibuildwheel.macos]; AppleClang raises an
# arm64 target below 11.0 to 11.0).
EXPECTED_MINOS = {"x86_64": (10, 15), "arm64": (11, 0)}
FMA = re.compile(r"\b(v?f(n)?m(add|sub)|fml[as])")
TOOL_ENV = ("ARCHFLAGS", "_PYTHON_HOST_PLATFORM", "MACOSX_DEPLOYMENT_TARGET", "CMAKE_OSX_ARCHITECTURES",
            "CMAKE_ARGS", "PIP_ONLY_BINARY", "SDIM_NO_NATIVE", "SDIM_NATIVE_ISA", "NUMBA_CACHE_DIR",
            "NUMBA_DISABLE_JIT", "CC", "CXX", "SDKROOT", "DEVELOPER_DIR")


def say(section, key, value):
    print(f"{section}: {key}: {value}")


def run(*cmd):
    """First line of a command's output (stdout, else stderr), or why it did not run."""
    if shutil.which(cmd[0]) is None:
        return f"(no {cmd[0]})"
    try:
        p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=60)
    except Exception as error:  # noqa: BLE001  (report anything)
        return f"({type(error).__name__}: {error})"
    out = (p.stdout.strip() or p.stderr.strip()).splitlines()
    return (out[0] if out else "") + ("" if p.returncode == 0 else f" (exit {p.returncode})")


def sysctl(name):
    value = run("sysctl", "-n", name)
    return value if not value.startswith("(") and "unknown oid" not in value else "absent"


# ---------------------------------------------------------------------------------------- Mach-O

def _version(v):
    return (v >> 16, (v >> 8) & 0xFF, v & 0xFF)


def _cstring(data, at):
    return data[at:data.index(b"\0", at)].decode("utf-8", "replace")


def macho_slices(data):
    """The thin Mach-O images of a file: one, or one per architecture of a fat (universal) file."""
    magic = struct.unpack_from(">I", data, 0)[0]
    if magic in (0xCAFEBABE, 0xCAFEBABF):
        count = struct.unpack_from(">I", data, 4)[0]
        slices = []
        for i in range(count):
            if magic == 0xCAFEBABE:
                _, _, offset, size, _ = struct.unpack_from(">iiIII", data, 8 + 20 * i)
            else:
                _, _, offset, size, _, _ = struct.unpack_from(">iiQQII", data, 8 + 32 * i)
            slices.append(data[offset:offset + size])
        return slices
    return [data]


def macho_info(image):
    """Architecture, minimum macOS, SDK, linked dylibs and undefined external symbols of a thin image."""
    magic, cputype, _, filetype, ncmds, _, flags, _ = struct.unpack_from("<IiiIIIII", image, 0)
    if magic != 0xFEEDFACF:
        raise ValueError(f"not a 64-bit Mach-O image (magic {magic:#x})")
    info = {"arch": CPU_TYPES.get(cputype & 0xFFFFFFFF, hex(cputype)), "filetype": filetype, "flags": flags,
            "minos": None, "sdk": None, "dylibs": [], "undefined": [], "defined": set()}
    at = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", image, at)
        cmd &= 0x7FFFFFFF  # LC_REQ_DYLD
        if cmd == 0x32:  # LC_BUILD_VERSION
            _, minos, sdk = struct.unpack_from("<III", image, at + 8)
            info["minos"], info["sdk"] = _version(minos), _version(sdk)
        elif cmd == 0x24:  # LC_VERSION_MIN_MACOSX
            minos, sdk = struct.unpack_from("<II", image, at + 8)
            info["minos"], info["sdk"] = _version(minos), _version(sdk)
        elif cmd in (0x0C, 0x18, 0x1F, 0x23):  # LC_LOAD_DYLIB, _WEAK_, _REEXPORT_, _UPWARD_
            info["dylibs"].append(_cstring(image, at + struct.unpack_from("<I", image, at + 8)[0]))
        elif cmd == 0x02:  # LC_SYMTAB
            symoff, nsyms, stroff, _ = struct.unpack_from("<IIII", image, at + 8)
            for i in range(nsyms):
                strx, ntype, _, _, value = struct.unpack_from("<IBBHQ", image, symoff + 16 * i)
                if ntype & 0xE0:  # debugging (stab) entry
                    continue
                name = _cstring(image, stroff + strx)
                if ntype & 0x0E == 0 and ntype & 0x01 and value == 0:  # N_UNDF, N_EXT, not common
                    info["undefined"].append(name)
                elif ntype & 0x0E:
                    info["defined"].add(name)
        at += size
    return info


def fma_count(path):
    """Fused multiply-adds in a Mach-O file, with otool or llvm-objdump (None if neither is there)."""
    tool = os.environ.get("OBJDUMP") or shutil.which("objdump") or shutil.which("llvm-objdump")
    if tool:
        cmd = [tool, "-d", "--no-show-raw-insn", path]
    elif shutil.which("otool"):
        cmd = ["otool", "-tV", path]
    else:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
    except Exception:  # noqa: BLE001
        return None
    return sum(1 for line in out.splitlines() if FMA.search(line))


def report_macho(section, path, data=None):
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    if data[:4] not in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        say(section, "format", f"not Mach-O (starts {data[:4]!r}); not inspected")
        return
    slices = macho_slices(data)
    say(section, "archs", " ".join(macho_info(s)["arch"] for s in slices) + (" (fat)" if len(slices) > 1 else ""))
    for image in slices:
        info = macho_info(image)
        arch = info["arch"]
        minos = info["minos"]
        want = EXPECTED_MINOS.get(arch)
        verdict = "" if minos is None or want is None else (" ok" if minos[:2] == want else f" (wheel target {want[0]}.{want[1]})")
        say(section, f"{arch} minos", ("%d.%d.%d" % minos if minos else "none") + verdict)
        say(section, f"{arch} sdk", "%d.%d.%d" % info["sdk"] if info["sdk"] else "none")
        say(section, f"{arch} dylibs", " ".join(info["dylibs"]) or "none")
        py = sorted(n for n in info["undefined"] if n.startswith("_Py") or n.startswith("__Py"))
        say(section, f"{arch} undefined _Py*", f"{len(py)} (looked up in the running Python at import)")
        cpu = sorted(n for n in info["undefined"] if "cpu_model" in n or "cpu_indicator" in n or "cpu_features" in n)
        say(section, f"{arch} undefined ___cpu_model", " ".join(cpu) or "none (libclang_rt.osx.a linked it in, or no __builtin_cpu_supports)")
        other = sorted(n for n in info["undefined"] if not n.startswith("_Py") and not n.startswith("__Py") and n not in cpu)
        say(section, f"{arch} undefined other", f"{len(other)} " + " ".join(n for n in other if "libcpp_verbose_abort" in n or "hash_memory" in n or "aligned" in n))
        if len(slices) == 1:
            count = fma_count(path)
        else:  # objdump disassembles one slice of a fat file
            tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"mac_probe_{os.getpid()}_{arch}.so")
            with open(tmp, "wb") as f:
                f.write(image)
            try:
                count = fma_count(tmp)
            finally:
                os.remove(tmp)
        say(section, f"{arch} fused multiply-adds", "not counted (no objdump/otool)" if count is None else f"{count} (expected 0)")


def report_wheel(path):
    name = os.path.basename(path)
    say("wheel", "file", name)
    tag = name[:-4].split("-")[-1] if name.endswith(".whl") else "?"
    say("wheel", "platform tag", tag + ("" if re.fullmatch(r"macosx_(10_15_x86_64|11_0_arm64)", tag) else " (cibuildwheel makes macosx_11_0_arm64 / macosx_10_15_x86_64)"))
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            if re.search(r"_native\..*\.so$", member):
                data = z.read(member)
                tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"mac_probe_{os.getpid()}.so")
                with open(tmp, "wb") as f:
                    f.write(data)
                try:
                    report_macho(f"wheel {member}", tmp, data)
                finally:
                    os.remove(tmp)


# ------------------------------------------------------------------------------------------ libm

def log_arguments():
    """(1 - s) / s for s as native/src/dem_edges.cpp forms it (1 - prod(1 - p (d - 1) / d), at most
    1/2), over a grid of p, d and merge counts, and for 100000 seeded uniform s in (0, 1/2]."""
    xs = []
    for k in range(1, 401):
        for p in (k / 1000.0, k / 4096.0, k * 1e-5):
            for d in (2, 3, 4, 5, 7):
                keep = 1.0
                for _ in range(4):
                    keep = keep * (1.0 - p * (d - 1) / d)
                    s = min(1.0 - keep, 0.5)
                    if s > 0.0:
                        xs.append((1.0 - s) / s)
    rng = random.Random(20261214)
    for _ in range(100000):
        s = 0.5 - rng.random() * 0.5
        if s > 0.0:
            xs.append((1.0 - s) / s)
    return xs


def correctly_rounded_log(x):
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        return float(decimal.Decimal(x).ln())


def glibc_table_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "glibc_log.txt")


def read_glibc_table():
    """{index: glibc's log} where glibc's log of log_arguments()[index] is not correctly rounded."""
    table = {}
    with open(glibc_table_path()) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                index, value = line.split()
                table[int(index)] = float.fromhex(value)
    return table


def report_libm(write_glibc_table=False):
    import math
    xs = log_arguments()
    exact = [correctly_rounded_log(x) for x in xs]
    say("libm", "arguments", f"{len(xs)} edge-weight arguments (1 - s) / s")
    say("libm", "correctly rounded sha256", hashlib.sha256(struct.pack(f"<{len(exact)}d", *exact)).hexdigest()[:16])
    if write_glibc_table:
        libc = platform.libc_ver()
        with open(glibc_table_path(), "w") as f:
            f.write(f"# math.log of {libc[0]} {libc[1]} ({platform.machine()}) on mac_probe.log_arguments(), where it is not\n"
                    "# correctly rounded: index and result. Everywhere else it is correctly rounded.\n")
            for i, (x, e) in enumerate(zip(xs, exact)):
                if math.log(x) != e:
                    f.write(f"{i} {math.log(x).hex()}\n")
    results = {"math.log": [math.log(x) for x in xs]}
    try:
        import numpy as np
        results["numpy.log"] = [float(v) for v in np.log(np.array(xs, dtype=np.float64))]
    except Exception as error:  # noqa: BLE001
        say("libm", "numpy.log", f"not run ({type(error).__name__}: {error})")
    try:
        import numba
        import numpy as np

        @numba.njit(cache=False)
        def logs(a):
            out = np.empty_like(a)
            for i in range(a.shape[0]):
                out[i] = math.log(a[i])
            return out
        results["numba math.log"] = [float(v) for v in logs(np.array(xs, dtype=np.float64))]
    except Exception as error:  # noqa: BLE001
        say("libm", "numba math.log", f"not run ({type(error).__name__}: {error})")
    try:
        table = read_glibc_table()
    except OSError:
        table = None
    for name, got in results.items():
        bad = [(x, g, e) for x, g, e in zip(xs, got, exact) if g != e]
        digest = hashlib.sha256(struct.pack(f"<{len(got)}d", *got)).hexdigest()[:16]
        say("libm", name, f"{len(bad)} of {len(xs)} not correctly rounded, sha256 {digest}")
        if table is not None:
            glibc = [table.get(i, e) for i, e in enumerate(exact)]
            differ = sum(1 for g, r in zip(got, glibc) if g != r)
            say("libm", f"{name} vs glibc", f"differs on {differ} of {len(xs)} (0: the same function as glibc's here; "
                "else edge weights differ from Linux by 1 ulp at such arguments)")
        for x, g, e in bad[:3]:
            say("libm", f"{name} example", f"log({x.hex()}) = {g.hex()}, correctly rounded {e.hex()}")


# ---------------------------------------------------------------------------------------- report

def report_host():
    say("host", "platform", platform.platform())
    say("host", "machine", f"{platform.machine()} (uname -m: {run('uname', '-m')})")
    if sys.platform == "darwin":
        say("host", "macOS", platform.mac_ver()[0])
        say("host", "rosetta (sysctl.proc_translated)", sysctl("sysctl.proc_translated"))
        say("host", "cpu", sysctl("machdep.cpu.brand_string"))
        for flag in ("arm64", "avx1_0", "avx2_0", "fma", "bmi2", "avx512f", "avx512bw"):
            say("host", f"hw.optional.{flag}", sysctl(f"hw.optional.{flag}"))
    say("python", "version", sys.version.replace("\n", " "))
    say("python", "executable", sys.executable)
    say("python", "sysconfig platform", sysconfig.get_platform())
    if sys.platform == "darwin":
        say("python", "executable archs", run("lipo", "-archs", os.path.realpath(sys.executable)))
    for name in TOOL_ENV:
        if name in os.environ:
            say("env", name, os.environ[name])
    if sys.platform == "darwin":
        say("toolchain", "xcode-select -p", run("xcode-select", "-p"))
        say("toolchain", "clang", run("clang", "--version"))
        say("toolchain", "ld -v", run("ld", "-v"))
        say("toolchain", "sdk", run("xcrun", "--show-sdk-version"))
        say("toolchain", "cmake", run("cmake", "--version"))


def report_packages():
    from importlib import metadata
    for name in ("numpy", "numba", "llvmlite", "scipy", "pymatching", "sdim", "shepherd", "nanobind", "scikit_build_core"):
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001
            say("package", name, f"not importable ({type(error).__name__}: {error})")
            continue
        try:
            version = metadata.version(name.replace("_", "-"))
        except metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "?")
        say("package", name, f"{version} ({os.path.dirname(getattr(module, '__file__', '') or '?')})")
    try:
        import numpy as np
        blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
        say("package", "numpy blas", f"{blas.get('name')} {blas.get('version', '')}".strip())
    except Exception as error:  # noqa: BLE001
        say("package", "numpy blas", f"unknown ({type(error).__name__})")


def report_native():
    try:
        import sdim._native as native
    except Exception as error:  # noqa: BLE001
        say("native", "import sdim._native", f"FAILED {type(error).__name__}: {error}")
        return
    say("native", "file", native.__file__)
    try:
        import sdim._backend as backend
        say("native", "report", backend.report())
    except Exception as error:  # noqa: BLE001
        say("native", "report", f"FAILED {type(error).__name__}: {error}")
    report_macho("native", native.__file__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wheels", nargs="*", help="built wheels to inspect")
    parser.add_argument("--macho", action="append", default=[], help="a Mach-O file to inspect (e.g. a zig-linked bundle)")
    parser.add_argument("--no-libm", action="store_true", help="skip the log comparison (a few seconds)")
    parser.add_argument("--write-glibc-table", action="store_true",
                        help="(on Linux) rewrite glibc_log.txt, the table the log comparison reads")
    args = parser.parse_args(argv)
    if args.macho and not args.wheels:
        for path in args.macho:
            report_macho(f"macho {os.path.basename(path)}", path)
        return 0
    report_host()
    report_packages()
    report_native()
    for path in args.wheels:
        report_wheel(path)
    for path in args.macho:
        report_macho(f"macho {os.path.basename(path)}", path)
    if not args.no_libm:
        report_libm(args.write_glibc_table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
