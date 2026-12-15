"""Tests of the cross-platform kit (standard library only):  python benchmarks/xplat/kit/test_kit.py

They cover the command and environment construction for every platform through --fake-platform
dry runs, the reading of pyproject.toml's [tool.cibuildwheel], the binary readers, the error
grouping, the MSVC runtime verdicts, --resume after a source change, the 60-line summary, the
fingerprint dumps in the zip, and the redaction."""

import contextlib
import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate as v  # noqa: E402

PROJECT = v.DEFAULT_PROJECT
PYPROJECT = v.load_toml(os.path.join(PROJECT, "pyproject.toml"))
CIBW = PYPROJECT["tool"]["cibuildwheel"]


def dry_run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = v.main(list(argv))
    return rc, out.getvalue()


def make_pe(imports, delay=()):
    """A minimal PE32+ file whose import (and delay-import) tables name these DLLs."""
    sect_rva, sect_raw = 0x1000, 0x400
    body = bytearray()
    desc_size = 20 * (len(imports) + 1)
    dl_off = desc_size
    dl_size = 32 * (len(delay) + 1)
    names_off = dl_off + dl_size
    names, rvas = bytearray(), []
    for n in list(imports) + list(delay):
        rvas.append(sect_rva + names_off + len(names))
        names += n.encode() + b"\0"
    for k in range(len(imports)):
        body += struct.pack("<IIIII", 1, 0, 0, rvas[k], 1)
    body += b"\0" * 20
    for k in range(len(delay)):
        body += struct.pack("<II", 1, rvas[len(imports) + k]) + b"\0" * 24
    body += b"\0" * 32
    body += names
    pe = 0x40
    opt = pe + 24
    data = bytearray(sect_raw)
    data[0:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, pe)
    data[pe:pe + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, pe + 4, 0x8664, 1, 0, 0, 0, 240, 0x2022)
    struct.pack_into("<H", data, opt, 0x20B)
    dd = opt + 112
    struct.pack_into("<II", data, dd + 8 * 1, sect_rva, desc_size)
    if delay:
        struct.pack_into("<II", data, dd + 8 * 13, sect_rva + dl_off, dl_size)
    sh = opt + 240
    data[sh:sh + 8] = b".idata\0\0"
    struct.pack_into("<IIII", data, sh + 8, len(body), sect_rva, len(body), sect_raw)
    return bytes(data) + bytes(body)


class TomlTest(unittest.TestCase):
    def test_fallback_reader_equals_tomllib_on_pyproject(self):
        try:
            import tomllib
        except ImportError:
            self.skipTest("tomllib needs Python 3.11")
        with open(os.path.join(PROJECT, "pyproject.toml"), "rb") as f:
            want = tomllib.load(f)
        with open(os.path.join(PROJECT, "pyproject.toml"), encoding="utf-8") as f:
            self.assertEqual(v._MiniToml(f.read()).parse(), want)

    def test_fallback_reader_subset(self):
        text = r'''
# comment
[tool.x]
a = "s\"q"   # trailing comment
b = 'C:\Windows\System32'
c = [
    "one",  # c1
    'two',
]
d = { K = "1", L = "x y" }
e.f = true
n = 12
[[tool.x.o]]
select = "cp313-*"
inherit.test-environment = "append"
[[tool.x.o]]
select = "*"
'''
        t = v._MiniToml(text).parse()["tool"]["x"]
        self.assertEqual(t["a"], 's"q')
        self.assertEqual(t["b"], "C:\\Windows\\System32")
        self.assertEqual(t["c"], ["one", "two"])
        self.assertEqual(t["d"], {"K": "1", "L": "x y"})
        self.assertEqual(t["e"], {"f": True})
        self.assertEqual(t["n"], 12)
        self.assertEqual([o["select"] for o in t["o"]], ["cp313-*", "*"])
        self.assertEqual(t["o"][0]["inherit"], {"test-environment": "append"})


class OptionsTest(unittest.TestCase):
    SYN = {"tool": {"cibuildwheel": {
        "build": "cp311-* cp312-* cp313-*", "skip": ["cp312-macosx_x86_64"],
        "test-command": ["python -c 1"], "test-requires": ["pytest"],
        "test-environment": {"A": "1"}, "environment": "X=1 Y='a b'",
        "macos": {"environment": {"M": "1"}},
        "windows": {"repair-wheel-command": r"tool --path C:\x -w {dest_dir} {wheel}"},
        "overrides": [
            {"select": "*-macosx_x86_64", "inherit": {"test-environment": "append"},
             "test-environment": {"B": "2"}},
            {"select": "cp313-*", "test-command": ["python -c 2", "python -c 3"]},
            {"select": "cp313-*", "inherit": {"test-command": "prepend"}, "test-command": "python -c 0"},
        ]}}}

    def test_resolution_order_and_inherit(self):
        mac = v.fake_platform("darwin-x86_64")
        o = v.cibw_options(self.SYN, mac, mac.ident("3.13"))
        self.assertEqual(o["environment"], {"M": "1"})
        self.assertEqual(o["test-environment"], {"A": "1", "B": "2"})
        self.assertEqual(o["test-command"], ["python -c 0", "python -c 2", "python -c 3"])
        self.assertEqual(o["repair-wheel-command"], [])
        self.assertTrue(o["built"])
        self.assertFalse(v.cibw_options(self.SYN, mac, mac.ident("3.12"))["built"])
        self.assertFalse(v.cibw_options(self.SYN, mac, mac.ident("3.14"))["built"])
        win = v.fake_platform("win-amd64")
        o = v.cibw_options(self.SYN, win, win.ident("3.11"))
        self.assertEqual(o["environment"], {"X": "1", "Y": "a b"})
        self.assertEqual(o["test-environment"], {"A": "1"})
        self.assertEqual(o["repair-wheel-command"], [r"tool --path C:\x -w {dest_dir} {wheel}"])

    def test_pyproject_skip_and_overrides(self):
        mac = v.fake_platform("darwin-x86_64")
        self.assertFalse(v.cibw_options(PYPROJECT, mac, mac.ident("3.14"))["built"])
        self.assertEqual(v.cibw_options(PYPROJECT, mac, mac.ident("3.13"))["test-environment"].get("PIP_ONLY_BINARY"),
                         "numba,llvmlite")
        arm = v.fake_platform("darwin-arm64")
        self.assertNotIn("PIP_ONLY_BINARY", v.cibw_options(PYPROJECT, arm, arm.ident("3.13"))["test-environment"])

    def test_windows_split_keeps_backslashes(self):
        win, lin = v.fake_platform("win-amd64"), v.fake_platform("linux-x86_64")
        self.assertEqual(v.cmd_split(r"delvewheel repair --add-path C:\Windows\System32 -w {dest_dir}", win),
                         ["delvewheel", "repair", "--add-path", "C:\\Windows\\System32", "-w", "{dest_dir}"])
        cmd = 'python -P -c "import sdim._backend as b; print(b.report())"'
        self.assertEqual(v.cmd_split(cmd, win), v.cmd_split(cmd, lin))
        self.assertEqual(v.split_command("python -m pytest {project}/tests/x.py", "C:\\sx\\src", "C:\\v\\python.exe", win),
                         ["C:\\v\\python.exe", "-m", "pytest", "C:\\sx\\src\\tests\\x.py"])
        toks = ["python", "-P", "{project}/tests/test_native.py", "a b", 'q"']
        self.assertEqual(v.cmd_split(v.join_tokens(toks), lin), toks)
        self.assertEqual(v.join_tokens(toks[:3]), "python -P {project}/tests/test_native.py")

    def test_deployment_targets_and_tags(self):
        env = v.cibw_options(PYPROJECT, v.fake_platform("darwin-x86_64"), "cp313-macosx_x86_64")["environment"]
        self.assertEqual(v.fake_platform("darwin-x86_64").expected_wheel_platform(env), "macosx_10_15_x86_64")
        self.assertEqual(v.fake_platform("darwin-arm64").expected_wheel_platform(env), "macosx_11_0_arm64")
        self.assertEqual(v.fake_platform("win-amd64").expected_wheel_platform(env), "win_amd64")


class ToolchainTest(unittest.TestCase):
    def test_linux_default_work_and_caches_are_in_tmp(self):
        k = v.Kit(v.parse_args(["--fake-platform", "linux-x86_64"]))
        self.assertEqual(k.work, "/tmp/sdim-xplat-work-1000")
        for name in ("PIP_CACHE_DIR", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"):
            self.assertTrue(k.common_env()[name].startswith(k.work + "/"), name)

    def test_parse_vcvars_json_and_set(self):
        js = 'noise\nVCVARS-JSON{"PATH": "C:\\\\VC\\\\bin;C:\\\\x", "INCLUDE": "C:\\\\inc", "USERPROFILE": "C:\\\\Users\\\\Jos\\u00e9"}\n'
        env = v.parse_vcvars(js)
        self.assertEqual(env["USERPROFILE"], "C:\\Users\\Jos\u00e9")
        self.assertEqual(v.env_get(env, "Path"), "C:\\VC\\bin;C:\\x")
        env = v.parse_vcvars("Path=C:\\VC\\bin\nINCLUDE=C:\\inc\nVCToolsVersion=14.44.35207\n=C:=C:\\sx\n")
        self.assertEqual(v.env_get(env, "PATH"), "C:\\VC\\bin")
        self.assertEqual(v.env_get(env, "vctoolsversion"), "14.44.35207")
        self.assertIsNone(v.env_get(env, "LIB"))

    def test_windows_build_env(self):
        k = v.Kit(v.parse_args(["--fake-platform", "win-amd64"]))
        k.generator = "ninja"
        k.vcvars_env = {"Path": "C:\\VC\\bin", "INCLUDE": "C:\\inc", "TEMP": "C:\\Users\\x\\Temp",
                        "SDIM_REQUIRE_NATIVE": "0", "PYTHONPATH": "C:\\bad",
                        "PIP_CACHE_DIR": "C:\\Users\\x\\cache", "NUMBA_CACHE_DIR": "C:\\Users\\x\\cache",
                        "CMAKE_GENERATOR": "bad"}
        k.runner.base_env = {"PATH": "C:\\Windows", "TEMP": "C:\\Users\\x\\Temp"}
        env = k.build_env("cp313-win_amd64")
        self.assertEqual([x for x in env if x.upper() == "PATH"], ["PATH"])
        self.assertEqual(env["PATH"], "C:\\VC\\bin")
        self.assertEqual(env["TEMP"], "C:\\sx\\t")
        self.assertEqual(env["VSLANG"], "1033")
        self.assertEqual(env["SDIM_REQUIRE_NATIVE"], "1")
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["PIP_CACHE_DIR"], "C:\\sx\\pip-cache")
        self.assertEqual(env["NUMBA_CACHE_DIR"], "C:\\sx\\numba-cache")
        self.assertEqual(env["CMAKE_GENERATOR"], "Ninja")

    def test_compiler_hints(self):
        mac, lin = v.fake_platform("darwin-x86_64"), v.fake_platform("linux-x86_64")
        self.assertIn("install-rosetta", v.compiler_hint(mac, "arch: posix_spawnp: c++: Bad CPU type in executable"))
        self.assertIn("xcodebuild -license", v.compiler_hint(
            mac, "You have not agreed to the Xcode license agreements. You must agree to both license agreements"))
        self.assertIn("xcode-select --install", v.compiler_hint(mac, "xcrun: error: invalid active developer path"))
        self.assertNotIn("xcode", v.compiler_hint(lin, ""))


class PlanTest(unittest.TestCase):
    """The commands of each level come from pyproject.toml, not from the script."""

    def kit(self, key):
        return v.Kit(v.parse_args(["--fake-platform", key]))

    def test_levels(self):
        g_cmds = CIBW["test-command"]
        for key in v.FAKE_PLATFORMS:
            k = self.kit(key)
            ref = v.cibw_options(PYPROJECT, k.plat, k.plat.ident("3.13"))
            cmds, req = k.commands_for("compile", "3.13")
            self.assertEqual([c[0] for c in cmds], ["report", "pytest"])
            self.assertEqual(cmds[0][1], g_cmds[0])
            self.assertTrue(cmds[1][1].endswith("{project}/tests/test_native.py"))
            self.assertNotIn("test_frame_sampler", cmds[1][1])
            self.assertEqual(req, CIBW["test-requires"])
            cmds, req = k.commands_for("quick", "3.13")
            self.assertEqual([c[1] for c in cmds[:len(g_cmds)]], g_cmds)
            fp = [c for kind, c in cmds if kind == "fingerprints"]
            self.assertEqual(len(fp), 1)
            self.assertNotIn("--all-modes", fp[0])
            self.assertIn("--dump", fp[0])
            self.assertEqual([c[0] for c in cmds].count("shepherd"), 1)
            cmds, req = k.commands_for("standard", "3.13")
            self.assertEqual([c[1] for c in cmds], ref["test-command"])
            self.assertEqual(req, ref["test-requires"])
            fp = [c for kind, c in cmds if kind == "fingerprints"][0]
            self.assertIn("--all-modes", fp)
            self.assertEqual("--no-fail" in fp, key == "win-amd64")
            cmds, _ = k.commands_for("release", "3.12")
            self.assertEqual([c[1] for c in cmds], g_cmds)


class DryRunTest(unittest.TestCase):
    def test_win_amd64(self):
        rc, out = dry_run("--fake-platform", "win-amd64", "--level", "compile")
        self.assertEqual(rc, 0, out)
        for want in ("vswhere.exe", "vcvars64.bat", "env CMAKE_GENERATOR=Ninja", "env SDIM_REQUIRE_NATIVE=1",
                     "env TEMP=C:\\sx\\t", "env TMP=C:\\sx\\t", "--config-settings=build.tool-args=-k0",
                     "delvewheel.exe repair --add-path C:\\Windows\\System32 -w C:\\sx\\wheels\\cp313\\repaired",
                     "pip install C:\\sx\\wheels\\cp313\\repaired\\", "C:\\sx\\src\\tests\\test_native.py",
                     "flag VCRUNTIME140*.dll, MSVCP140*.dll"):
            self.assertIn(want, out)
        self.assertNotIn("arch -", out)
        self.assertNotIn("MACOSX_DEPLOYMENT_TARGET", out)

    def check_mac(self, arch, target, only_binary):
        rc, out = dry_run("--fake-platform", "darwin-" + arch, "--level", "compile")
        self.assertEqual(rc, 0, out)
        build = out.split("[cp313:build")[1].split("[cp313:inspect")[0]
        for want in ("arch -%s " % arch, "env MACOSX_DEPLOYMENT_TARGET=%s" % target, "env ARCHFLAGS=-arch %s" % arch,
                     "env _PYTHON_HOST_PLATFORM=macosx-%s-%s" % (target, arch), "env SDIM_REQUIRE_NATIVE=1",
                     "build.tool-args=-k0"):
            self.assertIn(want, build)
        self.assertNotIn("PIP_ONLY_BINARY", build)
        tests = out.split("[cp313:install")[1]
        self.assertEqual("env PIP_ONLY_BINARY=numba,llvmlite" in tests, only_binary)
        self.assertIn("delocate-wheel --require-archs %s" % arch, out)
        for t in ("otool -L", "otool -l", "lipo -archs", "nm -m"):
            self.assertIn(t, out)
        self.assertIn("/Users/you/sdim-xplat-work-%s" % arch, out)
        for line in out.splitlines():
            if line.strip().startswith("RUN") and ("python" in line or "delocate" in line):
                self.assertIn("arch -%s " % arch, line)

    def test_darwin_arm64(self):
        self.check_mac("arm64", "11.0", False)

    def test_darwin_x86_64(self):
        self.check_mac("x86_64", "10.15", True)

    def test_linux_and_release(self):
        rc, out = dry_run("--fake-platform", "linux-x86_64", "--level", "release")
        self.assertEqual(rc, 0, out)
        for cp in ("cp311", "cp312", "cp313", "cp314"):
            self.assertIn("[%s:build" % cp, out)
        self.assertNotIn(":repair", out)
        rc, out = dry_run("--fake-platform", "darwin-x86_64", "--level", "release")
        self.assertIn("cp314-macosx_x86_64 is not built", out)
        self.assertNotIn("[cp314:build", out)

    def test_skip_phase(self):
        rc, out = dry_run("--fake-platform", "linux-x86_64", "--level", "standard", "--skip-phase", "fingerprints")
        self.assertEqual(rc, 0, out)
        self.assertIn("SKIP", [l.split("]")[1].split()[0] for l in out.splitlines() if "-fingerprints" in l and "]" in l])
        self.assertIn("skipped by --skip-phase fingerprints", out)
        self.assertNotIn("fingerprints.py", out)
        self.assertIn("pytest", out)


class BinaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pe_imports(self):
        p = os.path.join(self.tmp, "x.pyd")
        with open(p, "wb") as f:
            f.write(make_pe(["python313.dll", "KERNEL32.dll"], delay=["VCRUNTIME140_1.dll"]))
        self.assertEqual(v.pe_imports(p), ["python313.dll", "KERNEL32.dll", "VCRUNTIME140_1.dll (delay-load)"])

    @unittest.skipUnless(sys.platform.startswith("linux") and sys.executable, "ELF")
    def test_elf_needed(self):
        import sysconfig
        lib = sysconfig.get_config_var("LDLIBRARY")
        needed = v.elf_needed(os.path.realpath(sys.executable))
        self.assertTrue(any(n.startswith("libc.so") for n in needed) or lib in needed, needed)

    def inspect_windows(self, imports, cmake_mt):
        src = os.path.join(self.tmp, "src")
        os.makedirs(os.path.join(src, "native"), exist_ok=True)
        with open(os.path.join(src, "native", "CMakeLists.txt"), "w") as f:
            f.write('set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")\n' if cmake_mt else "\n")
        whl = os.path.join(self.tmp, "sdim-1.4.0-cp313-cp313-win_amd64.whl")
        with zipfile.ZipFile(whl, "w") as z:
            z.writestr("sdim/_native.cp313-win_amd64.pyd", make_pe(imports))
            z.writestr("sdim-1.4.0.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: cp313-cp313-win_amd64\n")
        k = v.Kit(v.parse_args(["--work-dir", os.path.join(self.tmp, "w"), "--wheel", whl]))
        k.plat = v.Plat("windows", "AMD64")
        k.src = src
        k.state["phases"]["cp313:build"] = {"msvc_runtime_flags": ["MT"]}
        return k.ph_inspect("3.13", "cp313", whl)

    def test_static_runtime_pass(self):
        status, detail, extra = self.inspect_windows(["python313.dll", "KERNEL32.dll"], True)
        self.assertEqual(status, v.PASS)
        self.assertTrue(detail.startswith("no VCRUNTIME140*/MSVCP140* imports (static C++ runtime, compiled with /MT)"),
                        detail)
        self.assertEqual(extra["inspect"]["msvc_runtime_imports"], [])

    def test_runtime_import_fails_when_mt_requested(self):
        status, detail, extra = self.inspect_windows(["python313.dll", "MSVCP140.dll", "VCRUNTIME140.dll"], True)
        self.assertEqual(status, v.FAIL)
        self.assertIn("imports MSVCP140.dll, VCRUNTIME140.dll although native/CMakeLists.txt asks for the static", detail)
        self.assertIn("FLAGGED", detail)

    def test_runtime_import_warns_with_md(self):
        status, detail, _ = self.inspect_windows(["python313.dll", "VCRUNTIME140.dll"], False)
        self.assertEqual(status, v.WARN)
        self.assertTrue(detail.startswith("FLAGGED VCRUNTIME140.dll"), detail)

    def inspect_mac(self, nm_line):
        plat = v.Plat("darwin", "x86_64")
        whl = os.path.join(self.tmp, "sdim-1.4.0-cp313-cp313-macosx_10_15_x86_64.whl")
        with zipfile.ZipFile(whl, "w") as z:
            z.writestr("sdim/_native.cpython-313-darwin.so", b"\xcf\xfa\xed\xfe")
            z.writestr("sdim-1.4.0.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: cp313-cp313-macosx_10_15_x86_64\n")
        k = v.Kit(v.parse_args(["--work-dir", os.path.join(self.tmp, "w"), "--wheel", whl]))
        k.plat = plat
        k.cfg_env = v.cibw_options(PYPROJECT, plat, plat.ident("3.13"))["environment"]
        canned = {"otool -L": "x.so:\n\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
                              "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n",
                  "otool -l": "      cmd LC_BUILD_VERSION\n    minos 10.15\n", "lipo -archs": "x86_64\n",
                  "nm -m": nm_line + "\n"}
        k.runner.run = lambda argv, env, cwd, log: v.Result(0, canned[" ".join(argv[:2])], 0.0)
        return k.ph_inspect("3.13", "cp313", whl)

    def test_cpu_model_defined(self):
        status, _, extra = self.inspect_mac(
            "0000000000123456 (__DATA,__common) non-external (was a private external) ___cpu_model")
        self.assertEqual(status, v.PASS)
        self.assertEqual(extra["inspect"]["cpu_model_symbols"],
                         ["(__DATA,__common) non-external (was a private external) ___cpu_model"])

    def test_cpu_model_undefined_fails(self):
        status, detail, extra = self.inspect_mac("                 (undefined) external ___cpu_model (from libSystem)")
        self.assertEqual(status, v.FAIL)
        self.assertIn("___cpu_model is undefined in _native", detail)
        self.assertEqual(extra["inspect"]["cpu_model_symbols"], ["(undefined) external ___cpu_model (from libSystem)"])


class LogTest(unittest.TestCase):
    def test_group_errors_gcc_ninja(self):
        log = "\n".join([
            "FAILED: CMakeFiles/_native.dir/native/src/a.cpp.o",
            "/w/src/native/src/a.cpp:12:5: error: 'x' was not declared in this scope",
            "/w/src/native/src/a.cpp:13:1: fatal error: y.h: No such file or directory",
            "FAILED: CMakeFiles/_native.dir/native/src/b.cpp.o",
            "/w/src/native/src/b.cpp:7:20: error: static assertion failed: B",
            "/w/src/native/src/b.cpp:7:20: error: static assertion failed: B",
        ])
        g = v.group_errors(log, "/w/src")
        self.assertEqual(g["by_file"], {"native/src/a.cpp": 2, "native/src/b.cpp": 1})
        self.assertEqual(len(g["failed_targets"]), 2)

    def test_group_errors_msvc(self):
        log = "\n".join([
            r"  3>C:\sx\src\native\src\b.cpp(34): error C2065: 'y': undeclared identifier [C:\sx\b\_native.vcxproj]",
            r"C:\sx\src\native\src\b.cpp(35,7): error C2143: syntax error: missing ';' before '}'",
            r"C:\sx\src\native\src\c.cpp(1): fatal error C1083: Cannot open include file: 'x.h'",
            "dem_walk.cpp.obj : error LNK2019: unresolved external symbol __cpu_model referenced in function f",
            "_native.cp313-win_amd64.pyd : fatal error LNK1120: 1 unresolved externals",
        ])
        g = v.group_errors(log, "C:\\sx\\src")
        self.assertEqual(g["by_file"]["native/src/b.cpp"], 2)
        self.assertEqual(g["by_file"]["native/src/c.cpp"], 1)
        self.assertIn(("native/src/b.cpp", "34", "C2065: 'y': undeclared identifier"), g["errors"])
        self.assertTrue(any(f == "dem_walk.cpp.obj" and m.startswith("LNK2019") for f, _, m in g["errors"]))

    def test_group_errors_ld64(self):
        log = "\n".join([
            "Undefined symbols for architecture x86_64:",
            '  "___cpu_model", referenced from:',
            "      sdim_native::f() in dem_walk.cpp.o",
            "ld: symbol(s) not found for architecture x86_64",
            "clang++: error: linker command failed with exit code 1 (use -v to see invocation)",
            "/Library/Developer/CommandLineTools/usr/bin/c++: error: linker command failed with exit code 1",
            "c++: error: linker command failed with exit code 1 (use -v to see invocation)",
        ])
        g = v.group_errors(log)
        self.assertEqual(g["errors"], [])
        self.assertEqual(len(g["link"]), 6)
        self.assertIn('"___cpu_model", referenced from:', g["link"])

    def test_group_errors_cmake_configure(self):
        log = "\n".join([
            "  -- Could NOT find Python (missing: Development.Module) (found suitable version \"3.11.15\")",
            "  CMake Error at CMakeLists.txt:40 (message):",
            "    sdim: SDIM_REQUIRE_NATIVE is set, but sdim._native cannot be built: no",
            "    Python development headers found",
            "  Call Stack (most recent call first):",
            "    CMakeLists.txt:66 (sdim_without_extension)",
            "",
            "  -- Configuring incomplete, errors occurred!",
        ])
        g = v.group_errors(log)
        self.assertEqual(g["errors"], [])
        self.assertEqual(g["link"], ["CMake Error at CMakeLists.txt:40 (message): sdim: SDIM_REQUIRE_NATIVE is set, "
                                     "but sdim._native cannot be built: no Python development headers found"])

    def test_python_without_headers(self):
        tmp = tempfile.mkdtemp()
        try:
            for extra, want in (([], None), (["--wheel", "x.whl"], "/usr/bin/python3.11")):
                k = v.Kit(v.parse_args(["--work-dir", tmp] + extra))
                out = "/usr/bin/python3.11\n3.11\n%s\n64\n0\ncpython\n0\n" % k.plat.arch
                k.runner.probe = lambda argv, env=None, timeout=120: type("R", (), {"rc": 0, "text": out})()
                self.assertEqual(k.check_python(["/usr/bin/python3.11"], "3.11"), want)
            k = v.Kit(v.parse_args(["--work-dir", tmp]))
            k.headerless["3.11"] = "/usr/bin/python3.11"
            k.find_python = lambda ver: None
            status, detail, _ = k.ph_venv("3.11", "cp311")
            self.assertEqual(status, v.FAIL)
            self.assertIn("/usr/bin/python3.11 has no Python.h", detail)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cpu_model_hint_in_summary(self):
        log = 'Undefined symbols for architecture x86_64:\n  "___cpu_model", referenced from:\n'
        k = v.Kit(v.parse_args(["--fake-platform", "darwin-x86_64"]))
        k.state["phases"]["cp313:build"] = {"status": v.FAIL, "seconds": 1.0, "detail": "build failed",
                                            "errors": v.group_errors(log), "log": "logs/cp313-build.log", "invocation": 1}
        out = k.summary(["cp313:build"], False)
        self.assertTrue(any(l.startswith("!! ld64 cannot resolve ___cpu_model. Run: git apply "
                                         "benchmarks/xplat/macos/apple-cpu-model.patch") for l in out), out)

    def test_parse_pytest(self):
        p = v.parse_pytest("FAILED tests/test_a.py::test_x - AssertionError\n"
                           "========= 1 failed, 80 passed, 1 skipped in 3.10s =========\n")
        self.assertEqual(p["summary"], "1 failed, 80 passed, 1 skipped in 3.10s")
        self.assertEqual(p["failed"], ["FAILED tests/test_a.py::test_x"])
        self.assertEqual(p["counts"], {"passed": 80, "failed": 1, "errors": 0, "skipped": 1})
        p = v.parse_pytest("===== 1 error, 2 passed, 3 skipped in 2.00s =====\n")
        self.assertEqual(p["counts"], {"passed": 2, "failed": 0, "errors": 1, "skipped": 3})

    def test_parse_pytest_ids_relative_to_the_project(self):
        import ntpath
        import posixpath
        text = ("FAILED ..\\..\\src\\tests\\test_law_oracle.py::test_quick[a-1] - assert 1.2 < 0.5\n"
                "ERROR ..\\..\\src\\tests\\test_b.py\n"
                "FAILED D:\\other\\test_c.py::test_y\n")
        p = v.parse_pytest(text, "C:\\sx\\t\\cwd", "C:\\sx\\src", ntpath)
        self.assertEqual(p["failed"], ["FAILED tests/test_law_oracle.py::test_quick[a-1]",
                                       "ERROR tests/test_b.py", "FAILED D:\\other\\test_c.py::test_y"])
        p = v.parse_pytest("FAILED ../../src/tests/test_a.py::test_x\n", "/w/t/cwd", "/w/src", posixpath)
        self.assertEqual(p["failed"], ["FAILED tests/test_a.py::test_x"])

    def test_junit_probe_counts(self):
        xml = ('<testsuites><testsuite><testcase classname="tests.test_native" name="test_ok"/>'
               '<testcase classname="tests.test_native.TestGroup" name="test_bad"><failure/></testcase>'
               '<testcase classname="tests.test_program" name="test_skip"><skipped/></testcase>'
               '<testcase classname="" name="tests/test_circuit.py"><error/></testcase>'
               '<testcase classname="tests.test_unrelated" name="test_ignore"/></testsuite></testsuites>')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "junit.xml")
            with open(path, "w") as f:
                f.write(xml)
            counts = v.parse_junit(path, ["test_native", "test_program", "test_circuit", "test_dem_compact"])
        self.assertEqual(counts["test_native"], {"passed": 1, "failed": 1, "errors": 0, "skipped": 0})
        self.assertEqual(counts["test_program"]["skipped"], 1)
        self.assertEqual(counts["test_circuit"]["errors"], 1)
        self.assertEqual(sum(counts["test_dem_compact"].values()), 0)

    def test_parse_fingerprints(self):
        f = v.parse_fingerprints("--- default, q = 0.001\ncheck against fp.json: 10 equal, 1 changed, 0 missing, 0 new\n"
                                 "CHANGED dem/x\n--- numba, q = 0.001\n"
                                 "check against fp.json: 11 equal, 0 changed, 0 missing, 0 new\n"
                                 "modes: 2, failed: default\n--no-fail: the mismatches above do not fail this run\n")
        self.assertEqual([(m["mode"], m["changed"]) for m in f["modes"]], [("default", 1), ("numba", 0)])
        self.assertEqual(f["keys"], ["default CHANGED dem/x"])
        self.assertTrue(f["no_fail"])
        self.assertEqual((f["changed"], f["total"], f["checked"], f["declared"]), (1, 22, 2, 2))
        f = v.parse_fingerprints("--- numba, q = 3\ncheck against fp.json: 7 equal, 2 changed, 1 missing, 3 new\n"
                                 "modes: 2, failed: numba\n")
        self.assertEqual((f["changed"], f["total"], f["checked"], f["declared"]), (6, 10, 1, 2))

    def test_incomplete_or_changed_fingerprints_are_not_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            k = v.Kit(v.parse_args(["--work-dir", tmp]))
            output = ["--- numba, q = 3\ncheck against fp.json: 7 equal, 0 changed, 0 missing, 0 new\n"
                      "modes: 2, failed: none\n"]
            k.runner.run = lambda *args: v.Result(0, output[0], 0)
            cmd = "python fingerprints.py --all-modes"
            status, _, _ = k.ph_command("3.13", "cp313", cmd, "fingerprints", 1)
            self.assertEqual(status, v.FAIL)
            output[0] = ("--- numba, q = 3\ncheck against fp.json: 7 equal, 1 changed, 0 missing, 0 new\n"
                         "modes: 1, failed: numba\n")
            status, _, _ = k.ph_command("3.13", "cp313", cmd + " --no-fail", "fingerprints", 1)
            self.assertEqual(status, v.WARN)
            status, _, _ = k.ph_command("3.13", "cp313", cmd, "fingerprints", 1)
            self.assertEqual(status, v.FAIL)


class SummaryTest(unittest.TestCase):
    def test_finish_ends_with_one_paste_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            k = v.Kit(v.parse_args(["--work-dir", tmp, "--keep"]))
            os.makedirs(k.logs)
            os.makedirs(k.wheels_dir)
            k.order = ["env"]
            k.state["phases"]["env"] = {"status": v.PASS, "seconds": 0, "detail": "", "invocation": 1}
            k.state["invocations"] = [{"n": 1, "started": "now", "level": "compile", "argv": []}]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(k.finish(), 0)
            text = output.getvalue()
            self.assertEqual(text.count("COPY FROM HERE"), 1)
            self.assertEqual(text.count("COPY UNTIL HERE"), 1)
            self.assertIn("COPY UNTIL HERE", text.splitlines()[-1])

    def test_failed_build_block(self):
        k = v.Kit(v.parse_args(["--fake-platform", "win-amd64"]))
        ph, names = k.state["phases"], ["env", "snapshot", "cp313:venv", "cp313:build"]
        for n in names:
            ph[n] = {"status": v.PASS, "seconds": 1.0, "detail": ""}
        errors = [("native/src/f%02d.cpp" % (i % 22), str(i), "C2065: 'x%d': undeclared identifier" % i) for i in range(60)]
        link = ["CMake Error at native/CMakeLists.txt:12", "LINK : fatal error LNK1104", "x"]
        ph["cp313:build"].update(status=v.FAIL, log="logs/cp313-build.log", errors={
            "errors": errors, "by_file": {f: 3 for f, _, _ in errors}, "failed_targets": ["a.obj"] * 22, "link": link})
        block = k.paste_block(names, False, k.summary(names, False), "C:\\sx\\sdim-xplat-win-amd64-462192d4.zip", 0, 0)
        self.assertLessEqual(len(block), v.SUMMARY_MAX_LINES, "\n".join(block))
        self.assertTrue(block[-1].startswith("SEND BACK: ") and "sdim-xplat-win-amd64-462192d4.zip" in block[-1], block[-1])
        shown = [l for l in block if l.startswith("  native/src/") or l.startswith("  link/cmake: ")]
        self.assertEqual(len(shown), 40)
        self.assertIn("  ... 23 more errors in report.md and logs/cp313-build.log", block)
        k.summary = lambda names, ok, compact=False: ["y"] * 80
        ok_block = k.paste_block(names[:3], True, ["x"] * 80, "C:\\sx\\z.zip", 0, 0)
        self.assertEqual(len(ok_block), v.SUMMARY_MAX_LINES)
        self.assertEqual(ok_block[-2:], ["... (truncated; everything is in report.md)", "zip: z.zip (in the work dir)"])

    def test_release_summary_fits(self):
        k = v.Kit(v.parse_args(["--fake-platform", "win-amd64", "--level", "release"]))
        ph, names = k.state["phases"], ["env", "snapshot"]
        ph["env"] = {"status": v.PASS, "seconds": 1, "detail": "cl 19.44"}
        ph["snapshot"] = {"status": v.PASS, "seconds": 1, "detail": "530 files"}
        for cp in ("cp311", "cp312", "cp313", "cp314"):
            whl = "sdim-1.4.0-%s-%s-win_amd64.whl" % (cp, cp)
            rows = [("venv", {"detail": "3.x.y AMD64 MSC"}),
                    ("build", {"detail": whl, "cmake_compiler": "MSVC 19.44", "cmake_generator": "ninja",
                               "msvc_runtime_flags": ["MT"]}),
                    ("inspect", {"inspect": {"wheel": whl, "sha256": "ab" * 32, "msvc_runtime_imports": [],
                                             "msvc_runtime_flags": ["MT"]}}),
                    ("repair", {"repair": {"wheel": whl, "sha256": "cd" * 32, "added": []}}),
                    ("install", {}), ("import", {}), ("1-report", {"detail": "sdim backend: native"}),
                    ("2-shepherd", {}),
                    ("3-fingerprints", {"fingerprints": {"modes": [{"mode": m, "equal": 40, "changed": 0, "missing": 0,
                                                                     "new": 0} for m in ("default", "numba", "x", "y")],
                                                         "keys": [], "final": "modes: 4, failed: none", "no_fail": True}}),
                    ("4-pytest", {"pytest": {"summary": "900 passed in 300s", "failed": []}})]
            for name, extra in rows:
                n = "%s:%s" % (cp, name)
                ph[n] = dict({"status": v.PASS, "seconds": 10.0, "detail": ""}, **extra)
                names.append(n)
        ph["cp312:4-pytest"].update(status=v.FAIL, detail="2 failed, 898 passed",
                                     pytest={"summary": "2 failed, 898 passed in 300s",
                                             "failed": ["FAILED tests/test_a.py::t1", "FAILED tests/test_b.py::t2"]})
        full = k.summary(names, False)
        self.assertGreater(len(full), v.SUMMARY_MAX_LINES)
        short = k.summary(names, False, compact=True)
        self.assertLessEqual(len(short) + 1, v.SUMMARY_MAX_LINES, "\n".join(short))
        text = "\n".join(short)
        self.assertIn("FAIL", text)
        self.assertIn("tests/test_b.py::t2", text)
        self.assertIn("cp311 (10 phases)", text)
        self.assertEqual(sum(l.startswith("wheel ") for l in short), 4)
        self.assertEqual(sum(l.startswith("repaired ") for l in short), 4)
        self.assertTrue(any(l.startswith("PASS") and "cp312:3-fingerprints" in l for l in short))


class ResumeTest(unittest.TestCase):
    def test_resume_invalidates_changed_level_or_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = os.path.join(tmp, "wheel.whl")
            with open(wheel, "wb") as f:
                f.write(b"first")
            k = v.Kit(v.parse_args(["--work-dir", tmp, "--wheel", wheel, "--resume"]))
            k.reconcile_resume()
            k.state["invocations"].append({"n": 1})
            k.state["phases"]["cp313:2-pytest"] = {"status": v.PASS}
            k.reconcile_resume()
            self.assertIn("cp313:2-pytest", k.state["phases"])
            k.args.level = "quick"
            k.reconcile_resume()
            self.assertFalse(k.state["phases"])
            k.state["phases"]["cp313:2-pytest"] = {"status": v.PASS}
            with open(wheel, "wb") as f:
                f.write(b"second")
            k.reconcile_resume()
            self.assertFalse(k.state["phases"])

    def test_resume_recreates_a_removed_venv_for_pending_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            k = v.Kit(v.parse_args(["--work-dir", tmp, "--resume"]))
            k.state["phases"] = {"cp313:venv": {"status": v.PASS},
                                 "cp313:1-report": {"status": v.PASS},
                                 "cp313:2-pytest": {"status": v.SKIP},
                                 "env": {"status": v.PASS}}
            cmds = [("report", "report"), ("pytest", "pytest")]
            k.invalidate_missing_venv("cp313", cmds)
            self.assertEqual(list(k.state["phases"]), ["env"])

    @unittest.skipUnless(shutil.which("git"), "git is required for candidate snapshots")
    def test_candidate_uses_committed_tree_not_current_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = os.path.join(tmp, "repo")
            os.makedirs(repo)

            def git(*args):
                return subprocess.check_output(["git", "-C", repo, "-c", "user.name=Kit Test",
                                                "-c", "user.email=kit@example.invalid"] + list(args),
                                               stderr=subprocess.STDOUT).decode().strip()

            git("init", "-q")
            with open(os.path.join(PROJECT, "pyproject.toml"), encoding="utf-8") as f:
                project = f.read()
            with open(os.path.join(repo, "pyproject.toml"), "w", encoding="utf-8") as f:
                f.write(project)
            with open(os.path.join(repo, "marker"), "w") as f:
                f.write("candidate")
            git("add", "pyproject.toml", "marker")
            git("commit", "-q", "-m", "candidate")
            sha = git("rev-parse", "HEAD")
            with open(os.path.join(repo, "marker"), "w") as f:
                f.write("newer checkout")
            git("add", "marker")
            git("commit", "-q", "-m", "newer checkout")
            checkout = git("rev-parse", "HEAD")
            with open(os.path.join(repo, "pyproject.toml"), "w") as f:
                f.write("not valid toml")
            k = v.Kit(v.parse_args(["--candidate", sha, "--project", repo, "--work-dir", os.path.join(tmp, "work")]))
            os.makedirs(k.logs)
            k.detect_compiler = lambda: (True, "test compiler")
            status, _, _ = k.ph_env()
            self.assertEqual(status, v.PASS)
            self.assertEqual(k.state["info"]["checkout_commit"], checkout)
            self.assertIn("differs; candidate snapshot is tested", "\n".join(k.summary([], True)))
            status, _, _ = k.ph_snapshot()
            self.assertEqual(status, v.PASS)
            with open(os.path.join(k.src, "marker")) as f:
                self.assertEqual(f.read(), "candidate")
            self.assertEqual(k.pyproject, v.parse_toml(project))
            self.assertEqual(k.common_env()["NUMBA_CACHE_DIR"], os.path.join(k.work, "numba-cache"))
            self.assertEqual(k.common_env()["PYTHONPYCACHEPREFIX"], os.path.join(k.work, "pycache"))
            rc, output = dry_run("--candidate", "0" * 40, "--project", repo, "--work-dir", os.path.join(tmp, "work"))
            self.assertEqual(rc, 2)
            self.assertIn("FAIL preflight: Candidate", output)
            self.assertEqual(output.count("COPY FROM HERE"), 1)
            self.assertIn("SEND BACK: this block (no zip was created)", output)

    def test_source_change_invalidates_builds(self):
        tmp = tempfile.mkdtemp()
        try:
            k = v.Kit(v.parse_args(["--work-dir", tmp]))
            os.makedirs(os.path.join(k.src, "native"))
            with open(os.path.join(k.src, "native", "cpu.cpp"), "w") as f:
                f.write("int a;\n")
            self.assertEqual(k.note_tree_change(), "")
            k.state["phases"].update({"cp313:venv": {}, "cp313:build": {}, "cp313:2-pytest": {}, "env": {}})
            self.assertEqual(k.note_tree_change(), "")
            with open(os.path.join(k.src, "native", "cpu.cpp"), "w") as f:
                f.write("int b;\n")
            self.assertIn("sources changed", k.note_tree_change())
            self.assertEqual(sorted(k.state["phases"]), ["cp313:venv", "env"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_zip_has_only_mismatched_dumps(self):
        tmp = tempfile.mkdtemp()
        try:
            k = v.Kit(v.parse_args(["--work-dir", tmp]))
            for tag, name in (("cp312", "q=7__rep__dem__text.txt"), ("cp313", "q=7__rep__dem__text.txt"),
                              ("cp313", "q=2__rot__sample.txt")):
                os.makedirs(os.path.join(k.dump_root, tag), exist_ok=True)
                with open(os.path.join(k.dump_root, tag, name), "w") as f:
                    f.write(tag + name)
            k.state["phases"]["cp313:4-fingerprints"] = {"fingerprints": {"keys": ["numba CHANGED q=7/rep/dem/text"]}}
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                self.assertEqual(k.zip_dumps(z), (1, 3))
            with zipfile.ZipFile(buf) as z:
                self.assertEqual(sorted(z.namelist()), ["fingerprint-dump/SHA256SUMS",
                                                        "fingerprint-dump/cp313/q=7__rep__dem__text.txt"])
                self.assertEqual(len(z.read("fingerprint-dump/SHA256SUMS").splitlines()), 3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class RedactTest(unittest.TestCase):
    def test_redaction(self):
        r = v.Redactor(extra_paths=["/Users/alice/sdim-xplat-work-arm64"], names={"alice"}, hosts={"alices-mbp.local", "alices-mbp"})
        text = ("/Users/alice/sdim-xplat-work-arm64/logs/x.log on alices-mbp.local (alices-mbp) user alice "
                "ip 192.168.1.20 mac 3c:22:fb:01:02:03 token ghp_" + "a" * 36 +
                " GITHUB_TOKEN=abc PASSWORD: hunter2 Serial Number: C02XYZ123 version 10.0.26100.0 cl 19.44.35211")
        out = r(text)
        for leak in ("alice", "192.168", "3c:22", "ghp_", "abc", "hunter2", "C02XYZ123"):
            self.assertNotIn(leak, out)
        self.assertIn("<dir>/logs/x.log", out)
        self.assertIn("10.0.26100.0", out)
        self.assertIn("19.44.35211", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
