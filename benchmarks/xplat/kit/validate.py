#!/usr/bin/env python3
"""Cross-platform validation kit for sdim's wheels (Windows/MSVC, macOS/Apple clang, Linux).

Run from the root of a checkout:

    python3 benchmarks/xplat/kit/validate.py --level compile              (macOS, Linux)
    py -3.13 benchmarks\\xplat\\kit\\validate.py --level compile           (Windows)

See README.md next to this file. Standard library only; runs under Python 3.8+. It reads the
build environment, test requirements and test commands from pyproject.toml ([tool.cibuildwheel]),
builds the wheel with the platform's compiler (SDIM_REQUIRE_NATIVE=1, so it never falls back to a
pure-Python wheel), installs it into a fresh venv and runs the tests. Everything it writes stays in
its work directory. It never pushes, commits or uploads anything; it uses the network only for pip
(and uv with --install-pythons).
"""
from __future__ import annotations

import argparse
import datetime
import fnmatch
import hashlib
import json
import ntpath
import os
import platform
import posixpath
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile

KIT_VERSION = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LEVELS = ("compile", "quick", "standard", "release")
ALL_PYTHONS = ("3.11", "3.12", "3.13", "3.14")
FAKE_PLATFORMS = ("win-amd64", "darwin-arm64", "darwin-x86_64", "linux-x86_64")
MSVC_RUNTIME_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll",
                     "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "concrt140.dll")
# Environment variables whose values may appear in the report.
ENV_ALLOWLIST = ("SDIM_REQUIRE_NATIVE", "SDIM_NO_NATIVE", "SDIM_NATIVE_ISA", "MACOSX_DEPLOYMENT_TARGET",
                 "ARCHFLAGS", "_PYTHON_HOST_PLATFORM", "CMAKE_GENERATOR", "CMAKE_BUILD_PARALLEL_LEVEL",
                 "PIP_ONLY_BINARY", "VSCMD_VER", "VCToolsVersion", "WindowsSDKVersion", "PROCESSOR_ARCHITECTURE")
SUMMARY_MAX_LINES = 60
# cibuildwheel's repair command where pyproject.toml sets none. Linux is not mirrored: auditwheel
# needs cibuildwheel's manylinux container.
DEFAULT_REPAIR = {"darwin": "delocate-wheel --require-archs {delocate_archs} -w {dest_dir} -v {wheel}"}
REPAIR_TOOL_PACKAGES = {"delvewheel": "delvewheel", "delocate-wheel": "delocate", "delocate-listdeps": "delocate",
                        "auditwheel": "auditwheel"}


# --------------------------------------------------------------------------------------------
# TOML: tomllib on 3.11+, otherwise a small reader for the subset pyproject.toml uses.
# --------------------------------------------------------------------------------------------

class _MiniToml:
    """Tables, arrays of tables, dotted keys, strings, numbers, booleans, arrays, inline tables."""

    KEY = re.compile(r"[A-Za-z0-9_-]+")
    SCALAR = re.compile(r"true|false|[+-]?[0-9][0-9_]*(\.[0-9_]+)?([eE][+-]?[0-9]+)?")

    def __init__(self, text):
        self.s = text
        self.i = 0

    def error(self, msg):
        raise ValueError("TOML line %d: %s" % (self.s.count("\n", 0, self.i) + 1, msg))

    def skip_ws(self, newlines=False):
        while self.i < len(self.s):
            c = self.s[self.i]
            if c in " \t\r" or (newlines and c == "\n"):
                self.i += 1
            elif c == "#":
                while self.i < len(self.s) and self.s[self.i] != "\n":
                    self.i += 1
            else:
                break

    def parse(self):
        root = {}
        current = root
        while True:
            self.skip_ws(newlines=True)
            if self.i >= len(self.s):
                return root
            if self.s.startswith("[[", self.i):
                self.i += 2
                keys = self.key()
                self.expect("]]")
                current = {}
                self.walk(root, keys[:-1]).setdefault(keys[-1], []).append(current)
            elif self.s[self.i] == "[":
                self.i += 1
                keys = self.key()
                self.expect("]")
                current = self.walk(root, keys)
            else:
                keys = self.key()
                self.expect("=")
                value = self.value()
                self.walk(current, keys[:-1])[keys[-1]] = value
            self.skip_ws()
            if self.i < len(self.s) and self.s[self.i] != "\n":
                self.error("expected end of line")

    @staticmethod
    def walk(table, keys):
        for k in keys:
            nxt = table.setdefault(k, {})
            table = nxt[-1] if isinstance(nxt, list) else nxt
        return table

    def expect(self, tok):
        self.skip_ws()
        if not self.s.startswith(tok, self.i):
            self.error("expected %r" % tok)
        self.i += len(tok)

    def key(self):
        keys = []
        while True:
            self.skip_ws()
            if self.s[self.i] in "\"'":
                keys.append(self.string())
            else:
                m = self.KEY.match(self.s, self.i)
                if not m:
                    self.error("bad key")
                keys.append(m.group(0))
                self.i = m.end()
            self.skip_ws()
            if self.i < len(self.s) and self.s[self.i] == ".":
                self.i += 1
                continue
            return keys

    def string(self):
        s = self.s
        if s.startswith('"""', self.i) or s.startswith("'''", self.i):
            q = s[self.i:self.i + 3]
            end = s.index(q, self.i + 3)
            raw = s[self.i + 3:end]
            self.i = end + 3
            if raw.startswith("\n"):
                raw = raw[1:]
            return raw if q == "'''" else self.unescape(raw)
        q = s[self.i]
        end = self.i + 1
        while s[end] != q:
            if q == '"' and s[end] == "\\":
                end += 1
            if s[end] == "\n":
                self.error("newline in string")
            end += 1
        raw = s[self.i + 1:end]
        self.i = end + 1
        return raw if q == "'" else self.unescape(raw)

    @staticmethod
    def unescape(raw):
        table = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "r": "\r", "b": "\b", "f": "\f"}

        def sub(m):
            e = m.group(1)
            return chr(int(e[1:], 16)) if e[0] in "uU" else table[e]
        return re.sub(r"\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)", sub, raw)

    def value(self):
        self.skip_ws()
        s = self.s
        c = s[self.i]
        if c in "\"'":
            return self.string()
        if c == "[":
            self.i += 1
            out = []
            while True:
                self.skip_ws(newlines=True)
                if s[self.i] == "]":
                    self.i += 1
                    return out
                out.append(self.value())
                self.skip_ws(newlines=True)
                if s[self.i] == ",":
                    self.i += 1
        if c == "{":
            self.i += 1
            out = {}
            while True:
                self.skip_ws()
                if s[self.i] == "}":
                    self.i += 1
                    return out
                keys = self.key()
                self.expect("=")
                self.walk(out, keys[:-1])[keys[-1]] = self.value()
                self.skip_ws()
                if s[self.i] == ",":
                    self.i += 1
        m = self.SCALAR.match(s, self.i)
        if not m:
            self.error("unsupported value")
        self.i = m.end()
        tok = m.group(0)
        if tok in ("true", "false"):
            return tok == "true"
        tok = tok.replace("_", "")
        return float(tok) if ("." in tok or "e" in tok.lower()) else int(tok)


def load_toml(path):
    with open(path, "rb") as f:
        text = f.read().decode("utf-8")
    return parse_toml(text)


def parse_toml(text):
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        return _MiniToml(text).parse()
    return tomllib.loads(text)


# --------------------------------------------------------------------------------------------
# Platforms and [tool.cibuildwheel]: the options cibuildwheel would use for one identifier.
# --------------------------------------------------------------------------------------------

class Plat:
    """The target platform: os in {windows, darwin, linux}; arch AMD64 (Windows), arm64/x86_64."""

    def __init__(self, os_name, arch, fake=False):
        self.os = os_name
        self.arch = arch
        self.fake = fake
        self.path = ntpath if os_name == "windows" else posixpath

    @property
    def key(self):
        return {"windows": "win-amd64", "darwin": "darwin-" + self.arch, "linux": "linux-" + self.arch}[self.os]

    @property
    def ci_platform(self):
        return {"windows": "windows", "darwin": "macos", "linux": "linux"}[self.os]

    def ident(self, pyver):
        cp = "cp" + pyver.replace(".", "")
        if self.os == "windows":
            return cp + "-win_amd64"
        if self.os == "darwin":
            return cp + "-macosx_" + self.arch
        return cp + "-manylinux_" + self.arch

    def deployment_target(self, cfg_env):
        """cibuildwheel: MACOSX_DEPLOYMENT_TARGET from the config, raised to 11.0 on arm64."""
        target = cfg_env.get("MACOSX_DEPLOYMENT_TARGET", "10.13" if self.arch == "x86_64" else "11.0")
        if self.arch == "arm64" and tuple(int(x) for x in target.split(".")) < (11, 0):
            target = "11.0"
        return target

    def expected_wheel_platform(self, cfg_env):
        if self.os == "windows":
            return "win_amd64"
        if self.os == "darwin":
            return "macosx_%s_%s" % (self.deployment_target(cfg_env).replace(".", "_"), self.arch)
        return "linux_" + self.arch

    def arch_prefix(self):
        """macOS: every child runs under an explicit `arch`, so a universal2 Python picks our slice."""
        return ["arch", "-" + self.arch] if self.os == "darwin" else []


def detect_platform():
    machine = platform.machine()
    if sys.platform == "win32":
        arch = os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get("PROCESSOR_ARCHITECTURE") or machine
        return Plat("windows", "AMD64" if arch.upper() in ("AMD64", "X86_64") else arch)
    if sys.platform == "darwin":
        return Plat("darwin", "arm64" if machine == "arm64" else "x86_64")
    return Plat("linux", machine)


def fake_platform(key):
    os_name, arch = key.split("-", 1)
    return Plat({"win": "windows"}.get(os_name, os_name), "AMD64" if arch == "amd64" else arch, fake=True)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _as_env(value):
    if isinstance(value, dict):
        return {k: str(v) for k, v in value.items()}
    out = {}
    for tok in shlex.split(value or ""):
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def _selected(ident, patterns):
    pats = []
    for p in _as_list(patterns):
        pats.extend(p.split())
    return any(fnmatch.fnmatch(ident, p) for p in pats)


def cibw_options(pyproject, plat, ident):
    """environment, test-environment, test-requires, test-command and whether ident is built.

    As cibuildwheel: [tool.cibuildwheel], then [tool.cibuildwheel.<platform>], then every matching
    [[tool.cibuildwheel.overrides]] in order (inherit.<key> = "append"/"prepend" merges)."""
    cfg = pyproject.get("tool", {}).get("cibuildwheel", {})
    keys = ("environment", "test-environment", "test-requires", "test-command", "build", "skip",
            "repair-wheel-command")
    opts = {k: cfg.get(k) for k in keys}
    for k, v in cfg.get(plat.ci_platform, {}).items():
        if k in keys:
            opts[k] = v
    applied = []
    for n, ov in enumerate(cfg.get("overrides", [])):
        if not _selected(ident, ov.get("select")):
            continue
        applied.append("overrides[%d] select=%s" % (n, ov.get("select")))
        inherit = ov.get("inherit", {})
        for k, v in ov.items():
            if k in ("select", "inherit") or k not in keys:
                continue
            mode = inherit.get(k, "none")
            if mode in ("append", "prepend") and opts.get(k) is not None:
                if k in ("environment", "test-environment"):
                    first, second = (_as_env(opts[k]), _as_env(v)) if mode == "append" else (_as_env(v), _as_env(opts[k]))
                    merged = dict(first)
                    merged.update(second)
                    opts[k] = merged
                else:
                    a, b = _as_list(opts[k]), _as_list(v)
                    opts[k] = a + b if mode == "append" else b + a
            else:
                opts[k] = v
    return {
        "environment": _as_env(opts["environment"]),
        "test-environment": _as_env(opts["test-environment"]),
        "test-requires": _as_list(opts["test-requires"]),
        "test-command": _as_list(opts["test-command"]),
        "repair-wheel-command": _as_list(opts["repair-wheel-command"]),
        "overrides": applied,
        "built": _selected(ident, opts["build"] or "*") and not _selected(ident, opts["skip"]),
    }


def cmd_split(cmd, plat):
    """shlex.split; on Windows without backslash escapes, as cmd.exe (C:\\Windows stays as it is)."""
    if plat.os != "windows":
        return shlex.split(cmd)
    lex = shlex.shlex(cmd, posix=True)
    lex.whitespace_split = True
    lex.escape = ""
    lex.commenters = ""
    return list(lex)


def split_command(cmd, project, python, plat):
    """A test-command as argv: split first, then {project} substituted and `python` -> the venv's."""
    argv = cmd_split(cmd, plat)
    out = []
    for a in argv:
        if "{project}" in a:
            a = a.replace("{project}", project)
            if plat.os == "windows":
                a = a.replace("/", "\\")
        out.append(a)
    if out and out[0] == "python":
        out[0] = python
    return out


def join_tokens(tokens):
    """The inverse of shlex.split that leaves {project}/... unquoted, so the printed commands stay readable."""
    return " ".join(t if re.match(r"^[^\s'\"\\]+$", t) else shlex.quote(t) for t in tokens)


def env_get(env, key, default=None):
    """Case-insensitive lookup: Windows environment names are case-insensitive."""
    for k, v in env.items():
        if k.upper() == key.upper():
            return v
    return default


def parse_vcvars(text):
    """The environment printed after vcvars64.bat: the VCVARS-JSON line, else the output of `set`."""
    lines = text.splitlines()
    for line in lines:
        if line.startswith("VCVARS-JSON"):
            try:
                return json.loads(line[len("VCVARS-JSON"):])
            except ValueError:
                return {}
    env = {}
    for line in lines:
        k, sep, v = line.partition("=")
        if sep and k:
            env[k] = v
    return env


def compiler_hint(plat, first):
    """What to do about a failing `c++ --version`, chosen from the first line it printed."""
    if plat.os != "darwin":
        return " Install g++ or clang++, or set CXX."
    if "Bad CPU type" in first:
        return " Rosetta is missing: softwareupdate --install-rosetta --agree-to-license"
    if "license" in first.lower():
        return (" Accept the Xcode license (sudo xcodebuild -license accept), or use the command line tools: "
                "DEVELOPER_DIR=/Library/Developer/CommandLineTools python3 benchmarks/xplat/kit/validate.py ... --resume")
    return " Run: xcode-select --install"


def classify(cmd):
    if "b.report()" in cmd:
        return "report"
    if " -m pip install" in cmd and "shepherd" in cmd:
        return "shepherd"
    if "fingerprints.py" in cmd:
        return "fingerprints"
    if " -m pytest" in cmd:
        return "pytest"
    return "cmd"


# --------------------------------------------------------------------------------------------
# Binary inspection: PE imports (Windows .pyd), ELF DT_NEEDED (Linux .so); Mach-O via otool.
# --------------------------------------------------------------------------------------------

def pe_imports(path):
    """The DLL names of the import and delay-import tables of a PE32+ (or PE32) file."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("no PE signature")
    nsect, = struct.unpack_from("<H", data, pe + 6)
    opt_size, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", data, opt)
    dd = opt + (112 if magic == 0x20B else 96)
    sections = []
    for k in range(nsect):
        s = opt + opt_size + 40 * k
        vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((va, max(vsize, rawsize), rawptr))

    def off(rva):
        for va, size, raw in sections:
            if va <= rva < va + size:
                return rva - va + raw
        raise ValueError("RVA %#x outside the sections" % rva)

    def cstr(rva):
        o = off(rva)
        return data[o:data.index(b"\0", o)].decode("ascii", "replace")

    names = []
    imp_rva, _ = struct.unpack_from("<II", data, dd + 8 * 1)
    if imp_rva:
        o = off(imp_rva)
        while True:
            ilt, _, _, name_rva, iat = struct.unpack_from("<IIIII", data, o)
            if not (ilt or name_rva or iat):
                break
            names.append(cstr(name_rva))
            o += 20
    dl_rva, _ = struct.unpack_from("<II", data, dd + 8 * 13)
    if dl_rva:
        o = off(dl_rva)
        while True:
            _, name_rva = struct.unpack_from("<II", data, o)
            if not name_rva:
                break
            names.append(cstr(name_rva) + " (delay-load)")
            o += 32
    return names


def elf_needed(path):
    """DT_NEEDED entries of a 64-bit little-endian ELF file."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF file")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + k * shentsize) for k in range(shnum)]
    out = []
    for s in secs:
        if s[1] != 6:  # SHT_DYNAMIC
            continue
        strtab = secs[s[6]]
        for o in range(s[4], s[4] + s[5], 16):
            tag, val = struct.unpack_from("<qQ", data, o)
            if tag == 0:
                break
            if tag == 1:
                p = strtab[4] + val
                out.append(data[p:data.index(b"\0", p)].decode())
    return out


# --------------------------------------------------------------------------------------------
# Log analysis: every compile and link error grouped by file; pytest and fingerprint summaries.
# --------------------------------------------------------------------------------------------

_ERR_PATTERNS = [
    # GCC / Clang:  path:line:col: error: message   (also "fatal error")
    re.compile(r"^(?P<file>(?:[A-Za-z]:)?[^:\s][^:]*?):(?P<line>\d+)(?::\d+)?: (?:fatal )?error: (?P<msg>.*)$"),
    # MSVC:  path(line[,col]): error C1234: message
    re.compile(r"^(?P<file>.+?)\((?P<line>\d+)(?:,\d+)?\)\s*: (?:fatal )?error (?P<code>[A-Z]+\d+)\s*: (?P<msg>.*?)(?: \[[^\]]*\.vcxproj\])?$"),
    # MSVC link:  file.obj : error LNK2019: ...   /   LINK : fatal error LNK1104: ...
    re.compile(r"^(?P<file>\S.*?)\s*: (?:fatal )?error (?P<code>LNK\d+)\s*: (?P<msg>.*?)(?: \[[^\]]*\.vcxproj\])?$"),
]
_LINK_PATTERNS = [
    re.compile(r"(?P<msg>undefined reference to .*)$"),
    re.compile(r"^(?P<msg>Undefined symbols for architecture .*)$"),
    re.compile(r"^\s*(?P<msg>\"_[^\"]+\", referenced from:.*)$"),
    re.compile(r"^\s*(?P<msg>ld: .*)$"),
    re.compile(r"^(?P<msg>(?:\S*/)?(?:clang(?:\+\+)?|c\+\+|cc): error: linker command failed.*)$"),
    re.compile(r"^(?P<msg>collect2: error: .*)$"),
    re.compile(r"(?P<msg>sdim: SDIM_REQUIRE_NATIVE is set, but sdim._native cannot be built.*)$"),
]
_FAILED_TU = re.compile(r"^FAILED: (?:\[code=\d+\] )?(?P<obj>\S+)")


def group_errors(text, src_root=None):
    """{"errors": [(file, line, msg)], "by_file": {file: n}, "failed_targets": [...], "link": [...]}"""
    errors, seen, link, failed = [], set(), [], []
    roots = []
    if src_root:
        roots = sorted({src_root, src_root.replace("\\", "/"), src_root.replace("/", "\\")}, key=len, reverse=True)
    cmake = None  # the lines of a "CMake Error ..." message, which CMake wraps over several lines

    def add_link(msg):
        if msg not in link:
            link.append(msg)

    for raw in text.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw).rstrip()
        line = re.sub(r"^\s*\d+>", "", line).strip()  # MSBuild's "12>" prefix
        if cmake is not None:
            if line and len(cmake) < 8 and not line.startswith(("Call Stack", "-- ", "CMake Error")):
                cmake.append(line)
                continue
            add_link(" ".join(cmake)[:400])
            cmake = None
        if line.startswith("CMake Error"):
            cmake = [line]
            continue
        m = _FAILED_TU.match(line)
        if m:
            if m.group("obj") not in failed:
                failed.append(m.group("obj"))
            continue
        for pat in _ERR_PATTERNS:
            m = pat.match(line)
            if m:
                f = m.group("file").strip()
                for root in roots:
                    if f.lower().startswith(root.lower()):
                        f = f[len(root):].lstrip("\\/")
                        break
                f = f.replace("\\", "/")
                msg = m.group("msg").strip()
                code = m.groupdict().get("code")
                if code:
                    msg = code + ": " + msg
                key = (f, m.groupdict().get("line") or "", msg)
                if key not in seen:
                    seen.add(key)
                    errors.append(key)
                break
        else:
            for pat in _LINK_PATTERNS:
                m = pat.search(line)
                if m:
                    add_link(m.group("msg"))
                    break
    if cmake:
        add_link(" ".join(cmake)[:400])
    by_file = {}
    for f, _, _ in errors:
        by_file[f] = by_file.get(f, 0) + 1
    return {"errors": errors, "by_file": by_file, "failed_targets": failed, "link": link}


def parse_pytest(text, cwd=None, src=None, path=os.path):
    """pytest's summary line and FAILED/ERROR ids. pytest prints the ids relative to its working directory
    (..\\..\\src\\tests\\... on Windows); with cwd and src they are made relative to the project (tests/...)."""
    summary = ""
    for line in text.splitlines():
        s = line.strip().strip("=").strip()
        if re.match(r"^(\d+ \w+(, )?)+.* in [\d.]+s", s) or s.startswith("no tests ran in"):
            summary = s

    def project_relative(entry):
        kind, _, nodeid = entry.partition(" ")
        fname, sep, rest = nodeid.partition("::")
        if cwd and src and fname:
            try:
                rel = path.relpath(path.normpath(path.join(cwd, fname)), src)
            except ValueError:  # another drive on Windows
                rel = ""
            if rel and not rel.startswith(".."):
                fname = rel.replace("\\", "/")
        return kind + " " + fname + sep + rest

    failed = [project_relative(l.split(" - ")[0].strip()) for l in text.splitlines() if re.match(r"^(FAILED|ERROR) ", l)]
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for number, name in re.findall(r"(\d+) (passed|failed|errors?|skipped)\b", summary):
        counts["errors" if name in ("error", "errors") else name] = int(number)
    for number, name in re.findall(r"(\d+) (xpassed|xfailed)\b", summary):
        counts["passed" if name == "xpassed" else "skipped"] += int(number)
    return {"summary": summary, "failed": failed, "counts": counts}


def parse_junit(path, stems):
    root = ET.parse(path).getroot()
    counts = {stem: {"passed": 0, "failed": 0, "errors": 0, "skipped": 0} for stem in stems}
    for case in root.iter("testcase"):
        label = case.get("classname", "") + "." + case.get("name", "")
        for stem in stems:
            if re.search(r"(?:^|[./\\])" + re.escape(stem) + r"(?:[./\\:]|$)", label):
                result = ("errors" if case.find("error") is not None else
                          "failed" if case.find("failure") is not None else
                          "skipped" if case.find("skipped") is not None else "passed")
                counts[stem][result] += 1
                break
    return counts


def parse_fingerprints(text):
    modes, current, keys = [], "default", []
    for line in text.splitlines():
        m = re.match(r"^--- (.+?), q = ", line)
        if m:
            current = m.group(1)
        m = re.match(r"^check against .*?: (\d+) equal, (\d+) changed, (\d+) missing, (\d+) new", line)
        if m:
            modes.append({"mode": current, "equal": int(m.group(1)), "changed": int(m.group(2)),
                          "missing": int(m.group(3)), "new": int(m.group(4))})
        m = re.match(r"^(CHANGED|MISSING|NEW) +(\S+)", line)
        if m:
            keys.append("%s %s %s" % (current, m.group(1), m.group(2)))
    final = [l for l in text.splitlines() if l.startswith("modes: ")]
    declared = re.match(r"^modes: (\d+), failed: (.+)$", final[-1]) if final else None
    changed = sum(m["changed"] + m["missing"] + m["new"] for m in modes)
    total = sum(m["equal"] + m["changed"] + m["missing"] for m in modes)
    return {"modes": modes, "keys": keys, "final": final[-1] if final else "",
            "no_fail": "--no-fail: the mismatches above" in text,
            "changed": changed, "total": total, "checked": len(modes),
            "declared": int(declared.group(1)) if declared else len(modes),
            "valid_final": bool(declared)}


# --------------------------------------------------------------------------------------------
# Redaction of everything meant to leave the machine (summary, report.md/json, the zip).
# --------------------------------------------------------------------------------------------

class Redactor:
    TOKENS = [re.compile(p) for p in (
        r"gh[pousr]_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"pypi-[A-Za-z0-9_-]{20,}",
        r"AKIA[0-9A-Z]{16}", r"xox[abprs]-[A-Za-z0-9-]{10,}", r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}=*")]
    SECRET_ASSIGN = re.compile(r"(?i)\b([A-Z0-9_]*(?:TOKEN|PASSWORD|PASSWD|SECRET|API_?KEY)[A-Z0-9_]*)\s*([=:])\s*\S+")
    IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
    IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){4,7}[0-9a-fA-F]{1,4}\b")
    MAC = re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b")
    SERIAL = re.compile(r"(?i)(serial(?: number)?|hardware uuid|platform uuid|provisioning udid)\s*[:=]\s*\S+")

    def __init__(self, extra_paths=(), names=None, hosts=None):
        home = os.path.expanduser("~")
        pairs = []
        paths = [p for p in list(extra_paths) + [home, os.environ.get("USERPROFILE", "")] if p and len(p) > 3]
        for p in sorted(set(paths), key=len, reverse=True):
            for v in sorted({p, p.replace("\\", "/"), p.replace("/", "\\"), p.replace("\\", "\\\\")}, key=len, reverse=True):
                pairs.append((re.compile(re.escape(v), re.I), "~" if p in (home, os.environ.get("USERPROFILE")) else "<dir>"))
        if names is None:
            names = {os.environ.get(k) for k in ("USER", "USERNAME", "LOGNAME")} | {os.path.basename(home)}
        if hosts is None:
            hosts = set()
            for getter in (socket.gethostname, platform.node, lambda: os.environ.get("COMPUTERNAME"),
                           lambda: os.environ.get("HOSTNAME")):
                try:
                    v = getter()
                except Exception:
                    v = None
                if v:
                    hosts.update({v, v.split(".")[0]})
        for h in sorted((h for h in hosts if h and len(h) >= 3 and h.lower() != "localhost"), key=len, reverse=True):
            pairs.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(h) + r"(?![A-Za-z0-9])", re.I), "<host>"))
        for n in sorted((n for n in names if n and len(n) >= 3 and
                         n.lower() not in ("root", "user", "admin", "runner", "sdim", "python")), key=len, reverse=True):
            pairs.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", re.I), "<user>"))
        self.pairs = pairs

    def __call__(self, text):
        for pat, rep in self.pairs:
            text = pat.sub(rep, text)
        for pat in self.TOKENS:
            text = pat.sub("<token>", text)
        text = self.SECRET_ASSIGN.sub(lambda m: m.group(1) + m.group(2) + "<redacted>", text)
        text = self.SERIAL.sub(lambda m: m.group(1) + ": <redacted>", text)
        text = self.IPV4.sub(lambda m: m.group(0) if m.group(0).startswith(("0.", "127.")) else "<ip>", text)
        text = self.IPV6.sub("<ip>", text)
        text = self.MAC.sub("<mac>", text)
        return text


# --------------------------------------------------------------------------------------------
# Running commands (or printing them, in --dry-run / --fake-platform).
# --------------------------------------------------------------------------------------------

class Result:
    def __init__(self, rc, text, seconds):
        self.rc, self.text, self.seconds = rc, text, seconds


def fmt_cmd(argv, plat):
    if isinstance(argv, str):
        return argv
    if plat.os == "windows":
        return subprocess.list2cmdline(argv)
    return " ".join(shlex.quote(a) for a in argv)


class Runner:
    def __init__(self, plat, dry, log_dir, console, heartbeat=300.0):
        self.plat, self.dry, self.log_dir, self.console = plat, dry, log_dir, console
        self.heartbeat = heartbeat
        self.base_env = {} if plat.fake else dict(os.environ)

    def run(self, argv, env, cwd, log_name):
        """Runs argv, appending its output to <log_dir>/<log_name>. Returns a Result."""
        if self.dry:
            self.console("  RUN  [cwd %s] %s" % (cwd, fmt_cmd(argv, self.plat)))
            for k in sorted(env):
                if self.base_env.get(k) != env[k]:
                    self.console("       env %s=%s" % (k, env[k]))
            for k in sorted(self.base_env):
                if k not in env:
                    self.console("       env -%s (removed)" % k)
            return Result(0, "", 0.0)
        log_path = os.path.join(self.log_dir, log_name)
        start = time.time()
        with open(log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write("\n$ [cwd %s] %s\n" % (cwd, fmt_cmd(argv, self.plat)))
            for k in sorted(env):
                if self.base_env.get(k) != env[k]:
                    log.write("# env %s=%s\n" % (k, env[k]))
            log.flush()
            chunks = []
            try:
                proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            except OSError as e:
                msg = "cannot run %s: %s\n" % (argv[0], e)
                log.write(msg)
                return Result(127, msg, time.time() - start)
            last = [""]
            stop = threading.Event()

            def beat():
                while not stop.wait(self.heartbeat):
                    self.console("    ... still running, %d s; last line: %s" % (time.time() - start, last[0][:100]))
            threading.Thread(target=beat, daemon=True).start()
            try:
                for raw in iter(proc.stdout.readline, b""):
                    line = raw.decode("utf-8", "replace")
                    log.write(line)
                    chunks.append(line)
                    if line.strip():
                        last[0] = line.strip()
                proc.wait()
            except KeyboardInterrupt:
                proc.kill()
                raise
            finally:
                stop.set()
                proc.stdout.close()
            log.write("# exit code %s after %.1f s\n" % (proc.returncode, time.time() - start))
        return Result(proc.returncode, "".join(chunks), time.time() - start)

    def probe(self, argv, env=None, timeout=120):
        """A quick read-only query (versions, vswhere, `py -3.13`). Only printed in fake mode."""
        if self.plat.fake:
            self.console("  PROBE %s" % fmt_cmd(argv, self.plat))
            return None
        try:
            out = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        return Result(out.returncode, out.stdout.decode("utf-8", "replace"), 0.0)


# --------------------------------------------------------------------------------------------
# The validation.
# --------------------------------------------------------------------------------------------

PASS, FAIL, SKIP, WARN = "PASS", "FAIL", "SKIP", "WARN"


def now_iso():
    return datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()


def _force_remove(func, path, _):
    try:
        os.chmod(path, 0o700)
        func(path)
    except OSError:
        pass


def rmtree(path):
    if os.path.isdir(path):
        shutil.rmtree(path, onerror=_force_remove)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Kit:
    def __init__(self, args):
        self.args = args
        self.plat = fake_platform(args.fake_platform) if args.fake_platform else detect_platform()
        if self.plat.os == "darwin" and args.arch:
            self.plat = Plat("darwin", args.arch, fake=self.plat.fake)
        self.dry = bool(args.dry_run or args.fake_platform)
        P = self.plat.path
        if self.plat.fake:
            self.project = "C:\\src\\sdim" if self.plat.os == "windows" else "/Users/you/sdim"
        else:
            self.project = os.path.abspath(args.project)
        if args.work_dir:
            self.work = args.work_dir if self.plat.fake else os.path.abspath(args.work_dir)
        else:
            self.work = self.default_work_dir()
        self.src = P.join(self.work, "src")
        self.logs = P.join(self.work, "logs")
        self.tmp = P.join(self.work, "t")
        self.wheels_dir = P.join(self.work, "wheels")
        self.dump_root = P.join(self.work, "fingerprint-dump")
        self.state_path = P.join(self.work, "state.json")
        self.state = {"kit": KIT_VERSION, "invocations": [], "phases": {}, "info": {}}
        self.invocation = 0
        self.order = []
        self.headerless = {}
        self.generator = args.generator
        self.vcvars_env = None
        self.redact = Redactor(extra_paths=[] if self.plat.fake else [self.work, self.project])
        self.runner = Runner(self.plat, self.dry, self.logs, self.say)
        if args.candidate and not self.plat.fake:
            check = subprocess.run(
                ["git", "-C", self.project, "rev-parse", "--verify", args.candidate + "^{commit}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if check.returncode or check.stdout.decode("ascii", "replace").strip().lower() != args.candidate:
                raise ValueError("Candidate %s is not a locally available commit. "
                                 "Fetch it from github.com/events555/sdim first." % args.candidate)
            result = subprocess.run(
                ["git", "-C", self.project, "show", args.candidate + ":pyproject.toml"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode:
                raise ValueError("Cannot read candidate %s: %s. Fetch it from github.com/events555/sdim first."
                                 % (args.candidate, result.stderr.decode("utf-8", "replace").strip()))
            self.pyproject = parse_toml(result.stdout.decode("utf-8"))
        else:
            self.pyproject = load_toml(os.path.join(DEFAULT_PROJECT if self.plat.fake else self.project, "pyproject.toml"))
        self.cfg_env = cibw_options(self.pyproject, self.plat, self.plat.ident("3.13"))["environment"]

    def say(self, msg):
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            print(msg.encode("ascii", "replace").decode("ascii"), flush=True)

    def default_work_dir(self):
        if self.plat.os == "windows":
            if self.plat.fake:
                return "C:\\sx"
            # Short, so that pip's isolated build and CMake's object paths stay below MAX_PATH.
            for cand in ("C:\\sx", os.path.join(os.environ.get("LOCALAPPDATA", "C:\\"), "sx")):
                try:
                    os.makedirs(cand, exist_ok=True)
                    probe = os.path.join(cand, ".w")
                    open(probe, "w").close()
                    os.remove(probe)
                    return cand
                except OSError:
                    continue
            return "C:\\sx"
        name = "sdim-xplat-work" + ("-" + self.plat.arch if self.plat.os == "darwin" else "")
        if self.plat.os == "linux":
            return "/tmp/sdim-xplat-work-%s" % ("1000" if self.plat.fake else os.getuid())
        if self.plat.fake:
            return "/Users/you/" + name
        return os.path.join(os.path.expanduser("~"), name)

    # ---- state ----
    def load_state(self):
        if self.dry or not self.args.resume or not os.path.exists(self.state_path):
            return
        with open(self.state_path, encoding="utf-8") as f:
            self.state = json.load(f)

    def save_state(self):
        if self.dry:
            return
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=1, sort_keys=True)
        os.replace(tmp, self.state_path)

    def reconcile_resume(self):
        a = self.args
        wheel = os.path.abspath(a.wheel) if a.wheel and not self.plat.fake else a.wheel
        config = {"candidate": a.candidate, "level": a.level, "python": a.python, "pythons": a.pythons,
                  "wheel": wheel, "wheel_sha256": sha256_file(wheel) if wheel and os.path.isfile(wheel) else None,
                  "repair": a.repair, "generator": a.generator, "arch": self.plat.arch, "jobs": a.jobs}
        if a.resume and self.state["invocations"] and self.state.get("run_config") != config:
            self.say("The requested validation changed since the earlier run: starting over.")
            self.state["phases"] = {}
        self.state["run_config"] = config

    def done(self, name):
        p = self.state["phases"].get(name)
        return bool(p and p["status"] in (PASS, WARN))

    def invalidate_missing_venv(self, tag, cmds):
        if self.args.resume and not self.dry and not os.path.exists(self.venv_python(tag)[1]):
            pending = any(not self.done("%s:%d-%s" % (tag, n, kind))
                          for n, (kind, _) in enumerate(cmds, 1))
            if pending and any(n.startswith(tag + ":") for n in self.state["phases"]):
                self.say("%s: the previous venv was removed; rerunning its phases." % tag)
                self.state["phases"] = {n: p for n, p in self.state["phases"].items()
                                        if not n.startswith(tag + ":")}

    def record(self, name, status, seconds, detail="", **extra):
        entry = {"status": status, "seconds": round(seconds, 1), "invocation": self.invocation,
                 "detail": detail, "finished": now_iso()}
        entry.update(extra)
        self.state["phases"][name] = entry
        self.save_state()
        if name not in self.order:
            self.order.append(name)
        self.say("[%-24s] %-4s %7.1f s  %s" % (name, status, seconds,
                                               self.redact(str(detail))[:150 if status in (PASS, SKIP) else 240]))
        return entry

    def phase(self, name, fn, *a):
        """Runs fn unless --resume finds the phase finished. fn returns (status, detail, extra)."""
        self.order.append(name)
        if self.done(name):
            p = self.state["phases"][name]
            self.say("[%-24s] %-4s (done in invocation %s; skipped by --resume)" % (name, p["status"], p["invocation"]))
            return p
        for s in self.args.skip_phase or ():
            if name == s or name.endswith((":" + s, "-" + s)):
                return self.record(name, SKIP, 0, "skipped by --skip-phase " + s)
        self.say("[%-24s] running ..." % name)
        start = time.time()
        try:
            status, detail, extra = fn(*a)
        except KeyboardInterrupt:
            self.say("[%-24s] interrupted after %.0f s" % (name, time.time() - start))
            raise
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            try:
                with open(os.path.join(self.work, "logs", "kit-error.log"), "a") as f:
                    f.write("phase %s\n%s\n" % (name, tb))
            except OSError:
                pass
            status, detail, extra = FAIL, "kit error %s: %s (traceback in logs/kit-error.log)" % (type(e).__name__, e), {}
        return self.record(name, status, time.time() - start, detail, **(extra or {}))

    # ---- environments ----
    @staticmethod
    def scrub(env):
        for k in list(env):
            ku = k.upper()
            if ku in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "VIRTUAL_ENV",
                      "CONDA_PREFIX", "__PYVENV_LAUNCHER__", "PIP_REQUIRE_VIRTUALENV", "PIP_USER",
                      "PIP_TARGET", "PIP_PREFIX") or ku.startswith(("SDIM_", "CIBW_")):
                del env[k]
        return env

    def common_env(self):
        P = self.plat.path
        env = self.scrub(dict(self.runner.base_env))
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PIP_NO_INPUT"] = "1"
        env["PIP_CACHE_DIR"] = P.join(self.work, "pip-cache")
        env["XDG_CACHE_HOME"] = P.join(self.work, "cache")
        env["NUMBA_CACHE_DIR"] = P.join(self.work, "numba-cache")
        env["PYTHONPYCACHEPREFIX"] = P.join(self.work, "pycache")
        env["PYTHONNOUSERSITE"] = "1"
        env["MPLCONFIGDIR"] = P.join(self.tmp, "mpl")
        env["TEMP"] = env["TMP"] = self.tmp
        if self.plat.os != "windows":
            env["TMPDIR"] = self.tmp
        if self.args.jobs:
            env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(self.args.jobs)
        return env

    def build_env(self, ident):
        """cibuildwheel's build environment for ident (pyproject + platform), plus the kit's."""
        opts = cibw_options(self.pyproject, self.plat, ident)
        env = self.common_env()
        env.update(opts["environment"])
        env["SDIM_REQUIRE_NATIVE"] = "1"
        if self.plat.os == "darwin":
            target = self.plat.deployment_target(opts["environment"])
            env["MACOSX_DEPLOYMENT_TARGET"] = target
            env["ARCHFLAGS"] = "-arch " + self.plat.arch
            env["_PYTHON_HOST_PLATFORM"] = "macosx-%s-%s" % (target, self.plat.arch)
        if self.generator == "ninja":
            env["CMAKE_GENERATOR"] = "Ninja"
        if self.plat.os == "windows" and self.vcvars_env:
            protected = {k.upper() for k in env if k.upper().startswith(
                ("SDIM_", "CIBW_", "PIP_", "PYTHON", "XDG_", "NUMBA_"))}
            protected.update(k.upper() for k in opts["environment"])
            protected.update(("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "CMAKE_GENERATOR",
                              "CMAKE_BUILD_PARALLEL_LEVEL"))
            for k, v in self.scrub(dict(self.vcvars_env)).items():
                if k.upper() == "PATH":
                    for old in [x for x in env if x.upper() == "PATH"]:
                        del env[old]
                    env["PATH"] = v
                elif k.upper() not in protected:
                    env[k] = v
        if self.plat.os == "windows":
            env["VSLANG"] = "1033"  # English cl, link and MSBuild messages, which group_errors parses
        return env

    def test_env(self, ident, venv_py):
        opts = cibw_options(self.pyproject, self.plat, ident)
        env = self.common_env()
        env.update(opts["test-environment"])
        env["SDIM_REQUIRE_NATIVE"] = "1"
        bindir = self.plat.path.dirname(venv_py)
        env["PATH"] = bindir + (";" if self.plat.os == "windows" else ":") + env.get("PATH", "")
        env["VIRTUAL_ENV"] = self.plat.path.dirname(bindir)
        return env

    # ---- discovery ----
    def detect_compiler(self):
        """Windows: vswhere, then the vcvars64 environment for Ninja; elsewhere `c++ --version`."""
        info = self.state["info"]
        self.generator = self.args.generator
        if self.plat.os == "windows":
            if self.generator == "auto":
                self.generator = "ninja"
            pf86 = os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")
            vswhere = ntpath.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
            res = self.runner.probe([vswhere, "-latest", "-products", "*", "-requires",
                                     "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
            if self.plat.fake:
                vs = "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools"
            else:
                vs = res.text.strip().splitlines()[-1].strip() if res and res.rc == 0 and res.text.strip() else ""
            info["visual_studio"] = vs or "not found"
            if not vs:
                return False, ("Visual Studio C++ build tools not found (vswhere). Install them (README, Windows step 2): "
                               "winget install Microsoft.VisualStudio.2022.BuildTools --override "
                               "\"--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended\". "
                               "If an installation is still running, wait for it to finish, then rerun with --resume")
            vcvars = ntpath.join(vs, "VC", "Auxiliary", "Build", "vcvars64.bat")
            if self.generator == "ninja":
                # Python prints the environment as ASCII JSON: `set` would print the console code page.
                dump = "import json,os;print('VCVARS-JSON'+json.dumps(dict(os.environ)))"
                res = self.runner.probe('cmd.exe /d /s /c ""%s" >nul && "%s" -c "%s""' % (vcvars, sys.executable, dump),
                                        timeout=300)
                if self.plat.fake:
                    self.vcvars_env = {"PATH": "<vcvars64 PATH>", "INCLUDE": "<vcvars64 INCLUDE>",
                                       "LIB": "<vcvars64 LIB>", "VCTOOLSVERSION": "<vcvars64>"}
                else:
                    env = parse_vcvars(res.text) if res and res.rc == 0 else {}
                    if not env_get(env, "INCLUDE"):
                        res = self.runner.probe('cmd.exe /d /s /c ""%s" >nul && set"' % vcvars, timeout=300)
                        env = parse_vcvars(res.text) if res and res.rc == 0 else {}
                    self.vcvars_env = env if env_get(env, "INCLUDE") else None
                if not self.vcvars_env:
                    info["vcvars"] = "vcvars64.bat failed (%s); using the Visual Studio generator" % vcvars
                    self.generator = "vs"
            if self.plat.fake:
                self.runner.probe(["cl.exe"])
                info["compiler"] = "<cl.exe banner>"
            elif self.vcvars_env:
                # CreateProcess looks a bare "cl.exe" up in the kit's own PATH, not in env's.
                exe = shutil.which("cl.exe", path=env_get(self.vcvars_env, "PATH"))
                env = {k: v for k, v in os.environ.items() if k.upper() != "PATH"}
                env.update(self.vcvars_env)
                env["VSLANG"] = "1033"
                cl = self.runner.probe([exe], env=env) if exe else None
                lines = [l for l in (cl.text.splitlines() if cl else []) if "Compiler Version" in l]
                info["compiler"] = lines[0].strip() if lines else "cl.exe (version in the CMake log)"
                info["vctools"] = env_get(self.vcvars_env, "VCToolsVersion", "?")
                info["winsdk"] = env_get(self.vcvars_env, "WindowsSDKVersion", "?").strip("\\")
            else:
                info["compiler"] = "MSVC from %s (version in the CMake log)" % vs
            info["generator"] = self.generator
            return True, "%s; generator %s" % (info["compiler"], self.generator)
        if self.generator == "auto":
            self.generator = "ninja"
        cxx = os.environ.get("CXX") or "c++"
        res = self.runner.probe(self.plat.arch_prefix() + [cxx, "--version"])
        if self.plat.fake:
            info["compiler"] = "<%s --version>" % cxx
        elif not res or res.rc != 0:
            first = (res.text.strip().splitlines() or [""])[0][:200] if res else ""
            return False, "no usable C++ compiler (%s): %s.%s" % (cxx, first or "not found", compiler_hint(self.plat, first))
        else:
            info["compiler"] = res.text.strip().splitlines()[0]
        if self.plat.os == "darwin":
            for key, argv in (("xcode", ["xcode-select", "-p"]), ("sdk", ["xcrun", "--show-sdk-version"]),
                              ("ld", ["ld", "-v"])):
                r = self.runner.probe(argv)
                if r and r.text.strip():
                    info[key] = r.text.strip().splitlines()[0]
        info["generator"] = self.generator
        return True, info["compiler"]

    def py_candidates(self, ver):
        cands = []
        if not self.plat.fake and sys.version_info[:2] == tuple(int(x) for x in ver.split(".")):
            cands.append([sys.executable])
        if self.plat.os == "windows":
            cands.append(["py", "-" + ver])
            local = os.environ.get("LOCALAPPDATA", "C:\\Users\\you\\AppData\\Local")
            cands.append([ntpath.join(local, "Programs", "Python", "Python" + ver.replace(".", ""), "python.exe")])
        else:
            if self.plat.os == "darwin":
                cands.append(["/Library/Frameworks/Python.framework/Versions/%s/bin/python%s" % (ver, ver)])
            w = "python" + ver if self.plat.fake else shutil.which("python" + ver)
            if w:
                cands.append([w])
            if self.plat.os == "darwin":
                cands.append(["/opt/homebrew/bin/python" + ver])
                cands.append(["/usr/local/bin/python" + ver])
        return cands

    def uv(self):
        if self.plat.fake:
            return "uv"
        for c in (shutil.which("uv"), os.path.expanduser("~/.local/bin/uv"), os.path.expanduser("~/.cargo/bin/uv")):
            if c and os.path.exists(c):
                return c
        return None

    def uv_env(self):
        env = dict(self.runner.base_env)
        P = self.plat.path
        env["UV_CACHE_DIR"] = P.join(self.work, "uv-cache")
        if self.args.install_pythons:
            env["UV_PYTHON_INSTALL_DIR"] = P.join(self.work, "pythons")
        return env

    def check_python(self, argv, ver):
        """The executable if argv runs a 64-bit, GIL-enabled CPython ver for our arch (with Python.h if we build)."""
        code = ("import os,sys,platform,struct,sysconfig;print(sys.executable);"
                "print('%d.%d'%sys.version_info[:2]);print(platform.machine());print(struct.calcsize('P')*8);"
                "print(sysconfig.get_config_var('Py_GIL_DISABLED') or 0);print(sys.implementation.name);"
                "print(int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'],'Python.h'))))")
        res = self.runner.probe(self.plat.arch_prefix() + argv + ["-c", code])
        if self.plat.fake:
            return argv[0] if len(argv) == 1 else "<%s>" % " ".join(argv)
        if not res or res.rc != 0:
            return None
        out = res.text.strip().splitlines()[-7:]
        if len(out) < 7:
            return None
        exe, v, mach, bits, nogil, impl, headers = [x.strip() for x in out]
        want = {"AMD64": ("AMD64", "x86_64"), "x86_64": ("x86_64", "AMD64"), "arm64": ("arm64", "aarch64"),
                "aarch64": ("aarch64", "arm64")}.get(self.plat.arch, (self.plat.arch,))
        if v != ver or bits != "64" or mach not in want or nogil not in ("0", "None") or impl != "cpython":
            return None
        if headers != "1" and not self.args.wheel:
            self.headerless.setdefault(ver, exe)
            return None
        return exe

    def find_python(self, ver):
        cache = self.state["info"].setdefault("pythons", {})
        if not self.plat.fake and cache.get(ver) and os.path.exists(cache[ver]) and self.check_python([cache[ver]], ver):
            return cache[ver]
        for argv in self.py_candidates(ver):
            if not self.plat.fake and len(argv) == 1 and not os.path.exists(argv[0]):
                continue
            exe = self.check_python(argv, ver)
            if exe:
                cache[ver] = exe
                return exe
        uv = self.uv()
        if not uv:
            return None
        req = ver
        if self.plat.os == "darwin":
            req = "cpython-%s-macos-%s" % (ver, "aarch64" if self.plat.arch == "arm64" else "x86_64")
        if self.args.install_pythons:
            if self.dry:
                self.say("  RUN  %s python install %s   (UV_PYTHON_INSTALL_DIR=%s)" % (
                    uv, req, self.uv_env()["UV_PYTHON_INSTALL_DIR"]))
            else:
                subprocess.run([uv, "python", "install", req], env=self.uv_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        res = self.runner.probe([uv, "python", "find", "--no-python-downloads", req], env=self.uv_env())
        if self.plat.fake:
            return "<uv python find %s>" % req
        if res and res.rc == 0 and res.text.strip():
            exe = self.check_python([res.text.strip().splitlines()[-1]], ver)
            if exe:
                cache[ver] = exe
                return exe
        return None

    # ---- phases ----
    def ph_env(self):
        info = self.state["info"]
        info.update(machine_info(self.plat, self.runner))
        ok, detail = self.detect_compiler()
        if self.args.candidate:
            info["git"] = {"commit": self.args.candidate, "clean": True, "branch": "candidate"}
            if self.plat.fake:
                info["checkout_commit"] = "<checkout-commit>"
            else:
                head = self.runner.probe(["git", "-C", self.project, "rev-parse", "HEAD"])
                lines = head.text.strip().splitlines() if head and head.rc == 0 else []
                if not lines or not re.fullmatch(r"[0-9a-fA-F]{40}", lines[-1]):
                    return FAIL, "cannot determine checkout HEAD; check the Git checkout", {}
                info["checkout_commit"] = lines[-1].lower()
            self.say("checkout HEAD %s (%s)" % (
                info["checkout_commit"], "matches candidate" if info["checkout_commit"] == self.args.candidate
                else "differs; candidate snapshot is tested"))
        elif self.plat.fake:
            info["git"] = {"commit": "<commit>", "clean": True}
        else:
            info["git"] = git_info(self.project, self.runner)
        if self.plat.os == "darwin" and not self.plat.fake:
            r = self.runner.probe(["sysctl", "-n", "sysctl.proc_translated"])
            info["rosetta_driver"] = bool(r and r.text.strip() == "1")
            r = self.runner.probe(["sysctl", "-n", "hw.optional.arm64"])
            info["apple_silicon"] = bool(r and r.text.strip() == "1")
            info["rosetta"] = self.plat.arch == "x86_64" and info["apple_silicon"]
        detail = "%s | commit %s%s" % (detail, info["git"]["commit"][:12], "" if info["git"].get("clean") else (" (DIRTY)" if info["git"].get("clean") is False else " (clean?)"))
        if not ok and self.args.wheel and self.args.level != "release":
            return WARN, "no compiler (not needed with --wheel): " + detail, {}
        return (PASS if ok else FAIL), detail, {}

    def ph_snapshot(self):
        """Copies the checkout (tracked and untracked, not ignored) into <work>/src, so builds, tests
        and the fingerprint dump never write into the user's checkout."""
        if self.dry:
            if self.args.candidate:
                self.say("  git archive %s -> %s" % (self.args.candidate, self.src))
            else:
                self.say("  COPY %s -> %s  (the files of `git ls-files -co --exclude-standard`)" % (self.project, self.src))
            return PASS, "", {}
        if self.args.candidate:
            archive = os.path.join(self.work, "candidate.tar")
            r = self.runner.run(["git", "-C", self.project, "archive", "--format=tar",
                                 "--output=" + archive, self.args.candidate],
                                self.common_env(), self.work, "snapshot.log")
            if r.rc:
                return FAIL, "git archive failed; see logs/snapshot.log", {}
            try:
                rmtree(self.src)
                os.makedirs(self.src)
                with tarfile.open(archive, "r:") as tf:
                    members = tf.getmembers()
                    for member in members:
                        parts = member.name.replace("\\", "/").split("/")
                        if (member.name.startswith(("/", "\\")) or ntpath.splitdrive(member.name)[0] or ".." in parts
                                or not (member.isfile() or member.isdir())):
                            raise ValueError("unsafe archive entry: " + member.name)
                    for member in members:
                        dest = os.path.join(self.src, *member.name.split("/"))
                        if member.isdir():
                            os.makedirs(dest, exist_ok=True)
                        else:
                            os.makedirs(os.path.dirname(dest), exist_ok=True)
                            with tf.extractfile(member) as source, open(dest, "wb") as target:
                                shutil.copyfileobj(source, target)
                            os.chmod(dest, member.mode & 0o777)
                return PASS, "%d candidate entries%s" % (len(members), self.note_tree_change()), {}
            finally:
                os.remove(archive)
        r = self.runner.probe(["git", "-C", self.project, "ls-files", "-z", "-co", "--exclude-standard"])
        files = [f for f in r.text.split("\0") if f] if r and r.rc == 0 else None
        rmtree(self.src)
        if files is None:
            ignore = shutil.ignore_patterns(".git", "build", "dist", "__pycache__", "*.egg-info", "fingerprint-dump")
            shutil.copytree(self.project, self.src, ignore=ignore)
            n = sum(len(fs) for _, _, fs in os.walk(self.src))
            return PASS, "%d files (no git: copied the tree)%s" % (n, self.note_tree_change()), {}
        os.makedirs(self.src)
        n = 0
        try:
            work_rel = os.path.relpath(self.work, self.project).replace(os.sep, "/") + "/"
        except ValueError:  # Windows: another drive, so the work dir is outside the checkout
            work_rel = "../"
        for f in files:
            if not work_rel.startswith("..") and f.startswith(work_rel):
                continue
            s = os.path.join(self.project, f)
            if not os.path.isfile(s):
                continue
            d = os.path.join(self.src, f)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
            n += 1
        return PASS, "%d files%s" % (n, self.note_tree_change()), {}

    def note_tree_change(self):
        """--resume after the sources changed (a patch, an edit): every build and test runs again."""
        h = hashlib.sha256()
        for root, dirs, files in os.walk(self.src):
            dirs.sort()
            for f in sorted(files):
                fp = os.path.join(root, f)
                h.update(os.path.relpath(fp, self.src).replace(os.sep, "/").encode())
                with open(fp, "rb") as fh:
                    h.update(hashlib.sha256(fh.read()).digest())
        digest, old = h.hexdigest(), self.state.get("tree_digest")
        self.state["tree_digest"] = digest
        if old is None or old == digest:
            return ""
        stale = [n for n in self.state["phases"] if ":" in n and not n.endswith(":venv")]
        for n in stale:
            del self.state["phases"][n]
        return "; the sources changed since the earlier run: building and testing again" if stale else ""

    def venv_python(self, tag):
        P = self.plat.path
        venv = P.join(self.work, "venv-" + tag)
        return venv, (P.join(venv, "Scripts", "python.exe") if self.plat.os == "windows" else P.join(venv, "bin", "python"))

    def ph_venv(self, ver, tag):
        base = self.find_python(ver)
        if not base:
            hint = {"windows": "`winget install Python.Python.%s` or the python.org installer" % ver,
                    "darwin": "the python.org installer for %s (universal2; needed for x86_64 under Rosetta), "
                              "or add --install-pythons (uses uv)" % ver,
                    "linux": "python%s from your package manager, or add --install-pythons (uses uv)" % ver}[self.plat.os]
            if self.headerless.get(ver):
                fix = ("add --install-pythons, or install its -devel/-dev package" if self.plat.os == "linux"
                       else "install " + hint)
                return FAIL, "Python %s at %s has no Python.h, so it cannot build the extension: %s" % (
                    ver, self.headerless[ver], fix), {}
            return FAIL, "no usable Python %s for %s: install %s" % (ver, self.plat.arch, hint), {}
        venv, py = self.venv_python(tag)
        if not self.dry:
            rmtree(venv)
        env = self.common_env()
        r = self.runner.run(self.plat.arch_prefix() + [base, "-m", "venv", venv], env, self.work, tag + "-venv.log")
        if r.rc != 0:
            return FAIL, "venv creation failed (logs/%s-venv.log)" % tag, {}
        r = self.runner.run(self.plat.arch_prefix() + [py, "-c", "import sys, platform; print(sys.version.split()[0], "
                                                       "platform.machine(), sys.version.split('[')[-1].rstrip(']'))"],
                            env, self.work, tag + "-venv.log")
        line = r.text.strip().splitlines()[-1] if r.text.strip() else ""
        return PASS, line[:100], {"base_python": base, "python_version": line}

    def keep_going_args(self):
        """Build-tool arguments that keep compiling after the first failing translation unit."""
        if self.generator == "ninja":
            return ["-k0"]
        if self.generator == "vs":
            # MSBuild: build the projects in parallel; cl.exe keeps going over the files of one call.
            return ["/m"]
        return []

    def ph_build(self, ver, tag):
        _, py = self.venv_python(tag)
        P = self.plat.path
        out = P.join(self.wheels_dir, tag)
        bdir = P.join(self.work, "b", tag)
        if not self.dry:
            rmtree(out)
            os.makedirs(out)
            rmtree(bdir)
        argv = self.plat.arch_prefix() + [py, "-m", "pip", "wheel", "--no-deps", "-v", "-w", out,
                                          "--config-settings=build-dir=" + bdir,
                                          "--config-settings=build.verbose=true"]
        kg = self.keep_going_args()
        if kg:
            argv.append("--config-settings=build.tool-args=" + ";".join(kg))
        argv.append(self.src)
        log = tag + "-build.log"
        r = self.runner.run(argv, self.build_env(self.plat.ident(ver)), self.work, log)
        extra = {"log": "logs/" + log}
        if self.dry:
            return PASS, "", extra
        cxx = re.findall(r"The CXX compiler identification is (.+)", r.text)
        gen = re.findall(r"-- Building for: (.+)", r.text)
        if cxx:
            extra["cmake_compiler"] = cxx[-1].strip()
        extra["cmake_generator"] = gen[-1].strip() if gen else self.generator
        if self.plat.os == "windows":
            extra["msvc_runtime_flags"] = sorted(set(re.findall(r"(?<=[\s\"])[/-](M[DT]d?)(?=[\s\"])", r.text)))
        wheels = sorted(f for f in os.listdir(out) if f.endswith(".whl"))
        if r.rc != 0 or not wheels:
            g = group_errors(r.text, self.src)
            extra["errors"] = g
            if not g["errors"] and not g["failed_targets"] and any(l.startswith("CMake Error") for l in g["link"]):
                return FAIL, "CMake configuration failed, see the link/cmake lines (SDIM_REQUIRE_NATIVE=1: no pure-Python fallback)", extra
            return FAIL, "build failed: %d errors in %d files, %d failed targets%s (SDIM_REQUIRE_NATIVE=1: no pure-Python fallback)" % (
                len(g["errors"]), len(g["by_file"]), len(g["failed_targets"]), ", link/cmake errors" if g["link"] else ""), extra
        warnings = len(re.findall(r"(?m)(: warning[: ]| warning C\d+:)", r.text))
        extra["wheel"] = P.join(out, wheels[0])
        extra["warnings"] = warnings
        return PASS, "%s (%d compiler warnings)" % (wheels[0], warnings), extra

    def ph_inspect(self, ver, tag, wheel):
        info = {"wheel": self.plat.path.basename(wheel)}
        if self.dry:
            self.say("  READ %s: sdim/_native*.(so|pyd), WHEEL tags, SHA256" % wheel)
            if self.plat.os == "windows":
                self.say("  READ the PE import table of sdim/_native*.pyd (built-in reader); flag VCRUNTIME140*.dll, MSVCP140*.dll")
            elif self.plat.os == "darwin":
                for t in ("otool -L", "otool -l", "lipo -archs", "nm -m"):
                    self.say("  RUN  %s <work>/inspect/%s/sdim/_native.<...>.so" % (t, tag))
            else:
                self.say("  READ DT_NEEDED of sdim/_native*.so (built-in reader)")
            return PASS, "", {"inspect": info}
        problems = []
        with open(wheel, "rb") as f:
            info["sha256"] = hashlib.sha256(f.read()).hexdigest()
        with zipfile.ZipFile(wheel) as z:
            names = z.namelist()
            natives = [n for n in names if re.match(r"^sdim/_native[^/]*\.(so|pyd)$", n)]
            meta = [n for n in names if n.endswith(".dist-info/WHEEL")]
            info["tags"] = [l.split(":", 1)[1].strip() for l in z.read(meta[0]).decode().splitlines()
                            if l.startswith("Tag:")] if meta else []
            info["native"] = natives
            if not natives:
                return FAIL, "NO sdim/_native extension in the wheel: a pure-Python wheel", {"inspect": info}
            dest = os.path.join(self.work, "inspect", tag)
            rmtree(dest)
            os.makedirs(dest)
            native_path = z.extract(natives[0], dest)
        cp = "cp" + ver.replace(".", "")
        want = "%s-%s-%s" % (cp, cp, self.plat.expected_wheel_platform(self.cfg_env))
        info["expected_tag"] = want
        if want not in info["tags"] or not os.path.basename(wheel).endswith(want + ".whl"):
            problems.append("tag %s, expected %s" % (",".join(info["tags"]), want))
        deps, flags = [], []
        env = dict(os.environ)
        if self.plat.os == "windows":
            try:
                deps = pe_imports(native_path)
            except Exception as e:
                problems.append("PE reader: %s" % e)
            flags = [d for d in deps if d.split(" ")[0].lower() in MSVC_RUNTIME_DLLS]
            info["msvc_runtime_imports"] = flags
            info["static_runtime_requested"] = self.static_runtime_requested()
            info["msvc_runtime_flags"] = self.state["phases"].get(tag + ":build", {}).get("msvc_runtime_flags", [])
            if flags and info["static_runtime_requested"]:
                problems.append("imports %s although native/CMakeLists.txt asks for the static runtime "
                                "(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded, /MT)" % ", ".join(flags))
            if flags:
                sysroot = os.environ.get("SystemRoot", "C:\\Windows")
                pydir = os.path.dirname(self.state["phases"].get(tag + ":venv", {}).get("base_python", "") or "")
                info["msvc_runtime_found"] = {
                    d.split(" ")[0]: {"System32": os.path.exists(os.path.join(sysroot, "System32", d.split(" ")[0])),
                                      "python_dir": bool(pydir) and os.path.exists(os.path.join(pydir, d.split(" ")[0]))}
                    for d in flags}
        elif self.plat.os == "darwin":
            log = tag + "-inspect.log"
            r = self.runner.run(["otool", "-L", native_path], env, self.work, log)
            deps = [l.strip().split(" (")[0] for l in r.text.splitlines()[1:] if l[:1] in ("\t", " ")]
            flags = [d for d in deps if not d.startswith(("/usr/lib/", "/System/"))]
            r = self.runner.run(["otool", "-l", native_path], env, self.work, log)
            m = re.search(r"minos (\S+)", r.text) or re.search(r"LC_VERSION_MIN_MACOSX.*?version (\S+)", r.text, re.S)
            info["minos"] = m.group(1) if m else "?"
            r = self.runner.run(["lipo", "-archs", native_path], env, self.work, log)
            info["archs"] = r.text.strip()
            r = self.runner.run(["nm", "-m", native_path], env, self.work, log)
            lines = [l.strip() for l in r.text.splitlines() if "cpu_model" in l]
            info["cpu_model_symbols"] = [re.sub(r"^[0-9a-fA-F]{8,16} ", "", l) for l in lines][:4]
            if any("(undefined)" in l for l in lines):
                problems.append("___cpu_model is undefined in _native, so the import will fail: %s" % "; ".join(lines[:2]))
            if info["archs"] != self.plat.arch:
                problems.append("lipo -archs: %r (expected %s)" % (info["archs"], self.plat.arch))
            if info["minos"] != self.plat.deployment_target(self.cfg_env):
                problems.append("minos %s (expected %s)" % (info["minos"], self.plat.deployment_target(self.cfg_env)))
        else:
            try:
                deps = elf_needed(native_path)
            except Exception as e:
                problems.append("ELF reader: %s" % e)
            flags = [d for d in deps if not re.match(r"^(libc|libm|libpthread|libdl|librt|libgcc_s|libstdc\+\+|ld-linux[^.]*)\.so", d)]
        info["imports"] = deps
        info["flagged"] = flags
        detail = "sha256 %s; imports: %s" % (info["sha256"][:16], ", ".join(deps))
        if self.plat.os == "windows" and not flags and deps:
            rt = info.get("msvc_runtime_flags") or []
            detail = "no VCRUNTIME140*/MSVCP140* imports (static C++ runtime%s) | %s" % (
                ", compiled with " + " ".join("/" + f for f in rt) if rt else "", detail)
        if flags:
            detail = "FLAGGED %s | %s" % (", ".join(flags), detail)
        if problems:
            return FAIL, "; ".join(problems) + " | " + detail, {"inspect": info}
        return (WARN if flags else PASS), detail, {"inspect": info}

    def repair_commands(self, ident):
        cmds = cibw_options(self.pyproject, self.plat, ident)["repair-wheel-command"]
        if not cmds and self.plat.os in DEFAULT_REPAIR:
            cmds = [DEFAULT_REPAIR[self.plat.os]]
        return [c for c in cmds if c.strip()]

    def static_runtime_requested(self):
        """native/CMakeLists.txt asks for MSVC's static runtime (/MT): CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded."""
        try:
            with open(os.path.join(self.src if os.path.isdir(self.src) else self.project, "native", "CMakeLists.txt")) as f:
                return bool(re.search(r'CMAKE_MSVC_RUNTIME_LIBRARY\s+"?MultiThreaded(?!DLL)', f.read()))
        except OSError:
            return False

    def ph_repair(self, ver, tag, wheel, cmds):
        """cibuildwheel's repair step (delvewheel on Windows, delocate on macOS), as configured in
        pyproject.toml; the tests then install the repaired wheel, as CI does."""
        venv, py = self.venv_python(tag)
        P = self.plat.path
        dest = P.join(self.wheels_dir, tag, "repaired")
        env = self.build_env(self.plat.ident(ver))
        log = tag + "-repair.log"
        tools = []
        for c in cmds:
            t = cmd_split(c, self.plat)[0]
            if t in REPAIR_TOOL_PACKAGES and REPAIR_TOOL_PACKAGES[t] not in tools:
                tools.append(REPAIR_TOOL_PACKAGES[t])
        if not self.dry:
            rmtree(dest)
            os.makedirs(dest)
        if tools:
            r = self.runner.run(self.plat.arch_prefix() + [py, "-m", "pip", "install"] + tools, env, self.work, log)
            if r.rc != 0 and not self.dry:
                return FAIL, "pip install %s failed (logs/%s)" % (" ".join(tools), log), {"log": "logs/" + log}
        scripts = P.join(venv, "Scripts" if self.plat.os == "windows" else "bin")
        subst = {"{wheel}": wheel, "{dest_dir}": dest, "{delocate_archs}": self.plat.arch,
                 "{project}": self.src, "{package}": self.src}
        for c in cmds:
            argv = []
            for a in cmd_split(c, self.plat):
                for k, v in subst.items():
                    a = a.replace(k, v)
                argv.append(a)
            exe = P.join(scripts, argv[0] + (".exe" if self.plat.os == "windows" else ""))
            if self.dry or os.path.exists(exe):
                argv[0] = exe
            r = self.runner.run(self.plat.arch_prefix() + argv, env, self.work, log)
            if r.rc != 0 and not self.dry:
                tail = [l for l in r.text.strip().splitlines() if l.strip()][-1:] or ["?"]
                return FAIL, "repair failed: %s (logs/%s; the tests use the unrepaired wheel)" % (tail[0][:150], log), \
                    {"log": "logs/" + log}
        extra = {"log": "logs/" + log, "commands": cmds}
        if self.dry:
            extra["wheel"] = P.join(dest, P.basename(wheel))
            return PASS, "", extra
        out = sorted(f for f in os.listdir(dest) if f.endswith(".whl"))
        if not out:
            return FAIL, "the repair wrote no wheel (logs/%s; the tests use the unrepaired wheel)" % log, extra
        rep_wheel = os.path.join(dest, out[0])
        with zipfile.ZipFile(wheel) as z:
            before = set(z.namelist())
        with zipfile.ZipFile(rep_wheel) as z:
            after = set(z.namelist())
        with open(rep_wheel, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        added = sorted(n for n in after - before if not n.endswith(("RECORD", "/")) and ".dist-info/" not in n)
        extra.update(wheel=rep_wheel, repair={"wheel": out[0], "sha256": sha, "added": added})
        cp = "cp" + ver.replace(".", "")
        want = "%s-%s-%s.whl" % (cp, cp, self.plat.expected_wheel_platform(self.cfg_env))
        detail = "%s: %s" % (out[0], ("added " + ", ".join(added)) if added else "nothing bundled")
        if not out[0].endswith(want):
            return WARN, "the repair changed the tag (expected *%s) | %s" % (want, detail), extra
        return PASS, detail, extra

    def ph_install(self, ver, tag, wheel, requires):
        _, py = self.venv_python(tag)
        env = self.test_env(self.plat.ident(ver), py)
        log = tag + "-install.log"
        r = self.runner.run(self.plat.arch_prefix() + [py, "-m", "pip", "install", wheel] + list(requires),
                            env, self.work, log)
        if r.rc != 0:
            return FAIL, "pip install failed (logs/%s)" % log, {}
        r = self.runner.run(self.plat.arch_prefix() + [py, "-m", "pip", "list", "--format=freeze"], env, self.work, log)
        pins = {}
        for line in r.text.splitlines():
            n, _, v = line.partition("==")
            if n.lower() in ("numpy", "numba", "llvmlite", "pymatching", "pytest", "sdim", "stim", "scipy"):
                pins[n.lower()] = v
        return PASS, " ".join("%s %s" % kv for kv in sorted(pins.items())), {"versions": pins}

    def ph_import(self, ver, tag):
        _, py = self.venv_python(tag)
        env = self.test_env(self.plat.ident(ver), py)
        code = ("import os, sysconfig, sdim, sdim._native as n; "
                "nc = lambda p: os.path.normcase(os.path.realpath(p)); "
                "site = nc(sysconfig.get_paths()['purelib']); "
                "print('sdim', sdim.__file__); print('native', n.__file__); "
                "assert nc(sdim.__file__).startswith(site), (sdim.__file__, site); print('IMPORT-OK')")
        cwd = self.tmp
        r = self.runner.run(self.plat.arch_prefix() + [py, "-P", "-c", code], env, cwd, tag + "-import.log")
        if self.dry:
            return PASS, "", {}
        if r.rc != 0 or "IMPORT-OK" not in r.text:
            last = [l for l in r.text.strip().splitlines() if l.strip()][-1:] or ["?"]
            return FAIL, "import sdim._native failed: %s" % last[0][:200], {}
        native = [l for l in r.text.splitlines() if l.startswith("native ")]
        return PASS, "from the venv: " + (os.path.basename(native[0][7:]) if native else ""), {}

    def ph_command(self, ver, tag, cmd, kind, n):
        _, py = self.venv_python(tag)
        env = self.test_env(self.plat.ident(ver), py)
        argv = self.plat.arch_prefix() + split_command(cmd, self.src, py, self.plat)
        junit = self.plat.path.join(self.tmp, "%s-%d-pytest.xml" % (tag, n))
        if kind == "pytest":
            argv.append("--junitxml=" + junit)
        log = "%s-%d-%s.log" % (tag, n, kind)
        cwd = self.plat.path.join(self.tmp, "cwd")
        if not self.dry:
            os.makedirs(cwd, exist_ok=True)
        r = self.runner.run(argv, env, cwd, log)
        extra = {"log": "logs/" + log, "command": cmd}
        if self.dry:
            return PASS, "", extra
        status = PASS if r.rc == 0 else FAIL
        detail = "exit code %d" % r.rc
        if kind == "report":
            lines = [l for l in r.text.splitlines() if l.startswith("sdim backend")]
            extra["report"] = lines[-1] if lines else r.text.strip()[-200:]
            detail = extra["report"]
            if not detail.startswith("sdim backend: native"):
                status = FAIL
        elif kind == "pytest":
            extra["pytest"] = parse_pytest(r.text, cwd, self.src, self.plat.path)
            detail = extra["pytest"]["summary"] or detail
            test_cmds = _as_list(self.pyproject["tool"]["cibuildwheel"].get("test-command"))
            stems = []
            for test_cmd in test_cmds:
                for token in shlex.split(test_cmd):
                    match = re.search(r"/tests/(test_[^/]+)\.py$", token)
                    if match and match.group(1) not in stems:
                        stems.append(match.group(1))
            try:
                extra["pytest"]["per_file"] = parse_junit(junit, stems)
            except (OSError, ET.ParseError) as e:
                status = FAIL
                detail = "pytest JUnit results unavailable: %s" % e
        elif kind == "fingerprints":
            f = parse_fingerprints(r.text)
            extra["fingerprints"] = f
            detail = "; ".join("%s: %d equal, %d changed, %d missing, %d new" % (
                m["mode"], m["equal"], m["changed"], m["missing"], m["new"]) for m in f["modes"]) or detail
            if status == PASS and (not f["checked"] or f["checked"] != f["declared"]
                                   or ("--all-modes" in cmd and not f["valid_final"])):
                status = FAIL
                detail = "incomplete fingerprint results: checked %d of %d modes" % (f["checked"], f["declared"])
            elif status == PASS and f["changed"]:
                status = WARN if "--no-fail" in shlex.split(cmd) else FAIL
            # Out of src (re-copied on every run) into one directory per Python, so --resume and release keep them.
            src_dump, dest = os.path.join(self.src, "fingerprint-dump"), os.path.join(self.dump_root, tag)
            rmtree(dest)
            if os.path.isdir(src_dump):
                os.makedirs(self.dump_root, exist_ok=True)
                shutil.move(src_dump, dest)
        return status, detail, extra

    # ---- plan: what runs at each level, all of it read from pyproject.toml ----
    def commands_for(self, level, ver):
        cfg = self.pyproject["tool"]["cibuildwheel"]
        base_cmds = _as_list(cfg.get("test-command"))
        base_req = _as_list(cfg.get("test-requires"))
        ref = cibw_options(self.pyproject, self.plat, self.plat.ident("3.13"))
        if level == "compile":
            out = [("report", c) for c in base_cmds if classify(c) == "report"][:1]
            pyt = [c for c in base_cmds if classify(c) == "pytest"][:1]
            if pyt:
                toks = [t for t in shlex.split(pyt[0]) if not t.startswith("{project}")]
                toks.append("{project}/tests/test_native.py")
                out.append(("pytest", join_tokens(toks)))
            return out, base_req
        if level == "quick":
            out = [(classify(c), c) for c in base_cmds]
            for c in ref["test-command"]:
                k = classify(c)
                if k == "shepherd":
                    out.append((k, c))
                elif k == "fingerprints":
                    out.append((k, join_tokens(t for t in shlex.split(c) if t != "--all-modes")))
            return out, list(dict.fromkeys(base_req + ref["test-requires"]))
        if level == "standard":
            return [(classify(c), c) for c in ref["test-command"]], ref["test-requires"]
        opts = cibw_options(self.pyproject, self.plat, self.plat.ident(ver))
        return [(classify(c), c) for c in opts["test-command"]], opts["test-requires"]

    def main(self):
        a = self.args
        if not self.dry:
            for d in (self.work, self.logs, self.tmp, self.wheels_dir):
                os.makedirs(d, exist_ok=True)
        self.load_state()
        self.reconcile_resume()
        if not self.dry and not a.resume:
            for d in (self.logs, self.wheels_dir, os.path.join(self.work, "inspect")):
                rmtree(d)
            os.makedirs(self.logs, exist_ok=True)
            os.makedirs(self.wheels_dir, exist_ok=True)
        self.invocation = len(self.state["invocations"]) + 1
        self.state["invocations"].append({"n": self.invocation, "started": now_iso(), "level": a.level,
                                          "argv": [self.redact(x) for x in (sys.argv[1:] if not self.plat.fake else [])],
                                          "kit": KIT_VERSION})
        self.say("sdim xplat kit %s: level %s, %s%s, work dir %s" % (
            KIT_VERSION, a.level, self.plat.key,
            " (FAKE PLATFORM: dry run)" if self.plat.fake else (" (dry run)" if self.dry else ""), self.work))
        if a.resume and not self.dry:
            old = self.state.get("info", {}).get("git", {}).get("commit")
            r = self.runner.probe(["git", "-C", self.project, "rev-parse", "HEAD"]) if not a.candidate else None
            current = a.candidate or (r.text.strip() if r and r.rc == 0 else None)
            if old and current and current != old:
                self.say("The candidate moved from %s to %s since the earlier run: starting over." % (old[:12], current[:12]))
                self.state["phases"] = {}
        vers = (a.pythons or list(ALL_PYTHONS)) if a.level == "release" else [a.python]
        try:
            self.state["phases"].pop("env", None)  # always re-detect (cheap): fills the vcvars environment
            self.state["phases"].pop("snapshot", None)  # always re-copy: a patch applied since then must be built
            env = self.phase("env", self.ph_env)
            if env["status"] == FAIL and not a.wheel:
                return self.finish()
            if self.phase("snapshot", self.ph_snapshot)["status"] == FAIL:
                return self.finish()
            for ver in vers:
                self.run_python(ver)
            if a.level == "release" and not self.dry:
                self.write_sha256sums()
        except KeyboardInterrupt:
            self.save_state()
            self.say("Interrupted. Continue later with the same command plus --resume.")
            return 130
        return self.finish()

    def run_python(self, ver):
        a = self.args
        tag = "cp" + ver.replace(".", "")
        ident = self.plat.ident(ver)
        if not cibw_options(self.pyproject, self.plat, ident)["built"]:
            self.record(tag, SKIP, 0, "%s is not built: [tool.cibuildwheel] skip" % ident)
            return
        if a.level != "compile" and a.level != "quick" and a.level != "release" and ver != "3.13":
            self.say("note: level standard runs the cp313 override of pyproject.toml, here with Python %s" % ver)
        if a.level == "release" and not a.pythons and not self.dry and not self.find_python(ver):
            self.record(tag, SKIP, 0, "Python %s not found (release builds every Python found; "
                                      "--install-pythons fetches them with uv)" % ver)
            return
        cmds, requires = self.commands_for(a.level, ver)
        self.invalidate_missing_venv(tag, cmds)
        v = self.phase(tag + ":venv", self.ph_venv, ver, tag)
        if v["status"] == FAIL:
            return
        if a.wheel:
            wheel = a.wheel if self.plat.fake else os.path.abspath(a.wheel)
            self.record(tag + ":build", SKIP, 0, "--wheel " + self.plat.path.basename(wheel))
        else:
            b = self.phase(tag + ":build", self.ph_build, ver, tag)
            if b["status"] == FAIL:
                return
            wheel = b.get("wheel") or self.plat.path.join(self.wheels_dir, tag, "sdim-<version>-%s-%s-<platform>.whl" % (tag, tag))
        i = self.phase(tag + ":inspect", self.ph_inspect, ver, tag, wheel)
        if i["status"] == FAIL and "NO sdim/_native" in i.get("detail", ""):
            return
        repair = self.repair_commands(ident)
        if repair and (not a.wheel or a.repair):
            r = self.phase(tag + ":repair", self.ph_repair, ver, tag, wheel, repair)
            if r["status"] != FAIL and r.get("wheel"):
                wheel = r["wheel"]
        elif repair:
            self.record(tag + ":repair", SKIP, 0, "--wheel: not repaired (add --repair to run: %s)" % repair[0][:60])
        if self.phase(tag + ":install", self.ph_install, ver, tag, wheel, requires)["status"] == FAIL:
            return
        self.phase(tag + ":import", self.ph_import, ver, tag)
        for n, (kind, cmd) in enumerate(cmds, 1):
            self.phase("%s:%d-%s" % (tag, n, kind), self.ph_command, ver, tag, cmd, kind, n)

    def write_sha256sums(self):
        lines = []
        for name in self.order:
            ph = self.state["phases"].get(name, {})
            for d, key in ((ph.get("inspect"), "wheel"), (ph.get("repair"), "wheel")):
                if d and d.get("sha256"):
                    lines.append("%s  %s" % (d["sha256"], ("repaired/" if d is ph.get("repair") else "") + d[key]))
        with open(os.path.join(self.wheels_dir, "SHA256SUMS"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # ---- reporting ----
    def finish(self):
        names = [n for n in dict.fromkeys(self.order) if n in self.state["phases"]]
        phases = self.state["phases"]
        ok = bool(names) and all(phases[n]["status"] in (PASS, WARN, SKIP) for n in names)
        if self.dry:
            self.say("dry run: nothing was executed.")
            return 0
        self.state["invocations"][-1]["finished"] = now_iso()
        self.save_state()
        summary = self.summary(names, ok)
        with open(os.path.join(self.work, "report.md"), "w", encoding="utf-8") as f:
            f.write(self.redact(self.report_md(names, summary)))
        rep = {"kit": KIT_VERSION, "ok": ok, "level": self.args.level, "platform": self.plat.key,
               "info": {k: v for k, v in self.state["info"].items() if k != "pythons"},
               "invocations": self.state["invocations"], "phases": {n: phases[n] for n in names}}
        with open(os.path.join(self.work, "report.json"), "w", encoding="utf-8") as f:
            f.write(self.redact(json.dumps(rep, indent=1, sort_keys=True, default=str)))
        zpath, (n_zip, n_dumps) = self.make_zip()
        lines = self.paste_block(names, ok, summary, zpath, n_zip, n_dumps)
        self.say("Full report: %s" % os.path.join(self.work, "report.md"))
        self.say("")
        self.say("=" * 24 + " COPY FROM HERE " + "=" * 24)
        for l in lines:
            self.say(l)
        self.say("=" * 24 + " COPY UNTIL HERE " + "=" * 23)
        if ok and not self.args.keep:
            for tag in {n.split(":")[0] for n in names if ":" in n}:
                rmtree(self.venv_python(tag)[0])
                rmtree(os.path.join(self.work, "b", tag))
            rmtree(self.dump_root)
        return 0 if ok else 1

    def paste_block(self, names, ok, summary, zpath, n_zip, n_dumps):
        """The block between the COPY markers: at most SUMMARY_MAX_LINES lines, whose last line (never cut)
        names the zip, and on a failure says what to send back."""
        dumps = "; %d of %d fingerprint dumps in it" % (n_zip, n_dumps) if n_dumps else ""
        if ok:
            trailer = ["zip: %s (in the work dir)%s" % (self.plat.path.basename(zpath), dumps)]
        else:
            # Only the home directory is shortened here (to ~), so the user can find the file.
            trailer = ["SEND BACK: this block, and attach the zip %s (logs and reports, redacted)%s" % (
                Redactor()(zpath), dumps)]
        room = SUMMARY_MAX_LINES - len(trailer)
        lines = self.redact("\n".join(summary)).splitlines()
        if len(lines) > room:
            lines = self.redact("\n".join(self.summary(names, ok, compact=True))).splitlines()
        if len(lines) > room:
            lines = lines[:room - 1] + ["... (truncated; everything is in report.md)"]
        return lines + trailer

    def summary(self, names, ok, compact=False):
        info, phases = self.state["info"], self.state["phases"]
        git = info.get("git", {})
        out = ["sdim xplat kit %s | level %s | %s | %s" % (KIT_VERSION, self.args.level, self.plat.key,
                                                         "ALL PASSED" if ok else "FAILED")]
        out.append("commit %s %s(%s)" % (git.get("commit", "?")[:12], git.get("branch", "") + " ",
                                          "clean" if git.get("clean") else ("DIRTY: " if git.get("clean") is False else "") + ", ".join(git.get("dirty", [])[:4])))
        if self.args.candidate:
            checkout = info.get("checkout_commit", "?")
            out.append("checkout HEAD %s (%s)" % (
                checkout[:12], "matches candidate" if checkout == self.args.candidate else
                "differs; candidate snapshot is tested"))
        out.append("os %s | cpu %s | %s cores | %s GB RAM | driver Python %s" % (
            info.get("os"), info.get("cpu"), info.get("cores"), info.get("ram_gb"), info.get("driver_python")))
        comp = [info.get("compiler", "?"), "generator " + info.get("generator", "?")]
        if self.args.wheel and not info.get("compiler"):
            comp = ["none (--wheel: nothing compiled here)"]
        for k in ("vctools", "winsdk", "sdk", "ld"):
            if info.get(k):
                comp.append("%s %s" % (k, info[k]))
        if info.get("rosetta"):
            comp.append("x86_64 under Rosetta 2")
        out.append("compiler " + " | ".join(comp))
        # compact (only when the full summary is too long): one line per Python whose phases all passed.
        tags = {}
        for n in names:
            if ":" in n:
                tags.setdefault(n.split(":")[0], []).append(n)
        folded = {t for t, ns in tags.items() if compact and all(phases[n]["status"] in (PASS, SKIP) for n in ns)}
        shown = set()

        def once(kind, tag):
            """In compact mode, a passing Python's per-wheel detail lines are shown for the first one only."""
            if tag not in folded:
                return True
            if kind in shown:
                return False
            shown.add(kind)
            return True

        for n in names:
            p = phases[n]
            tag = n.split(":")[0] if ":" in n else None
            if tag in folded:
                if n == tags[tag][0]:
                    ps = [phases[x] for x in tags[tag]]
                    brief = [phases[tags[tag][0]].get("detail", "").split(" ")[0]]
                    brief += [x["pytest"]["summary"] for x in ps if x.get("pytest") and x["pytest"].get("summary")]
                    out.append("%-4s %7.1fs %-18s %s" % (PASS, sum(x.get("seconds", 0) for x in ps),
                                                         "%s (%d phases)" % (tag, len(ps)), "; ".join(brief)[:120]))
                continue
            out.append("%-4s %7.1fs %-18s %s" % (p["status"], p.get("seconds", 0), n,
                                                 str(p.get("detail", ""))[:120 if p["status"] in (PASS, SKIP) else 220]))
        for n in names:
            p = phases[n]
            tag = n.split(":")[0] if ":" in n else None
            if p.get("cmake_compiler") and once("cmake", tag):
                out.append("  %s: cmake %s, %s%s" % (n, p["cmake_compiler"], p.get("cmake_generator"),
                                                     ", runtime flags " + " ".join(p["msvc_runtime_flags"])
                                                     if p.get("msvc_runtime_flags") else ""))
            ins = p.get("inspect")
            if ins and ins.get("sha256"):
                out.append("wheel %s sha256 %s" % (ins["wheel"], ins["sha256"]))
                if ins.get("msvc_runtime_imports"):
                    out.append("!! MSVC RUNTIME IMPORTS: %s | present: %s%s" % (
                        ", ".join(ins["msvc_runtime_imports"]), json.dumps(ins.get("msvc_runtime_found")),
                        " | /MT was requested by CMakeLists.txt" if ins.get("static_runtime_requested") else ""))
                    out.append("!! python.org Python ships vcruntime140*.dll but not msvcp140.dll; without the VC++ "
                               "redistributable, sdim falls back to numba silently.")
                elif "msvc_runtime_imports" in ins and once("msvc", tag):
                    out.append("  no VCRUNTIME140*/MSVCP140* imports%s%s" % (
                        " (runtime flags " + " ".join("/" + f for f in ins["msvc_runtime_flags"]) + ")"
                        if ins.get("msvc_runtime_flags") else "", " (all wheels)" if tag in folded else ""))
                if ins.get("minos") and once("minos", tag):
                    out.append("  minos %s, archs %s, cpu_model: %s" % (ins["minos"], ins.get("archs"),
                                                                       "; ".join(ins.get("cpu_model_symbols", [])) or "none"))
            rp = p.get("repair")
            if rp:
                out.append("repaired %s sha256 %s%s" % (rp["wheel"], rp["sha256"],
                                                        " | added " + ", ".join(rp["added"]) if rp["added"] else ""))
            fp = p.get("fingerprints")
            if fp and tag in folded and not fp["keys"] and all(m["changed"] == m["missing"] == m["new"] == 0 for m in fp["modes"]):
                out.append("  %s fingerprints: %d modes, all equal (%s)" % (
                    tag, len(fp["modes"]), ", ".join("%s %d" % (m["mode"], m["equal"]) for m in fp["modes"])[:100]))
                fp = None
            if fp:
                modes = fp["modes"]
                changed = sum(m["changed"] + m["missing"] + m["new"] for m in modes)
                total = sum(m["equal"] + m["changed"] + m["missing"] for m in modes)
                out.append("  probe fingerprints: changed=%d of %d keys, modes %d/%d" % (
                    changed, total, fp.get("checked", len(modes)), fp.get("declared", len(modes))))
                for m in fp["modes"]:
                    out.append("  fingerprints %s: %d equal, %d changed, %d missing, %d new" % (
                        m["mode"], m["equal"], m["changed"], m["missing"], m["new"]))
                if fp["final"]:
                    out.append("  " + fp["final"])
                for k in fp["keys"][:6]:
                    out.append("    " + k)
                if len(fp["keys"]) > 6:
                    out.append("    ... %d more keys in report.md" % (len(fp["keys"]) - 6))
            pt = p.get("pytest")
            if pt:
                if pt.get("counts"):
                    counts = pt["counts"]
                    out.append("  probe tests (aggregate): passed=%d failed=%d errors=%d skipped=%d" % (
                        counts["passed"], counts["failed"], counts["errors"], counts["skipped"]))
                for stem, counts in sorted(pt.get("per_file", {}).items()):
                    result = ("NOT-RUN" if not sum(counts.values()) else
                              "FAIL" if counts["failed"] or counts["errors"] else "PASS")
                    out.append("  probe %s %s: passed=%d failed=%d errors=%d skipped=%d" % (
                        stem, result, counts["passed"], counts["failed"], counts["errors"], counts["skipped"]))
                for f in pt["failed"][:8]:
                    out.append("    " + f)
                if len(pt["failed"]) > 8:
                    out.append("    ... %d more failed tests in report.md" % (len(pt["failed"]) - 8))
            err = p.get("errors")
            if err:
                if err["by_file"]:
                    out.append("  errors by file: " + ", ".join("%s x%d" % kv for kv in sorted(err["by_file"].items())))
                if err["failed_targets"]:
                    out.append("  failed targets: " + " ".join(os.path.basename(t) for t in err["failed_targets"]))
                budget = 40 - min(5, len(err["link"]))
                for f, line, msg in err["errors"][:budget]:
                    out.append("  %s:%s: %s" % (f, line, msg[:150]))
                if len(err["errors"]) > budget:
                    out.append("  ... %d more errors in report.md and %s" % (len(err["errors"]) - budget, p.get("log")))
                for l in err["link"][:5]:
                    out.append("  link/cmake: " + l[:240])
                if any("___cpu_model" in l for l in err["link"]) and self.args.candidate:
                    out.append("!! ld64 cannot resolve ___cpu_model. Paste this failure and request a new candidate SHA.")
                elif any("___cpu_model" in l for l in err["link"]):
                    out.append("!! ld64 cannot resolve ___cpu_model. Run: git apply benchmarks/xplat/macos/apple-cpu-model.patch, "
                               "then the same command with --resume (README troubleshooting 6), and paste both summaries.")
                out.append("  full log: " + str(p.get("log")))
        invs = sorted({phases[n].get("invocation") for n in names})
        if len(invs) > 1:
            out.append("phases ran in invocations %s (--resume)" % ", ".join(map(str, invs)))
        return out

    def report_md(self, names, summary):
        info, phases = self.state["info"], self.state["phases"]
        L = ["# sdim xplat kit report", "", "```"] + summary + ["```", "", "## Machine and tools", ""]
        for k in sorted(info):
            if k != "pythons":
                L.append("- %s: %s" % (k, info[k]))
        L += ["", "## Invocations", ""]
        for inv in self.state["invocations"]:
            L.append("- %s: %s to %s, level %s: `%s`" % (inv["n"], inv["started"], inv.get("finished", "-"),
                                                         inv.get("level"), " ".join(inv["argv"])))
        L += ["", "## Phases", "", "| phase | status | seconds | invocation | detail |", "| --- | --- | --- | --- | --- |"]
        for n in names:
            p = phases[n]
            L.append("| %s | %s | %s | %s | %s |" % (n, p["status"], p.get("seconds"), p.get("invocation"),
                                                     str(p.get("detail", "")).replace("|", "/")))
        for n in names:
            p = phases[n]
            if p.get("command"):
                L += ["", "### %s" % n, "", "`%s`" % p["command"]]
            if p.get("inspect"):
                L += ["", "### %s" % n, "", "```", json.dumps(p["inspect"], indent=1), "```"]
            if p.get("fingerprints") and p["fingerprints"]["keys"]:
                L += ["", "Every changed, missing or new key:", "", "```"] + p["fingerprints"]["keys"] + ["```"]
            if p.get("pytest") and p["pytest"]["failed"]:
                L += ["", "Failed tests:", "", "```"] + p["pytest"]["failed"] + ["```"]
            if p.get("errors"):
                e = p["errors"]
                L += ["", "### %s: every compile and link error" % n, "", "```"]
                L += ["%s:%s: %s" % tuple(x) for x in e["errors"]] + ["link: " + x for x in e["link"]]
                L += ["failed targets: " + " ".join(e["failed_targets"]), "```"]
        L += ["", "## Environment (allowlist)", ""]
        for k in ENV_ALLOWLIST:
            if k in os.environ:
                L.append("- %s=%s" % (k, os.environ[k]))
        return "\n".join(L) + "\n"

    def make_zip(self):
        git = self.state["info"].get("git", {})
        name = "sdim-xplat-%s-%s-%s.zip" % ({"windows": "win", "darwin": "macos"}.get(self.plat.os, self.plat.os),
                                             self.plat.arch.lower(), git.get("commit", "unknown")[:8])
        path = os.path.join(self.work, name)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in ("report.md", "report.json"):
                z.write(os.path.join(self.work, f), f)
            st = dict(self.state)
            st["info"] = {k: v for k, v in st["info"].items() if k != "pythons"}
            z.writestr("state.json", self.redact(json.dumps(st, indent=1, sort_keys=True, default=str)))
            for f in sorted(os.listdir(self.logs)):
                with open(os.path.join(self.logs, f), encoding="utf-8", errors="replace") as fh:
                    z.writestr("logs/" + f, self.redact(fh.read()))
            n_dumps = self.zip_dumps(z)
            sums = os.path.join(self.wheels_dir, "SHA256SUMS")
            if os.path.exists(sums):
                z.write(sums, "SHA256SUMS")
        return path, n_dumps

    def zip_dumps(self, z):
        """The fingerprint dumps are about 1 GB per Python. An equal key's dump equals CI's, so the zip gets
        only the dumps of changed, missing or new keys (all with --zip-all-dumps), and a SHA256 list of every
        dump. Returns (dumps in the zip, dumps on disk)."""
        if not os.path.isdir(self.dump_root):
            return 0, 0
        wanted = set()
        for n, p in self.state["phases"].items():
            for k in (p.get("fingerprints") or {}).get("keys", []):
                wanted.add((n.split(":")[0], k.split()[-1].replace("/", "__") + ".txt"))
        manifest, added = [], 0
        for tag in sorted(os.listdir(self.dump_root)):
            top = os.path.join(self.dump_root, tag)
            for r, dirs, fs in os.walk(top):
                dirs.sort()
                for f in sorted(fs):
                    full = os.path.join(r, f)
                    rel = tag + "/" + os.path.relpath(full, top).replace(os.sep, "/")
                    manifest.append("%s  %10d  %s" % (sha256_file(full), os.path.getsize(full), rel))
                    if self.args.zip_all_dumps or (tag, f) in wanted:
                        z.write(full, "fingerprint-dump/" + rel)
                        added += 1
        z.writestr("fingerprint-dump/SHA256SUMS", "\n".join(manifest) + "\n")
        return added, len(manifest)


def git_info(project, runner):
    out = {"commit": "unknown", "clean": False, "dirty": []}
    r = runner.probe(["git", "-C", project, "rev-parse", "HEAD"])
    if r and r.rc == 0:
        out["commit"] = r.text.strip()
    r = runner.probe(["git", "-C", project, "status", "--porcelain", "--untracked-files=normal"])
    if r and r.rc == 0:
        out["dirty"] = [l[3:] for l in r.text.splitlines() if l.strip()]
        out["clean"] = not out["dirty"]
    r = runner.probe(["git", "-C", project, "rev-parse", "--abbrev-ref", "HEAD"])
    if r and r.rc == 0:
        out["branch"] = r.text.strip()
    if out["commit"] == "unknown":
        out.update(git_head_files(project))
    return out


def git_head_files(project):
    """The commit from .git without the git program; the clean state is then unknown."""
    out = {"clean": None, "dirty": ["git not found: clean state unknown"]}
    gd = os.path.join(project, ".git")
    try:
        if os.path.isfile(gd):
            with open(gd) as f:
                gd = os.path.join(project, f.read().split("gitdir:", 1)[1].strip())
        with open(os.path.join(gd, "HEAD")) as f:
            head = f.read().strip()
        if not head.startswith("ref:"):
            out["commit"] = head
            return out
        ref = head[4:].strip()
        out["branch"] = ref.rsplit("refs/heads/", 1)[-1]
        if os.path.isfile(os.path.join(gd, ref)):
            with open(os.path.join(gd, ref)) as f:
                out["commit"] = f.read().strip()
        elif os.path.isfile(os.path.join(gd, "packed-refs")):
            with open(os.path.join(gd, "packed-refs")) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        out["commit"] = parts[0]
    except (OSError, IndexError):
        pass
    return out


def machine_info(plat, runner):
    info = {"cores": os.cpu_count(), "driver_python": sys.version.split()[0]}
    if plat.fake:
        info.update(os="<%s>" % plat.key, cpu="<cpu>", ram_gb="<ram>")
        for argv in {"windows": [], "darwin": [["sysctl", "-n", "machdep.cpu.brand_string"], ["sysctl", "-n", "hw.memsize"],
                                               ["sw_vers", "-productVersion"]], "linux": []}[plat.os]:
            runner.probe(argv)
        return info
    info["os"] = platform.platform()
    cpu, ram = platform.processor() or "?", None
    if plat.os == "windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "ave")]
            ms = MemoryStatusEx()
            ms.length = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram = ms.total
        except Exception:
            pass
        info["os"] = "Windows %s (%s)" % (platform.release(), platform.version())
    elif plat.os == "darwin":
        r = runner.probe(["sysctl", "-n", "machdep.cpu.brand_string"])
        if r and r.rc == 0:
            cpu = r.text.strip()
        r = runner.probe(["sysctl", "-n", "hw.memsize"])
        if r and r.rc == 0 and r.text.strip().isdigit():
            ram = int(r.text.strip())
        r = runner.probe(["sw_vers", "-productVersion"])
        if r and r.rc == 0:
            info["os"] = "macOS %s" % r.text.strip()
    else:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
            with open("/proc/meminfo") as f:
                ram = int(f.readline().split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    info["cpu"] = cpu
    info["ram_gb"] = round(ram / 2 ** 30, 1) if ram else "?"
    return info


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Build and validate sdim's wheel on this machine (see README.md).",
        epilog="Levels: compile (~5-15 min), quick (~20-30 min), standard (~1-2 h), release (every Python 3.11-3.14 "
               "found; several hours). Nothing is pushed or uploaded.")
    p.add_argument("--level", choices=LEVELS, default="compile")
    p.add_argument("--python", default="3.13", metavar="X.Y", help="Python for compile/quick/standard (default 3.13)")
    p.add_argument("--pythons", nargs="+", metavar="X.Y", help="release: these Pythons only (default 3.11 to 3.14)")
    p.add_argument("--wheel", metavar="PATH", help="validate this wheel instead of building one")
    p.add_argument("--candidate", metavar="SHA", help="validate this full 40-character candidate commit, fetched into the checkout")
    p.add_argument("--repair", action="store_true",
                   help="with --wheel: run pyproject's repair-wheel-command on it too (always done after a build)")
    p.add_argument("--work-dir", metavar="DIR", help="default: C:\\sx on Windows, ~/sdim-xplat-work-<arch> on macOS, /tmp/sdim-xplat-work-<uid> on Linux")
    p.add_argument("--project", default=DEFAULT_PROJECT, help=argparse.SUPPRESS)
    p.add_argument("--skip-phase", action="append", metavar="NAME", help=argparse.SUPPRESS)
    p.add_argument("--resume", action="store_true", help="skip the phases an earlier run finished")
    p.add_argument("--keep", action="store_true", help="keep the venvs, build trees and fingerprint dumps after a passing run")
    p.add_argument("--zip-all-dumps", action="store_true",
                   help="put every fingerprint dump into the zip (default: only those of changed, missing or new keys)")
    p.add_argument("--dry-run", action="store_true", help="print every command and environment variable; run nothing")
    p.add_argument("--fake-platform", choices=FAKE_PLATFORMS, help="dry run as if on this platform")
    p.add_argument("--arch", choices=("arm64", "x86_64"), help="macOS: the wheel's architecture (default: this process's)")
    p.add_argument("--generator", choices=("auto", "ninja", "vs"), default="auto",
                   help="CMake generator. Windows auto = Ninja inside the vcvars64 environment; vs = CI's Visual Studio")
    p.add_argument("--jobs", type=int, help="parallel compile jobs (CMAKE_BUILD_PARALLEL_LEVEL)")
    p.add_argument("--install-pythons", action="store_true",
                   help="let uv download missing Pythons (into the work dir)")
    a = p.parse_args(argv)
    if a.candidate and not re.fullmatch(r"[0-9a-fA-F]{40}", a.candidate):
        p.error("--candidate requires a full 40-character commit SHA")
    if a.candidate:
        a.candidate = a.candidate.lower()
    if a.pythons and a.level != "release":
        if len(a.pythons) != 1:
            p.error("--pythons with several versions needs --level release; use --python X.Y")
        a.python = a.pythons[0]
        a.pythons = None
    return a


def preflight_error(message):
    print("=" * 24 + " COPY FROM HERE " + "=" * 24)
    print("FAIL preflight: " + Redactor()(str(message)))
    print("SEND BACK: this block (no zip was created)")
    print("=" * 24 + " COPY UNTIL HERE " + "=" * 23)
    return 2


def main(argv=None):
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace", line_buffering=True)
        except Exception:
            pass
    if not args.fake_platform and not os.path.exists(os.path.join(args.project, "pyproject.toml")):
        return preflight_error("Run this from a checkout of sdim: no pyproject.toml in %s" % args.project)
    try:
        kit = Kit(args)
    except (OSError, ValueError) as e:
        return preflight_error(e)
    return kit.main()


if __name__ == "__main__":
    sys.exit(main())
