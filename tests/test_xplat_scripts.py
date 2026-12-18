"""
The shell scripts of benchmarks/xplat that check fingerprints and build the emulated rootfs must
report failures. compare_dumps.sh fails when a dump directory is missing or unreadable, and
setup_rootfs.sh writes its .complete marker only after every layer extracted, tolerating only the
device nodes that an unprivileged tar cannot create. The aarch64 runners take a run's status from
what pytest or fingerprints.py printed, since proot can exit 0 when the command it started failed.
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

XPLAT = Path(__file__).resolve().parent.parent / "benchmarks" / "xplat"

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="bash scripts for Linux hosts"),
    pytest.mark.skipif(not XPLAT.is_dir(), reason="needs the benchmarks directory of a checkout"),
    pytest.mark.skipif(shutil.which("bash") is None or shutil.which("sha256sum") is None,
                       reason="needs bash and sha256sum"),
]


def _gnu_tar():
    try:
        return "GNU tar" in subprocess.run(["tar", "--version"], capture_output=True, text=True).stdout
    except OSError:
        return False


def _run(script, *args, env=None):
    return subprocess.run(["bash", str(script), *map(str, args)], capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def _dump(path, files):
    path.mkdir()
    for name, text in files.items():
        (path / name).write_text(text)
    return path


def test_compare_dumps(tmp_path):
    script = XPLAT / "linux" / "compare_dumps.sh"
    ref = _dump(tmp_path / "ref", {"a": "0x1.0p+0\n", "b": "7\n"})
    same = _dump(tmp_path / "same", {"a": "0x1.0p+0\n", "b": "7\n"})
    other = _dump(tmp_path / "other", {"a": "0x1.8p+0\n", "b": "7\n"})
    result = _run(script, ref, same)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 differences" in result.stdout
    result = _run(script, ref, other)
    assert result.returncode == 1
    assert "1 differences" in result.stdout
    # A missing dump directory, alone or after one that matches, and a missing reference.
    for args in [(ref, tmp_path / "missing"), (ref, same, tmp_path / "missing"),
                 (tmp_path / "missing", same)]:
        result = _run(script, *args)
        assert result.returncode == 1, result.stdout
        assert "comparison failed" in result.stdout
        assert "missing is not a directory" in result.stdout
    # A regular file with the reference's contents, given as a dump directory.
    (tmp_path / "a").write_text("0x1.0p+0\n")
    result = _run(script, ref, tmp_path / "a")
    assert result.returncode == 1 and "is not a directory" in result.stdout, result.stdout
    # No directory to compare with.
    assert _run(script, ref).returncode == 1


def _layer(path, members):
    """A gzipped tar layer of (name, bytes or None for a directory, or "chr" for a device node)."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            elif data == "chr":
                info.type = tarfile.CHRTYPE
                info.devmajor, info.devminor = 1, 3
                info.mode = 0o666
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return path


def _aarch64_downloads(tmp_path, layers, final_newline=True):
    """A download directory as aarch64/setup_rootfs.sh reads it: layers.txt with a header line, the blobs, bin/."""
    dl = tmp_path / "xplat" / "dl" / "arm64"
    (dl / "blobs").mkdir(parents=True)
    (dl / "bin").mkdir()
    for tool in ("qemu-aarch64", "proot"):
        (dl / "bin" / tool).write_text("")
    lines = ["digest size"]
    for i, blob in enumerate(layers):
        digest = f"{i:064x}"
        if blob is not None:
            shutil.copy(blob, dl / "blobs" / digest)
        lines.append(f"sha256:{digest} 0")
    (dl / "layers.txt").write_text("\n".join(lines) + ("\n" if final_newline else ""))
    return {"XPLAT": str(tmp_path / "xplat"), "ARM64_BASE": str(tmp_path / "base")}


@pytest.mark.skipif(not _gnu_tar(), reason="the script runs GNU tar")
def test_aarch64_rootfs_complete_only_after_every_layer(tmp_path):
    script = XPLAT / "aarch64" / "setup_rootfs.sh"
    root = tmp_path / "base" / "rootfs"
    good = _layer(tmp_path / "good.tar.gz", [("etc", None), ("etc/a", b"1"), ("etc/gone", b"2"),
                                             ("etc/F\u0151tan\u00fas\u00edtv\u00e1ny.pem", b"4")])
    # The second layer deletes etc/gone and a file with a non-ASCII name, and has a device node,
    # which only root can create.
    second = _layer(tmp_path / "second.tar.gz", [("etc/.wh.gone", b""), ("etc/.wh.F\u0151tan\u00fas\u00edtv\u00e1ny.pem", b""),
                                                 ("etc/b", b"3"), ("dev", None), ("dev/null", "chr")])
    corrupt = tmp_path / "corrupt.tar.gz"
    corrupt.write_bytes(good.read_bytes()[:40])

    env = _aarch64_downloads(tmp_path / "ok", [good, second])
    env["ARM64_BASE"] = str(tmp_path / "base")
    result = _run(script, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / ".complete").exists()
    assert (root / "etc" / "a").read_text() == "1" and (root / "etc" / "b").read_text() == "3"
    assert not (root / "etc" / "gone").exists()
    assert sorted(p.name for p in (root / "etc").iterdir()) == ["a", "b"]

    # A layers.txt with no layer is not a rootfs.
    shutil.rmtree(tmp_path / "base")
    env = _aarch64_downloads(tmp_path / "empty", [])
    env["ARM64_BASE"] = str(tmp_path / "base")
    result = _run(script, env=env)
    assert result.returncode != 0 and "no layers" in result.stderr
    assert not (root / ".complete").exists()

    # Without a newline after its last line, layers.txt still applies every layer.
    shutil.rmtree(tmp_path / "base")
    env = _aarch64_downloads(tmp_path / "unterminated", [good, second], final_newline=False)
    env["ARM64_BASE"] = str(tmp_path / "base")
    result = _run(script, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / "etc" / "b").read_text() == "3"

    # A corrupt layer, and a layer whose blob is missing (also as the unterminated last line): no
    # marker, and the next run starts over.
    for name, layers, final_newline in [("corrupt", [good, corrupt, second], True), ("missing", [good, None], True),
                                        ("missing-last", [good, None], False)]:
        shutil.rmtree(tmp_path / "base")
        env = _aarch64_downloads(tmp_path / name, layers, final_newline)
        env["ARM64_BASE"] = str(tmp_path / "base")
        result = _run(script, env=env)
        assert result.returncode != 0, result.stdout
        assert "apply_layer" in result.stderr
        assert not (root / ".complete").exists()
        assert _run(script, env=env).returncode != 0
        assert not (root / ".complete").exists()


# A stand-in for arun.sh (proot under qemu) that prints $FAKE_LOG and exits with $FAKE_RC, 0 by
# default, as proot does when a child outlives the failed main process.
FAKE_ARUN = """#!/bin/bash
cat "$FAKE_LOG"
exit "${FAKE_RC:-0}"
"""


def _runner_dir(tmp_path, script):
    """A copy of an aarch64 runner and results.sh next to the fake arun.sh."""
    d = tmp_path / "runner"
    d.mkdir(exist_ok=True)
    for name in (script, "results.sh"):
        shutil.copy(XPLAT / "aarch64" / name, d / name)
    (d / "arun.sh").write_text(FAKE_ARUN)
    (d / "arun.sh").chmod(0o755)
    return d


@pytest.mark.parametrize("log, rc, want", [
    ("....\n4 passed in 1.02s\n", 0, 0),
    ("....\n== 3 passed, 1 skipped, 2 warnings in 2.50s ==\n", 0, 0),
    ("F...\n1 failed, 3 passed in 1.10s\n", 0, 1),
    ("E\n1 error in 0.50s\n", 0, 1),
    ("EE\n1 passed, 2 errors in 0.50s\n", 0, 1),
    # One file per run: a file that holds no tests is an empty shard, whatever proot reports.
    ("\nno tests ran in 0.01s\n", 0, 0),
    ("\nno tests ran in 0.01s\n", 5, 0),
    ("\n9 deselected in 0.01s\n", 0, 5),
    # A missing file: pytest exits 4, but proot may report 0.
    ("ERROR: file or directory not found: tests/test_x.py\n\nno tests ran in 0.00s\n", 0, 5),
    ("....Fatal Python error: Segmentation fault\n", 0, 99),
    ("....\n4 passed in 1.02s\n", 3, 3),
])
def test_aarch64_run_tests_status_from_pytest_summary(tmp_path, log, rc, want):
    d = _runner_dir(tmp_path, "run_tests.sh")
    (tmp_path / "pytest.log").write_text(log)
    out = tmp_path / "out"
    result = _run(d / "run_tests.sh", tmp_path / "venv", tmp_path, out, 1, "X=1", "tests/test_x.py",
                  env={"FAKE_LOG": str(tmp_path / "pytest.log"), "FAKE_RC": str(rc)})
    assert result.returncode == 0, result.stderr
    summary = (out / "summary.txt").read_text()
    assert summary.startswith(f"test_x rc={want} "), summary


@pytest.mark.parametrize("log, want", [
    ("check against benchmarks/fingerprints.json: 994 equal, 0 changed, 0 missing, 0 new\n", 0),
    ("CHANGED  dem.q3\ncheck against benchmarks/fingerprints.json: 993 equal, 1 changed, 0 missing, 0 new\n", 1),
    ("check against benchmarks/fingerprints.json: 990 equal, 0 changed, 4 missing, 0 new\n", 1),
    ("check against benchmarks/fingerprints.json: 994 equal, 0 changed, 0 missing, 2 new\n", 1),
    ("Traceback (most recent call last):\n", 99),
])
def test_aarch64_run_fp_status_from_check_line(tmp_path, log, want):
    d = _runner_dir(tmp_path, "run_fp.sh")
    (tmp_path / "fp.log").write_text(log)
    out = tmp_path / "out"
    result = _run(d / "run_fp.sh", tmp_path / "venv", tmp_path, out, 1, "numba",
                  env={"FAKE_LOG": str(tmp_path / "fp.log"), "QS": "3"})
    assert result.returncode == 0, result.stderr
    summary = (out / "summary.txt").read_text()
    assert summary.startswith(f"numba q=3 rc={want} "), summary


def test_pytest_status_counts_every_run(tmp_path):
    """The race job runs pytest five times into one log: every run must finish, and cleanly."""
    log = tmp_path / "race.log"

    def status(text, runs):
        log.write_text(text)
        cmd = f'. "{XPLAT / "aarch64" / "results.sh"}"; pytest_status "{log}" 0 {runs}'
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()

    assert status("\n9 deselected in 0.01s\n", 1) == "5"
    # Without empty-ok (the race job's -k, several files in one run) no tests is a failure.
    assert status("\nno tests ran in 0.01s\n", 1) == "5"
    assert status("\n== 2 passed, 7 deselected in 0.10s ==\n", 1) == "0"
    assert status("..\n3 subtests passed, 2 passed in 0.10s\n", 1) == "0"
    assert status("F.\n3 failed, 6 deselected, 1 subtests passed in 0.10s\n", 1) == "1"
    assert status("..\n2 passed in 61.20s (0:01:01)\n", 1) == "0"
    ok = "..\n2 passed in 0.10s\n"
    assert status(ok * 5, 5) == "0"
    assert status(ok * 4, 5) == "99"
    assert status(ok * 2 + "F.\n1 failed, 1 passed in 0.10s\n" + ok * 2, 5) == "1"


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("timeout") is None,
                    reason="qworker.sh runs on the Linux nodes of the aarch64 emulation and calls GNU timeout")
def test_aarch64_race_rerun_reads_only_its_own_runs(tmp_path):
    """qworker.sh's race job runs pytest five times into one log: a rerun must not count the old runs."""
    d = _runner_dir(tmp_path, "qworker.sh")
    q = tmp_path / "queue"
    q.mkdir()
    env = {"ONLY": "race:native:x", "FAKE_LOG": str(tmp_path / "pytest.log"), "STRESS": "/nonexistent"}

    def rerun(log):
        (tmp_path / "pytest.log").write_text(log)
        result = _run(d / "qworker.sh", q, 1, tmp_path, tmp_path / "vn", tmp_path / "vp", env=env)
        assert result.returncode == 0, result.stderr
        return (q / "results" / "race__native__x").read_text()

    assert rerun("..\n2 passed in 0.10s\n").startswith("rc=0 ")
    assert rerun("..Fatal Python error: Segmentation fault\n").startswith("rc=99 ")
    assert rerun("F.\n1 failed, 1 passed in 0.10s\n").startswith("rc=1 ")
    assert rerun("..\n2 passed in 0.10s\n").startswith("rc=0 ")


def test_aarch64_runner_without_results_sh_reports_no_pass(tmp_path):
    d = _runner_dir(tmp_path, "run_tests.sh")
    (d / "results.sh").unlink()
    (tmp_path / "pytest.log").write_text("F\n1 failed in 0.10s\n")
    out = tmp_path / "out"
    result = _run(d / "run_tests.sh", tmp_path / "venv", tmp_path, out, 1, "X=1", "tests/test_x.py",
                  env={"FAKE_LOG": str(tmp_path / "pytest.log")})
    assert result.returncode != 0
    summary = (out / "summary.txt").read_text() if (out / "summary.txt").exists() else ""
    assert "rc=0" not in summary and "rc= " not in summary, summary


@pytest.mark.parametrize("log, rc, want", [
    ("..\n2 passed in 0.10s\n", 0, 0),
    ("\nno tests ran in 0.01s\n", 5, 0),
    ("F.\n1 failed, 1 passed in 0.10s\n", 1, 1),
    ("\n3 deselected in 0.01s\n", 5, 5),
])
def test_windows_shard_passes_a_file_without_tests(tmp_path, log, rc, want):
    """benchmarks/xplat/windows/shard.sh: pytest's 5 for a file that holds no tests is an empty shard."""
    d = tmp_path / "windows"
    d.mkdir()
    for name in ("shard.sh", "winenv.sh"):
        shutil.copy(XPLAT / "windows" / name, d / name)
    wine = tmp_path / "wine-0-amd64-wow64" / "bin"
    wine.mkdir(parents=True)
    (wine / "wine").write_text('#!/bin/bash\ncat "$FAKE_LOG"\nexit "$FAKE_RC"\n')
    (wine / "wine").chmod(0o755)
    (tmp_path / "pytest.log").write_text(log)
    result = _run(d / "shard.sh", "lab", "tests/test_x.py",
                  env={"SDIM_WIN": str(tmp_path), "WINEROOT": str(tmp_path / "wine-0-amd64-wow64"),
                       "FAKE_LOG": str(tmp_path / "pytest.log"), "FAKE_RC": str(rc)})
    assert result.returncode == 0, result.stderr
    summary = (tmp_path / "out" / "lab" / "summary.txt").read_text()
    assert summary.startswith(f"test_x rc={want} "), summary


def _windows_install(tmp_path, with_native_wheel):
    """Run windows/install.sh with a stand-in wine that logs its arguments; returns (result, log)."""
    d = tmp_path / "windows"
    (d / "shim").mkdir(parents=True)
    for name in ("install.sh", "winenv.sh"):
        shutil.copy(XPLAT / "windows" / name, d / name)
    (d / "shim" / "build_shims.sh").write_text("#!/bin/bash\nmkdir -p \"$1\"\n")
    for name in ("_wine_ucrt_shim.py", "_wine_ucrt_perturb.py", "zz_wine_ucrt_a.pth", "ucrtbase-stubs.txt"):
        (d / "shim" / name).write_text("")
    win = tmp_path / "sdim-win"
    (win / "shim").mkdir(parents=True)
    (win / "shim" / "a.dll").write_text("")
    (win / "whl" / "pure").mkdir(parents=True)
    (win / "whl" / "pure" / "sdim-2.0.0-py3-none-any.whl").write_text("")
    if with_native_wheel:
        (win / "whl" / "win").mkdir()
        (win / "whl" / "win" / "sdim-2.0.0-cp313-cp313-win_amd64.whl").write_text("")
    for v in ("venv", "venv-pure"):
        (win / "prefix" / "drive_c" / v / "Lib" / "site-packages").mkdir(parents=True)
    bin_dir = win / "wine-0-amd64-wow64" / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "wine.log"
    (bin_dir / "wine").write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
    (bin_dir / "wine").chmod(0o755)
    (tmp_path / "shepherd").mkdir()
    # WINEROOT too: winenv.sh keeps one from the environment, which on a Wine node is the real wine.
    result = _run(d / "install.sh", tmp_path, tmp_path,
                  env={"SDIM_WIN": str(win), "WINEROOT": str(win / "wine-0-amd64-wow64")})
    return result, log.read_text() if log.exists() else ""


def test_windows_install_puts_each_wheel_in_its_venv(tmp_path):
    result, log = _windows_install(tmp_path, with_native_wheel=True)
    assert result.returncode == 0, result.stderr
    installs = [line for line in log.splitlines() if "--force-reinstall" in line]
    assert len(installs) == 2
    assert "venv\\Scripts" in installs[0] and "win_amd64.whl" in installs[0]
    assert "venv-pure\\Scripts" in installs[1] and "py3-none-any.whl" in installs[1]


def test_windows_install_stops_without_the_native_wheel(tmp_path):
    """Without the win_amd64 wheel, C:\\venv must not get the pure wheel: the native backend would go untested."""
    result, log = _windows_install(tmp_path, with_native_wheel=False)
    assert result.returncode != 0
    assert "win_amd64.whl" in result.stderr, result.stderr
    assert "--force-reinstall" not in log, log
