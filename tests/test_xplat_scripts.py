"""
The shell scripts of benchmarks/xplat that check fingerprints and build the emulated rootfs must
report failures. compare_dumps.sh fails when a dump directory is missing or unreadable, and
setup_rootfs.sh writes its .complete marker only after every layer extracted, tolerating only the
device nodes that an unprivileged tar cannot create.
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
        assert "No such file or directory" in result.stdout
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
    good = _layer(tmp_path / "good.tar.gz", [("etc", None), ("etc/a", b"1"), ("etc/gone", b"2")])
    # The second layer deletes etc/gone and has a device node, which only root can create.
    second = _layer(tmp_path / "second.tar.gz", [("etc/.wh.gone", b""), ("etc/b", b"3"), ("dev", None),
                                                 ("dev/null", "chr")])
    corrupt = tmp_path / "corrupt.tar.gz"
    corrupt.write_bytes(good.read_bytes()[:40])

    env = _aarch64_downloads(tmp_path / "ok", [good, second])
    env["ARM64_BASE"] = str(tmp_path / "base")
    result = _run(script, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / ".complete").exists()
    assert (root / "etc" / "a").read_text() == "1" and (root / "etc" / "b").read_text() == "3"
    assert not (root / "etc" / "gone").exists()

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
