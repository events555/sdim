"""Check a native installation against the checkout and the wheel that should supply its extension."""
import hashlib
import os
import re
import sys
import sysconfig
import zipfile
from pathlib import Path

import sdim
from sdim import _backend, _native


project, wheel = map(Path, sys.argv[1:3])
assert os.environ["SDIM_REQUIRE_NATIVE"] == "1"
assert _backend.backend() == "native", _backend.report()
site = Path(sysconfig.get_path("platlib")).resolve()
assert sys.prefix != sys.base_prefix and site.is_relative_to(Path(sys.prefix).resolve())
print(_backend.report())
for module in (sdim, _native):
    installed_path = Path(module.__file__).resolve()
    print(installed_path)
    assert installed_path.is_relative_to(site), installed_path

path = Path(_native.__file__).resolve()
with zipfile.ZipFile(wheel) as archive:
    extensions = [name for name in archive.namelist() if name.endswith(".so")]
    assert extensions == [path.relative_to(site).as_posix()], extensions
    expected = archive.read(extensions[0])
    installed = path.read_bytes()
    print("wheel extension sha256:", hashlib.sha256(expected).hexdigest())
    print("installed extension sha256:", hashlib.sha256(installed).hexdigest())
    assert installed == expected, "installed extension differs from wheel"

# The CMake target links all the translation units into one nanobind module.
native = project / "native"
cmake = (native / "CMakeLists.txt").read_text()
sources = cmake.split("set(SDIM_SOURCES", 1)[1].split(")", 1)[0].split()
assert sorted(sources) == sorted(str(p.relative_to(native)) for p in native.glob("src/*.cpp"))
bindings = set()
for source in sources:
    text = (native / source).read_text()
    names = set(re.findall(r'\bm\.def\(\s*"(\w+)"', text))
    names.update(re.findall(r'nb::class_<[^>]+>\s*\w*\(m,\s*"(\w+)"', text))
    names.update(re.findall(r'\{\s*"(\w+)",\s*\(PyCFunction\)', text))
    print(source, *sorted(names))
    bindings.update(names)
exports = {name for name in dir(_native) if not name.startswith("_")}
print(f"{len(sources)} CMake units; {len(bindings)} declared names; {len(exports)} public exports")
assert exports == bindings, (bindings - exports, exports - bindings)
