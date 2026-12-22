"""pytest plugin: stop unless the tests use the sdim that is under test, with or without its native module as asked."""
import os, sys, pytest

def state():
    import sdim
    from sdim import _backend
    try:
        import sdim._native as n; built = True
    except ImportError: built = False
    return sdim.__file__, built, os.environ.get("SDIM_NO_NATIVE", "")

def pytest_collection_finish(session):
    inst, want = os.environ["GUARD_INST"], os.environ["GUARD_NATIVE"]
    path, built, off = state()
    line = f"GUARD sdim={path} native_built={built} SDIM_NO_NATIVE={off!r} wanted_native={want}\n"
    open(os.environ["GUARD_LOG"], "a").write(line)
    if not path.startswith(inst + "/") or not built or (want == "1") != (off == ""):
        pytest.exit("wrong sdim under test: " + line, returncode=3)
