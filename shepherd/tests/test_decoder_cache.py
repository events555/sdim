"""Tests of decoder fingerprints and the on-disk decoder cache, alone and through collect."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_collect import repetition_circuit

from shepherd import decoder_cache
from shepherd.collect import collect
from shepherd.decoder import Decoder
from shepherd.decoders.none import CompiledZeroDecoder, ZeroDecoder
from shepherd.task import Task


# -- test decoders (module level, so worker processes can unpickle them) -------------------------

class CountingDecoder(ZeroDecoder):
    """Cacheable; appends a line to `log` every time it compiles, from whichever process."""

    cacheable = True

    def __init__(self, log: str, tag: int = 0):
        super().__init__(log=log, tag=tag)
        self.log = Path(log)

    def compile_decoder_for_dem(self, dem):
        with open(self.log, "a") as f:
            f.write("compiled\n")
        return super().compile_decoder_for_dem(dem)


class UncachedCountingDecoder(CountingDecoder):
    cacheable = False


class CountingDecoderV2(CountingDecoder):
    version = 2


class NoSuperInitDecoder(ZeroDecoder):
    def __init__(self, x: int = 1):
        self.x = x


def compiles(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


def dem(p: float = 0.01):
    return Task(repetition_circuit(p=p), "unused").dem()


# -- fingerprints ---------------------------------------------------------------------------------

def test_fingerprint_follows_class_version_and_settings(tmp_path):
    log = str(tmp_path / "log")
    assert CountingDecoder(log).fingerprint() == CountingDecoder(log).fingerprint()
    prints = {CountingDecoder(log).fingerprint(), CountingDecoder(log, tag=1).fingerprint(),
              CountingDecoderV2(log).fingerprint(), UncachedCountingDecoder(log).fingerprint()}
    assert len(prints) == 4


def test_fingerprint_rejects_unusable_settings():
    with pytest.raises(TypeError, match="super"):
        NoSuperInitDecoder().fingerprint()
    with pytest.raises(TypeError, match="JSON"):
        ZeroDecoder(weights=object()).fingerprint()


def test_create_passes_settings():
    class Named(ZeroDecoder, name="_test_named_decoder"):
        def __init__(self, width: int = 1):
            super().__init__(width=width)
    try:
        assert Decoder.create("_test_named_decoder", width=4).params == {"width": 4}
    finally:
        del Decoder.registry["_test_named_decoder"]


def test_cache_key_follows_dem_and_decoder(tmp_path):
    d = CountingDecoder(str(tmp_path / "log"))
    assert decoder_cache.cache_key(d, dem()) == decoder_cache.cache_key(d, dem())
    assert decoder_cache.cache_key(d, dem()) != decoder_cache.cache_key(d, dem(0.02))
    assert decoder_cache.cache_key(d, dem()) != decoder_cache.cache_key(CountingDecoder(str(d.log), 1), dem())


def test_cacheable_without_fingerprint_is_an_error():
    class Duck:
        cacheable = True
    with pytest.raises(TypeError, match="fingerprint"):
        decoder_cache.is_cacheable(Duck())


# -- the cache on its own ------------------------------------------------------------------------

def test_compiles_once_then_loads(tmp_path):
    log, cache = tmp_path / "log", tmp_path / "cache"
    d, m = CountingDecoder(str(log)), dem()
    first = decoder_cache.load_or_compile(cache, d, m)
    second = decoder_cache.load_or_compile(cache, d, m)
    assert compiles(log) == 1
    assert isinstance(second, CompiledZeroDecoder) and second.num_observables == first.num_observables
    key = decoder_cache.cache_key(d, m)
    data = (decoder_cache.entry_path(cache, d, key) / "meta.json").read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    meta = json.loads(data.decode("utf-8"))
    assert meta["key"] == key and meta["decoder_params"] == {"log": str(log), "tag": 0}


def test_damaged_entry_is_replaced(tmp_path):
    log, cache = tmp_path / "log", tmp_path / "cache"
    d, m = CountingDecoder(str(log)), dem()
    decoder_cache.load_or_compile(cache, d, m)
    path = decoder_cache.entry_path(cache, d, decoder_cache.cache_key(d, m))
    (path / "compiled.pkl").write_bytes(b"not a pickle")
    with pytest.warns(RuntimeWarning, match="could not be loaded"):
        decoder_cache.load_or_compile(cache, d, m)
    decoder_cache.load_or_compile(cache, d, m)
    assert compiles(log) == 2           # recompiled once, then loaded again


@pytest.mark.parametrize("damage", ["not json", "wrong key", "other schema", "truncated payload"])
def test_damaged_metadata_or_payload_is_removed(tmp_path, damage):
    log, cache = tmp_path / "log", tmp_path / "cache"
    d, m = CountingDecoder(str(log)), dem()
    decoder_cache.load_or_compile(cache, d, m)
    path = decoder_cache.entry_path(cache, d, decoder_cache.cache_key(d, m))
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if damage == "not json":
        (path / "meta.json").write_bytes(b"{\xff")
    elif damage == "truncated payload":
        (path / "compiled.pkl").write_bytes((path / "compiled.pkl").read_bytes()[:-3])
    else:
        meta["key" if damage == "wrong key" else "schema"] = "x"
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="removing it"):
        assert decoder_cache.load(cache, d, decoder_cache.cache_key(d, m)) is None
    assert not path.exists()


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_every_flipped_payload_bit_removes_the_entry(tmp_path, name):
    # Unpickling garbled bytes raises almost anything (ValueError, UnicodeDecodeError, an
    # ImportError for a garbled class name, ...) or even succeeds, so damage is found by the
    # payload's hash, before anything is unpickled.
    if name == "pymatching":
        pytest.importorskip("pymatching")
    d, m = Decoder.create(name), dem()
    key = decoder_cache.cache_key(d, m)
    pristine = tmp_path / "pristine"
    decoder_cache.store(pristine, d, key, d.compile_decoder_for_dem(m))
    source = decoder_cache.entry_path(pristine, d, key)
    payload = (source / "compiled.pkl").read_bytes()
    rng = np.random.default_rng(20261217)
    positions = sorted({0, len(payload) - 1, *rng.integers(0, len(payload), 300).tolist()})
    cache = tmp_path / "cache"
    path = decoder_cache.entry_path(cache, d, key)
    for position in positions:
        shutil.copytree(source, path)
        garbled = bytearray(payload)
        garbled[position] ^= 1 << int(rng.integers(8))
        (path / "compiled.pkl").write_bytes(bytes(garbled))
        with pytest.warns(RuntimeWarning, match="removing it"):
            assert decoder_cache.load(cache, d, key) is None, position
        assert not path.exists(), position
    assert decoder_cache.load(pristine, d, key) is not None


@pytest.mark.parametrize("damage", ["missing payload", "no hash"])
def test_incomplete_or_unhashed_entry_is_removed(tmp_path, damage):
    log, cache = tmp_path / "log", tmp_path / "cache"
    d, m = CountingDecoder(str(log)), dem()
    decoder_cache.load_or_compile(cache, d, m)
    path = decoder_cache.entry_path(cache, d, decoder_cache.cache_key(d, m))
    if damage == "missing payload":
        (path / "compiled.pkl").unlink()
    else:
        # An entry written before payload hashes were stored.
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        meta.pop("payload_sha256", None)
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="removing it"):
        decoder_cache.load_or_compile(cache, d, m)
    decoder_cache.load_or_compile(cache, d, m)
    assert compiles(log) == 2           # compiled again and stored once, then loaded


@pytest.mark.parametrize("failure", [ModuleNotFoundError("No module named 'shepherd.decoders.none'"),
                                     PermissionError(13, "Permission denied"), MemoryError()])
def test_load_failure_of_one_worker_leaves_the_entry_for_the_others(tmp_path, monkeypatch, failure):
    # A worker that cannot import the compiled class, or read the file, says so and compiles in
    # memory; the entry stays for the workers that can load it.
    log, cache = tmp_path / "log", tmp_path / "cache"
    d, m = CountingDecoder(str(log)), dem()
    decoder_cache.load_or_compile(cache, d, m)
    path = decoder_cache.entry_path(cache, d, decoder_cache.cache_key(d, m))
    files = sorted((p.name, p.read_bytes()) for p in path.iterdir())

    def fail(*args, **kwargs):
        raise failure

    with monkeypatch.context() as patch:
        if isinstance(failure, ImportError):
            patch.setattr(decoder_cache.importlib, "import_module", fail)
        else:
            patch.setattr(CompiledZeroDecoder, "load", classmethod(fail))
        with pytest.warns(RuntimeWarning, match="leaving it in place"):
            compiled = decoder_cache.load_or_compile(cache, d, m)
    assert isinstance(compiled, CompiledZeroDecoder)
    assert compiles(log) == 2
    assert sorted((p.name, p.read_bytes()) for p in path.iterdir()) == files
    assert [p.name for p in cache.iterdir()] == [path.name]
    decoder_cache.load_or_compile(cache, d, m)
    assert compiles(log) == 2


def test_store_that_loses_a_race_keeps_the_first_entry(tmp_path):
    cache = tmp_path / "cache"
    d, m = CountingDecoder(str(tmp_path / "log")), dem()
    key = decoder_cache.cache_key(d, m)
    decoder_cache.store(cache, d, key, CompiledZeroDecoder(1))
    decoder_cache.store(cache, d, key, CompiledZeroDecoder(1))
    assert [p.name for p in cache.iterdir()] == [decoder_cache.entry_path(cache, d, key).name]


# -- through collect ----------------------------------------------------------------------------

def test_collect_compiles_each_entry_once_across_workers_and_runs(tmp_path):
    log, cache = tmp_path / "log", tmp_path / "cache"
    decoders = {"counting": CountingDecoder(str(log))}
    # The first two share a DEM (only their metadata differs), so they share a cache entry.
    tasks = [Task(repetition_circuit(p=0.01), "counting", json_metadata={"run": "a"}),
             Task(repetition_circuit(p=0.01), "counting", json_metadata={"run": "b"}),
             Task(repetition_circuit(p=0.02), "counting", json_metadata={"run": "c"})]
    stats = collect(tasks=tasks, num_workers=2, max_shots=3000, custom_decoders=decoders,
                    decoder_cache_dir=cache)
    assert [s.shots for s in stats] == [3000] * 3
    assert compiles(log) == 2
    collect(tasks=tasks, num_workers=2, max_shots=3000, custom_decoders=decoders,
            decoder_cache_dir=cache)
    assert compiles(log) == 2


def test_collect_leaves_uncacheable_decoders_alone(tmp_path):
    log, cache = tmp_path / "log", tmp_path / "cache"
    collect(tasks=[Task(repetition_circuit(), "u")], num_workers=0, max_shots=500,
            custom_decoders={"u": UncachedCountingDecoder(str(log))}, decoder_cache_dir=cache)
    assert compiles(log) == 1 and not cache.exists()
