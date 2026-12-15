"""
Compile sdim's numba kernels ahead of their first use and store them in numba's on-disk cache.

Without it, the first run after installing sdim compiles each kernel when it is first called, about
20 seconds for each width of the tableau (int8, int16 and int32, picked from the dimension).  Run

    python -m sdim.precompile

once after installing, with the same Python, numba and environment (NUMBA_CACHE_DIR in particular)
as later runs, and their first calls load the kernels from the cache instead.  The cache stays valid
until sdim or numba changes.  It also compiles the kernels of shepherd's decoders when shepherd is
installed.
"""

import argparse
import concurrent.futures
import importlib
import os
import subprocess
import sys
import time

# 3 and 257 are the smallest odd primes whose tableaus are int8 and int16, 65537 is int32; 2 adds the
# qubit paths and 4 the composite tableau.
DIMENSIONS = (2, 3, 257, 65537, 4)
# shepherd's decoders with numba kernels.
_DECODERS = ("pymatching", "union_find")


def _circuit(q: int):
    """Every Clifford gate and noise channel, deterministic detectors, and random M and M_X measurements."""
    from sdim import Circuit

    c = Circuit(6, q)
    c.add_gate("RESET", [0, 1, 2, 3, 4, 5])
    c.add_gate("H", [4, 5])
    # Enough operations for the compiled gate loop (see TableauRunner.compile).
    for _ in range(6):
        c.add_gate("H", 0)
        c.add_gate("H_INV", 0)
        c.add_gate("P", 0)
        c.add_gate("P_INV", 1)
        c.add_gate("X", 3)
        c.add_gate("Z", 3)
        c.add_gate("N1", [0, 1], noise_channel="d", prob=0.01)
        c.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
        c.add_gate("N1", [0, 1], noise_channel="p", prob=0.01)
        c.add_gate("CNOT", 0, 2)
        c.add_gate("CNOT_INV", 1, 2)
        c.add_gate("CZ", 0, 3)
        c.add_gate("N2", 1, 2, prob=0.01)
        c.add_gate("SWAP", 0, 1)
    c.add_gate("M", [2, 3])
    c.add_gate("M_X", 4)
    c.add_gate("M", [0, 1, 5])
    c.add_gate("DETECTOR", expr="rec[-6]")
    c.add_gate("DETECTOR", expr="rec[-5]")
    c.add_gate("DETECTOR", expr="rec[-4]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] + rec[-2]")
    # Qudit 2 was measured in Z, so its M_X is random, a branch of its own in the tableau loops. After
    # the detectors, it changes neither them nor the detector error model.
    c.add_gate("M_X", 2)
    return c


def _compile_dimension(q: int) -> None:
    """Runs every compiled path of sdim (and shepherd's decoders) once on a small circuit of dimension `q`."""
    from sdim import Program
    from sdim._primes import isprime

    c = _circuit(q)
    Program(c).simulate()
    Program(c).simulate(shots=8)
    # Noisy shots run the compiled tableau loop on the tableau's own int64 arrays, not on its
    # narrow copy. Eight shots of this circuit are enough operations for it (see TableauRunner.compile).
    Program(c).simulate(shots=8, force_tableau=True)
    program = Program(c)
    program.sample_measurements(4)
    program.sample_measurements(4, dtype="auto")
    program.sample_detectors(4)
    program.sample_detectors(4, dtype="auto")
    if q == 2:
        program.sample_measurements(4, bit_packed=True)
        program.sample_detectors(4, bit_packed=True)
    if not isprime(q):
        return

    from sdim.dem import DetectorErrorModel

    dem = DetectorErrorModel.from_circuit(c)
    dem.sample(4, seed=0)
    for dtype in (None, "auto"):
        kwargs = {} if dtype is None else {"dtype": dtype}
        sampler = dem.compile_sampler(0, **kwargs)
        sampler.sample(4)
        sampler.sample_sparse(4)
    if q == 2:
        sampler = dem.compile_sampler(0)
        sampler.sample(4, bit_packed=True)
        sampler.sample_sparse(4)
    # The fast walk (sdim.dem_fast) and method="dem", which draws with it.
    for dtype in (None, "auto"):
        kwargs = {} if dtype is None else {"dtype": dtype}
        dem.compile_sampler(0, fast=True, **kwargs).sample(4)
        program.sample_detectors(4, method="dem", **kwargs)
    if q == 2:
        dem.compile_sampler(0, fast=True).sample(4, bit_packed=True)
        program.sample_detectors(4, method="dem", bit_packed=True)
    try:
        # shepherd is optional and depends on sdim, so it is not imported by name.
        decoder_module = importlib.import_module("shepherd.decoder")
    except ImportError:
        return
    import numpy as np
    from sdim.dem import ErrorMechanism

    # The circuit's model has no line on more than two detectors.  This one has a line on four
    # detectors and the observable, which the matching decoder splits into the two edges.
    hyperedge = DetectorErrorModel(q, 4, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}]),
                                             ErrorMechanism(0.01, [{2: 1, 3: 1}]),
                                             ErrorMechanism(0.01, [{0: 1, 1: 1, 2: 1, 3: 1, 4: 1}])])
    models = [(dem, ("auto",)), (hyperedge, ("auto", "lines", "generators"))]
    for name in _DECODERS:
        for model, edge_settings in models:
            detectors, _ = model.compile_sampler(0, dtype="auto").sample(4)
            if model is hyperedge:
                # The syndrome of its first mechanism, so that the kernels that run only on shots
                # with a detection are compiled whatever the sampled shots are.
                fired = np.zeros((1, detectors.shape[1]), dtype=detectors.dtype)
                fired[0, :2] = 1
                detectors = np.concatenate([detectors, fired])
            for edges in edge_settings:
                try:
                    decoder = decoder_module.Decoder.create(name, edges=edges)
                except ImportError:
                    # A decoder whose optional dependency (pymatching) is missing.
                    break
                decoder.compile_decoder_for_dem(model).decode_shots(detectors)


def _compile_in_subprocess(dimensions: list) -> None:
    command = [sys.executable, "-m", "sdim.precompile", "--dimensions", *map(str, dimensions), "--processes", "1"]
    # The child compiles this copy of sdim, wherever it was imported from.  `python -m` puts the
    # working directory first on the path, so the child runs in the directory that holds this copy.
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [package_root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    result = subprocess.run(command, capture_output=True, text=True, env=env, cwd=package_root)
    if result.returncode:
        raise RuntimeError(f"compiling the kernels at q = {dimensions} failed:\n{result.stderr}")


def _check_cache() -> None:
    """
    Raises if numba would not store the compiled kernels: its JIT is switched off, or no cache
    directory is writable (sdim's kernels then compile in every process).

    Raises:
        RuntimeError: If the kernels would not be stored.
    """
    from numba.core.dispatcher import Dispatcher

    from sdim._lazy_jit import _Kernel
    from sdim.program import _rng_seed

    if isinstance(_rng_seed, _Kernel):
        _rng_seed = _rng_seed.resolve()
    if not isinstance(_rng_seed, Dispatcher):
        raise RuntimeError("numba's JIT is switched off (NUMBA_DISABLE_JIT), so there are no kernels to compile")
    if _rng_seed.stats.cache_path is None:
        raise RuntimeError("numba has no writable cache directory, so the compiled kernels would not be kept: "
                           "set NUMBA_CACHE_DIR to a writable directory, here and in the processes that use sdim")


def precompile(dimensions=DIMENSIONS, processes: int | None = None) -> None:
    """
    Compiles the kernels that circuits of the given dimensions use, into numba's on-disk cache.

    Dimensions whose tableaus have the same width (about q < 128, q < 32768 and larger) share most
    kernels and compile in the same process; the widths compile in separate processes, `processes`
    (default: the number of CPUs) at a time.
    The cache index of a kernel is rewritten by every process that adds to it, so a last pass in this
    process loads every kernel and compiles again any whose entry another process overwrote.

    Raises:
        RuntimeError: If numba's JIT is switched off or numba has no writable cache directory.
    """
    _check_cache()
    dimensions = list(dict.fromkeys(int(q) for q in dimensions))
    processes = processes or os.cpu_count() or 1
    groups = {}
    for q in dimensions:
        groups.setdefault(0 if q < 128 else 1 if q < 32768 else 2, []).append(q)
    if processes > 1 and len(groups) > 1:
        with concurrent.futures.ThreadPoolExecutor(min(processes, len(groups))) as pool:
            list(pool.map(_compile_in_subprocess, groups.values()))
    for q in dimensions:
        _compile_dimension(q)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m sdim.precompile", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(DIMENSIONS),
                        help="dimensions whose kernels to compile (default: %(default)s)")
    parser.add_argument("--processes", type=int, default=None,
                        help="processes compiling at the same time (default: the number of CPUs)")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    try:
        precompile(args.dimensions, args.processes)
    except RuntimeError as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"sdim kernels compiled in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
