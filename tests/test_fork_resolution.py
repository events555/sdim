import os
import subprocess
import sys
import textwrap

import pytest
import sdim

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(code):
    paths = [_ROOT, os.path.join(_CHECKOUT, "shepherd", "src")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, NUMBA_DISABLE_JIT="1", SDIM_NO_NATIVE="1",
               PYTHONPATH=os.pathsep.join(paths))
    result = subprocess.run(
        [sys.executable, "-P", "-c", textwrap.dedent(code)],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_nojit_concurrent_first_kernel_resolves_once():
    _run("""
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Lock
        import time
        from sdim import _jit
        from sdim.tableau import tableau_optimized as tableau

        pending = tableau._canon
        original = _jit._kernel
        barrier = Barrier(8)
        count_lock = Lock()
        count = [0]
        def delayed(*args, **kwargs):
            with count_lock:
                count[0] += 1
            time.sleep(0.05)
            return original(*args, **kwargs)
        _jit._kernel = delayed
        def run(_):
            barrier.wait()
            return pending.resolve()
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run, range(8)))
        assert count[0] == 1, count
        assert all(result is results[0] for result in results)
    """)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_nojit_fork_from_the_resolving_thread():
    _run("""
        import os, select, signal
        from sdim import _jit
        from sdim.tableau import tableau_optimized as tableau

        read_fd, write_fd = os.pipe()
        original = _jit._kernel
        pid = [-1]
        def forking(*args, **kwargs):
            pid[0] = os.fork()
            return original(*args, **kwargs)
        _jit._kernel = forking
        try:
            result = tableau._canon(1, 3)
            if pid[0] == 0:
                os.write(write_fd, f"OK {result}".encode())
        except BaseException as error:
            if pid[0] == 0:
                os.write(write_fd, repr(error).encode())
            else:
                raise
        finally:
            if pid[0] == 0:
                os._exit(0)
        assert pid[0] > 0, "kernel was already resolved; no child was forked"
        os.close(write_fd)
        ready, _, _ = select.select([read_fd], [], [], 60)
        if not ready:
            os.kill(pid[0], signal.SIGKILL)
        os.waitpid(pid[0], 0)
        result = os.read(read_fd, 4096)
        os.close(read_fd)
        assert ready and result == b"OK 1", result
    """)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_nojit_first_kernel_after_fork_during_initialization():
    _run("""
        import os, select, signal, threading, warnings
        from sdim import Circuit, Program, _jit
        from sdim.tableau import tableau_optimized as tableau
        from shepherd.decoders._jit import _kernel, on_first_kernel

        circuit = Circuit(2, 3)
        circuit.add_gate("N1", 0, prob=0.1)
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        program = Program(circuit)
        on_first_kernel(lambda: None)
        @_kernel
        def add_one(value):
            return value + 1
        original = _jit._kernel
        parent = os.getpid()
        entered, resume = threading.Event(), threading.Event()
        def paused(*args, **kwargs):
            if os.getpid() == parent:
                entered.set()
                assert resume.wait(150)
            return original(*args, **kwargs)
        _jit._kernel = paused
        worker = threading.Thread(target=lambda: tableau._canon(1, 3))
        worker.start()
        assert entered.wait(60)
        read_fd, write_fd = os.pipe()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            os.close(read_fd)
            try:
                assert program.sample_detectors(3)[0].shape == (3, 1)
                assert add_one(4) == 5
                os.write(write_fd, b"OK")
            except BaseException as error:
                os.write(write_fd, repr(error).encode())
            finally:
                os._exit(0)
        os.close(write_fd)
        ready, _, _ = select.select([read_fd], [], [], 60)
        if not ready:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        result = os.read(read_fd, 4096)
        os.close(read_fd)
        resume.set()
        worker.join(timeout=60)
        assert not worker.is_alive()
        assert ready and result == b"OK", result
    """)
