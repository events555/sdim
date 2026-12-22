"""The pause of the garbage collector while sdim builds models: threads that overlap, and forks."""

import gc
import os
import subprocess
import sys
import threading

import pytest

import sdim._gc
from sdim._gc import _gc_paused


@pytest.fixture(params=[True, False])
def collector(request):
    """The collector switched on or off for the test, and as it was before afterwards."""
    original = gc.isenabled()
    (gc.enable if request.param else gc.disable)()
    yield request.param
    (gc.enable if original else gc.disable)()


def test_every_module_uses_one_pause():
    import sdim.dem
    import sdim.program
    assert sdim.program._gc_paused is sdim.dem._gc_paused is _gc_paused


def test_a_pause_restores_the_collector_also_nested_and_after_an_error(collector):
    with _gc_paused():
        assert not gc.isenabled()
        with _gc_paused():
            assert not gc.isenabled()
        assert not gc.isenabled()
    assert gc.isenabled() is collector
    with pytest.raises(KeyError):
        with _gc_paused():
            raise KeyError
    assert gc.isenabled() is collector


def test_a_pause_that_begins_while_another_ends_does_not_leave_the_collector_off(collector, monkeypatch):
    """
    The second thread reads the collector's state while the first has it paused, and the first ends
    before the second acts on what it read. The collector then stayed off for good.
    """
    read, ended = threading.Event(), threading.Event()

    class SlowCollector:
        enable, disable = staticmethod(gc.enable), staticmethod(gc.disable)

        @staticmethod
        def isenabled():
            state = gc.isenabled()
            if threading.current_thread() is second:
                read.set()
                ended.wait(0.5)     # with the lock the first pause cannot end here, so this runs out
            return state

    def pause():
        with _gc_paused():
            pass

    second = threading.Thread(target=pause)
    monkeypatch.setattr(sdim._gc, "gc", SlowCollector)
    with _gc_paused():
        second.start()
        assert read.wait(30)
    ended.set()
    second.join(30)
    assert not second.is_alive() and gc.isenabled() is collector


@pytest.mark.parametrize("switch", ["disable", "enable"])
def test_an_interrupt_while_switching_restores_the_collector(collector, monkeypatch, switch):
    class Interrupted:
        isenabled, disable, enable = map(staticmethod, (gc.isenabled, gc.disable, gc.enable))

    calls = []

    def interrupt():
        calls.append(switch)
        if switch == "disable":
            gc.disable()                # a Ctrl-C is raised when the call returns
        if len(calls) == 1:
            raise KeyboardInterrupt
        getattr(gc, switch)()

    setattr(Interrupted, switch, staticmethod(interrupt))
    monkeypatch.setattr(sdim._gc, "gc", Interrupted)
    if switch == "disable" or collector:
        with pytest.raises(KeyboardInterrupt):
            with _gc_paused():
                assert switch == "enable"
    assert gc.isenabled() is collector


FORK = """
import gc, os, sys, threading
import sdim._gc
from sdim._gc import _gc_paused
paused, go = threading.Event(), threading.Event()
class Held:
    enable, isenabled = staticmethod(gc.enable), staticmethod(gc.isenabled)
    @staticmethod
    def disable():
        gc.disable(); paused.set(); go.wait(30)      # holds the lock over the fork
def build():
    with _gc_paused():
        pass
sdim._gc.gc = Held
other = threading.Thread(target=build); other.start(); paused.wait(30)
pid = os.fork()
if pid == 0:
    on = gc.isenabled(); sdim._gc.gc = gc
    with _gc_paused():
        pass
    os._exit(0 if on and gc.isenabled() else 3)
go.set(); other.join()
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) or (0 if gc.isenabled() else 4))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_during_the_pause_of_another_thread_works():
    """The child has neither the lock nor the paused collector of a thread that it does not have."""
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


FORK_AT_EACH_LINE = """
import gc, inspect, os, sys, threading
from sdim._gc import _gc_paused
failed = []
for step in (_gc_paused.__enter__, _gc_paused.__exit__):
    source, first = inspect.getsourcelines(step)
    for line in range(first + 1, first + len(source)):
        reached, go = threading.Event(), threading.Event()
        def trace(frame, event, arg):
            if event == "line" and frame.f_code is step.__code__ and frame.f_lineno == line and not go.is_set():
                reached.set(); go.wait(30)
            return trace
        def build():
            sys.settrace(trace)
            with _gc_paused():
                pass
            sys.settrace(None); go.set(); reached.set()
        other = threading.Thread(target=build); other.start(); reached.wait(30)
        pid = os.fork()
        if pid == 0:
            states = [gc.isenabled()]
            with _gc_paused():
                states.append(gc.isenabled())
            os._exit(0 if states + [gc.isenabled()] == [True, False, True] else 3)
        if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
            failed.append(source[line - first].strip())
        go.set(); other.join()
        if not gc.isenabled():
            failed.append("parent, " + source[line - first].strip())
sys.exit(str(failed) if failed else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_at_any_line_of_a_pause_has_its_collector_on():
    """Another thread stops before each line of the pause's begin and end in turn, and the process forks."""
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK_AT_EACH_LINE], capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr
