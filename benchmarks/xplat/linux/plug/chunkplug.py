"""pytest plugin: keep every n-th collected test (SDIM_CHUNK='i/n'), so one slow file can run as several jobs."""
import os


def pytest_collection_modifyitems(config, items):
    spec = os.environ.get("SDIM_CHUNK")
    if not spec:
        return
    i, n = (int(x) for x in spec.split("/"))
    keep = [item for k, item in enumerate(items) if k % n == i]
    config.hook.pytest_deselected(items=[item for k, item in enumerate(items) if k % n != i])
    items[:] = keep
