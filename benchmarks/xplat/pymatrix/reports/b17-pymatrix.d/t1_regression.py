import time


def pytest_configure():
    import sdim.dem as dem

    original = dem._is_straight_line_arithmetic

    def slow_scan(fn):
        start = time.process_time()
        while time.process_time() - start < 0.05:
            pass
        return original(fn)

    dem._is_straight_line_arithmetic = slow_scan
