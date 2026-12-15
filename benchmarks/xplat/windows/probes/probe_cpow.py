# Minimal reproducer: NumPy complex128 power with a large integer exponent calls the CRT's cpow().
import numpy as np
print("numpy", np.__version__, flush=True)
tau = np.exp(1j * np.pi * (4**2 + 1) / 4)   # sdim.unitary.generate_tau(4)
print("tau ** 2 =", tau ** 2, flush=True)        # small-int fast path, no cpow
print("tau ** 200 =", tau ** 200, flush=True)    # numpy npy_cpow -> ucrtbase cpow
