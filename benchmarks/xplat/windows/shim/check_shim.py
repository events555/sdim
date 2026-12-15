# Compare NumPy complex ufuncs that reach Wine's stubbed C99 complex functions against reference values.
import sys, json
sys.path.append(sys.argv[1])
import numpy as np
if len(sys.argv) > 2:
    import _wine_ucrt_shim
    print("patched:", len(_wine_ucrt_shim.patched), " ".join(_wine_ucrt_shim.patched))
tau = np.exp(1j * np.pi * 17 / 4)
zs = np.array([0.3 + 0.4j, -1.5 + 2.25j, 1e-3 - 7j, -2 - 0.5j])
out = {
    "tau**200": tau ** 200,
    "pow": zs ** (0.5 + 1.25j),
    "abs64": np.abs(zs.astype(np.complex64)),
    "abs128": np.abs(zs),
    "log": np.log(zs), "sqrt": np.sqrt(zs), "sqrt64": np.sqrt(zs.astype(np.complex64)),
    "sin": np.sin(zs), "cos": np.cos(zs), "tan": np.tan(zs),
    "sinh": np.sinh(zs), "cosh": np.cosh(zs), "tanh": np.tanh(zs),
    "exp64": np.exp(zs.astype(np.complex64)), "pow64": zs.astype(np.complex64) ** np.complex64(0.5 + 1.25j),
}
ser = {k: [[float(np.real(x)), float(np.imag(x))] for x in np.atleast_1d(v)] for k, v in out.items()}
print(json.dumps(ser))
