# Compare NumPy complex ufuncs that reach Wine's stubbed C99 complex functions against reference values.
# check_shim.py <shim dir> [ref.json]: with ref.json, imports _wine_ucrt_shim first (the venv's
# copy if its .pth loaded it, else the one next to this script), prints each ufunc's error relative
# to |reference| and exits 1 above 1e-6 (complex64 rounding). Without ref.json, prints the values as
# JSON (how ref-linux.json was made on Linux).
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
if len(sys.argv) <= 2:
    print(json.dumps(ser))
    sys.exit(0)
with open(sys.argv[2]) as f:
    ref = json.load(f)
worst = 0.0
for k, vals in ref.items():
    err = max(abs(complex(*a) - complex(*b)) / max(abs(complex(*b)), 1e-300) for a, b in zip(ser[k], vals))
    worst = max(worst, err)
    print("%-9s max error relative to |ref| %.3g" % (k, err))
print("worst %.3g: %s" % (worst, "ok" if worst <= 1e-6 else "MISMATCH"))
sys.exit(0 if worst <= 1e-6 else 1)
