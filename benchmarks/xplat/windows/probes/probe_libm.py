# Bitwise libm comparison: writes math.f(x) for fixed inputs as raw little-endian doubles.
# Inputs cover what the sampler feeds libm: probabilities, uniforms, their logs and complements.
import array, hashlib, math, random, struct, sys
out = sys.argv[1]
rng = random.Random(20261214)
N = 200_000
u = [rng.random() or 0.5 for _ in range(N)]
p = [math.ldexp(rng.random() or 0.5, -rng.randrange(1, 40)) for _ in range(N)]  # exact, no libm
neg = [-rng.uniform(0, 40) for _ in range(N)]
wide = [rng.uniform(-700, 700) for _ in range(N)]
cases = {
    "log(u)": (math.log, u), "log(1-p)": (lambda x: math.log(1 - x), p), "log1p(-p)": (lambda x: math.log1p(-x), p),
    "log(p)": (math.log, p), "exp(neg)": (math.exp, neg), "expm1(neg)": (math.expm1, neg),
    "exp(wide)": (math.exp, wide), "pow(u,p)": (None, None), "sin(wide)": (math.sin, wide), "atan2": (None, None),
    "log2(p)": (math.log2, p), "log10(p)": (math.log10, p),
}
res = {}
for name, (f, xs) in cases.items():
    if name == "pow(u,p)":
        ys = [math.pow(a, b * 1e3) for a, b in zip(u, p)]
    elif name == "atan2":
        ys = [math.atan2(a, b) for a, b in zip(neg, wide)]
    else:
        ys = [f(x) for x in xs]
    a = array.array("d", ys)
    if sys.byteorder != "little":
        a.byteswap()
    res[name] = a.tobytes()
with open(out, "wb") as fh:
    for name in cases:
        fh.write(struct.pack("<I", len(name)) + name.encode() + res[name])
print(sys.platform, sys.version.split()[0], {k: hashlib.sha256(v).hexdigest()[:12] for k, v in res.items()})
