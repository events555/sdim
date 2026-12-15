"""Public-API byte oracle shared by b17, the candidate and test/bc3bd5d."""
import hashlib
import json
import random

import numpy as np
import sdim
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel
from sdim.pauli_channel import canonical_pauli_probs

assert "/site-packages/" in sdim.__file__, sdim.__file__


def digest(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def array(value):
    return [str(value.dtype), value.shape, hashlib.sha256(value.tobytes()).hexdigest()]


def state():
    n = np.random.get_state()
    return digest((random.getstate(), n[0], n[1].tobytes(), n[2:]))


def model(dem):
    return [dem.dimension, dem.num_detectors, dem.num_observables,
            dem.detector_labels, dem.observable_labels,
            [[m.probability.hex(), [list(g.items()) for g in m.generators], m.source,
              None if m.table is None else repr(m.table)] for m in dem.mechanisms]]


out = {}
for q in (2, 3, 5, 7, 65537, 2147483629):
    for seed in (0, 7, 99):
        random.seed(seed)
        np.random.seed(seed)
        c = Circuit(4, q)
        table = canonical_pauli_probs({"X*": 0.01, "Z*": 0.01, "X*Z*": 0.01}, q, 1)
        c.add_gate("N1", [-4, -3, 2, 3], pauli_probs=table)
        c.add_gate("N2", -4, -3, pauli_probs={"X*,I": 0.02})
        c.add_gate("N1", 2, prob=0.03, noise_channel="f")
        c.add_gate("CNOT", 0, 2)
        c.add_gate("M", [0, 1, 2, 3])
        c.add_gate("DETECTOR", expr="rec[-4] - rec[-2]")
        c.add_gate("DETECTOR", expr="rec[-3]")
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
        for mutation in range(2):
            for merge in (False, True):
                before = state()
                dem = DetectorErrorModel.from_circuit(c, merge=merge)
                compiled = dem.compile_sampler(seed, dtype="auto")
                samples = [[array(v) for v in compiled.sample(n)] for n in (1, 63, 1025)]
                frame = [array(v) for v in Program(c).sample_detectors(17, dtype="auto")]
                out[f"{q}/{seed}/{mutation}/{merge}"] = [model(dem), samples, frame, before, state()]
            table[("*", 0)] = 0.012
            c.add_gate("N1", 1, pauli_probs={"X*": 0.025})
            c.add_gate("M", 1)
            c.add_gate("DETECTOR", expr="rec[-1]")
print(json.dumps(out, sort_keys=True, separators=(",", ":")))
