"""
Makes tests/testdata/xtim/output_states.json: xtim's output states and record fidelities at q = 2.

Run with xtim installed in its own environment:

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python python tests/testdata/xtim/make_output_states.py

For each of xtim's examples with an output register, the file holds the circuit as sdim writes it (Stim
text), its output register and xtim's `output_state` of the register: the rotations, the Pauli
stabilizers and the Clifford Paulis, each with xtim's weight or sign. For the examples in `NOISY`, with
every noise rate of 0.001 set to the rate given there, it also holds statistics of xtim's
`RecordFidelity` on that many shots of `compile_twirl_sampler`: the accepted shots (every detector 0),
the sums of 1 - F and of (1 - F)**2 over all shots and over the accepted ones, and the number of shots
with each value of F. The examples in `DROP_OBSERVABLES` have an observable that is random without noise,
which `sdim.magic` refuses, so their noisy circuit leaves out `OBSERVABLE_INCLUDE`. xtim's F does not read
the observables. `tests/test_magic_output.py` compares sdim with these numbers.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sdim.stim_io import from_stim, to_stim  # noqa: E402
from tests._xtim import run_xtim, xtim_version  # noqa: E402

OUT = Path(__file__).with_name("output_states.json")
EXAMPLES = ["cultivation_d3_faithful", "cultivation_d3_rate", "ch_cultivation", "miniature_oracle",
            "distillation_15_1_3", "cube_ccz", "code_switching_faithful", "code_switching_rate",
            "cultivation_d5", "color5_cultivation"]
# (rate, shots). The cultivations at d = 5 keep their own rate, since almost no shot passes at 0.01.
NOISY = {
    "cultivation_d3_faithful": ("0.01", 1_000_000),
    "miniature_oracle": ("0.01", 1_000_000),
    "distillation_15_1_3": ("0.01", 1_000_000),
    "code_switching_faithful": ("0.01", 1_000_000),
    "code_switching_rate": ("0.01", 1_000_000),
    "cultivation_d5": ("0.001", 200_000),
    "color5_cultivation": ("0.001", 200_000),
}
DROP_OBSERVABLES = {"code_switching_faithful", "code_switching_rate"}
SEED = 11


def example(name: str) -> str:
    return run_xtim("_out(xtim.load_example(_args['name']).text)", name=name)


def output_state(text: str, qubits: list) -> dict:
    return run_xtim("""
        st = xtim.output_state(xtim.Circuit(_args['text']), _args['qubits'])
        _out({'rotations': [list(r) for r in st.rotations],
              'pauli_stabilizers': [list(s) for s in st.pauli_stabilizers],
              'clifford_paulis': [list(s) for s in st.clifford_paulis]})
    """, text=text, qubits=qubits)


def record_fidelity(text: str, shots: int) -> dict:
    return run_xtim("""
        s = xtim.compile_twirl_sampler(_args['text'], selfcheck=0)
        buf = s.sample_barrier(_args['shots'], seed=_args['seed'])
        F = np.asarray(xtim.RecordFidelity(s).evaluate(buf), dtype=float)
        dets = np.unpackbits(np.asarray(buf.dets(), dtype=np.uint8), axis=1, bitorder='little')[:, :s.num_detectors]
        acc = ~dets.any(axis=1)
        values, counts = np.unique(np.round(F, 12), return_counts=True)
        _out({'shots': _args['shots'], 'seed': _args['seed'], 'accepted': int(acc.sum()),
              'sum_1mF': float((1 - F).sum()), 'sumsq_1mF': float(((1 - F) ** 2).sum()),
              'accepted_sum_1mF': float((1 - F[acc]).sum()),
              'histogram': [[float(v), int(n)] for v, n in zip(values, counts)]})
    """, text=text, shots=shots, seed=SEED)


def main() -> None:
    circuits = []
    for name in EXAMPLES:
        text = example(name)
        circuit = from_stim(text)
        registers = [op.params for op in circuit.operations if op.name == "OUTPUT_QUBITS"]
        qubits = list(registers[0]["qudits"])
        sdim_text = to_stim(circuit)
        entry = {"name": name, "text": sdim_text, "output": qubits, "output_state": output_state(sdim_text, qubits)}
        if name in NOISY:
            rate, shots = NOISY[name]
            noisy = re.sub(r"\(0\.001\)", f"({rate})", text)
            if name in DROP_OBSERVABLES:
                noisy = "\n".join(line for line in noisy.splitlines() if not line.startswith("OBSERVABLE_INCLUDE"))
                entry["dropped"] = "OBSERVABLE_INCLUDE"
            noisy = to_stim(from_stim(noisy))
            entry["noisy_text"] = noisy
            entry["noise_rate"] = float(rate)
            entry["record_fidelity"] = record_fidelity(noisy, shots)
        circuits.append(entry)
        print(name, entry["output_state"]["rotations"], file=sys.stderr)
    OUT.write_text(json.dumps({"xtim": xtim_version(), "circuits": circuits}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
