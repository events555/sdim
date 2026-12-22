"""
QuickQudits, on the circuits it can run: fresh ancillas in every round and one-qudit noise. It
returns one outcome per qudit, so its samplers have the default output form only.
"""

from __future__ import annotations

from api import Case, NotSupported

NAME = "quickqudits"
PYTHON_ENV = ("GRID_PYTHON_QUICKQUDITS",)
REFERENCE = False


def versions(args) -> dict:
    from importlib.metadata import version

    import numpy
    return {"quickqudits": version("quickqudits"), "numba": version("numba"), "numpy": numpy.__version__}


class Runner:
    def __init__(self, ir, spec, args):
        import harness
        from adapters import quickqudits_adapter as qqa
        try:
            qqa.check_fresh_form(ir)
        except harness.NotSupported as e:
            raise NotSupported(str(e)) from e
        self.ir, self.spec, self.args, self.qqa = ir, spec, args, qqa

    def build(self, batch, output):
        return Case(lambda: self.qqa.to_qq(self.ir))

    def _sampler(self):
        import numpy as np
        import quickqudits as qq
        circuit = self.qqa.to_qq(self.ir)
        n, d = self.ir.num_qudits, self.ir.d
        rng = np.random.default_rng(self.args.seed)
        return lambda shots: qq.Tableau(n, d).sample_measurements_noisy_pf(circuit, shots, rng=rng)

    def _detectors(self, records):
        from circuits import detector_values
        return detector_values(self.ir, records[:, self.ir.record_qudit])

    def frame_setup(self, batch, output):
        return Case(lambda sample: self._detectors(sample(1)), self._sampler)

    def frame_sample(self, batch, output):
        if output != "default":
            raise NotSupported("QuickQudits has no bit-packed output")
        sample = self._sampler()
        return Case(lambda: self._detectors(sample(batch)))

    def measure_sample(self, batch, output):
        if output != "default":
            raise NotSupported("QuickQudits has no bit-packed output")
        sample = self._sampler()
        return Case(lambda: sample(batch))

    def _noiseless(self):
        from circuits import build
        return self.qqa.to_qq(build(self.spec.replace(noise="none")))

    def one_shot(self, batch, output):
        import numpy as np
        import quickqudits as qq
        n, d = self.ir.num_qudits, self.ir.d
        rng = np.random.default_rng(self.args.seed)

        def run(circuit):
            tableau = qq.Tableau(n, d)
            tableau.apply_circuit(circuit)
            return tableau.measure_all(rng=rng, in_place=True)[1]

        return Case(run, self._noiseless)

    def one_shot_again(self, batch, output):
        circuit, case = self._noiseless(), self.one_shot(batch, output)
        return Case(lambda: case.run(circuit))
