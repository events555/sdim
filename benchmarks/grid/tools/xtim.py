"""xtim, at q = 2. Its samplers return bit-packed rows only, and it has no decoder."""

from __future__ import annotations

from api import Case, NotSupported

NAME = "xtim"
PYTHON_ENV = ("GRID_PYTHON_XTIM",)
REFERENCE = False


def versions(args) -> dict:
    import numpy
    import xtim
    return {"xtim": xtim.__version__, "engine": xtim.ENGINE_VERSION, "numpy": numpy.__version__}


def _packed_only(output):
    if output != "packed":
        raise NotSupported("xtim's samplers return bit-packed rows only")


class Runner:
    def __init__(self, ir, spec, args):
        if ir.d != 2:
            raise NotSupported(f"xtim simulates qubits only; this circuit has q = {ir.d}")
        self.ir, self.spec, self.args = ir, spec, args
        self.seed = args.seed

    def _text(self):
        from circuits import to_stim_text
        return to_stim_text(self.ir)

    def _next_seed(self):
        self.seed += 1
        return self.seed

    def _dem_text(self):
        import xtim
        return xtim.Circuit(self._text()).detector_error_model_text()

    def build(self, batch, output):
        import xtim

        from circuits import to_stim_text
        return Case(lambda: xtim.Circuit(to_stim_text(self.ir)))

    def read(self, batch, output):
        import xtim

        from loops import loop_text
        text = loop_text(self.spec)
        return Case(lambda: xtim.Circuit(text))

    def loop_dem(self, batch, output):
        import xtim

        from loops import loop_text
        text = loop_text(self.spec)
        return Case(lambda: xtim.Circuit(text).detector_error_model_text())

    def dem(self, batch, output):
        import xtim
        text = self._text()
        return Case(lambda c: c.detector_error_model_text(), lambda: xtim.Circuit(text))

    def frame_setup(self, batch, output):
        import xtim
        text, t = self._text(), self.args.threads
        return Case(lambda: xtim.compile_twirl_sampler(text, selfcheck=0, decisions=False)
                    .sample(1, seed=self._next_seed(), threads=t))

    def frame_sample(self, batch, output):
        import xtim
        _packed_only(output)
        sampler, t = xtim.compile_twirl_sampler(self._text(), selfcheck=0, decisions=False), self.args.threads
        return Case(lambda: sampler.sample(batch, seed=self._next_seed(), threads=t))

    def dem_setup(self, batch, output):
        import xtim
        text, t = self._dem_text(), self.args.threads
        return Case(lambda: xtim.XdemSampler(text).sample(1, seed=self._next_seed(), threads=t, status=False,
                                                          compute_cspace=False))

    def dem_sample(self, batch, output):
        import xtim
        _packed_only(output)
        sampler, t = xtim.XdemSampler(self._dem_text()), self.args.threads
        return Case(lambda: sampler.sample(batch, seed=self._next_seed(), threads=t, status=False,
                                           compute_cspace=False))
