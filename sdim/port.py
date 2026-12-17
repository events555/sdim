"""
The segment port: a consumer declares what it reads, and sdim computes nothing else.

This is xtim's `xtim.port` (`Consume`, `compile_segment`, `Segment`, `Result`) at every prime q:

```python
from sdim.examples import load_example
from sdim.port import Consume, compile_segment

consume = Consume(detectors=True, groups=True)
segment = compile_segment(load_example("magic_state_verification", dimension=5), consume)
result = segment.run(shots=10_000, seed=42)

result.detectors           # int64[shots, num_detectors]           (detectors)
result.group_id            # int64[shots]: the group of each shot  (groups)
result.num_groups
result.group_keys          # tuple of bytes, one key per group
result.group_first_shot    # int64[num_groups]
result.group_law(g)        # the CosetLaw of group g
result.group_totals(g)     # (F, T) of group g, per detector and per axis
result.counters            # shots, fired faults, rotating shots, terms, groups, coins
```

## Declarations and routes

| `Consume` field | `Result` or `Segment` output | route |
|---|---|---|
| `detectors`, `observables` | per-shot values, residues mod q | the exact sampler of the circuit (`sdim.magic.compile_sampler`, or `sdim.dem` for a circuit without non-Clifford gates) |
| `groups` | `group_id`, `num_groups`, `group_keys`, `group_first_shot`, `group_detectors`, `group_observables`, `group_law`, `group_totals`, `counters` | the record route below |
| `model` | `Segment.model`, `Segment.analysis` | read once when the segment is compiled |

A declaration of nothing is refused. An undeclared output raises AttributeError, and the port does
not compute the record route or keep the model unless they are declared. The samplers draw detectors
and observables together, so a declaration of one of them computes both and returns only that one.

The record route (section 25.5 of `sdim/tableau/MAGIC.md`) draws the fired mechanisms of each shot
with the walk of `sdim.dem` (`return_fired`), adds their rows into the totals (F, T) of the shot (T
in the chain form of section 15), and groups the shots by their totals. Shots with equal totals have
one law (section 4), which the route computes once per group, and each shot is drawn uniformly on its
group's coset, with coins from the same seed. It is a second exact stream of the law, distinct from
the one of the sampler at the same seed, as xtim's bare and record surfaces are.

The group key is the canonical byte string of the totals: the number of entries of F as a
little-endian int64, then (target, value) pairs of F in increasing target order, then the number of
entries of T and its (axis, value) pairs in increasing axis order, all int64, values in [1, q).
Equal keys mean equal totals, hence equal laws. xtim's layout-3 keys, plan contents, P_rec prefixes,
outcome records, signs and the plan read model belong to its engine and have no sdim counterpart
here; section 25.5 of the note gives the sdim meaning of each.

`run(shots, seed)` is a stateless draw: it compiles a fresh stream from the seed, so equal arguments
give equal results, whatever ran before. There is no frame or state that crosses from one call to the
next, as in xtim's seam contract.

## Cost

The detector route costs the sampler. The record route costs per shot the walk, the entries of the
fired rows (a sort of them per shot), one dictionary lookup of the key, and per basis vector of its
group's law one coin and the entries of the vector. Per group it costs one law (section 11 of the
note). Nothing depends on q.
"""

from __future__ import annotations

import dataclasses
import operator

import numpy as np

from .circuit import Circuit

__all__ = ["Consume", "Result", "Segment", "compile_segment"]


@dataclasses.dataclass(frozen=True)
class Consume:
    """
    What a consumer reads from a `Segment`. Every field defaults to False.

    Attributes:
        detectors (bool): Per-shot detector values in `Result.detectors`.
        observables (bool): Per-shot observable values in `Result.observables`.
        groups (bool): The record route: per-shot groups and per-group keys, totals and laws.
        model (bool): The model of the circuit on the segment (`Segment.model`, `Segment.analysis`).
    """

    detectors: bool = False
    observables: bool = False
    groups: bool = False
    model: bool = False

    def __post_init__(self):
        for f in dataclasses.fields(self):
            object.__setattr__(self, f.name, bool(getattr(self, f.name)))


class _Frozen:
    __slots__ = ()

    def __setattr__(self, name, value):
        raise AttributeError(f"a {type(self).__name__} is immutable (cannot set {name!r})")

    def __delattr__(self, name):
        raise AttributeError(f"a {type(self).__name__} is immutable (cannot delete {name!r})")


class Result(_Frozen):
    """
    The outputs of one `Segment.run`, only those that its `Consume` declared.

    Reading an undeclared output raises AttributeError that names the declaration it needs.
    """

    __slots__ = ("_consume", "_det", "_obs", "_groups", "_segment")

    def __init__(self, consume, det, obs, groups, segment):
        for k, v in (("_consume", consume), ("_det", det), ("_obs", obs), ("_groups", groups),
                     ("_segment", segment)):
            object.__setattr__(self, k, v)

    def _need(self, field: str, name: str):
        if not getattr(self._consume, field):
            raise AttributeError(f"Result has no {name!r}: declare Consume({field}=True) to read it")

    @property
    def detectors(self) -> np.ndarray:
        """int64[shots, num_detectors]: the detector values, as shifts from their noiseless values."""
        self._need("detectors", "detectors")
        return self._det

    @property
    def observables(self) -> np.ndarray:
        """int64[shots, num_observables]: the observable values."""
        self._need("observables", "observables")
        return self._obs

    @property
    def group_id(self) -> np.ndarray:
        """int64[shots]: the group of each shot, groups numbered in the order of their first shot."""
        self._need("groups", "group_id")
        return self._groups["group_id"]

    @property
    def num_groups(self) -> int:
        """The number of distinct totals among the shots."""
        self._need("groups", "num_groups")
        return len(self._groups["keys"])

    @property
    def group_keys(self) -> tuple:
        """The key of each group: the canonical bytes of its totals (module docstring)."""
        self._need("groups", "group_keys")
        return self._groups["keys"]

    @property
    def group_first_shot(self) -> np.ndarray:
        """int64[num_groups]: the first shot of each group."""
        self._need("groups", "group_first_shot")
        return self._groups["first"]

    @property
    def group_detectors(self) -> np.ndarray:
        """The detector values of the first shot of each group. Needs `detectors` too."""
        self._need("groups", "group_detectors")
        self._need("detectors", "group_detectors")
        return self._det[self._groups["first"]]

    @property
    def group_observables(self) -> np.ndarray:
        """The observable values of the first shot of each group. Needs `observables` too."""
        self._need("groups", "group_observables")
        self._need("observables", "group_observables")
        return self._obs[self._groups["first"]]

    def group_law(self, g: int):
        """
        The exact law of the shots of group g: a `sdim.magic.CosetLaw` over the targets (detectors,
        then observables). For a circuit without non-Clifford gates it is the plain shift F.
        """
        self._need("groups", "group_law")
        return self._groups["laws"][operator.index(g)]

    def group_totals(self, g: int) -> tuple:
        """(F, T) of group g: {target: value} and {axis: value} with T per axis (section 4 of the note)."""
        self._need("groups", "group_totals")
        F, chain = self._groups["totals"][operator.index(g)]
        mdl = self._segment._model
        if self._segment._backend == "dem" or not chain:
            return dict(F), {}
        from .magic import _expand
        return dict(F), _expand(mdl._axes, chain)

    @property
    def counters(self) -> dict:
        """Counters of the record route: shots, fired_faults, rotating_shots, terms, max_terms, groups, coins."""
        self._need("groups", "counters")
        return dict(self._groups["counters"])

    def _report(self) -> dict:
        out = {"shots": int(len(self._groups["group_id"])) if self._groups else None}
        if self._groups:
            out["counters"] = dict(self._groups["counters"])
        return out

    @property
    def _report_source(self):
        return self._segment._model

    def __repr__(self):
        parts = []
        if self._consume.detectors:
            parts.append(f"detectors={self._det.shape}")
        if self._consume.observables:
            parts.append(f"observables={self._obs.shape}")
        if self._consume.groups:
            parts.append(f"num_groups={len(self._groups['keys'])}")
        return f"sdim.port.Result({', '.join(parts)})"


class Segment(_Frozen):
    """
    A circuit compiled for one `Consume` declaration. Made by `compile_segment`.

    `run(shots, seed)` is its only entry point. With `Consume(model=True)` it also carries `model`
    and `analysis`.
    """

    __slots__ = ("_consume", "_model", "_backend", "_walker", "_rows", "_n_det", "_n_obs", "_dimension")

    def __init__(self, consume, mdl, backend, walker, rows, n_det, n_obs, d):
        for k, v in (("_consume", consume), ("_model", mdl), ("_backend", backend), ("_walker", walker),
                     ("_rows", rows), ("_n_det", n_det), ("_n_obs", n_obs), ("_dimension", d)):
            object.__setattr__(self, k, v)

    @property
    def consume(self) -> Consume:
        """The declaration."""
        return self._consume

    @property
    def dimension(self) -> int:
        """The qudit dimension q."""
        return self._dimension

    @property
    def num_detectors(self) -> int:
        """Number of detectors."""
        return self._n_det

    @property
    def num_observables(self) -> int:
        """Number of observables."""
        return self._n_obs

    @property
    def model(self):
        """The exact model: a `MagicModel` or a `DetectorErrorModel`. Needs `Consume(model=True)`."""
        if not self._consume.model:
            raise AttributeError("Segment has no 'model': declare Consume(model=True) to read it")
        return self._model

    @property
    def analysis(self):
        """The `MagicAnalysis` of a circuit with T gates, None without. Needs `Consume(model=True)`."""
        if not self._consume.model:
            raise AttributeError("Segment has no 'analysis': declare Consume(model=True) to read it")
        return self._model.analysis if self._backend == "magic" else None

    @property
    def _report_source(self):
        return self._model

    def _report(self) -> dict:
        from .reports import report
        out = report(self._model)
        out["consume"] = dataclasses.asdict(self._consume)
        return out

    def __repr__(self):
        return (f"sdim.port.Segment(backend={self._backend!r}, dimension={self._dimension}, "
                f"num_detectors={self._n_det}, consume={self._consume!r})")

    def run(self, shots: int, seed) -> Result:
        """
        Draws `shots` shots and returns the declared outputs.

        Args:
            shots (int): Number of shots, >= 0.
            seed: An int >= 0, a sequence of ints or a np.random.SeedSequence. Equal arguments give
                equal results. None is refused.

        Returns:
            Result: The declared outputs only.

        Raises:
            ValueError: If shots is negative or seed is None.
            TypeError: If shots is not an integer.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"shots must be >= 0, got {shots}")
        if seed is None:
            raise ValueError("seed=None is refused: a run is a function of its seed")
        c = self._consume
        if c.groups:
            det, obs, groups = self._run_record(shots, seed)
        else:
            groups = None
            det, obs = self._sampler(seed).sample(shots) if shots else (
                np.zeros((0, self._n_det), np.int64), np.zeros((0, self._n_obs), np.int64))
        return Result(c, det if c.detectors else None, obs if c.observables else None, groups, self)

    def _sampler(self, seed):
        if self._backend == "magic":
            from .magic import MagicSampler
            return MagicSampler(self._model, seed)
        return self._model.compile_sampler(seed)

    # ---------------------------------------------------------------------------------------------- record route
    def _run_record(self, shots: int, seed) -> tuple:
        d = self._dimension
        mdl = self._model
        ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        walk_seed, coin_seed = ss.spawn(2)
        n_t = self._n_det + self._n_obs
        x = np.zeros((shots, n_t), dtype=np.int64)
        counters = {"shots": shots, "fired_faults": 0, "rotating_shots": 0, "terms": 0, "max_terms": 0,
                    "groups": 0, "coins": 0}
        if shots == 0 or self._walker is None:
            keys, firsts, totals, gid = [], [], [], np.zeros(shots, dtype=np.int64)
            if shots:
                keys, firsts, totals = [_key({}, {})], [0], [({}, {})]
        else:
            _, _, fired = self._walker.compile_sampler(walk_seed).sample(shots, return_fired=True)
            counters["fired_faults"] = int(len(fired.mechanism_index))
            gid, keys, firsts, totals = self._group(fired, shots)
        laws, terms = [], []
        for F, chain in totals:
            if self._backend == "magic" and chain:
                from .magic import _law_chain, _terms
                laws.append(_law_chain(mdl._axes, F, chain))
                terms.append(len(_terms(mdl._axes, [chain])[0]))
            else:
                from .magic import CosetLaw
                laws.append(CosetLaw(dict(sorted(F.items())), []))
                terms.append(0)
        rng = np.random.default_rng(coin_seed)
        size = np.bincount(gid, minlength=len(keys)) if shots else np.zeros(0, np.int64)
        order = np.argsort(gid, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(size)))
        for g, law in enumerate(laws):
            idx = order[bounds[g]:bounds[g + 1]]
            for t, v in law.offset.items():
                x[idx, t] = v
            for row in law.basis:
                u = rng.integers(0, d, size=len(idx), dtype=np.int64)
                counters["coins"] += len(idx)
                for t, v in row.items():
                    x[idx, t] = (x[idx, t] + u * v % d) % d
            if totals[g][1]:
                counters["rotating_shots"] += int(len(idx)) if terms[g] else 0
            counters["terms"] += terms[g] * int(len(idx))
            counters["max_terms"] = max(counters["max_terms"], terms[g])
        counters["groups"] = len(keys)
        groups = {"group_id": gid, "keys": tuple(keys), "first": np.array(firsts, dtype=np.int64),
                  "totals": totals, "laws": laws, "counters": counters}
        return x[:, :self._n_det], x[:, self._n_det:], groups

    def _group(self, fired, shots: int) -> tuple:
        """Group ids, keys, first shots and totals (F, chain T) of the shots of a fired list."""
        d = self._dimension
        rows_f, rows_t, gen_ptr, tables, table_of = self._rows
        offs = fired.offsets
        mi, co_ptr, co = fired.mechanism_index, fired.coefficient_offsets, fired.coefficients
        # (shot, row, coefficient) of every fired row.
        shot_of = np.repeat(np.arange(shots, dtype=np.int64), np.diff(offs))
        s_list, r_list, c_list = [], [], []
        mi_l, cp_l, co_l, shot_l = mi.tolist(), co_ptr.tolist(), co.tolist(), shot_of.tolist()
        for e, m in enumerate(mi_l):
            a, b = gen_ptr[m], gen_ptr[m + 1]
            t = table_of[m]
            coefs = co_l[cp_l[e]:cp_l[e + 1]] if t < 0 else tables[t][co_l[cp_l[e]]]
            for j, c in enumerate(coefs):
                if c % d:
                    s_list.append(shot_l[e])
                    r_list.append(a + j)
                    c_list.append(c % d)
        s_arr = np.array(s_list, dtype=np.int64)
        r_arr = np.array(r_list, dtype=np.int64)
        c_arr = np.array(c_list, dtype=np.int64)
        F_shot = _accumulate(s_arr, r_arr, c_arr, rows_f, d, shots)
        T_shot = _accumulate(s_arr, r_arr, c_arr, rows_t, d, shots) if rows_t is not None else None
        index, keys, firsts, totals = {}, [], [], []
        gid = np.empty(shots, dtype=np.int64)
        Fp, Fk, Fv = F_shot
        if T_shot is not None:
            Tp, Tk, Tv = T_shot
        for s in range(shots):
            a, b = Fp[s], Fp[s + 1]
            parts = [np.array([b - a], dtype="<i8"), np.stack((Fk[a:b], Fv[a:b]), axis=1).astype("<i8").ravel()]
            if T_shot is not None:
                ta, tb = Tp[s], Tp[s + 1]
                parts += [np.array([tb - ta], dtype="<i8"),
                          np.stack((Tk[ta:tb], Tv[ta:tb]), axis=1).astype("<i8").ravel()]
            else:
                ta = tb = 0
                parts.append(np.zeros(1, dtype="<i8"))
            key = b"".join(p.tobytes() for p in parts)
            g = index.get(key)
            if g is None:
                g = index[key] = len(keys)
                keys.append(key)
                firsts.append(s)
                F = dict(zip(Fk[a:b].tolist(), Fv[a:b].tolist()))
                T = dict(zip(Tk[ta:tb].tolist(), Tv[ta:tb].tolist())) if T_shot is not None else {}
                totals.append((F, T))
            gid[s] = g
        return gid, keys, firsts, totals


def _key(F: dict, T: dict) -> bytes:
    parts = [np.array([len(F)], dtype="<i8"), np.array(sorted(F.items()), dtype="<i8").ravel(),
             np.array([len(T)], dtype="<i8"), np.array(sorted(T.items()), dtype="<i8").ravel()]
    return b"".join(p.tobytes() for p in parts)


def _accumulate(s_arr, r_arr, c_arr, rows, d: int, shots: int) -> tuple:
    """Per-shot sums mod q of c times the CSR rows `rows` (ptr, idx, val): CSR (ptr, idx, val) over shots."""
    ptr, idx, val = rows
    lens = ptr[r_arr + 1] - ptr[r_arr]
    total = int(lens.sum())
    if total == 0:
        return np.zeros(shots + 1, dtype=np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    starts = np.repeat(ptr[r_arr], lens)
    within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    pos = starts + within
    shot = np.repeat(s_arr, lens)
    key = idx[pos]
    v = val[pos] * np.repeat(c_arr, lens) % d
    order = np.lexsort((key, shot))
    shot, key, v = shot[order], key[order], v[order]
    new = np.ones(len(shot), dtype=bool)
    new[1:] = (shot[1:] != shot[:-1]) | (key[1:] != key[:-1])
    starts = np.flatnonzero(new)
    sums = np.add.reduceat(v, starts) % d
    shot, key = shot[starts], key[starts]
    keep = sums != 0
    shot, key, sums = shot[keep], key[keep], sums[keep]
    p = np.zeros(shots + 1, dtype=np.int64)
    np.add.at(p, shot + 1, 1)
    return np.cumsum(p), key, sums


def _walker(mdl, backend: str):
    """A DetectorErrorModel with the mechanisms of mdl, one dummy target per generator, for the fired lists."""
    from .dem import DetectorErrorModel, ErrorMechanism
    d = int(mdl.dimension)
    mechs = []
    if backend == "dem":
        sizes = [len(mech.generators) for mech in mdl.mechanisms]
        probs = [mech.probability for mech in mdl.mechanisms]
        tabs = [mech.table for mech in mdl.mechanisms]
    else:
        sizes = [len(mdl.rows(m)) for m in range(mdl.num_mechanisms)]
        probs = [float(p) for p in mdl.probability]
        tabs = [mdl.table(m) for m in range(mdl.num_mechanisms)]
    for size, p, tab in zip(sizes, probs, tabs):
        mechs.append(ErrorMechanism(p, [{0: 1} for _ in range(size)], table=tab))
    if not mechs:
        return None
    return DetectorErrorModel(d, 1, 0, mechs)


def _row_arrays(mdl, backend: str) -> tuple:
    """(f rows, chain tau rows or None, generator ptr, table coefficient lists, table index per mechanism)."""
    if backend == "dem":
        ptr, idx, val, gen_ptr, tables, table_of = [0], [], [], [0], [], []
        seen = {}
        for mech in mdl.mechanisms:
            for g in mech.generators:
                for k in sorted(g):
                    if g[k] % mdl.dimension:
                        idx.append(k)
                        val.append(g[k] % mdl.dimension)
                ptr.append(len(idx))
            gen_ptr.append(gen_ptr[-1] + len(mech.generators))
            if mech.table is None:
                table_of.append(-1)
            else:
                k = seen.get(id(mech.table))
                if k is None:
                    k = seen[id(mech.table)] = len(tables)
                    tables.append(mech.table.coefficients.tolist())
                table_of.append(k)
        f = (np.array(ptr, np.int64), np.array(idx, np.int64), np.array(val, np.int64))
        return f, None, gen_ptr, tables, table_of
    f = (np.asarray(mdl.f_ptr, np.int64), np.asarray(mdl.f_target, np.int64), np.asarray(mdl.f_value, np.int64))
    t = (np.asarray(mdl.tau_ptr, np.int64), np.asarray(mdl.tau_axis, np.int64), np.asarray(mdl.tau_value, np.int64))
    tables = [tab.coefficients.tolist() for tab in mdl.tables]
    return f, t, np.asarray(mdl.generator_ptr).tolist(), tables, np.asarray(mdl.table_index).tolist()


def compile_segment(source, consume: Consume, *, merge: bool = True) -> Segment:
    """
    Compiles a circuit for the outputs that `consume` declares.

    Args:
        source (Circuit, MagicModel, MagicDetectorErrorModel or DetectorErrorModel): The circuit or
            its exact model. A circuit with a non-Clifford gate is read by `sdim.magic.model`, any
            other by `DetectorErrorModel.from_circuit`.
        consume (Consume): The declaration.
        merge (bool): For a circuit, whether the model merges mechanisms on one line. Defaults to True.

    Returns:
        Segment: The compiled segment.

    Raises:
        ValueError: If `consume` declares nothing, and as the models raise for a refused circuit.
        TypeError: If `consume` is not a `Consume` or `source` has another type.
    """
    if not isinstance(consume, Consume):
        raise TypeError(f"consume must be an sdim.port.Consume, not {type(consume).__name__}")
    if not any(dataclasses.astuple(consume)):
        raise ValueError("Consume declares nothing: set at least one of detectors, observables, groups, model")
    from .attempts import _model_of
    if not isinstance(source, Circuit):
        from .dem import DetectorErrorModel
        from .magic import _FaultTable
        if not isinstance(source, (DetectorErrorModel, _FaultTable)):
            raise TypeError(f"compile_segment takes a Circuit or an exact model, not {type(source).__name__}")
    mdl, backend = _model_of(source, merge)
    if backend == "magic":
        an = mdl._axes
        n_det, n_obs = int(an.num_detectors), int(an.num_observables)
    else:
        n_det, n_obs = int(mdl.num_detectors), int(mdl.num_observables)
    walker = _walker(mdl, backend) if consume.groups else None
    rows = _row_arrays(mdl, backend) if consume.groups else None
    return Segment(consume, mdl, backend, walker, rows, n_det, n_obs, int(mdl.dimension))
