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
result.group_law(0)        # the CosetLaw of group 0
result.group_totals(0)     # (F, T) of group 0, per detector and per axis
result.counters            # shots, fired faults, rotating shots, terms, groups, coins
```

## Declarations and routes

| `Consume` field | `Result` or `Segment` output | route |
|---|---|---|
| `detectors`, `observables` | per-shot values, residues mod q | the exact sampler of the circuit (`sdim.magic.compile_sampler`, or `sdim.dem` for a circuit without a gate that only `sdim.magic` runs) |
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

from ._lazy_jit import _kernel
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
        return self._groups.gid

    @property
    def num_groups(self) -> int:
        """The number of distinct totals among the shots."""
        self._need("groups", "num_groups")
        return len(self._groups.first)

    @property
    def group_keys(self) -> tuple:
        """The key of each group: the canonical bytes of its totals (module docstring). Built on first read."""
        self._need("groups", "group_keys")
        return self._groups.keys()

    @property
    def group_first_shot(self) -> np.ndarray:
        """int64[num_groups]: the first shot of each group."""
        self._need("groups", "group_first_shot")
        return self._groups.first

    @property
    def group_detectors(self) -> np.ndarray:
        """The detector values of the first shot of each group. Needs `detectors` too."""
        self._need("groups", "group_detectors")
        self._need("detectors", "group_detectors")
        return self._det[self._groups.first]

    @property
    def group_observables(self) -> np.ndarray:
        """The observable values of the first shot of each group. Needs `observables` too."""
        self._need("groups", "group_observables")
        self._need("observables", "group_observables")
        return self._obs[self._groups.first]

    def group_law(self, g: int):
        """
        The exact law of the shots of group g: a `sdim.magic.CosetLaw` over the targets (detectors,
        then observables). For a group whose faults rotate no axis it is the plain shift F.
        """
        self._need("groups", "group_law")
        return self._groups.law(operator.index(g))

    def group_totals(self, g: int) -> tuple:
        """(F, T) of group g: {target: value} and {axis: value} with T per axis (section 4 of the note)."""
        self._need("groups", "group_totals")
        F, chain = self._groups.totals(operator.index(g))
        if not chain:
            return F, {}
        from .magic import _expand
        return F, _expand(self._segment._model._axes, chain)

    @property
    def counters(self) -> dict:
        """Counters of the record route: shots, fired_faults, rotating_shots, terms, max_terms, groups, coins."""
        self._need("groups", "counters")
        return dict(self._groups.counters)

    def _report(self) -> dict:
        out = {"shots": int(len(self._groups.gid)) if self._groups else None}
        if self._groups:
            out["counters"] = dict(self._groups.counters)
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
            parts.append(f"num_groups={len(self._groups.first)}")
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
        """
        The axes of the model: the `MagicAnalysis` of a `MagicModel`, the `MagicDetectorErrorModel` itself
        for an exported model (it holds the axes, img and kappa), and None for a model without T gates.
        Needs `Consume(model=True)`.
        """
        if not self._consume.model:
            raise AttributeError("Segment has no 'analysis': declare Consume(model=True) to read it")
        return self._model._axes if self._backend == "magic" else None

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
        n_det, n_t = self._n_det, self._n_det + self._n_obs
        # The two streams are the children 0 and 1 of the seed, made without `spawn`, which would change
        # the caller's SeedSequence and give the next call with it other children.
        ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        walk_seed, coin_seed = (np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, i), pool_size=ss.pool_size)
                                for i in (0, 1))
        x = np.zeros((shots, n_t), dtype=np.int64)
        counters = {"shots": shots, "fired_faults": 0, "rotating_shots": 0, "terms": 0, "max_terms": 0,
                    "groups": 0, "coins": 0}
        if shots and self._walker is not None:
            _, _, fired = self._walker.compile_sampler(walk_seed).sample(shots, return_fired=True)
            counters["fired_faults"] = int(len(fired.mechanism_index))
            n_keys = n_t + (self._model._axes.num_axes if self._backend == "magic" else 0)
            ptr, key, val, gid, first = _shot_totals(fired, shots, self._rows, d, n_keys)
        else:
            ptr, key, val = np.zeros(shots + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
            gid, first = np.zeros(shots, np.int64), np.zeros(min(shots, 1), np.int64)
        groups = _Groups(self, gid, first, ptr, key, val, counters)
        # Shots whose faults rotate no axis are the plain shift F: write F of every shot at once.
        shot = np.repeat(np.arange(shots, dtype=np.int64), np.diff(ptr))
        is_f = key < n_t
        x[shot[is_f], key[is_f]] = val[is_f]
        # Groups with chain totals: their law, then the offset and fresh coins for each of their shots.
        rotating = np.unique(gid[shot[~is_f]]) if len(shot) else np.zeros(0, np.int64)
        if len(rotating):
            from .magic import _terms
            rng = np.random.default_rng(coin_seed)
            order = np.argsort(gid, kind="stable")
            size = np.bincount(gid, minlength=len(first))
            bounds = np.concatenate(([0], np.cumsum(size)))
            for g in rotating.tolist():
                law = groups.law(g)
                idx = order[bounds[g]:bounds[g + 1]]
                n_terms = len(_terms(self._model._axes, [groups.totals(g)[1]])[0])
                if n_terms:
                    counters["rotating_shots"] += len(idx)
                    counters["terms"] += n_terms * len(idx)
                    counters["max_terms"] = max(counters["max_terms"], n_terms)
                x[idx] = 0
                for t, v in law.offset.items():
                    x[idx, t] = v
                for row in law.basis:
                    u = rng.integers(0, d, size=len(idx), dtype=np.int64)
                    counters["coins"] += len(idx)
                    for t, v in row.items():
                        x[idx, t] = (x[idx, t] + u * v % d) % d
        counters["groups"] = len(first)
        return x[:, :n_det], x[:, n_det:], groups


class _Groups:
    """The groups of one run of the record route. Keys, totals and laws are built per group on first use."""

    def __init__(self, segment, gid, first, ptr, key, val, counters):
        self.segment, self.gid, self.first = segment, gid, first
        self.ptr, self.key, self.val = ptr, key, val
        self.counters = counters
        self._laws = {}
        self._keys = None

    def _slice(self, g: int) -> tuple:
        s = int(self.first[g])
        a, b = int(self.ptr[s]), int(self.ptr[s + 1])
        n_t = self.segment._n_det + self.segment._n_obs
        k, v = self.key[a:b], self.val[a:b]
        f = k < n_t
        return k[f], v[f], k[~f] - n_t, v[~f]

    def totals(self, g: int) -> tuple:
        """(F, chain T) of group g as dicts."""
        fk, fv, tk, tv = self._slice(g)
        return dict(zip(fk.tolist(), fv.tolist())), dict(zip(tk.tolist(), tv.tolist()))

    def law(self, g: int):
        law = self._laws.get(g)
        if law is None:
            from .magic import CosetLaw, _law_chain
            F, chain = self.totals(g)
            if chain:
                law = _law_chain(self.segment._model._axes, F, chain)
            else:
                law = CosetLaw(F, [])
            self._laws[g] = law
        return law

    def keys(self) -> tuple:
        if self._keys is None:
            out = []
            for g in range(len(self.first)):
                fk, fv, tk, tv = self._slice(g)
                out.append(b"".join((np.array([len(fk)], "<i8").tobytes(), np.stack((fk, fv), 1).astype("<i8").tobytes(),
                                     np.array([len(tk)], "<i8").tobytes(), np.stack((tk, tv), 1).astype("<i8").tobytes())))
            self._keys = tuple(out)
        return self._keys


def _shot_totals(fired, shots: int, rows, d: int, n_keys: int) -> tuple:
    """
    The totals of every shot of a fired list and its groups: (ptr, key, val, gid, first).

    (ptr, key, val) is CSR over the shots, keys in increasing order: keys below num_targets are targets (the
    totals F) and num_targets + g is axis g in chain form (the chain totals), values in [1, q). gid is the
    group of each shot and first the first shot of each group, groups in the order of their first shot.
    """
    (rptr, rkey, rval), gen_ptr, tab_flat, tab_off, tab_nc, table_of = rows
    return _record_kernel(fired.offsets, fired.mechanism_index, fired.coefficient_offsets, fired.coefficients,
                          rptr, rkey, rval, gen_ptr, tab_flat, tab_off, tab_nc, table_of, d, n_keys, shots)


@_kernel()
def _record_kernel(offs, mi, cptr, co, rptr, rkey, rval, gen_ptr, tab_flat, tab_off, tab_nc, table_of, d, n_keys,
                   shots):
    acc = np.zeros(max(n_keys, 1), dtype=np.int64)
    stamp = np.full(max(n_keys, 1), -1, dtype=np.int64)
    touched = np.empty(max(n_keys, 1), dtype=np.int64)
    cap = 16 + 4 * len(co)
    key = np.empty(cap, dtype=np.int64)
    val = np.empty(cap, dtype=np.int64)
    ptr = np.zeros(shots + 1, dtype=np.int64)
    n = 0
    for s in range(shots):
        nt = 0
        for e in range(offs[s], offs[s + 1]):
            m = mi[e]
            t = table_of[m]
            nc = cptr[e + 1] - cptr[e] if t < 0 else tab_nc[t]
            for j in range(nc):
                if t < 0:
                    c = co[cptr[e] + j] % d
                else:
                    c = tab_flat[tab_off[t] + co[cptr[e]] * tab_nc[t] + j] % d
                if c == 0:
                    continue
                r = gen_ptr[m] + j
                for x in range(rptr[r], rptr[r + 1]):
                    k = rkey[x]
                    if stamp[k] != s:
                        stamp[k] = s
                        acc[k] = 0
                        touched[nt] = k
                        nt += 1
                    acc[k] = (acc[k] + c * rval[x] % d) % d
        if nt:
            ks = np.sort(touched[:nt])
            if n + nt > cap:
                while n + nt > cap:
                    cap *= 2
                key2 = np.empty(cap, dtype=np.int64)
                val2 = np.empty(cap, dtype=np.int64)
                key2[:n] = key[:n]
                val2[:n] = val[:n]
                key, val = key2, val2
            for k in ks:
                if acc[k]:
                    key[n] = k
                    val[n] = acc[k]
                    n += 1
        ptr[s + 1] = n
    # Groups: an open-addressing table on a 64-bit hash of each shot's entries, compared entry by entry.
    size = 1
    while size < 2 * shots + 2:
        size *= 2
    slot_group = np.full(size, -1, dtype=np.int64)
    slot_hash = np.zeros(size, dtype=np.uint64)
    first = np.empty(shots, dtype=np.int64)
    gid = np.empty(shots, dtype=np.int64)
    n_groups = 0
    mask = np.uint64(size - 1)
    for s in range(shots):
        h = np.uint64(0x9E3779B97F4A7C15) * np.uint64(ptr[s + 1] - ptr[s] + 1)
        for e in range(ptr[s], ptr[s + 1]):
            h ^= np.uint64(key[e]) * np.uint64(0xBF58476D1CE4E5B9) + np.uint64(val[e])
            h *= np.uint64(0x94D049BB133111EB)
            h ^= h >> np.uint64(31)
        i = h & mask
        while True:
            g = slot_group[i]
            if g < 0:
                slot_group[i] = n_groups
                slot_hash[i] = h
                first[n_groups] = s
                gid[s] = n_groups
                n_groups += 1
                break
            if slot_hash[i] == h:
                r = first[g]
                same = ptr[r + 1] - ptr[r] == ptr[s + 1] - ptr[s]
                if same:
                    for e in range(ptr[s + 1] - ptr[s]):
                        if key[ptr[r] + e] != key[ptr[s] + e] or val[ptr[r] + e] != val[ptr[s] + e]:
                            same = False
                            break
                if same:
                    gid[s] = g
                    break
            i = (i + np.uint64(1)) & mask
    return ptr, key[:n].copy(), val[:n].copy(), gid, first[:n_groups].copy()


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


def _row_arrays(mdl, backend: str, n_t: int) -> tuple:
    """
    The rows of the walk's mechanisms for the record route: ((ptr, key, val), gen_ptr, tables).

    Row r holds f with keys below n_t and, for a model with T gates, its chain row tau with keys n_t + axis.
    The tables are flat: (coefficients of every table, offset of each table, coordinates of each table,
    table of each mechanism or -1).
    """
    d = int(mdl.dimension)
    if backend == "dem":
        gens = [g for mech in mdl.mechanisms for g in mech.generators]
        ptr, key, val = [0], [], []
        for g in gens:
            for k in sorted(g):
                if g[k] % d:
                    key.append(k)
                    val.append(g[k] % d)
            ptr.append(len(key))
        sizes = [len(mech.generators) for mech in mdl.mechanisms]
        tabs = [mech.table for mech in mdl.mechanisms]
        rows = (np.array(ptr, np.int64), np.array(key, np.int64), np.array(val, np.int64))
    else:
        f_ptr, f_tgt, f_val = (np.asarray(a, np.int64) for a in (mdl.f_ptr, mdl.f_target, mdl.f_value))
        t_ptr, t_ax, t_val = (np.asarray(a, np.int64) for a in (mdl.tau_ptr, mdl.tau_axis, mdl.tau_value))
        n_rows = len(f_ptr) - 1
        lf, lt = np.diff(f_ptr), np.diff(t_ptr)
        ptr = np.concatenate(([0], np.cumsum(lf + lt))).astype(np.int64)
        key = np.empty(int(ptr[-1]), np.int64)
        val = np.empty(int(ptr[-1]), np.int64)
        row_f = np.repeat(np.arange(n_rows), lf)
        pos_f = ptr[row_f] + (np.arange(len(f_tgt)) - np.repeat(f_ptr[:-1], lf))
        key[pos_f], val[pos_f] = f_tgt, f_val
        row_t = np.repeat(np.arange(n_rows), lt)
        pos_t = ptr[row_t] + lf[row_t] + (np.arange(len(t_ax)) - np.repeat(t_ptr[:-1], lt))
        key[pos_t], val[pos_t] = t_ax + n_t, t_val
        rows = (ptr, key, val)
        sizes = [len(mdl.rows(m)) for m in range(mdl.num_mechanisms)]
        tabs = [mdl.table(m) for m in range(mdl.num_mechanisms)]
    gen_ptr = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    flat, off, nc, table_of, seen = [], [], [], [], {}
    for tab in tabs:
        if tab is None:
            table_of.append(-1)
            continue
        k = seen.get(id(tab))
        if k is None:
            k = seen[id(tab)] = len(off)
            off.append(sum(len(x) for x in flat))
            nc.append(int(tab.num_coords))
            flat.append(np.asarray(tab.coefficients, np.int64).ravel())
        table_of.append(k)
    tab_flat = np.concatenate(flat) if flat else np.zeros(0, np.int64)
    return (rows, gen_ptr, tab_flat, np.array(off, np.int64), np.array(nc, np.int64), np.array(table_of, np.int64))


def compile_segment(source, consume: Consume, *, merge: bool = True) -> Segment:
    """
    Compiles a circuit for the outputs that `consume` declares.

    Args:
        source (Circuit, MagicModel, MagicDetectorErrorModel or DetectorErrorModel): The circuit or
            its exact model. A circuit with a gate that only `sdim.magic` runs (a non-Clifford gate,
            `SPP`, `SPP_INV` or a Pauli controlled by a record) is read by `sdim.magic.model`, any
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
    rows = _row_arrays(mdl, backend, n_det + n_obs) if consume.groups else None
    return Segment(consume, mdl, backend, walker, rows, n_det, n_obs, int(mdl.dimension))
