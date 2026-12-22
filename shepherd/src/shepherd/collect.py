"""
collect.py -- run many tasks across worker processes until each reaches its shot or error limit,
modeled on sinter.collect.

    from shepherd.collect import collect
    from shepherd.task import Task

    if __name__ == "__main__":          # required: workers are started with "spawn"
        stats = collect(tasks=[Task(circuit, "my_decoder", json_metadata={"p": p}) for ...],
                        num_workers=8, max_shots=10**6, max_errors=500,
                        save_resume_filepath="results.jsonl",
                        custom_decoders={"my_decoder": MyDecoder()})

Each finished batch is appended to `save_resume_filepath` straight away. Running the same call
again reads the file, counts what each task already has, and only samples what is missing, so an
interrupted run resumes where it stopped, and raising max_shots extends a finished one.

Fault-count sampling. `collect(..., sampling="fault_count")`, or a `FaultCountSampling` for
other settings, draws each task's shots by the number K of mechanisms that fire, instead of as
plain shots. For each k of a window kmin .. kmax it draws shots with exactly k firings
(`CompiledDemSampler.sample_with_fault_count`), decodes and post-selects them as the direct mode
does, and estimates the logical error rate as sum_k P(K = k) f_k, with P(K = k) exact
(`sdim.fault_count.estimate_from_counts`). At low noise this spends the shots on the fault counts
that fail instead of on the many shots near the mean of K that never do. The rows record the
per-k counts (see stats.py), so resuming and summing work as in the direct mode. The rows of the
two modes have different strong ids (`Task.strong_id("fault_count")`), so one file can hold both.
"""

from __future__ import annotations

import multiprocessing
import pickle
import sys
import math
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from shepherd.stats import (FaultCountStats, StatsWriter, TaskStats, _open_results,
                            note_settings_without_effect, same_settings)
from shepherd.task import LOOP_CORRECTIONS, Task, decoder_model, is_magic_model
from shepherd import decoder_cache
from shepherd.worker import (WorkerState, WorkerTask, init_worker, run_batch, run_fault_count_batch,
                             warm_decoder_cache)


@dataclass(frozen=True)
class FaultCountSampling:
    """
    Settings of the fault-count mode of `collect`: the window of fault counts and the shots per k.

    The window. Given `kmin` and `kmax`, those. Otherwise `window` picks the smallest kmax with
    P(K > kmax) <= `tail_tolerance` and the largest kmin with P(K < kmin) <= `tail_tolerance`, so
    the window is centred on the bulk of K and each tail it leaves out holds at most that much
    probability. The left-out mass is in the results as `below` and `tail` and in the upper
    bound, so set the tolerance well below the rate you expect to measure. Strata with
    P(K = k) = 0 in the window get no shots.

    The shots per k. `max_shots` of `collect` counts the shots of all strata of a task, and each
    batch is split among the strata:

    - "even" (the default): every stratum gets the same number of shots. Each f_k is then known
      to about the same relative precision, whatever its weight P(K = k), and the allocation does
      not depend on the results.
    - "neyman": shots in proportion to P(K = k) * sqrt(g_k (1 - g_k)), with
      g_k = (errors_k + 1) / (kept_k + 2), the allocation that minimizes the variance of the
      estimate for a given number of shots, with each f_k replaced by an estimate that stays
      above 0 for a stratum without failures yet. It moves shots towards the strata that
      dominate the estimate, as they show failures. With a wide window it needs far fewer shots
      than "even" for one standard error. The shots of a stratum then depend on its own results
      so far, which biases f_k by much less than its standard error once each stratum has a few
      batches.

    Every batch first tops up each stratum to its share of the task's shots so far plus the
    batch, so a resumed run continues the same split. When the model has no mechanism that fires
    in every shot, every K = 0 shot is the zero shot and the stratum K = 0 gets exactly one shot,
    which gives f_0 exactly.

    The window is found with about 2 log2(kmax) calls of `fault_count_distribution` on a window
    of one count, each of which costs the number of groups of equal-probability mechanisms times
    the count. Nothing here depends on q.

    Attributes:
        kmin: Smallest fault count to sample, or None to choose it from `tail_tolerance`.
        kmax: Largest fault count to sample, or None to choose it from `tail_tolerance`.
        tail_tolerance: Largest probability each tail outside a chosen window may hold.
        allocation: "even" or "neyman".
    """

    kmin: int | None = None
    kmax: int | None = None
    tail_tolerance: float = 1e-9
    allocation: str = "even"

    def __post_init__(self) -> None:
        if self.allocation not in ("even", "neyman"):
            raise ValueError(f"allocation must be 'even' or 'neyman', not {self.allocation!r}")
        if not 0.0 < self.tail_tolerance < 1.0:
            raise ValueError(f"tail_tolerance must be in (0, 1), not {self.tail_tolerance}")
        for name in ("kmin", "kmax"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
                                      or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None, not {value!r}")
        if self.kmin is not None and self.kmax is not None and self.kmin > self.kmax:
            raise ValueError(f"kmin = {self.kmin} is above kmax = {self.kmax}")

    def window(self, dem: Any) -> tuple[int, int]:
        """
        The window kmin .. kmax this setting samples for a model (see the class docstring).

        Returns:
            (kmin, kmax), with kmin <= kmax.

        Raises:
            ValueError: If `kmin` is above the number n of counted mechanisms, so that
                P(K = k) = 0 on the whole window (a window that only ends above n is allowed,
                and its strata above n get no shots), or if `kmin` alone is above the kmax
                chosen from `tail_tolerance`, or `kmin` > `kmax`.
        """
        counted = [m.probability for m in dem.mechanisms
                   if 0.0 < m.probability < 1.0 and any(map(len, m.generators))]
        n = len(counted)
        mean = math.fsum(counted)
        sd = math.sqrt(math.fsum(p * (1.0 - p) for p in counted))
        tol = self.tail_tolerance
        if self.kmin is not None and self.kmin > n:
            raise ValueError(f"kmin = {self.kmin} is above the {n} mechanisms that count in K, so "
                             f"P(K = k) = 0 on the whole window; give kmin <= {n}")

        def above(k: int) -> float:
            return dem.fault_count_distribution(k, k).above

        def below(k: int) -> float:
            return dem.fault_count_distribution(k, k).below

        kmax = self.kmax
        if kmax is None:
            # P(K > k) falls with k: find a k past the tolerance, then the smallest one by bisection.
            hi = min(n, math.ceil(mean + 6.0 * sd + 6.0))
            lo = -1
            while above(hi) > tol:
                lo, hi = hi, min(n, math.ceil(mean + 2.0 * (hi - mean) + 1.0))
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if above(mid) <= tol else (mid, hi)
            kmax = hi
        kmin = self.kmin
        if kmin is None:
            # P(K < k) grows with k and P(K < 0) = 0: the largest k within the tolerance.
            lo, hi = 0, min(kmax, max(0, math.floor(mean))) + 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if below(mid) <= tol else (lo, mid)
            kmin = lo
        if kmin > kmax:
            # Only reached with kmin given and kmax chosen: __post_init__ checks both given.
            raise ValueError(f"kmin = {kmin} is above kmax = {kmax}, the smallest count with "
                             f"P(K > kmax) <= tail_tolerance = {tol:g}; give a smaller kmin, or a kmax too")
        return kmin, kmax

    def plan(self, dem: Any) -> FaultCountStats:
        """
        Zero counts on the window of a model, with its exact P(K = k) and tails.

        Raises:
            ValueError: As `window`.
        """
        kmin, kmax = self.window(dem)
        dist = dem.fault_count_distribution(kmin, kmax)
        exact_zero = not any(m.probability >= 1.0 and any(map(len, m.generators)) for m in dem.mechanisms)
        return FaultCountStats.empty(kmin, dist.probabilities, dist.below, dist.above, exact_zero)

    def split(self, have: FaultCountStats, shots: int) -> np.ndarray:
        """
        How many of `shots` new shots each stratum of `have`'s window gets.

        Args:
            have: The counts so far on the plan's window, shots in flight included.
            shots: Shots of the batch.

        Returns:
            int64 array, one entry per stratum, summing to `shots` (or less, when the only
            stratum left is an exact K = 0 stratum that already has its shot).
        """
        p = have.probabilities
        out = np.zeros(p.shape[0], dtype=np.int64)
        live = p > 0.0
        if have.exact_zero and have.kmin == 0 and live[0]:
            live[0] = False
            if have.shots[0] == 0 and shots > 0:
                out[0] = 1
                shots -= 1
        if shots <= 0 or not live.any():
            return out
        if self.allocation == "even":
            weight = live.astype(np.float64)
        else:
            kept = have.shots - have.discards
            g = (have.errors + 1.0) / (kept + 2.0)
            weight = np.where(live, p * np.sqrt(g * (1.0 - g)), 0.0)
            if not weight.any():
                weight = live.astype(np.float64)
        weight = weight / weight.sum()
        current = np.where(live, have.shots, 0).astype(np.float64)
        deficit = np.maximum(weight * (current.sum() + shots) - current, 0.0)
        deficit = deficit / deficit.sum() * shots
        base = np.floor(deficit).astype(np.int64)
        rest = shots - int(base.sum())
        if rest > 0:
            base[np.argsort(-(deficit - base), kind="stable")[:rest]] += 1
        return out + base

    def num_strata(self, plan: FaultCountStats) -> int:
        """Strata of a plan that get more than one shot."""
        live = plan.probabilities > 0.0
        if plan.exact_zero and plan.kmin == 0:
            live[0] = False
        return int(live.sum())


class _InlineExecutor(Executor):
    """
    Runs each batch in this process as it is submitted (num_workers=0): easy to debug and profile.

    The batches get the state of this one `collect`, not the state of the process.
    """

    def __init__(self, state: WorkerState):
        self._state = state

    def submit(self, fn, /, *args, **kwargs) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, state=self._state, **kwargs))
        except BaseException as e:
            future.set_exception(e)
        return future


class _NullWriter:
    def __enter__(self):
        return self

    def write(self, stats: TaskStats) -> None:
        pass

    def __exit__(self, *exc) -> None:
        pass


def collect(
    *,
    tasks: Iterable[Task],
    num_workers: int,
    max_shots: int,
    max_errors: int | None = None,
    save_resume_filepath: str | Path | None = None,
    custom_decoders: dict[str, Any] | None = None,
    decoder_cache_dir: str | Path | None = None,
    start_batch_shots: int = 256,
    max_batch_shots: int = 1 << 20,
    target_batch_seconds: float = 2.0,
    print_progress: bool = False,
    sampling: str | FaultCountSampling = "direct",
) -> list[TaskStats]:
    """
    Samples and decodes every task until it has `max_shots` shots or `max_errors` errors.

    Args:
        tasks: The tasks. Tasks with equal strong_ids are run once.
        num_workers: Worker processes. 0 runs everything in this process.
        max_shots: Shot limit per task, counting shots already in the results file.
        max_errors: Error limit per task, or None for no limit. Batches already running when a
            task reaches it still finish, so a task can end slightly above it. With fault-count
            sampling it counts effective errors instead (`TaskStats.effective_counts`): the
            errors of direct sampling with the stratified estimate's rate and standard error,
            about 1 / (relative standard error)**2, so `max_errors = 100` stops a task near a
            relative standard error of 10% as it does for direct sampling. The raw errors of
            the strata do not count, since most come from the strata of many faults.
        save_resume_filepath: JSONL results file to append to and resume from. None keeps
            results in memory only.
        custom_decoders: Decoder objects by name, each with `compile_decoder_for_dem(dem)`.
            Names not given here are looked up in the `Decoder` registry. With num_workers > 0
            they are pickled and sent to every worker.
        decoder_cache_dir: Directory where compiled decoders with `cacheable = True` are kept
            (see decoder_cache.py), so each is compiled once and then loaded, by every worker and
            by later runs. With num_workers > 0, missing entries are compiled before sampling
            starts, each by one worker. None compiles every decoder in every worker.
        start_batch_shots: Size of a task's first batches, before its speed is known.
        max_batch_shots: Upper limit on any batch, except the first fault-count batch of a task
            (see `sampling`).
        target_batch_seconds: Batches are sized to take about this long once a task's speed is
            known: long enough that scheduling overhead is small, short enough that the shot and
            error limits are not overshot by much.
        print_progress: Print a progress line to stderr about once a second.
        sampling: "direct" (the default) draws plain shots. "fault_count", or a
            `FaultCountSampling` with other settings, draws shots per fault count and estimates
            the rate as sum_k P(K = k) f_k (see the module docstring). Then `max_shots` counts
            the shots of all strata of a task, `max_errors` the effective errors, each batch is
            spread over the strata as `FaultCountSampling.split` says, and its rows and totals
            carry the per-k counts (`TaskStats.fault_count`). The first batch of a task in a
            run covers at least `start_batch_shots` shots per stratum, above
            `max_batch_shots` if need be; later batches obey `max_batch_shots` and
            `target_batch_seconds` as in the direct mode. A task with T gates is sampled by
            `sdim.magic`, which has no fault-count sampler, so for it "fault_count" raises a
            ValueError before anything is sampled.

    Returns:
        Totals for each distinct task, in the order the tasks were given, including results
        that were already in the file. With fault-count sampling, `logical_error_rate` of a
        total is the stratified estimate, and `fault_count.estimate()` gives the rest.
    """
    if max_shots < 0:
        raise ValueError("max_shots must be non-negative")
    if max_errors is not None and max_errors < 0:
        raise ValueError("max_errors must be non-negative or None")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    
    if sampling == "fault_count":
        sampling = FaultCountSampling()
    elif sampling != "direct" and not isinstance(sampling, FaultCountSampling):
        raise ValueError(f"sampling must be 'direct', 'fault_count' or a FaultCountSampling, not {sampling!r}")
    by_fault_count = isinstance(sampling, FaultCountSampling)
    custom_decoders = dict(custom_decoders or {})

    # Strong ids (which build the DEMs) are computed here once, in this process.
    by_id: dict[str, Task] = {}
    for task in tasks:
        by_id.setdefault(task.strong_id("fault_count" if by_fault_count else "direct"), task)
    _check_decoders(by_id.values(), custom_decoders, pickled=num_workers > 0)
    _check_t_gate_tasks(by_id.values(), custom_decoders, by_fault_count)

    # The settings of each decoder of this call that change no prediction. The file's rows are summed
    # by them, as in the guard of _run_tasks. The names go with the call: another collect may note
    # others for a decoder of the same name.
    declared = {name: tuple(getattr(_decoder_or_class(name, custom_decoders),
                                    "settings_without_effect_on_predictions", ()))
                for name in {*custom_decoders, *(t.decoder for t in by_id.values())}}
    for name in custom_decoders:
        note_settings_without_effect(name, declared[name])
    # Asks the decoders, which may run a collect of their own, so before the file is read.
    settings = _resolved_settings(by_id, custom_decoders)
    # The settings that change no prediction, written into each row next to its settings.
    no_effect = {i: declared[t.decoder] if settings[i] else () for i, t in by_id.items()}
    with (_open_results(save_resume_filepath, settings, no_effect, declared) if save_resume_filepath is not None
          else nullcontext({})) as previous:
        return _run_tasks(by_id, previous, settings, no_effect, custom_decoders, sampling, by_fault_count,
                          num_workers=num_workers, max_shots=max_shots, max_errors=max_errors,
                          save_resume_filepath=save_resume_filepath, start_batch_shots=start_batch_shots,
                          max_batch_shots=max_batch_shots, target_batch_seconds=target_batch_seconds,
                          print_progress=print_progress, decoder_cache_dir=decoder_cache_dir)


def _run_tasks(by_id: dict[str, Task], previous: dict[str, TaskStats], settings: dict[str, dict | None],
               no_effect: dict[str, tuple[str, ...]], custom_decoders: dict[str, Any], sampling: Any,
               by_fault_count: bool, *, num_workers: int, max_shots: int, max_errors: int | None,
               save_resume_filepath: str | Path | None, start_batch_shots: int, max_batch_shots: int,
               target_batch_seconds: float, print_progress: bool,
               decoder_cache_dir: str | Path | None) -> list[TaskStats]:
    """The rest of `collect`: runs its tasks from the totals in `previous` on, and gives the new totals."""
    totals = {i: previous.get(i) or TaskStats(i, t.decoder, t.json_metadata) for i, t in by_id.items()}
    for i, s in totals.items():
        # Rows from before the key existed have no settings and are taken as they are. A
        # setting that changes no prediction (see stats.py) may differ. This process knows
        # every decoder it runs, so only the names the decoder declares count, not the names
        # the file's rows carry.
        if s.decoder_settings and settings[i] and not same_settings(s.decoder_settings, settings[i], no_effect[i]):
            raise ValueError(f"{save_resume_filepath}: task {i[:12]}... ({s.decoder}) was decoded with "
                             f"settings {s.decoder_settings}, and this run would decode it with "
                             f"{settings[i]}; use another results file, or another decoder name")
        s.decoder_settings = settings[i]
        s.settings_without_effect = no_effect[i]
    # Fault-count mode: each task's window with its exact P(K = k), and the shots per stratum
    # submitted but not finished.
    plans = {i: sampling.plan(t.dem()) for i, t in by_id.items()} if by_fault_count else {}
    strata_in_flight = {i: np.zeros(len(plan.probabilities), dtype=np.int64) for i, plan in plans.items()}
    for i, plan in plans.items():
        if totals[i].fault_count is None:   # a task with no rows yet
            totals[i].fault_count = FaultCountStats.empty(plan.kmin, plan.probabilities, plan.below,
                                                          plan.tail, plan.exact_zero)
    in_flight = defaultdict(int)          # strong_id -> shots submitted but not finished
    run_seconds = defaultdict(float)      # this run's measured time per task, for batch sizing
    run_shots = defaultdict(int)

    def remaining_shots(i: str) -> int:
        return max_shots - totals[i].shots - in_flight[i]

    def next_batch(i: str) -> int:
        """Size of the next batch of task i, or 0 if it should get no more batches right now."""
        s = totals[i]
        left = remaining_shots(i)
        errors = _counted_errors(s)
        if left <= 0 or (max_errors is not None and errors >= max_errors):
            return 0
        if run_seconds[i] > 0:
            n = int(run_shots[i] / run_seconds[i] * target_batch_seconds)
        else:
            n = start_batch_shots
        
        if max_errors is not None and errors > 0:
            shots_per_error = s.shots / errors
            expected_left = max_errors - errors - in_flight[i] / shots_per_error
            if expected_left <= 0:
                return 0                  # enough errors are probably already on their way
            n = min(n, int(expected_left * shots_per_error))
        if by_fault_count and run_shots[i] == 0 and in_flight[i] == 0:
            # A task's first fault-count batch of this run covers every stratum with
            # start_batch_shots shots, whatever the caps; later batches obey them.
            smallest = start_batch_shots * max(1, sampling.num_strata(plans[i]))
            return max(1, min(max(n, smallest), left))
        return max(1, min(max(n, start_batch_shots), max_batch_shots, left))

    def fault_count_counts(i: str) -> FaultCountStats:
        """Task i's counts so far on its plan's window, with the shots in flight."""
        plan = plans[i]
        have = plan if totals[i].fault_count is None else totals[i].fault_count + plan
        at = slice(plan.kmin - have.kmin, plan.kmax - have.kmin + 1)
        return FaultCountStats(plan.kmin, plan.probabilities, have.shots[at] + strata_in_flight[i],
                               have.errors[at], have.discards[at], plan.below, plan.tail, plan.exact_zero)

    def submit(i: str, n: int) -> int:
        """Submits a batch of about n shots of task i and returns its size (0 if none is left)."""
        if not by_fault_count:
            pending[executor.submit(run_batch, i, n)] = (i, n, None)
            return n
        split = sampling.split(fault_count_counts(i), n)
        n = int(split.sum())
        if n == 0:
            return 0
        strata_in_flight[i] += split
        kmin = plans[i].kmin
        strata = [(kmin + int(j), int(split[j])) for j in np.flatnonzero(split)]
        pending[executor.submit(run_fault_count_batch, i, strata)] = (i, n, split)
        return n

    cache_dir = Path(decoder_cache_dir) if decoder_cache_dir is not None else None
    # Inline, the first batch of each task fills the cache itself.
    to_warm = _missing_cache_entries(by_id, custom_decoders, cache_dir) if cache_dir and num_workers else []

    # A task with T gates sends its decoder model along, built once here (see decoder_model).
    payloads = {i: _worker_task(i, t, custom_decoders) for i, t in by_id.items()}
    if num_workers == 0:
        executor: Executor = _InlineExecutor(WorkerState(payloads, custom_decoders, cache_dir))
        max_pending = 1
    else:
        executor = ProcessPoolExecutor(max_workers=num_workers,
                                       mp_context=multiprocessing.get_context("spawn"),
                                       initializer=init_worker,
                                       initargs=(payloads, custom_decoders, cache_dir))
        max_pending = 2 * num_workers     # keep every worker busy while results come back

    writer = StatsWriter(Path(save_resume_filepath)) if save_resume_filepath is not None else _NullWriter()
    pending: dict[Future, tuple[str, int, np.ndarray | None]] = {}
    last_print = 0.0
    exhausted: set[str] = set()            # fault-count tasks whose split has nothing left to give

    def fill() -> None:
        while len(pending) < max_pending:
            candidates = [(totals[i].shots + in_flight[i], i) for i in by_id if i not in exhausted]
            candidates = [(c, i) for c, i in sorted(candidates) if next_batch(i) > 0]
            if not candidates:
                return
            i = candidates[0][1]          # least-sampled task first
            n = submit(i, next_batch(i))
            if n == 0:
                exhausted.add(i)
                continue
            in_flight[i] += n

    try:
        with writer:
            # Compile each missing cache entry once, spread over the workers, before any batch
            # asks for it; otherwise every worker would compile it at the same moment.
            for future in [executor.submit(warm_decoder_cache, i) for i in to_warm]:
                future.result()
            fill()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    i, n, split = pending.pop(future)
                    in_flight[i] -= n
                    result = future.result()
                    batch = result[1]
                    if split is not None:
                        strata_in_flight[i] -= split
                        batch.fault_count = _per_k_counts(plans[i], result[2])
                    totals[i] = totals[i] + batch
                    run_shots[i] += batch.shots
                    run_seconds[i] += batch.seconds
                    writer.write(TaskStats(i, by_id[i].decoder, by_id[i].json_metadata,
                                           batch.shots, batch.errors, batch.discards, batch.seconds,
                                           settings[i], batch.sparse_path_shots, no_effect[i],
                                           batch.fault_count))
                if print_progress and time.monotonic() - last_print > 1.0:
                    last_print = time.monotonic()
                    _print_progress(totals, max_shots, max_errors, exhausted)
                fill()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    if print_progress:
        _print_progress(totals, max_shots, max_errors, exhausted)
    return list(totals.values())


def _per_k_counts(plan: FaultCountStats, per_k: list[tuple[int, int, int, int]]) -> FaultCountStats:
    """The (k, shots, errors, discards) of a fault-count batch as counts on the plan's window."""
    counts = FaultCountStats.empty(plan.kmin, plan.probabilities, plan.below, plan.tail, plan.exact_zero)
    for k, shots, errors, discards in per_k:
        j = k - plan.kmin
        counts.shots[j] += shots
        counts.errors[j] += errors
        counts.discards[j] += discards
    return counts


def _check_decoders(tasks: Iterable[Task], custom_decoders: dict[str, Any], pickled: bool) -> None:
    """Fails fast, in this process, on a decoder name that cannot be resolved or sent to workers."""
    for name in sorted({t.decoder for t in tasks}):
        if name in custom_decoders:
            if not hasattr(custom_decoders[name], "compile_decoder_for_dem"):
                raise TypeError(f"custom decoder {name!r} has no compile_decoder_for_dem method")
            if pickled:
                try:
                    pickle.dumps(custom_decoders[name])
                except Exception as e:
                    raise TypeError(f"custom decoder {name!r} cannot be pickled to send to the "
                                    f"workers ({e}); use num_workers=0, or define it at module "
                                    f"level") from None
        else:
            from shepherd.decoder import Decoder
            Decoder.lookup(name)          # raises KeyError with the available names


def _worker_task(strong_id: str, t: Task, custom_decoders: dict[str, Any]) -> WorkerTask:
    """
    What a worker needs of a task. A task with T gates sends its decoder model along, built once
    here (see decoder_model). A task with correction "r2b" or "optimal" also sends the operator
    model of its circuit, and its decoder is compiled on that model's first-order lines, which
    are the lines its hypotheses are read from.
    """
    decoder = _decoder_or_class(t.decoder, custom_decoders)
    if t.correction in LOOP_CORRECTIONS:
        op = t.operator_model()
        lines = op.model.to_generator_lines(approximate=True) if getattr(decoder, "reads_mechanisms", True) else None
        return WorkerTask(strong_id, t.dimension, t.dem(), t.decoder, t.postselection, lines, t.correction, op)
    return WorkerTask(strong_id, t.dimension, t.dem(), t.decoder, t.postselection, decoder_model(t.dem(), decoder),
                      t.correction)


def _check_t_gate_tasks(tasks: Iterable[Task], custom_decoders: dict[str, Any], by_fault_count: bool) -> None:
    """
    Fails fast, before anything is sampled or built, on what a task with T gates cannot do.

    Its exact sampler (`sdim.magic`) draws no shots of a fixed fault count, so fault-count
    sampling is refused for it. A decoder that `needs_fired`, such as "genie", gets the fired
    mechanisms of `sdim.magic.MagicSampler` (`sample(return_fired=True)`). A task with a
    correction other than "first_order" is refused for a decoder that says `names_lines = False`
    (every registered decoder but "union_find", "pymatching" and "genie", which takes the faults
    that fired); a custom decoder that does not say is refused by the worker if its compiled
    decoder has no `decode_shots_with_lines`. A task with correction "r2b" or "optimal" builds its
    operator model here, so that a circuit where "r2b" is not defined is refused before anything
    is sampled.
    """
    for t in tasks:
        if not is_magic_model(t.dem()):
            continue
        where = f"the task with decoder {t.decoder!r} and metadata {t.json_metadata!r} is sampled by sdim.magic"
        if by_fault_count:
            raise ValueError(f"sampling='fault_count' is not supported for a circuit with T gates: "
                             f"{where}, which draws no shots of a fixed fault count; use sampling='direct'")
        decoder = _decoder_or_class(t.decoder, custom_decoders)
        if (t.correction != "first_order" and not getattr(decoder, "needs_fired", False)
                and getattr(decoder, "names_lines", None) is False):
            raise ValueError(f"decoder {t.decoder!r} does not name the lines of its correction "
                             f"(names_lines = False), which correction={t.correction!r} reads: use 'union_find', "
                             f"'pymatching' or 'genie'")
        if t.correction in LOOP_CORRECTIONS:
            t.operator_model()


def _resolved_settings(by_id: dict[str, Task], custom_decoders: dict[str, Any]) -> dict[str, dict | None]:
    """
    For each task, its decoder's settings as they resolve for the task's model
    (`Decoder.resolved_params`), or None for a decoder without settings or without that method.
    A task with correction="exact" also records {"correction": "exact"}, so its rows say how
    they were decoded (its id differs from the first-order task's as well).
    """
    from shepherd.decoder import Decoder
    decoders: dict[str, Any] = {}
    out: dict[str, dict | None] = {}
    for i, t in by_id.items():
        if t.decoder not in decoders:
            decoders[t.decoder] = (custom_decoders[t.decoder] if t.decoder in custom_decoders
                                   else Decoder.lookup(t.decoder)())
        decoder = decoders[t.decoder]
        resolve = getattr(decoder, "resolved_params", None)
        if not callable(resolve):
            out[i] = None
        else:
            # The default reads no model, so the decoder model of a task with T gates is not built for it.
            reads_model = getattr(type(decoder), "resolved_params", None) is not Decoder.resolved_params
            out[i] = resolve(decoder_model(t.dem(), decoder) if reads_model else t.dem()) or None
        if t.correction != "first_order":
            out[i] = {**(out[i] or {}), "correction": t.correction}
    return out


def _decoder_or_class(name: str, custom_decoders: dict[str, Any]) -> Any:
    """The custom decoder called `name`, or the registered Decoder class (enough for its ClassVars)."""
    if name in custom_decoders:
        return custom_decoders[name]
    from shepherd.decoder import Decoder
    return Decoder.lookup(name)


def _missing_cache_entries(by_id: dict[str, Task], custom_decoders: dict[str, Any],
                           cache_dir: Path) -> list[str]:
    """One task id for each decoder cache entry the tasks need but the cache lacks."""
    from shepherd.decoder import Decoder
    decoders: dict[str, Any] = {}
    missing: dict[str, str] = {}             # cache key -> a task that needs it
    for i, t in by_id.items():
        if t.decoder not in decoders:
            decoders[t.decoder] = (custom_decoders[t.decoder] if t.decoder in custom_decoders
                                   else Decoder.lookup(t.decoder)())
        decoder = decoders[t.decoder]
        if not decoder_cache.is_cacheable(decoder):
            continue
        key = decoder_cache.cache_key(decoder, decoder_model(t.dem(), decoder))
        if key not in missing and not decoder_cache.has_entry(cache_dir, decoder, key):
            missing[key] = i
    return list(missing.values())


def _counted_errors(s: TaskStats) -> float:
    """
    The errors `max_errors` counts: the errors of a direct task, and the effective errors
    (`TaskStats.effective_counts`) of a fault-count task, about 1 / (relative standard error)**2
    of its stratified estimate.
    """
    return s.effective_counts()[1] if s.fault_count is not None else s.errors


def _print_progress(totals: dict[str, TaskStats], max_shots: int, max_errors: int | None,
                    exhausted: set[str] = frozenset()) -> None:
    finished = sum(1 for i, s in totals.items()
                   if s.shots >= max_shots or i in exhausted
                   or (max_errors is not None and _counted_errors(s) >= max_errors))
    shots = sum(s.shots for s in totals.values())
    errors = sum(s.errors for s in totals.values())
    print(f"[shepherd] {finished}/{len(totals)} tasks done, {shots} shots, {errors} errors",
          file=sys.stderr, flush=True)


# In the package, `shepherd.collect` is the function (see shepherd/__init__.py). Code that means this
# module by that name still finds its public names.
collect.collect = collect
collect.FaultCountSampling = FaultCountSampling
