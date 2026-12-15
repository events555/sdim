"""
Distance and dimension sweep of fault-count sampling.

For a surface code memory experiment of each distance L and dimension q
(circuit-level noise, L rounds) this prints the size of the model, the time
and peak memory of `fault_count_distribution` on a window of six standard
deviations around the mean of K, and of `sample_with_fault_count` at k near
the mean: the first call, which builds the tables for that k, and the time
per shot after it, for choosing the mechanisms alone and for whole shots,
and the time of a call for a single shot.

    python benchmarks/bench_fault_count.py --distances 7 11 21 31 --q 3
    python benchmarks/bench_fault_count.py --distances 7 --q 3 65537 1000003 2147483629

Needs shepherd (`pip install -e ./shepherd`) for the circuits. Building the
circuit dominates the run time at large L and is not part of what is
measured.
"""

import argparse
import math
import time
import tracemalloc

import numpy as np

from sdim.dem import DetectorErrorModel


def build(q, distance, p):
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel

    circuit = NoiseModel.circuit_level(q, p, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(distance, q)))
    return DetectorErrorModel.from_circuit(circuit)


def measured(call, repeats=3):
    """Returns (seconds, peak bytes): the best time of `repeats` calls, then the allocation peak of one more.

    The time is taken without tracemalloc, which slows every allocation.
    """
    seconds = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        seconds = min(seconds, time.perf_counter() - start)
    tracemalloc.start()
    call()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distances", type=int, nargs="+", default=[7, 11, 21])
    parser.add_argument("--q", type=int, nargs="+", default=[3])
    parser.add_argument("--p", type=float, default=0.003)
    parser.add_argument("--shots", type=int, default=1024)
    args = parser.parse_args()
    # Compile the kernels on a small model first.
    warm = build(3, 3, args.p).compile_sampler(seed=0)
    warm.fault_count_distribution(5)
    warm.sample_with_fault_count(1, 300)
    warm.sample_with_fault_count(warm._fault_count.num_counted // 2, 300)
    for q in args.q:
        for distance in args.distances:
            start = time.perf_counter()
            dem = build(q, distance, args.p)
            build_seconds = time.perf_counter() - start
            sampler = dem.compile_sampler(seed=1)
            draws = sampler._fault_count
            probs = np.array([m.probability for m in dem.mechanisms])
            mean = float(probs.sum())
            sigma = math.sqrt(float((probs * (1 - probs)).sum()))
            k = round(mean)
            kmin, kmax = max(0, int(mean - 6 * sigma)), int(mean + 6 * sigma) + 1
            dist, below, above = sampler.fault_count_distribution(kmin, kmax)
            dist_seconds, dist_peak = measured(lambda: sampler.fault_count_distribution(kmin, kmax))
            shots = args.shots
            start = time.perf_counter()
            draws.draw(sampler._arrays, k, 256, fire=False)
            first_seconds = time.perf_counter() - start
            select_seconds, select_peak = measured(lambda: draws.draw(sampler._arrays, k, shots, fire=False))
            shot_seconds, shot_peak = measured(lambda: sampler.sample_with_fault_count(k, shots))
            plain_seconds, _ = measured(lambda: sampler.sample(shots))
            # One-shot calls: choosing alone at k near the mean, and at a fixed small k.
            one_seconds, _ = measured(lambda: [draws.draw(sampler._arrays, k, 1, fire=False) for _ in range(50)])
            small = min(k, 20)
            draws.draw(sampler._arrays, small, 1, fire=False)
            small_seconds, _ = measured(lambda: [draws.draw(sampler._arrays, small, 1, fire=False) for _ in range(50)])
            draws.draw(sampler._arrays, k, 1, fire=False)
            plan = draws._plan
            table = sum(a.nbytes for a in plan.data(plan.branch))
            print(f"q={q} L={distance}: build {build_seconds:.1f} s, mechanisms {len(dem.mechanisms)}, "
                  f"groups {len(draws._counted()[3].n)}, detectors {dem.num_detectors}, mean K {mean:.1f} "
                  f"(sigma {sigma:.1f})")
            print(f"    distribution on {kmin} .. {kmax}: {dist_seconds * 1e3:.1f} ms, peak {dist_peak / 1e6:.2f} MB, "
                  f"mass inside {dist.sum():.9f}, below {below:.2e}, above {above:.2e}")
            print(f"    k = {k}: {plan.branch}, acceptance of rejection {plan.acceptance:.3g}, P_c(K = k) "
                  f"{plan.count_probability:.3g}, first call {first_seconds * 1e3:.1f} ms (tables {table / 1e6:.2f} MB)")
            print(f"    choosing: {select_seconds / shots * 1e6:.1f} us/shot (peak {select_peak / 1e6:.1f} MB for "
                  f"{shots} shots); whole shots: {shot_seconds / shots * 1e6:.1f} us/shot (peak "
                  f"{shot_peak / 1e6:.1f} MB); sample(): {plain_seconds / shots * 1e6:.1f} us/shot")
            print(f"    one-shot choosing call: {one_seconds / 50 * 1e6:.1f} us at k = {k}, "
                  f"{small_seconds / 50 * 1e6:.1f} us at k = {small}")


if __name__ == "__main__":
    main()
