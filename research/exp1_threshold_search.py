"""Experiment 1: find a slot above a similarity threshold, three families of method.

The ``write`` rule needs "a slot with the same label whose similarity beats
a threshold"; ``lookup`` can be phrased the same way.  With M of N slots
marked, classical random probing needs N/M expected queries, a scan N/M as
well (random order) with worst case N; BBHT needs O(sqrt(N/M)).

Methods (all charged through the same ``CountingOracle``):
  binary (classical)  scan, random_probe
  ours (search)       bbht            returns a marked index
  partner (counting)  iqae_exists     IQAE stopped as soon as the interval says "M >= 1"
                      iqae_count      IQAE run to +-0.5 slots, i.e. the exact M
                      Both are the IQAE of amplitude_estimation/sample.ipynb on
                      ideal-device statistics, 32 shots per round, alpha 0.05.
                      IQAE returns a count, never an index, so "success" means
                      the right decision / the right count.

Two problem sources:
  synthetic  random values, M marked slots planted (controls N and M exactly)
  real       similarity rows of MNIST queries to the trained memory, slots
             subsampled to N, threshold = the (M+1)-th largest similarity so
             exactly M slots are marked

Writes exp1_threshold.csv with mean / p95 queries and success per cell; for
the IQAE rows ``mean_queries_2k1`` is the notebook's own (2k+1)-per-shot count.

    python research/exp1_threshold_search.py [--trials 200]
"""

import argparse
import csv

import numpy as np

from common import out_path, real_similarity_rows, subsample_slots
from qmem import (CountingOracle, bbht_search, iqae_count, iqae_exists, linear_scan_threshold,
                  random_probe_threshold)

NS = (64, 256, 1024, 4096)
MS = (1, 2, 4, 16, 64)
METHODS = ("scan", "random_probe", "bbht", "iqae_exists", "iqae_count")
SHOTS = 32


def instance(source: str, n: int, m: int, rng: np.random.Generator,
             rows: np.ndarray | None) -> tuple[np.ndarray, float]:
    if source == "synthetic":
        values = rng.random(n)
        values[rng.choice(n, m, replace=False)] += 1.0
        return values, 1.0
    row = rows[rng.integers(rows.shape[0])]
    top = np.argsort(-row)[:m]
    values = subsample_slots(row, n, rng, keep=top)
    threshold = float(np.sort(values)[-m - 1]) if m < n else -np.inf
    return values, threshold


def run(method: str, oracle: CountingOracle, threshold: float, m: int,
        rng: np.random.Generator) -> tuple[bool, int]:
    """Run one method; return (success, queries in the notebook's 2k+1 convention or 0)."""
    values = oracle.values
    if method == "bbht":
        i = bbht_search(oracle, threshold, rng)
        return i is not None and values[i] > threshold, 0
    if method == "random_probe":
        i = random_probe_threshold(oracle, threshold, rng, max_queries=20 * oracle.n)
        return i is not None and values[i] > threshold, 0
    if method == "scan":
        i = linear_scan_threshold(oracle, threshold, rng)
        return i is not None and values[i] > threshold, 0
    if method == "iqae_exists":
        answer, res = iqae_exists(oracle, threshold, rng, shots=SHOTS)
        return answer is True, res.queries_2k1
    res = iqae_count(oracle, threshold, rng, shots=SHOTS)
    return res.decided and abs(res.a * oracle.n - m) <= 0.5 + 1e-6, res.queries_2k1


def main(trials: int) -> None:
    rng = np.random.default_rng(0)
    rows, _ = real_similarity_rows()
    out = out_path("exp1_threshold.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "N", "M", "method", "mean_queries", "p95_queries", "success",
                    "sqrt_N_over_M", "mean_queries_2k1"])
        for source in ("synthetic", "real"):
            for n in NS:
                for m in MS:
                    if m >= n:
                        continue
                    queries = {k: [] for k in METHODS}
                    q2k1 = {k: [] for k in METHODS}
                    ok = {k: 0 for k in METHODS}
                    for _ in range(trials):
                        values, threshold = instance(source, n, m, rng, rows)
                        for method in METHODS:
                            oracle = CountingOracle(values)
                            hit, alt = run(method, oracle, threshold, m, rng)
                            queries[method].append(oracle.queries)
                            q2k1[method].append(alt)
                            ok[method] += int(hit)
                    for method in METHODS:
                        qs = queries[method]
                        w.writerow([source, n, m, method, f"{np.mean(qs):.2f}",
                                    f"{np.percentile(qs, 95):.1f}", f"{ok[method] / trials:.3f}",
                                    f"{np.sqrt(n / m):.2f}",
                                    f"{np.mean(q2k1[method]):.2f}" if method.startswith("iqae") else ""])
                    print(f"{source:9s} N={n:5d} M={m:3d}  probe {np.mean(queries['random_probe']):8.1f}"
                          f"  bbht {np.mean(queries['bbht']):7.1f}"
                          f"  iqae_exists {np.mean(queries['iqae_exists']):9.1f}"
                          f"  iqae_count {np.mean(queries['iqae_count']):10.1f}"
                          f"  sqrt(N/M)={np.sqrt(n / m):6.1f}")
    print(f"-> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    main(parser.parse_args().trials)
