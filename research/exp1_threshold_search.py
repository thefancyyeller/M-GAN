"""Experiment 1: find a slot above a similarity threshold.

The ``write`` rule needs "a slot with the same label whose similarity beats
a threshold"; ``lookup`` can be phrased the same way.  With M of N slots
marked, classical random probing needs N/M expected queries, a scan N/(M+1)
in expectation with worst case N; Grover-type search needs O(sqrt(N/M)).

One task for every method: return the index of a marked slot.  Success is
"the returned index is marked"; the cost is oracle queries charged through
the same ``CountingOracle`` (one predicate evaluation or one phase flip each).
None of the methods is told M.

  binary (classical)  scan          read slots in random order, stop at the first hit
                      random_probe  probe uniformly at random, stop at the first hit
  ours                bbht          Boyer-Brassard-Hoyer-Tapp: Grover with the iteration
                                    count grown geometrically, one verification query
                                    per measurement
  partner's           iqae_find     the IQAE of amplitude_estimation/sample.ipynb with
                                    the index register read out: Grover powers on IQAE's
                                    schedule, 32 shots per power, stop at the first shot
                                    whose flag reads "marked" and return its index.
                                    k + 1 queries per shot.

Two problem sources:
  synthetic  random values, M marked slots planted (controls N and M exactly)
  real       similarity rows of MNIST queries to the trained memory, slots
             subsampled to N, threshold = the (M+1)-th largest similarity so
             exactly M slots are marked

Writes exp1_threshold.csv: source, N, M, method, iterations (mean oracle
queries over the trials).  Every run must return a marked slot; the script
asserts this rather than reporting a success rate.

    python research/exp1_threshold_search.py [--trials 200]
"""

import argparse
import csv

import numpy as np

from common import out_path, real_similarity_rows, subsample_slots
from qmem import (CountingOracle, bbht_search, iqae_find, linear_scan_threshold,
                  random_probe_threshold)

NS = (64, 256, 1024, 4096)
MS = (1, 2, 4, 16, 64)
METHODS = ("scan", "random_probe", "bbht", "iqae_find")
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
    """Run one method; return (returned slot is marked, queries in the notebook's 2k+1 convention or 0)."""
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
    i, res = iqae_find(oracle, threshold, rng, shots=SHOTS)
    return i is not None and values[i] > threshold, res.queries_2k1


def main(trials: int) -> None:
    rng = np.random.default_rng(0)
    rows, _ = real_similarity_rows()
    out = out_path("exp1_threshold.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "N", "M", "method", "iterations"])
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
                        assert ok[method] == trials, (source, n, m, method, ok[method])   # every run must find a slot
                        w.writerow([source, n, m, method, f"{np.mean(queries[method]):.2f}"])
                    print(f"{source:9s} N={n:5d} M={m:3d}  scan {np.mean(queries['scan']):8.1f}"
                          f"  probe {np.mean(queries['random_probe']):8.1f}"
                          f"  bbht {np.mean(queries['bbht']):7.1f}"
                          f"  iqae_find {np.mean(queries['iqae_find']):8.1f}"
                          f"  sqrt(N/M)={np.sqrt(n / m):6.1f}")
    print(f"-> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    main(parser.parse_args().trials)
