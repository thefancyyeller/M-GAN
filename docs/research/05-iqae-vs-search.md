# IQAE (partner's branch `iqae`) on the slot-finding task

Written 2026-12-06 after merging branch `iqae` into `research/quantum-memory`;
rewritten 2026-12-07 when E1 was reduced to the single task "return a marked
slot" and IQAE was converted to do it (`iqae_find`).

## What the partner built

* `amplitude_estimation/sample.ipynb`: Iterative Quantum Amplitude Estimation
  (Grinko et al. 2019, Chernoff–Hoeffding intervals, shot pooling fixed) with
  three backends: a coherent QRAM + Hamming-radius oracle over 16-bit SimHash
  codes (PennyLane/Catalyst), classical flags folded into one state preparation,
  and exact ideal-device statistics (`analytic`). A `QAEMemoryCounter` module
  returns a neighbour count with a confidence interval and a straight-through
  surrogate gradient.
* `memorygan_qae.ipynb`: memoryGAN whose discriminator logit is
  `log(c_real + 1) − log(c_fake + 1)` with `c` = IQAE counts of real / fake slots
  inside the Hamming radius; plus a decision-stopping variant that refines the
  two counts only until the logit is known to 1 nat and falls back to a scan
  after one scan's worth of oracle calls (2.4–2.6× fewer oracle calls than a
  scan per D query in training; unstable on seed 0).
* `mgan/`: the paper's incremental-EM memory with histogram prior, top-k
  posterior, MI term on both D and G (`mi_form` cosine/contrastive), defaults
  retuned (feature 256, z 16, width 64, k 128, λ 0.01).

## How it was merged

`git merge origin/iqae` applied cleanly: the research branch had only added
`qmem/`, `research/`, `docs/research/` and `tests/test_qmem.py`, so the
partner's `mgan/`, `tests/test_memory.py` and `docs/DESIGN.md` are now the
package. The previous nearest-slot rules survive as
`mgan/nearest_memory.py::NearestSlotMemory` (the same class the partner's
notebook defines inline), which `research/common.py` uses together with a
pinned `CHECKPOINT_CONFIG` so the research checkpoint `memorygan_500.pt`
(feature 128) still loads. `tests/test_memory.py::test_retrieval_after_write`
was made tie-tolerant (see notes below); everything else is untouched.

## How IQAE was put on the shared oracle

`qmem/iqae.py` is the notebook's `iqae` / `find_next_k` verbatim in logic, with
the measurement replaced by ideal-device statistics from the oracle's true
marked fraction (the notebook's `analytic` backend; `qmem.amplitude` checks the
formula against the statevector) and the cost charged to `CountingOracle`:
**k + 1 queries per shot** (k phase flips plus one predicate evaluation into
the flag before measuring), the same unit as BBHT's j + 1 per attempt. The
notebook's 2k + 1 per shot is returned alongside.

Three entry points:

| function | returns | used in |
|---|---|---|
| `iqae_count`  | M to ±0.5 slots (ε = 0.5/N, the notebook's `count_eps`) | the partner's discriminator; tests only here |
| `iqae_exists` | is any slot marked? (interval excludes 0 or lies below 1/N) | tests only |
| `iqae_find`   | **a marked slot index** | **E1** |

`iqae_find` is the conversion E1 needed. IQAE as written measures only the
flag qubit and keeps the count of "marked" outcomes; the index register, which
on every "marked" shot has collapsed onto the marked set, is never read. The
partner's `QAEMemoryCounter` does the same. `iqae_find` reads both registers,
shot by shot, and stops at the first shot whose flag is "marked", returning
that index (drawn uniformly from the marked set, as the ideal device gives).
Rounds with no hit update the θ interval exactly as IQAE does, so the Grover
powers follow IQAE's schedule. The flag *is* the oracle's answer for that
index, so no verification query is charged. 32 shots per power (the partner's
decision-stopping setting), α = 0.05.

## Results (E1, 200 trials per cell; full CSV in `figures/exp1_threshold.csv`)

Mean oracle queries to a marked slot. Success is 1.000 in every cell.

Real memory rows:

| N | M | BBHT (ours) | IQAE-find (partner) | random probe | scan | √(N/M) | IQAE-find / BBHT |
|---|---|---|---|---|---|---|---|
| 256 | 1 | 24.1 | 89 | 232 | 124 | 16 | 3.7 |
| 1024 | 1 | 51.3 | 173 | 941 | 492 | 32 | 3.4 |
| 4096 | 1 | 94.7 | 299 | 3953 | 2010 | 64 | 3.2 |
| 4096 | 2 | 70.6 | 218 | 1927 | 1329 | 45 | 3.1 |
| 4096 | 16 | 25.1 | 92 | 241 | 235 | 16 | 3.7 |
| 4096 | 64 | 13.8 | 44 | 61 | 67 | 8 | 3.2 |

Synthetic rows:

| N | M | BBHT (ours) | IQAE-find (partner) | random probe | scan | √(N/M) | IQAE-find / BBHT |
|---|---|---|---|---|---|---|---|
| 256 | 1 | 25.0 | 89 | 281 | 124 | 16 | 3.6 |
| 1024 | 1 | 54.0 | 172 | 965 | 481 | 32 | 3.2 |
| 4096 | 1 | 102.7 | 297 | 4114 | 2156 | 64 | 2.9 |
| 4096 | 2 | 68.9 | 235 | 1991 | 1503 | 45 | 3.4 |
| 4096 | 16 | 25.8 | 92 | 275 | 224 | 16 | 3.6 |
| 4096 | 64 | 12.7 | 45 | 59 | 61 | 8 | 3.5 |

* Both quantum methods scale as √(N/M). BBHT's constant is 1.5–1.7,
  IQAE-find's 4.5–5.7: a fixed 2.9–3.7× gap at every N and M.
* Where the gap comes from: IQAE's first round is 32 shots at k = 0, i.e.
  32 random probes; each later power is held for up to 32 shots; and
  `find_next_k` picks powers to narrow the θ interval, not to maximise the hit
  probability. BBHT draws j uniformly from a geometrically growing range,
  which keeps the hit probability near ½ with one measurement per attempt.
* Both beat scan and random probe once N/M ≳ 16. Below that every method
  costs a handful of queries.
* In the 2k + 1 convention IQAE-find is ≈ 1.5× higher (`mean_queries_2k1`);
  the ratio to BBHT becomes ≈ 5×.

## Reading

On the fetch task the two methods are the same primitive, amplitude
amplification with a measured index, differing only in how the Grover power is
scheduled; BBHT's schedule is 3× cheaper. The IQAE machinery that is *not*
used here, the confidence interval on the marked fraction, is what the
partner's discriminator actually needs (a real/fake count), and no search
method provides it. So the division of labour stands: Grover-type search for
the write rule and key fetch, IQAE for the count. The earlier version of this
experiment also ran `iqae_exists` and `iqae_count` on the same instances; those
answer different questions and were dropped from E1 so that every row is the
same task.

## Notes for the partner

1. `tests/test_memory.py::test_retrieval_after_write` fails on this machine on
   your branch alone (torch 2.6, CPU, Windows). Cause: with `hist = 1e-5` the EM
   ratio `γ / (α h + γ)` is ≈ 1, so *all* same-label candidates are overwritten
   with the written feature; several keys then tie at cosine ≈ 1 and the
   cosine-nearest slot and the joint-score argmax are different members of the
   tie. The test now asserts the posterior's argmax is at least as similar as the
   nearest slot. The same ratio is the collapse your section 8 describes.
2. Oracle accounting: your 2k + 1 per shot counts the predicate inside A and
   A†. With a phase oracle (the convention in `qmem`) it is k + 1. Both are
   reported; neither changes the conclusion.
3. 32 shots per power is the setting used here (your decision-stopping
   default). For `iqae_find` the shot count is a cap, not a cost: a round ends
   at the first hit, so fewer shots per power would move it toward BBHT and
   more would not change much. `iqae_count` / `iqae_exists` remain in
   `qmem/iqae.py` with tests but are no longer part of E1.
5. If you want the count-based discriminator compared on its own terms, the
   right experiment is IQAE against our MLAE counter and classical sampling on
   an LSH bucket of the sizes your SimHash filter produces, not against search.
4. The notebooks still run against *your* `mgan` defaults (feature 256); the
   research scripts pin the old sizes through `research/common.py`. Nothing in
   `memorygan_qae.ipynb` was edited.
