# IQAE (partner's branch `iqae`) against the search algorithms

Written 2026-12-06 after merging branch `iqae` into `research/quantum-memory`.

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
the measurement replaced by `Binomial(shots, sin²((2k+1)θ))` from the oracle's
true marked fraction (the notebook's `analytic` backend; `qmem.amplitude`
checks the formula against the statevector) and the cost charged to
`CountingOracle`: **k + 1 queries per shot** (k phase flips plus one predicate
evaluation into the flag before measuring), the same unit as BBHT. The
notebook's 2k + 1 per shot is returned alongside. Two stopping rules:

| method | stops when | answers |
|---|---|---|
| `iqae_exists` | interval excludes a = 0 (or lies below 1/N) | is any slot marked? |
| `iqae_count`  | interval width ≤ 1 slot (ε = 0.5/N, the notebook's `count_eps`) | how many? |

Both use 32 shots per round (the partner's decision-stopping setting; the
notebook's precision runs use 1024, which multiplies every number below by 32)
and α = 0.05.

## Results (E1, 200 trials per cell; full CSV in `figures/exp1_threshold.csv`)

Real memory rows:

| N | M | BBHT (ours) | IQAE, decides M ≥ 1 | IQAE, exact count | random probe | scan | √(N/M) |
|---|---|---|---|---|---|---|---|
| 256 | 1 | 25.9 | 544 | 1180 | 227 | 125 | 16 |
| 1024 | 1 | 52.4 | 904 | 2635 | 950 | 470 | 32 |
| 4096 | 1 | 94.1 | 1483 | 4943 | 4198 | 2038 | 64 |
| 4096 | 2 | 68.9 | 1217 | 6002 | 1970 | 1395 | 45 |
| 4096 | 16 | 26.5 | 560 | 18160 | 222 | 236 | 16 |

Synthetic rows:

| N | M | BBHT (ours) | IQAE, decides M ≥ 1 | IQAE, exact count | random probe | scan | √(N/M) |
|---|---|---|---|---|---|---|---|
| 256 | 1 | 25.4 | 528 | 1199 | 241 | 124 | 16 |
| 1024 | 1 | 53.4 | 922 | 2677 | 1012 | 538 | 32 |
| 4096 | 1 | 101.7 | 1479 | 5020 | 3895 | 1971 | 64 |
| 4096 | 2 | 67.6 | 1216 | 6106 | 1963 | 1354 | 45 |
| 4096 | 16 | 26.0 | 562 | 17707 | 238 | 222 | 16 |

* `iqae_exists` scales as √(N/M) with constant ≈ 23 (M = 1) to 35 (M = 16)
  at N = 4096, against 1.6 for BBHT: 16–21× more queries. The gap is the
  32 shots per Grover power plus the confidence-interval stop; BBHT stops on a
  single verified measurement.
* `iqae_count` costs 1.2·N (M = 1) to 8.4·N (M = 64): more than a classical
  scan at every N and M, and increasing in M.
* Success is 1.000 everywhere except one cell at 0.995, consistent with α.
* In the 2k + 1 convention all IQAE costs are ≈ 1.9× higher.

## Reading

The memory's fetch steps (`write`'s same-label neighbour, `lookup`) want an
*index*; amplitude amplification with a verified measurement (BBHT, Dürr–Høyer)
is the right primitive and IQAE cannot return one. The partner's discriminator
wants a *count*, which search algorithms cannot return, so IQAE is the right
primitive there, and its cost question is the one the notebook already asks
(shots × (2k + 1) per round against a 4096-slot scan). The two efforts are
complementary: a quantum memoryGAN would use Grover-type search for the write
rule and key fetch, and IQAE (or classical sampling, which the notebook also
measures) for the real/fake count.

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
3. 32 vs 1024 shots is a 32× factor on every IQAE cost; the decision-stopping
   setting (32) is the one worth comparing against search.
4. The notebooks still run against *your* `mgan` defaults (feature 256); the
   research scripts pin the old sizes through `research/common.py`. Nothing in
   `memorygan_qae.ipynb` was edited.
