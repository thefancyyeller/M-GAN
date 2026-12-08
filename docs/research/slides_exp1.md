# BBHT: Grover Search with an Unknown Number of Solutions

**Boyer, Brassard, Høyer and Tapp (1998), "Tight Bounds on Quantum Searching"**

- Grover's algorithm finds a marked item among N in about (π/4)·√(N/M) iterations, but it needs M, the number of marked items, to pick the iteration count. Too many iterations rotate past the answer.
- In a memory lookup M is unknown: how many slots clear the similarity threshold depends on the query.
- BBHT removes that requirement:
  1. Set m = 1.
  2. Draw j uniformly from {0, …, ⌈m⌉ − 1} and run j Grover iterations.
  3. Measure one slot index and check it with a single oracle query.
  4. If it is not marked, grow m ← min(λ·m, √N) with λ = 6/5 and repeat.
- Expected cost is still O(√(N/M)) with no knowledge of M. In our runs the constant was about 1.6.
- Role in the memory GAN: it replaces the linear scan the Kim et al. (2018) memory performs on every read and write, where every one of the 4096 keys is compared to the query.

---

# Real and Synthetic Problem Instances

**Every method receives the same thing: N slot scores and a threshold. A slot is marked if its score exceeds the threshold. Exactly M slots are marked by construction, and M is never told to the method.**

**Synthetic**
- N scores drawn uniformly from [0, 1); M randomly chosen slots are raised by +1; the threshold is 1.0.
- Full control of N and M with no structure in the scores.
- Purpose: a clean measurement of how each method scales with N and M.

**Real**
- A memory GAN (Kim et al., 2018) is trained for 500 steps on MNIST, producing an encoder and 4096 memory keys.
- 64 MNIST test images are encoded and compared to all 4096 keys by cosine similarity, giving 64 rows of real similarity scores.
- Each trial draws one row, subsamples it to N slots while keeping its top M scores, and sets the threshold to the (M+1)-th largest score so exactly M slots are marked.
- Purpose: the score distribution of a trained memory is far from uniform. Most keys sit near zero similarity and a few sit near one. This checks that the ranking of methods holds on the distribution a real lookup faces.

**Why both:** synthetic isolates the algorithm; real confirms the result survives contact with the model. The two agree to within noise at every N and M.

---

# Experiment 1: Search for Marked Slots

**Task.** Return the index of one marked slot. Cost is the number of oracle queries (one similarity test or one Grover phase flip each), averaged over 200 trials per setting.

**Methods**
- **Scan**: read slots in random order, stop at the first marked one (the memory GAN's own lookup).
- **Random probe**: sample slots uniformly with replacement, stop at the first marked one.
- **BBHT**: Grover search with geometrically grown iteration count.
- **IQAE-find**: Iterative Quantum Amplitude Estimation (Grinko et al., 2021) with the index register read out, stopping at the first shot whose flag reads "marked".

**Settings.** N ∈ {64, 256, 1024, 4096}, M ∈ {1, 2, 4, 16, 64}, real and synthetic instances. Every run of every method returned a marked slot.

**Iterations required, real instances, N = 4096**

| M | BBHT | IQAE-find | Random probe | Scan |
|---|---|---|---|---|
| 1 | 95 | 299 | 3953 | 2010 |
| 4 | 52 | 169 | 1021 | 800 |
| 16 | 25 | 92 | 241 | 235 |
| 64 | 14 | 44 | 61 | 67 |

**Findings**
- BBHT requires the fewest iterations at every N and M. Scan and random probe grow linearly with N; BBHT and IQAE-find grow with √N.
- IQAE-find follows the same curve as BBHT at about three times the cost. It spends 32 shots per Grover power and chooses powers to narrow a confidence interval rather than to hit early.
- Both quantum methods beat the classical baselines once N/M exceeds about 16. When marked slots are plentiful, all four cost a handful of iterations.
- Synthetic instances give the same picture (figures: `fig_exp1_{real,synthetic}_m{1,16}.png`, data: `exp1_marked_slot_search.csv`).
