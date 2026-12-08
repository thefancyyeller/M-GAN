# M-GAN

A minimal PyTorch baseline of memoryGAN (Kim, Kim & Kim, ICLR 2018), written
to be modified: the memory (`mgan/memory.py`) is the part that will be
swapped for a quantum implementation.  See `docs/DESIGN.md` for the rationale.

Code lives here on C:.  Data and outputs go to `D:\M-GAN\` (set in
`mgan/config.py`).

```
pip install -r requirements.txt
python scripts/smoke_test.py          # build, 3 steps, write a sample grid
python -m pytest tests                # memory contract tests
python scripts/train.py --steps 500   # optional short training run
```

Public API (all in `mgan`):

* `Memory` – keys/values/ages; `similarity`, `lookup`, `read_keys`, `write`
  are the storage primitives to replace; `real_logit`, `slot_posterior`,
  `sample_real_keys` are what the GAN uses.
* `MemoryDiscriminator` – `Encoder` + `Memory`; `forward(x)` gives real/fake
  log-odds, `remember(real, fake)` is the only write path.
* `MemoryGAN` – `train_step(real_images) -> losses`, `generate(n) -> images`.

## Research branch: quantum memory lookups

`qmem/` holds exact amplitude-level simulators (Grover/BBHT, Dürr–Høyer,
k-maxima, amplitude estimation) with a shared query counter; `research/`
holds the experiments; `docs/research/` holds the literature reviews,
`PLAN.md` and `REPORT.md` (the findings).  The Qiskit cross-check uses a
separate venv at `D:\M-GAN\venv-q` (qiskit 2.6.2, qiskit-aer 0.18.4).

### Merged from branch `iqae` (partner)

`mgan/memory.py` is now the paper's incremental-EM memory with histogram
prior (defaults retuned: feature 256, z 16, width 64, k 128, λ 0.01); the
earlier nearest-slot memory is kept as `mgan.NearestSlotMemory`, which the
research scripts use so the checkpoint behind them still loads.
`amplitude_estimation/sample.ipynb` (IQAE with a coherent QRAM Hamming
oracle, PennyLane) and `memorygan_qae.ipynb` (IQAE neighbour-count
discriminator) are the partner's notebooks and are unchanged. `qmem/iqae.py`
is that IQAE on the shared query counter, plus `iqae_find`, the same IQAE
with the index register read out so it returns a marked slot; experiment 1
is one task, "return a marked slot", for scan, random probe, BBHT (ours) and
IQAE-find (partner's) on synthetic and real rows
(`docs/research/05-iqae-vs-search.md`).
