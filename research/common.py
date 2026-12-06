"""Shared helpers for the research scripts: real similarity rows and output paths."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mgan import MemoryGAN, MemoryGANConfig, NearestSlotMemory   # noqa: E402
from mgan.data import images_only, mnist_loader                  # noqa: E402

# The checkpoint predates the merge of the paper's EM memory (branch iqae): it was
# trained with the nearest-slot memory at the repo's original sizes.  Build the
# model the same way so its weights load; the EM memory's ``hist`` buffer is
# absent from the file and is left at its default (strict=False).
CHECKPOINT = Path(r"D:\M-GAN\outputs\memorygan_500.pt")
CHECKPOINT_CONFIG = MemoryGANConfig(feature_dim=128, neighbours=16, kappa=10.0, latent_dim=64,
                                    base_channels=32, mi_form="contrastive", mi_weight=1.0)
OUT_DIR = MemoryGANConfig().output_root / "research"


def out_path(name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name


def real_similarity_rows(n_queries: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Cosine similarities of MNIST test queries to the trained memory.

    Returns ``(sims [Q, N], is_real [N])`` as numpy arrays.  This is the
    actual problem instance a quantum lookup inside the memoryGAN would face.
    """
    torch.manual_seed(seed)
    config = CHECKPOINT_CONFIG
    model = MemoryGAN(config)
    model.discriminator.memory = NearestSlotMemory(config.memory_slots, config.feature_dim,
                                                   config.neighbours, config.kappa)
    missing, unexpected = model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"), strict=False)
    assert not unexpected and all(k.endswith("memory.hist") for k in missing), (missing, unexpected)
    model.eval()
    loader = mnist_loader(config.data_root, n_queries, train=False)
    with torch.no_grad():
        q = model.discriminator.encoder(images_only(next(iter(loader))))
        sims = model.memory.similarity(q).numpy()
    return sims, (model.memory.values == 1.0).numpy()


def subsample_slots(row: np.ndarray, n: int, rng: np.random.Generator,
                    keep: np.ndarray | None = None) -> np.ndarray:
    """Restrict one similarity row to ``n`` random slots (always keeping ``keep``)."""
    if n >= row.shape[0]:
        return row
    keep = np.array([], dtype=int) if keep is None else np.asarray(keep)
    others = np.setdiff1d(np.arange(row.shape[0]), keep)
    chosen = np.concatenate([keep, rng.choice(others, n - keep.size, replace=False)])
    return row[chosen]
