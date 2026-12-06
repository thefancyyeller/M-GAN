"""The nearest-slot memory this repo used before the paper's EM update was merged.

``NearestSlotMemory`` keeps the storage layout and group-B interface of
``Memory`` (including the ``hist`` buffer, so state dicts are interchangeable)
but restores the earlier rules:

* ``write``: merge each feature into its single nearest slot if that slot has
  the same label, otherwise replace the oldest slot;
* ``real_logit``: dense vMF-mixture log-odds over *all* slots, no histogram prior;
* ``slot_posterior``: softmax(kappa * similarity) over all slots;
* ``sample_real_keys``: uniform over real slots.

It is what the checkpoint behind ``research/common.py`` was trained with, and
it is the same class the partner's ``memorygan_qae.ipynb`` defines inline for
its QAE discriminator (the EM update collapses live keys onto one real and
one fake vector, which a neighbour count cannot use; see that notebook's
section 8).  Kept here so both memories stay available from the package.
"""

import torch
import torch.nn.functional as F

from .memory import Memory


class NearestSlotMemory(Memory):
    """``Memory`` with nearest-slot merge/replace writes and no histogram prior."""

    @torch.no_grad()
    def write(self, q: torch.Tensor, is_real: torch.Tensor) -> None:
        """Rows are written one at a time: merge into the nearest same-label slot, else replace the oldest."""
        for query, label in zip(q, is_real.bool()):
            nearest = self.lookup(query[None], k=1)[0][0, 0]
            if self.values[nearest] == float(label):
                merged = self.keys[nearest] + query
                self.keys[nearest] = F.normalize(merged if merged.norm() > 1e-6 else query, dim=0)
                self.ages[nearest] = 0
            else:
                self._replace(self._oldest_slot(), query, label)
        self.ages += 1

    def real_logit(self, q: torch.Tensor) -> torch.Tensor:
        """Dense log p(real | q) - log p(fake | q) of the vMF mixture with a uniform prior."""
        scores = self.kappa * self.similarity(q)
        is_real = (self.values == 1.0)[None]
        return (torch.logsumexp(scores.masked_fill(~is_real, float("-inf")), dim=1)
                - torch.logsumexp(scores.masked_fill(is_real, float("-inf")), dim=1))

    def slot_posterior(self, q: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.kappa * self.similarity(q), dim=1)

    def sample_real_keys(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_slots = (self.values == 1.0).nonzero(as_tuple=True)[0]
        if real_slots.numel() == 0:
            raise RuntimeError("memory has no real slots to sample from")
        indices = real_slots[torch.randint(real_slots.numel(), (n,), device=real_slots.device)]
        return self.read_keys(indices), indices
