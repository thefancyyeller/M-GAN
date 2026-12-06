"""Minimal memoryGAN baseline (Kim, Kim & Kim, ICLR 2018)."""

from .config import MemoryGANConfig
from .memory import Memory
from .nearest_memory import NearestSlotMemory
from .model import MemoryDiscriminator, MemoryGAN
from .networks import Encoder, Generator

__all__ = ["MemoryGANConfig", "Memory", "NearestSlotMemory", "MemoryDiscriminator", "MemoryGAN", "Encoder", "Generator"]
