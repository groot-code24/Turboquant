"""
FAISS-compatible adapter for TurboQuantIndex.

Provides drop-in replacements for:
    faiss.IndexFlatIP(d)  → TurboFlatIP(d, bits=4)
    faiss.IndexPQ(d, M, b) → TurboPQ(d, bits=b)
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from .index import TurboQuantIndex


class TurboFlatIP(TurboQuantIndex):
    """Drop-in for faiss.IndexFlatIP — compressed inner product index."""

    def __init__(self, d: int, bits: int = 4, **kwargs):
        super().__init__(d=d, bits=bits, algo="prod", **kwargs)

    @property
    def ntotal(self) -> int:
        return self._N

    def train(self, vectors: np.ndarray) -> None:
        """No-op: TurboQuant requires no training."""
        pass

    def reset(self) -> None:
        """Clear all stored vectors."""
        self._key_codes = None
        self._key_norms = None
        self._qjl_bits = None
        self._qjl_norms = None
        self._N = 0


class TurboPQ(TurboQuantIndex):
    """Drop-in for faiss.IndexPQ."""

    def __init__(self, d: int, M: int = 8, bits: int = 4, **kwargs):
        # M (number of subquantizers) is ignored — TurboQuant is not PQ
        # We use bits directly as bits-per-coordinate
        super().__init__(d=d, bits=bits, algo="prod", **kwargs)
        self.M = M

    @property
    def ntotal(self) -> int:
        return self._N

    def train(self, vectors: np.ndarray) -> None:
        """No-op."""
        pass
