"""
TurboQuantIndex: Near-optimal Approximate Nearest Neighbor Search.

Implements Section 5 of the paper: replacing Product Quantization (PQ)
with TurboQuant for ANN search. Key advantages over PQ/RaBitQ:

1. ZERO training time — no k-means clustering of the database
2. Build time O(N·d) vs PQ's O(N·d·k·iterations)
3. Proven near-optimal inner product estimation (Theorem 2)
4. No codebook overfitting to the database distribution

Compatible with the faiss.IndexFlatIP / IndexPQ interface.

Usage:
    from turboquant.search import TurboQuantIndex

    index = TurboQuantIndex(d=1536, bits=4, algo="prod")
    index.add(database_vectors)          # numpy [N, d]
    I, D = index.search(queries, k=100) # returns (indices, scores)
"""

from __future__ import annotations

import math
import os
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from ..core.quantizer import TurboQuantMSE, TurboQuantProd
from ..core.qjl import unpack_indices


class TurboQuantIndex:
    """
    Compressed vector index for approximate nearest neighbor search.

    The index stores all vectors in compressed TurboQuant format.
    At search time, queries are scored against all vectors using the
    same LUT-based approach as the KV cache attention scoring.

    Args:
        d: Vector dimension.
        bits: Bits per coordinate (2, 3, or 4).
        algo: "mse" or "prod". Use "prod" for unbiased inner products.
        rotation: "wht" or "haar".
        seed: Random seed for rotation.
        device: Torch device.
    """

    def __init__(
        self,
        d: int,
        bits: int = 4,
        algo: str = "prod",
        rotation: str = "wht",
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        self.d = d
        self.bits = bits
        self.algo = algo
        self.rotation = rotation
        self.seed = seed
        self.device = device or torch.device("cpu")

        # Quantizer
        if algo == "prod":
            self._quantizer = TurboQuantProd(d, bits, rotation, seed, self.device)
        else:
            self._quantizer = TurboQuantMSE(d, bits, rotation, seed, self.device)

        # Storage (populated by add())
        self._key_codes: Optional[torch.Tensor] = None   # (N, D*b//8) uint8
        self._key_norms: Optional[torch.Tensor] = None   # (N,) float16
        self._qjl_bits: Optional[torch.Tensor] = None    # (N, d) int8 (prod only)
        self._qjl_norms: Optional[torch.Tensor] = None   # (N,) float16 (prod only)
        self._N = 0

        # Get MSE bits (may differ from bits for prod mode)
        if algo == "prod":
            self._mse_bits = self._quantizer.mse_bits
        else:
            self._mse_bits = bits

        self._centroids = None  # loaded from quantizer

    def add(self, vectors: np.ndarray) -> None:
        """
        Add vectors to the index.

        Build time: O(N·d). No training required.

        Args:
            vectors: Float array of shape (N, d).
        """
        N, d = vectors.shape
        assert d == self.d, f"Expected d={self.d}, got {d}"

        # Process in batches to avoid OOM
        batch_size = 512
        all_codes = []
        all_norms = []
        all_qjl_bits = []
        all_qjl_norms = []

        for start in range(0, N, batch_size):
            batch = torch.from_numpy(
                vectors[start:start + batch_size].astype(np.float32)
            ).to(self.device)

            if self.algo == "prod":
                code = self._quantizer.encode(batch)
                all_codes.append(code.mse_code.codes.cpu())
                all_norms.append(code.mse_code.norms.cpu())
                all_qjl_bits.append(code.qjl_bits.cpu())
                all_qjl_norms.append(code.qjl_norms.cpu())
                if self._centroids is None:
                    self._centroids = code.mse_code.centroids
            else:
                code = self._quantizer.encode(batch)
                all_codes.append(code.codes.cpu())
                all_norms.append(code.norms.cpu())
                if self._centroids is None:
                    self._centroids = code.centroids

        self._key_codes = torch.cat(all_codes, dim=0)  # (N, nb)
        self._key_norms = torch.cat(all_norms, dim=0).float()  # (N,)

        if self.algo == "prod":
            self._qjl_bits = torch.cat(all_qjl_bits, dim=0).float()  # (N, d)
            self._qjl_norms = torch.cat(all_qjl_norms, dim=0).float()  # (N,)

        self._N = N

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Approximate nearest neighbor search.

        For each query, returns top-k indices and scores.
        Search complexity: O(Q·N) with small constant via LUT precomputation.

        Args:
            queries: Query vectors, shape (Q, d) or (d,) for single query.
            k: Number of nearest neighbors to return.

        Returns:
            I: Integer indices, shape (Q, k).
            D: Inner product scores, shape (Q, k).
        """
        if queries.ndim == 1:
            queries = queries[None]
        Q = queries.shape[0]

        q_tensor = torch.from_numpy(queries.astype(np.float32)).to(self.device)
        centroids = torch.from_numpy(self._centroids).float().to(self.device)
        key_codes = self._key_codes.to(self.device)
        key_norms = self._key_norms.to(self.device)

        all_I = np.zeros((Q, k), dtype=np.int64)
        all_D = np.zeros((Q, k), dtype=np.float32)

        for qi in range(Q):
            q = q_tensor[qi]

            # Rotate query (use the quantizer's rotation)
            if self.algo == "prod":
                q_rot = self._quantizer.mse_quantizer._rotation.apply(q)
            else:
                q_rot = self._quantizer._rotation.apply(q)

            # Score all database vectors: score[n] = norm[n] * sum_i(q_rot[i] * centroids[idx_{n,i}])
            indices = unpack_indices(key_codes, self.d, self._mse_bits)  # (N, d)
            centroid_vals = centroids[indices]  # (N, d)
            scores = key_norms * (centroid_vals * q_rot).sum(dim=-1)  # (N,)

            # QJL correction (prod mode)
            if self.algo == "prod" and self._qjl_bits is not None:
                qjl_bits = self._qjl_bits.to(self.device)
                qjl_norms = self._qjl_norms.to(self.device)

                Sq = self._quantizer.qjl_estimator.precompute_query(q)  # (d,)
                dot_qjl = qjl_bits @ Sq  # (N,)
                scores_qjl = math.sqrt(math.pi / 2.0) * qjl_norms * dot_qjl / self.d
                scores = scores + scores_qjl

            # Top-k
            actual_k = min(k, self._N)
            top_scores, top_idx = torch.topk(scores, actual_k)
            all_I[qi, :actual_k] = top_idx.cpu().numpy()
            all_D[qi, :actual_k] = top_scores.cpu().numpy()

        return all_I, all_D

    def save(self, path: str) -> None:
        """Save index to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "d": self.d,
            "bits": self.bits,
            "algo": self.algo,
            "rotation": self.rotation,
            "seed": self.seed,
            "N": self._N,
            "key_codes": self._key_codes,
            "key_norms": self._key_norms,
            "qjl_bits": self._qjl_bits,
            "qjl_norms": self._qjl_norms,
            "centroids": self._centroids,
            "mse_bits": self._mse_bits,
        }
        torch.save(data, path)

    @classmethod
    def load(cls, path: str) -> "TurboQuantIndex":
        """Load index from disk."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        idx = cls(
            d=data["d"],
            bits=data["bits"],
            algo=data["algo"],
            rotation=data["rotation"],
            seed=data["seed"],
        )
        idx._N = data["N"]
        idx._key_codes = data["key_codes"]
        idx._key_norms = data["key_norms"]
        idx._qjl_bits = data["qjl_bits"]
        idx._qjl_norms = data["qjl_norms"]
        idx._centroids = data["centroids"]
        idx._mse_bits = data["mse_bits"]
        return idx

    def __len__(self):
        return self._N

    def __repr__(self):
        return (
            f"TurboQuantIndex(d={self.d}, bits={self.bits}, algo={self.algo!r}, "
            f"N={self._N})"
        )

    @property
    def ntotal(self) -> int:
        """Number of vectors in the index (FAISS-compatible)."""
        return self._N

    def load(self, path: str) -> None:
        """Load index state from disk into this instance."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        self._N = data["N"]
        self._key_codes = data["key_codes"]
        self._key_norms = data["key_norms"]
        self._qjl_bits = data["qjl_bits"]
        self._qjl_norms = data["qjl_norms"]
        self._centroids = data["centroids"]
        self._mse_bits = data["mse_bits"]

    @classmethod
    def load_from_file(cls, path: str) -> "TurboQuantIndex":
        """Create a new TurboQuantIndex loaded from disk (classmethod)."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        idx = cls(d=data["d"], bits=data["bits"], algo=data["algo"],
                  rotation=data["rotation"], seed=data["seed"])
        idx._N = data["N"]
        idx._key_codes = data["key_codes"]
        idx._key_norms = data["key_norms"]
        idx._qjl_bits = data["qjl_bits"]
        idx._qjl_norms = data["qjl_norms"]
        idx._centroids = data["centroids"]
        idx._mse_bits = data["mse_bits"]
        return idx

    def __repr__(self) -> str:
        return (f"TurboQuantIndex(d={self.d}, bits={self.bits}, "
                f"algo={self.algo!r}, N={self._N})")
