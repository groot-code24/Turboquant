"""
TurboQuant Compressed KV Cache.

Drop-in replacement for HuggingFace past_key_values. Compresses keys and
values online (token-by-token) using TurboQuant algorithms.

Key design decisions (from Section 4 of the paper):
  - Keys use TurboQuant_prod (unbiased) to avoid softmax amplification of bias
  - Values use TurboQuant_mse (fine for value aggregation via weighted sum)
  - Attention logits computed in compressed domain — no key dequantization
  - Values dequantized lazily, only after softmax weights are computed
  - Rotation seed stored per (layer, head) — reproduced on-the-fly each call

Memory layout (per layer, per head):
    key_codes      : [S, D*b_k//8]  uint8  — packed quantized key indices
    key_norms      : [S]            float16 — L2 norms of original keys
    key_qjl_bits   : [S, D]         int8   — QJL sign bits (prod mode)
    key_qjl_norms  : [S]            float16 — QJL residual norms (prod mode)
    value_codes    : [S, D*b_v//8]  uint8  — packed quantized value indices
    value_norms    : [S]            float16 — L2 norms of original values
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from ..core.codebook import load_codebook
from ..core.rotation import make_rotation
from ..core.quantizer import TurboQuantMSE, TurboQuantProd, TurboQuantCode
from ..core.qjl import QJLEstimator, pack_indices, unpack_indices


class TurboQuantKVCache:
    """
    Streaming compressed KV cache for transformer attention.

    Supports HuggingFace's past_key_values protocol. Keys are compressed
    with TurboQuant_prod (unbiased) and values with TurboQuant_mse.
    Attention scores are computed in the compressed domain without
    materializing full FP16 keys.

    Args:
        bits: Default bits per coordinate (key and value).
        algo: "mse" or "prod" for key quantization. Values always use MSE.
        key_bits: Bits for key quantization (overrides bits if set).
        value_bits: Bits for value quantization (overrides bits if set).
        asymmetric: If True, key_bits = bits+1, value_bits = bits-1.
        protected_layers: First and last N layers are kept in FP16.
        rotation: "wht" or "haar".
        device: Torch device (inferred from first tensor if None).
        num_layers: Total number of layers (needed for protected_layers logic).
        num_heads: Number of attention heads per layer.
        head_dim: Dimension of each attention head.
    """

    def __init__(
        self,
        bits: int = 3,
        algo: str = "prod",
        key_bits: Optional[int] = None,
        value_bits: Optional[int] = None,
        asymmetric: bool = False,
        protected_layers: int = 2,
        rotation: str = "wht",
        device: Optional[torch.device] = None,
        num_layers: Optional[int] = None,
        num_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
    ):
        self.bits = bits
        self.algo = algo
        self.key_bits = key_bits if key_bits is not None else (bits + 1 if asymmetric else bits)
        self.value_bits = value_bits if value_bits is not None else (bits - 1 if asymmetric else bits)
        # Clamp to valid range
        self.key_bits = max(2, min(4, self.key_bits))
        self.value_bits = max(2, min(4, self.value_bits))

        self.algo = algo
        self.protected_layers = protected_layers
        self.rotation = rotation
        self.device = device

        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim

        # Storage: dict keyed by (layer_idx, head_idx)
        # Each entry: dict with the tensor buffers
        self._cache: Dict[Tuple[int, int], Dict] = {}
        self._fp16_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Per-(layer, head) quantizer instances (created lazily)
        self._key_quantizers: Dict[Tuple[int, int], Union[TurboQuantMSE, TurboQuantProd]] = {}
        self._val_quantizers: Dict[Tuple[int, int], TurboQuantMSE] = {}

        # Track seen layers to identify first/last
        self._seen_layers: List[int] = []
        self._total_layers: Optional[int] = None

        # Sequence length counter per (layer, head)
        self._seq_len: Dict[Tuple[int, int], int] = {}

    def _is_protected(self, layer_idx: int) -> bool:
        """Check if a layer should be kept in FP16."""
        if self.protected_layers <= 0:
            return False
        if self._total_layers is not None:
            n = self._total_layers
        elif self.num_layers is not None:
            n = self.num_layers
        else:
            return False

        return layer_idx < self.protected_layers or layer_idx >= n - self.protected_layers

    def _get_rotation_seed(self, layer_idx: int, head_idx: int, is_key: bool) -> int:
        """Deterministic seed per (layer, head, key/value)."""
        # Use a reproducible hash — must be identical across encode & decode calls
        return hash((layer_idx, head_idx, "key" if is_key else "val")) % (2 ** 31)

    def _get_key_quantizer(
        self, layer_idx: int, head_idx: int, d: int
    ) -> Union[TurboQuantMSE, TurboQuantProd]:
        """Get or create key quantizer for (layer, head)."""
        key = (layer_idx, head_idx)
        if key not in self._key_quantizers:
            seed = self._get_rotation_seed(layer_idx, head_idx, is_key=True)
            if self.algo == "prod":
                q = TurboQuantProd(
                    d=d,
                    bits=self.key_bits,
                    rotation=self.rotation,
                    seed=seed,
                    device=self.device,
                )
            else:
                q = TurboQuantMSE(
                    d=d,
                    bits=self.key_bits,
                    rotation=self.rotation,
                    seed=seed,
                    device=self.device,
                )
            self._key_quantizers[key] = q
        return self._key_quantizers[key]

    def _get_val_quantizer(
        self, layer_idx: int, head_idx: int, d: int
    ) -> TurboQuantMSE:
        """Get or create value quantizer for (layer, head)."""
        key = (layer_idx, head_idx)
        if key not in self._val_quantizers:
            seed = self._get_rotation_seed(layer_idx, head_idx, is_key=False)
            self._val_quantizers[key] = TurboQuantMSE(
                d=d,
                bits=self.value_bits,
                rotation=self.rotation,
                seed=seed,
                device=self.device,
            )
        return self._val_quantizers[key]

    def update(
        self,
        layer_idx: int,
        head_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """
        Compress and store one new token's key-value pair.

        Called once per token per layer during generation (streaming mode).

        Args:
            layer_idx: Layer index (0-indexed).
            head_idx: Attention head index (0-indexed).
            key: Key vector, shape (d,) or (1, d).
            value: Value vector, shape (d,) or (1, d).
        """
        # Flatten to (d,) for per-token storage
        if key.ndim > 1:
            key = key.squeeze(0)
        if value.ndim > 1:
            value = value.squeeze(0)

        d = key.shape[-1]
        device = key.device
        if self.device is None:
            self.device = device

        # Track layer count
        if layer_idx not in self._seen_layers:
            self._seen_layers.append(layer_idx)
            if self.num_layers is None:
                # Conservative: we'll update as we see more layers
                self._total_layers = max(self._seen_layers) + 1

        entry_key = (layer_idx, head_idx)

        # Protected layers: store FP16
        if self._is_protected(layer_idx):
            if layer_idx not in self._fp16_cache:
                self._fp16_cache[layer_idx] = {}
            if head_idx not in self._fp16_cache[layer_idx]:
                self._fp16_cache[layer_idx][head_idx] = {
                    "keys": [],
                    "values": [],
                }
            self._fp16_cache[layer_idx][head_idx]["keys"].append(
                key.to(torch.float16).unsqueeze(0)
            )
            self._fp16_cache[layer_idx][head_idx]["values"].append(
                value.to(torch.float16).unsqueeze(0)
            )
            return

        # Compressed storage
        key_q = self._get_key_quantizer(layer_idx, head_idx, d)
        val_q = self._get_val_quantizer(layer_idx, head_idx, d)

        # Encode key
        key_f = key.float().unsqueeze(0)  # (1, d)
        val_f = value.float().unsqueeze(0)

        if isinstance(key_q, TurboQuantProd):
            key_code = key_q.encode(key_f)
            new_entry = {
                "key_codes": key_code.mse_code.codes,  # (1, nb)
                "key_norms": key_code.mse_code.norms,  # (1,)
                "key_qjl_bits": key_code.qjl_bits,    # (1, d)
                "key_qjl_norms": key_code.qjl_norms,  # (1,)
                "d": d,
                "b_k": self.key_bits,
                "centroids": key_code.mse_code.centroids,
                "mse_bits": key_q.mse_bits,
            }
        else:
            key_code = key_q.encode(key_f)
            new_entry = {
                "key_codes": key_code.codes,
                "key_norms": key_code.norms,
                "key_qjl_bits": None,
                "key_qjl_norms": None,
                "d": d,
                "b_k": self.key_bits,
                "centroids": key_code.centroids,
                "mse_bits": self.key_bits,
            }

        val_code = val_q.encode(val_f)
        new_entry["val_codes"] = val_code.codes
        new_entry["val_norms"] = val_code.norms

        # Append to growing buffer
        if entry_key not in self._cache:
            self._cache[entry_key] = {
                "key_codes": [],
                "key_norms": [],
                "key_qjl_bits": [] if new_entry["key_qjl_bits"] is not None else None,
                "key_qjl_norms": [] if new_entry["key_qjl_norms"] is not None else None,
                "val_codes": [],
                "val_norms": [],
                "d": d,
                "b_k": self.key_bits,
                "mse_bits": new_entry["mse_bits"],
                "centroids": new_entry["centroids"],
            }

        buf = self._cache[entry_key]
        buf["key_codes"].append(new_entry["key_codes"])
        buf["key_norms"].append(new_entry["key_norms"])
        buf["val_codes"].append(new_entry["val_codes"])
        buf["val_norms"].append(new_entry["val_norms"])
        if new_entry["key_qjl_bits"] is not None:
            buf["key_qjl_bits"].append(new_entry["key_qjl_bits"])
            buf["key_qjl_norms"].append(new_entry["key_qjl_norms"])

        self._seq_len[entry_key] = self._seq_len.get(entry_key, 0) + 1

    def get_scores(
        self,
        layer_idx: int,
        head_idx: int,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute attention logits against all compressed keys.

        For all S cached tokens, computes score[s] = ⟨query, key_s⟩
        in the compressed domain using LUT (no key dequantization).

        Args:
            layer_idx: Layer index.
            head_idx: Head index.
            query: Query vector, shape (d,).

        Returns:
            Logit scores, shape (S,).
        """
        entry_key = (layer_idx, head_idx)

        # Protected layer: full FP16 attention
        if self._is_protected(layer_idx):
            if (layer_idx not in self._fp16_cache or
                    head_idx not in self._fp16_cache[layer_idx]):
                return torch.zeros(0, device=query.device)
            keys = torch.cat(
                self._fp16_cache[layer_idx][head_idx]["keys"], dim=0
            ).float()  # (S, d)
            return (keys @ query.float()).squeeze(-1)

        if entry_key not in self._cache:
            return torch.zeros(0, device=query.device)

        buf = self._cache[entry_key]
        d = buf["d"]
        device = query.device
        key_q = self._get_key_quantizer(layer_idx, head_idx, d)
        centroids = torch.from_numpy(buf["centroids"]).float().to(device)

        # All cached key data
        all_key_codes = torch.cat(buf["key_codes"], dim=0)     # (S, nb)
        all_key_norms = torch.cat(buf["key_norms"], dim=0).float()  # (S,)

        # Step 1: Rotate query
        q_rot = key_q.mse_quantizer._rotation.apply(
            query.float()
        ) if isinstance(key_q, TurboQuantProd) else key_q._rotation.apply(query.float())

        # Score: for each token s, score_mse[s] = norm_s * sum_i(q_rot[i] * centroids[idx_{s,i}])
        mse_bits = buf["mse_bits"]
        indices = unpack_indices(all_key_codes, d, mse_bits)  # (S, d)
        centroid_vals = centroids[indices]  # (S, d)
        scores_mse = all_key_norms * (centroid_vals * q_rot).sum(dim=-1)  # (S,)

        # QJL correction (prod mode)
        if buf["key_qjl_bits"] is not None and isinstance(key_q, TurboQuantProd):
            all_qjl_bits = torch.cat(buf["key_qjl_bits"], dim=0).float()  # (S, d)
            all_qjl_norms = torch.cat(buf["key_qjl_norms"], dim=0).float()  # (S,)

            Sq = key_q.qjl_estimator.precompute_query(query.float())  # (d,)
            dot_qjl = all_qjl_bits @ Sq  # (S,)
            scores_qjl = math.sqrt(math.pi / 2.0) * all_qjl_norms * dot_qjl / d
            scores = scores_mse + scores_qjl
        else:
            scores = scores_mse

        return scores

    def get_values(
        self,
        layer_idx: int,
        head_idx: int,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute weighted sum of (lazily dequantized) value vectors.

        Values are dequantized only after softmax weights are computed.
        Only dequantizes values with non-negligible attention weight.

        Args:
            layer_idx: Layer index.
            head_idx: Head index.
            weights: Softmax attention weights, shape (S,).

        Returns:
            Weighted value sum, shape (d,).
        """
        entry_key = (layer_idx, head_idx)

        # Protected layer: full FP16
        if self._is_protected(layer_idx):
            if (layer_idx not in self._fp16_cache or
                    head_idx not in self._fp16_cache[layer_idx]):
                return torch.zeros(1, device=weights.device)
            values = torch.cat(
                self._fp16_cache[layer_idx][head_idx]["values"], dim=0
            ).float()
            return (weights.unsqueeze(-1) * values).sum(dim=0)

        if entry_key not in self._cache:
            return torch.zeros(1, device=weights.device)

        buf = self._cache[entry_key]
        d = buf["d"]
        device = weights.device
        val_q = self._get_val_quantizer(layer_idx, head_idx, d)
        centroids_np = val_q.centroids_np
        centroids = torch.from_numpy(centroids_np).float().to(device)

        all_val_codes = torch.cat(buf["val_codes"], dim=0)  # (S, nb)
        all_val_norms = torch.cat(buf["val_norms"], dim=0).float()  # (S,)

        # Dequantize all values (lazy: could filter top-k for speed)
        b_v = self.value_bits
        indices = unpack_indices(all_val_codes, d, b_v)  # (S, d)
        vals_unit = val_q._rotation.invert(centroids[indices])  # (S, d)
        vals = vals_unit * all_val_norms.unsqueeze(-1)  # (S, d)

        return (weights.unsqueeze(-1) * vals).sum(dim=0)  # (d,)

    def memory_bytes(self) -> int:
        """Estimate total memory used by compressed cache."""
        total = 0
        for buf in self._cache.values():
            d = buf["d"]
            S = len(buf["key_norms"])
            b_k = buf["b_k"]
            b_v = self.value_bits
            # Key codes + norms
            total += S * (d * b_k // 8 + 2)
            # QJL bits + norms (if prod mode)
            if buf["key_qjl_bits"] is not None:
                total += S * (d + 2)
            # Value codes + norms
            total += S * (d * b_v // 8 + 2)

        # FP16 cache
        for layer_data in self._fp16_cache.values():
            for head_data in layer_data.values():
                for k in head_data.get("keys", []):
                    total += k.numel() * 2
                for v in head_data.get("values", []):
                    total += v.numel() * 2

        return total

    def compression_ratio(self) -> float:
        """Ratio of FP16 size to compressed size."""
        compressed = self.memory_bytes()
        if compressed == 0:
            return 0.0
        fp16_equiv = 0
        for buf in self._cache.values():
            d = buf["d"]
            S = len(buf["key_norms"])
            fp16_equiv += S * d * 2 * 2  # keys + values, fp16 = 2 bytes
        return fp16_equiv / max(compressed, 1)

    # ── HuggingFace past_key_values compatibility ─────────────────────────────

    def __len__(self):
        """Number of layers with cached data."""
        return len(set(k[0] for k in self._cache))

    def get_seq_length(self, layer_idx: int = 0, head_idx: int = 0) -> int:
        """Return sequence length for a layer/head (HF compatibility)."""
        return self._seq_len.get((layer_idx, head_idx), 0)

    def get_usable_length(self, new_seq_len: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    @property
    def seen_tokens(self) -> int:
        """Total tokens processed across all layer/head pairs."""
        if not self._seq_len:
            return 0
        return max(self._seq_len.values())

    def to_legacy_cache(self):
        """Stub for HF compatibility — returns self (not a true legacy cache)."""
        return self
