"""
Quantized Johnson-Lindenstrauss (QJL) Transform.

Implements the building block from Section 3.3 of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

The QJL provides a 1-bit unbiased estimator of inner products. It is used
inside TurboQuant_prod to correct the bias introduced by TurboQuant_mse
(Theorem 1 of the paper).

Key result (paper Theorem 2):
For the combined TurboQuant_prod estimator:
    E[⟨q, x̂_prod⟩] = ⟨q, x⟩   for all q, x ∈ ℝ^d

The QJL correction term is:
    s_qjl = (π/2) · ‖r‖₂ · ⟨S^T q, sign(S r)⟩ / d

where r = x - decode(encode_mse(x)) is the MSE residual, and
S ∈ {±1/√d}^{d×d} is a random sign matrix (Rademacher).

Unbiasedness proof sketch:
    E[s_qjl] = (π/2)·‖r‖₂/d · Σ_i q_i · E[(Sr)_i / ‖Sr‖ · sign((Sr)_i)]
             = (π/2)·‖r‖₂/d · ... (via symmetry of Rademacher) → ⟨q, r⟩

Variance: Var[s_qjl] = O(‖q‖²‖r‖²/d) — shrinks with dimension.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch


# ─── QJL Encoder ──────────────────────────────────────────────────────────────


class QJLEncoder:
    """
    1-bit Quantized Johnson-Lindenstrauss encoder.

    Encodes a vector r ∈ ℝ^d as:
        bits = sign(S @ r)     ∈ {-1, +1}^d, stored as packed int8
        norm = ‖r‖₂           ∈ ℝ, stored as float16

    The sign matrix S is parameterised by a seed — never materialised in
    full (O(d²) memory). Instead, rows are generated on-the-fly.

    For memory efficiency and SIMD alignment, bits are stored as int8 in
    {-1, +1} (not packed as bits). The packed-bit variant is in QJLEncoder.encode_packed.

    Args:
        d: Dimension of the residual vector.
        seed: Seed for reproducible S matrix generation.
        device: Torch device.
    """

    def __init__(self, d: int, seed: int, device: Optional[torch.device] = None):
        self.d = d
        self.seed = seed
        self.device = device or torch.device("cpu")

    def _get_S_rows(self, num_rows: Optional[int] = None) -> torch.Tensor:
        """
        Generate S ∈ {±1}^{num_rows × d} (Rademacher entries).

        Uses a seeded generator so S is identical on every call.
        Not normalised by 1/√d here — applied at score computation.

        Args:
            num_rows: Rows to generate (default: d for square matrix).

        Returns:
            Tensor of shape (num_rows, d) with values ±1.
        """
        if num_rows is None:
            num_rows = self.d
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)
        S = (
            torch.bernoulli(
                torch.full((num_rows, self.d), 0.5, device=self.device),
                generator=gen,
            )
            * 2
            - 1
        )
        return S

    def encode(self, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode residual vector r into 1-bit QJL representation.

        Args:
            r: Residual vector(s), shape (..., d).

        Returns:
            qjl_bits: Sign vector(s) ∈ {-1,+1}^d, shape (..., d), dtype int8.
            r_norms: L2 norm(s), shape (...,), dtype float16.
        """
        S = self._get_S_rows().to(r.device)  # (d, d)
        # Project: (S @ r.T).T = r @ S.T → shape (..., d)
        projected = r @ S.T  # (..., d)
        qjl_bits = torch.sign(projected).to(torch.int8)
        # Handle exact zeros (rare but possible): assign +1
        qjl_bits[qjl_bits == 0] = 1

        r_norms = torch.norm(r.float(), dim=-1).to(torch.float16)  # (...,)
        return qjl_bits, r_norms

    def encode_packed(self, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode r with bits packed into uint8 (ceil(d/8) bytes per vector).

        Args:
            r: Shape (..., d).

        Returns:
            packed_bits: Shape (..., ceil(d/8)), dtype uint8.
            r_norms: Shape (...,), dtype float16.
        """
        qjl_bits, r_norms = self.encode(r)
        # Convert {-1,+1} → {0,1} before packing
        bits01 = ((qjl_bits + 1) // 2).to(torch.uint8)  # (..., d)
        packed = _pack_bits(bits01)
        return packed, r_norms


# ─── QJL Inner Product Estimator ─────────────────────────────────────────────


class QJLEstimator:
    """
    Unbiased inner product estimator using 1-bit QJL compressed vector.

    Given query q and QJL-encoded residual (qjl_bits, r_norm):
        s_qjl = (π/2) · r_norm · ⟨S^T q, qjl_bits⟩ / d

    This is unbiased: E[s_qjl] = ⟨q, r⟩.

    Variance: O(‖q‖²‖r‖²/d) → small for large d.

    Args:
        d: Dimension.
        seed: Same seed used in the corresponding QJLEncoder.
        device: Torch device.
    """

    def __init__(self, d: int, seed: int, device: Optional[torch.device] = None):
        self.d = d
        self.seed = seed
        self.device = device or torch.device("cpu")
        self._encoder = QJLEncoder(d, seed, device)

    def score(
        self,
        query: torch.Tensor,
        qjl_bits: torch.Tensor,
        r_norms: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute unbiased inner product estimates for all stored residuals.

        Implements Eq. (correction term) from paper Section 3.3:
            s_qjl = (π/2) · r_norm · (S^T q)^T · qjl_bits / d

        Precomputation: S^T q = Σ_i S[:,i] * q[i] is done once per query,
        then reused across all cached tokens.

        Args:
            query: Query vector, shape (d,) or (batch, d).
            qjl_bits: Stored sign bits, shape (S_tokens, d) or (batch, S, d).
            r_norms: Stored residual norms, shape (S_tokens,) or (batch, S).

        Returns:
            QJL correction scores, same batch/token dimensions as qjl_bits/r_norms.
        """
        S = self._encoder._get_S_rows().to(query.device)  # (d, d)

        # Precompute S^T @ q: shape (..._batch, d)
        if query.ndim == 1:
            Sq = S @ query.float()    # same row orientation as encode()
        else:
            Sq = query.float() @ S.T     # (batch, d)

        # Compute ⟨Sq, qjl_bits⟩ for each token
        bits_f = qjl_bits.float()
        if query.ndim == 1:
            # qjl_bits: (S_tokens, d)
            dot = bits_f @ Sq  # (S_tokens,)
        else:
            # qjl_bits: (batch, S_tokens, d), Sq: (batch, d)
            dot = torch.einsum("bsd,bd->bs", bits_f, Sq)  # (batch, S_tokens)

        # Scale: (π/2) · r_norm · dot / d
        correction = math.sqrt(math.pi / 2.0) * r_norms.float() * dot / self.d
        return correction

    def score_from_query_transform(
        self,
        Sq: torch.Tensor,
        qjl_bits: torch.Tensor,
        r_norms: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute correction scores from a pre-computed S^T q transform.

        Use this when the same query is scored against many cached tokens,
        to avoid redundant computation of S^T q.

        Args:
            Sq: Pre-computed S^T @ query, shape (d,) or (batch, d).
            qjl_bits: Stored sign bits, shape (S_tokens, d) or (batch, S, d).
            r_norms: Stored residual norms, shape (S_tokens,) or (batch, S).

        Returns:
            QJL correction scores.
        """
        bits_f = qjl_bits.float()
        if Sq.ndim == 1:
            dot = bits_f @ Sq
        else:
            dot = torch.einsum("bsd,bd->bs", bits_f, Sq)

        return math.sqrt(math.pi / 2.0) * r_norms.float() * dot / self.d

    def precompute_query(self, query: torch.Tensor) -> torch.Tensor:
        """
        Pre-compute S^T @ query for efficient batch scoring.

        Args:
            query: Shape (d,) or (batch, d).

        Returns:
            S^T q: Shape (d,) or (batch, d).
        """
        S = self._encoder._get_S_rows().to(query.device)
        if query.ndim == 1:
            return S @ query.float()    # same orientation as encode()
        else:
            return query.float() @ S.T  # (batch, d)


# ─── Bit packing utilities ────────────────────────────────────────────────────


def _pack_bits(bits01: torch.Tensor) -> torch.Tensor:
    """
    Pack a {0,1} tensor into uint8 bytes (LSB-first).

    Args:
        bits01: Binary tensor, shape (..., d). Values must be 0 or 1.

    Returns:
        Packed bytes, shape (..., ceil(d/8)), dtype uint8.
    """
    *batch, d = bits01.shape
    d_padded = ((d + 7) // 8) * 8
    if d_padded != d:
        pad = torch.zeros(*batch, d_padded - d, dtype=torch.uint8, device=bits01.device)
        bits01 = torch.cat([bits01.to(torch.uint8), pad], dim=-1)
    else:
        bits01 = bits01.to(torch.uint8)

    # Reshape to (..., num_bytes, 8) and pack
    num_bytes = d_padded // 8
    bits_reshaped = bits01.reshape(*batch, num_bytes, 8)
    # Powers of 2 for LSB-first packing
    powers = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=bits01.device)
    packed = (bits_reshaped * powers).sum(dim=-1).to(torch.uint8)
    return packed


def _unpack_bits(packed: torch.Tensor, d: int) -> torch.Tensor:
    """
    Unpack uint8 bytes into {0,1} bits (LSB-first).

    Args:
        packed: Packed bytes, shape (..., ceil(d/8)), dtype uint8.
        d: Number of bits to unpack (may be less than packed.shape[-1] * 8).

    Returns:
        Binary tensor, shape (..., d), dtype uint8.
    """
    *batch, num_bytes = packed.shape
    powers = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(-1) & powers).bool().to(torch.uint8)
    bits = bits.reshape(*batch, num_bytes * 8)
    return bits[..., :d]


def pack_indices(indices: torch.Tensor, b: int) -> torch.Tensor:
    """
    Pack quantization indices (b-bit each) into uint8 bytes.

    Paper constraint: D×b must be divisible by 8. Verified at cache init.

    Args:
        indices: Integer indices, shape (..., D), values in [0, 2^b).
        b: Bits per index (2, 3, or 4).

    Returns:
        Packed bytes, shape (..., D*b//8), dtype uint8.

    Example:
        D=128, b=3 → 48 bytes; D=256, b=4 → 128 bytes.
    """
    *batch, D = indices.shape
    total_bits = D * b

    if total_bits % 8 != 0:
        raise ValueError(
            f"D*b = {D}*{b} = {total_bits} must be divisible by 8. "
            "Pad D to satisfy this constraint."
        )

    num_bytes = total_bits // 8

    if b == 4:
        # Efficient: 2 indices per byte
        assert D % 2 == 0
        low = indices[..., 0::2].to(torch.uint8)   # even indices in low nibble
        high = indices[..., 1::2].to(torch.uint8)  # odd indices in high nibble
        packed = (low & 0x0F) | ((high & 0x0F) << 4)
        return packed

    elif b == 2:
        # 4 indices per byte
        assert D % 4 == 0
        idx = indices.to(torch.uint8)
        packed = (
            (idx[..., 0::4] & 0x03)
            | ((idx[..., 1::4] & 0x03) << 2)
            | ((idx[..., 2::4] & 0x03) << 4)
            | ((idx[..., 3::4] & 0x03) << 6)
        )
        return packed

    elif b == 3:
        # 8 indices per 3 bytes (general case)
        # Convert to numpy for bit manipulation, then back
        idx_np = indices.cpu().numpy().astype(np.uint8)
        original_shape = idx_np.shape
        idx_np = idx_np.reshape(-1, D)
        N = idx_np.shape[0]
        out = np.zeros((N, num_bytes), dtype=np.uint8)

        bit_pos = 0
        for i in range(D):
            byte_pos = bit_pos // 8
            bit_offset = bit_pos % 8

            val = idx_np[:, i]  # (N,)
            # Spread the b bits starting at bit_pos
            bits_in_first_byte = min(b, 8 - bit_offset)
            out[:, byte_pos] |= (val << bit_offset).astype(np.uint8)
            if bits_in_first_byte < b:
                # Overflow into next byte
                out[:, byte_pos + 1] |= (val >> bits_in_first_byte).astype(np.uint8)
            bit_pos += b

        packed_tensor = torch.from_numpy(out).reshape(*batch, num_bytes)
        return packed_tensor.to(indices.device)

    else:
        raise ValueError(f"b must be 2, 3, or 4, got {b}")


def unpack_indices(packed: torch.Tensor, D: int, b: int) -> torch.Tensor:
    """
    Unpack b-bit quantization indices from uint8 bytes.

    Args:
        packed: Packed bytes, shape (..., D*b//8), dtype uint8.
        D: Number of indices per vector.
        b: Bits per index.

    Returns:
        Indices, shape (..., D), dtype int32.
    """
    *batch, num_bytes = packed.shape

    if b == 4:
        low = (packed & 0x0F).to(torch.int32)
        high = ((packed >> 4) & 0x0F).to(torch.int32)
        indices = torch.stack([low, high], dim=-1).reshape(*batch, -1)
        return indices[..., :D]

    elif b == 2:
        i0 = (packed & 0x03).to(torch.int32)
        i1 = ((packed >> 2) & 0x03).to(torch.int32)
        i2 = ((packed >> 4) & 0x03).to(torch.int32)
        i3 = ((packed >> 6) & 0x03).to(torch.int32)
        indices = torch.stack([i0, i1, i2, i3], dim=-1).reshape(*batch, -1)
        return indices[..., :D]

    elif b == 3:
        packed_np = packed.cpu().numpy().astype(np.uint8)
        flat = packed_np.reshape(-1, num_bytes)
        N = flat.shape[0]
        out = np.zeros((N, D), dtype=np.int32)

        bit_pos = 0
        mask = (1 << b) - 1
        for i in range(D):
            byte_pos = bit_pos // 8
            bit_offset = bit_pos % 8
            val = flat[:, byte_pos].astype(np.int32) >> bit_offset
            if bit_offset + b > 8:
                val |= flat[:, byte_pos + 1].astype(np.int32) << (8 - bit_offset)
            out[:, i] = val & mask
            bit_pos += b

        return torch.from_numpy(out.reshape(*batch, D)).to(packed.device)

    else:
        raise ValueError(f"b must be 2, 3, or 4, got {b}")
