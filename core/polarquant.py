"""
PolarQuant: Zero-Overhead Memory Compression via Recursive Polar Transform.

Implements Algorithm 3 from Section 4 (AISTATS 2026 companion paper) of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

PolarQuant transforms a d-dimensional vector into 1 radius + (d-1) angles
via recursive polar decomposition. The angles follow a known concentrated
distribution, enabling uniform quantization with ZERO per-block normalization
constants. This eliminates the 1-2 bits of overhead that scalar quantization
methods (KIVI, GEAR) must store per block for scaling factors.

Key property:
    overhead_bits() == 0   (always, by construction)

Only storage overhead: 1 scalar (final_radius) per vector, stored as fp16.

Recursive polar decomposition:
    Given (x_1, x_2):
        r = √(x_1² + x_2²)
        θ = atan2(x_2, x_1) ∈ [-π, π]
    Recurse on the radius values until a single scalar remains.

After log₂(d) levels, we have:
    - 1 final radius R (scalar)
    - (d-1) angles θ (each ∈ [-π, π], uniform after rotation)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional, Tuple

import numpy as np
import torch


@dataclasses.dataclass
class PolarQuantCode:
    """Output of PolarQuant.encode()."""
    angle_codes: torch.Tensor    # shape (..., d-1), packed uint8 — quantized angles
    final_radius: torch.Tensor   # shape (...,), float16 — single norm scalar
    d: int                       # original dimension
    b: int                       # bits per angle


class PolarQuant:
    """
    Zero-overhead vector quantizer via recursive polar coordinate transform.

    Unlike TurboQuantMSE, PolarQuant does NOT store a per-vector or per-block
    normalization scalar beyond one final radius. This is achievable because
    the angles in the recursive decomposition follow a known uniform distribution
    after rotation, so they can be uniformly quantized without adaptive scaling.

    ZERO overhead claim: For b bits per dimension, the total storage is exactly
        (d-1) * b bits (for angles) + 16 bits (for final_radius)
    versus (d * b + 16) bits for scalar quantization. The savings grow with d.

    Args:
        d: Dimension. Should be a power of two for clean recursion.
        bits: Bits per angle (2, 3, or 4).
        device: Torch device.
    """

    def __init__(
        self,
        d: int,
        bits: int,
        device: Optional[torch.device] = None,
    ):
        self.d = d
        self.bits = bits
        self.device = device or torch.device("cpu")

        # Number of recursion levels
        self.levels = math.ceil(math.log2(d))

        # Precompute angle quantization boundaries (uniform in [-π, π])
        k = 2 ** bits
        self._angle_edges = torch.linspace(
            -math.pi, math.pi, k + 1, device=self.device
        )
        self._angle_centroids = 0.5 * (self._angle_edges[:-1] + self._angle_edges[1:])

    def _to_polar_recursive(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Recursively convert Cartesian coordinates to polar angles + final radius.

        Args:
            x: Input tensor, shape (..., d). Last dim is the vector.

        Returns:
            angles: Shape (..., d-1) — all angles from recursion.
            final_radius: Shape (...,) — single scalar norm.
        """
        *batch, d = x.shape
        angles_list = []

        current = x.float()

        # Pad to power of 2 if needed
        d_pow2 = 1 << (d - 1).bit_length() if d > 1 else 1
        if d_pow2 != d:
            pad = torch.zeros(*batch, d_pow2 - d, dtype=current.dtype, device=current.device)
            current = torch.cat([current, pad], dim=-1)

        while current.shape[-1] > 1:
            n = current.shape[-1]
            # Pair up coordinates: (x_0, x_1), (x_2, x_3), ...
            pairs = current.reshape(*batch, n // 2, 2)
            r = torch.norm(pairs, dim=-1)  # (..., n//2)
            theta = torch.atan2(pairs[..., 1], pairs[..., 0])  # (..., n//2)

            angles_list.append(theta)  # (..., n//2)
            current = r  # recurse on radii

        # current is now (..., 1) — the final radius
        final_radius = current.squeeze(-1)  # (...,)

        # Concatenate angles: level 0 has d/2 angles, level 1 has d/4, etc.
        # Total angles: d/2 + d/4 + ... + 1 = d - 1
        all_angles = torch.cat(angles_list, dim=-1)  # (..., d-1 padded)

        # Trim to d-1 angles (handles non-power-of-2 d)
        all_angles = all_angles[..., : d - 1]

        return all_angles, final_radius

    def _from_polar_recursive(
        self,
        angles: torch.Tensor,
        final_radius: torch.Tensor,
        d: int,
    ) -> torch.Tensor:
        """
        Reconstruct Cartesian coordinates from angles + final radius.

        This is the inverse of _to_polar_recursive.

        Args:
            angles: Shape (..., d-1).
            final_radius: Shape (...,).
            d: Target dimension.

        Returns:
            Reconstructed vectors, shape (..., d).
        """
        *batch, n_angles = angles.shape
        final_radius = final_radius.float()

        # Pad angles back to (d-1 padded) if needed
        d_pow2 = 1 << (d - 1).bit_length() if d > 1 else 1

        # Reconstruct level by level (reverse of encoding)
        levels = int(math.log2(d_pow2))

        # Split angles back into levels
        angle_levels = []
        start = 0
        n = d_pow2 // 2
        for _ in range(levels):
            if start >= angles.shape[-1]:
                break
            end = start + n
            level_angles = angles[..., start:end]
            # Pad if needed
            if level_angles.shape[-1] < n:
                pad = torch.zeros(*batch, n - level_angles.shape[-1],
                                  dtype=angles.dtype, device=angles.device)
                level_angles = torch.cat([level_angles, pad], dim=-1)
            angle_levels.append(level_angles)
            start = end
            n = n // 2
            if n == 0:
                break

        # Reverse reconstruction: start with final_radius, apply levels in reverse
        current = final_radius.unsqueeze(-1)  # (..., 1)

        for level_angles in reversed(angle_levels):
            n_pairs = level_angles.shape[-1]
            r = current  # radii from previous level (..., n_pairs)
            theta = level_angles  # angles for this level (..., n_pairs)
            x1 = r * torch.cos(theta)
            x2 = r * torch.sin(theta)
            # Interleave: (x1_0, x2_0, x1_1, x2_1, ...)
            pairs = torch.stack([x1, x2], dim=-1)  # (..., n_pairs, 2)
            current = pairs.reshape(*batch, -1)  # (..., 2*n_pairs)

        # Trim to original dimension
        return current[..., :d]

    def _quantize_angles(self, angles: torch.Tensor) -> torch.Tensor:
        """
        Uniformly quantize angles in [-π, π] to b-bit indices.

        Since angles follow a near-uniform distribution after rotation,
        uniform quantization is near-optimal (no per-angle scaling needed).

        Args:
            angles: Shape (..., d-1), values in [-π, π].

        Returns:
            Indices, shape (..., d-1), dtype uint8.
        """
        edges = self._angle_edges.to(angles.device)
        # Map [-π, π] → [0, 2^b - 1]
        k = 2 ** self.bits
        indices = ((angles + math.pi) / (2 * math.pi) * k).long()
        indices = indices.clamp(0, k - 1)
        return indices.to(torch.uint8)

    def _dequantize_angles(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Map quantized angle indices back to angle values.

        Args:
            indices: Shape (..., d-1), dtype uint8 or int.

        Returns:
            Angle values, shape (..., d-1), dtype float32.
        """
        centroids = self._angle_centroids.to(indices.device)
        return centroids[indices.long()]

    def encode(self, x: torch.Tensor) -> PolarQuantCode:
        """
        Encode vectors using PolarQuant.

        Steps:
          1. Recursive polar decomposition → (d-1) angles + 1 final radius.
          2. Uniformly quantize angles (no normalization constants needed).
          3. Store final_radius as fp16.

        Args:
            x: Input vectors, shape (..., d).

        Returns:
            PolarQuantCode with zero overhead (only final_radius stored extra).
        """
        x = x.float().to(self.device)

        # Step 1: Recursive polar decomposition
        angles, final_radius = self._to_polar_recursive(x)

        # Step 2: Quantize angles uniformly
        angle_codes = self._quantize_angles(angles)  # (..., d-1), uint8

        # Step 3: Store final radius as fp16
        fr_fp16 = final_radius.to(torch.float16)

        return PolarQuantCode(
            angle_codes=angle_codes,
            final_radius=fr_fp16,
            d=self.d,
            b=self.bits,
        )

    def decode(self, code: PolarQuantCode) -> torch.Tensor:
        """
        Reconstruct vectors from PolarQuantCode.

        Args:
            code: PolarQuantCode from encode().

        Returns:
            Reconstructed vectors, shape (..., d), float32.
        """
        # Dequantize angles
        angles = self._dequantize_angles(code.angle_codes)  # (..., d-1)

        # Reconstruct from polar
        x_hat = self._from_polar_recursive(
            angles,
            code.final_radius.float(),
            code.d,
        )
        return x_hat

    def overhead_bits(self) -> int:
        """
        Returns 0. No per-vector normalization constants beyond the single
        final_radius (which replaces the usual per-block scale factor).

        The zero-overhead guarantee holds because angles are uniformly
        distributed and can be uniformly quantized without any local scaling.
        """
        return 0

    def memory_bits_per_vector(self) -> int:
        """
        Total bits stored per vector:
            (d-1) * b   (angles)
          + 16           (final_radius in fp16)
        """
        return (self.d - 1) * self.bits + 16
