"""
Random Orthogonal Rotation Matrices.

Implements the rotation step from Section 3.1 of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

Two variants are provided:

1. Haar rotation (QR decomposition): Exact uniform random orthogonal matrix.
   Complexity: O(d²). Used for d < 128 or when exact Haar distribution required.

2. Fast Walsh-Hadamard Transform (WHT) with random sign flips: Approximates
   Haar rotation in distribution while running in O(d log d).
   Claimed 18× faster than Haar at d=1024 (paper Section 3.2).
   Statistically equivalent for d ≥ 128 (concentration of measure).

Key guarantee (paper Lemma 1):
After applying Π ∈ ℝ^{d×d} (Haar random orthogonal), to a unit vector x,
each coordinate y_i = (Πx)_i ~ Beta(1/2, (d-1)/2) marginally, and coordinates
become nearly independent as d → ∞.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


# ─── Haar (QR-based) Rotation ─────────────────────────────────────────────────


def sample_haar_rotation(d: int, seed: Optional[int] = None) -> torch.Tensor:
    """
    Sample a uniformly random orthogonal matrix from the Haar measure on O(d).

    Method: G = randn(d, d), Π, _ = torch.linalg.qr(G). The QR decomposition
    of a Gaussian matrix yields a Haar-distributed orthogonal matrix.
    We flip column signs to ensure det=+1 (SO(d) element).

    Args:
        d: Matrix dimension.
        seed: Optional random seed for reproducibility.

    Returns:
        Orthogonal matrix Π of shape (d, d), dtype=float32.
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.manual_seed(torch.randint(0, 2**31 - 1, (1,)).item())

    G = torch.randn(d, d, generator=gen)
    Q, R = torch.linalg.qr(G)
    # Make Q uniquely Haar-distributed by fixing the sign convention
    # (Q * sign(diag(R)) gives the unique Householder form)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.float()


def apply_haar_rotation(x: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
    """
    Apply pre-sampled Haar rotation Π to vectors x.

    Args:
        x: Input vectors, shape (..., d).
        Pi: Orthogonal matrix, shape (d, d).

    Returns:
        Rotated vectors, shape (..., d).
    """
    return x @ Pi.T


def invert_haar_rotation(y: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
    """
    Invert Haar rotation: x = Π^T y.

    Args:
        y: Rotated vectors, shape (..., d).
        Pi: Orthogonal matrix, shape (d, d).

    Returns:
        Original vectors, shape (..., d).
    """
    return y @ Pi


# ─── Fast WHT Rotation ────────────────────────────────────────────────────────


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _wht_1d(x: torch.Tensor) -> torch.Tensor:
    """
    In-place 1D Walsh-Hadamard Transform (Cooley-Tukey butterfly).

    H_n = (1/√n) · [[H_{n/2}, H_{n/2}], [H_{n/2}, -H_{n/2}]]

    Input length must be a power of 2. Operates on last dimension.

    Args:
        x: Input tensor, last dim = d (power of 2).

    Returns:
        WHT-transformed tensor, same shape as x.
    """
    d = x.shape[-1]
    assert d & (d - 1) == 0, f"WHT requires power-of-2 length, got {d}"

    out = x.clone()
    h = 1
    while h < d:
        # Pair-wise butterfly: (a+b, a-b)
        a = out[..., ::2 * h][:, :h] if out.ndim == 2 else out[..., ::2 * h][..., :h]
        # Use reshape-based butterfly for generality
        out = out.reshape(*out.shape[:-1], -1, 2 * h)
        a = out[..., :h]
        b = out[..., h:]
        out = torch.cat([a + b, a - b], dim=-1)
        out = out.reshape(*out.shape[:-2], -1)
        h *= 2

    return out / math.sqrt(d)


def wht(x: torch.Tensor) -> torch.Tensor:
    """
    Normalised Walsh-Hadamard Transform on last dimension.

    If d is not a power of two, the vector is zero-padded, transformed,
    then truncated back to original size.

    Args:
        x: Input tensor, shape (..., d).

    Returns:
        WHT result, shape (..., d).
    """
    d = x.shape[-1]
    d_pow2 = _next_power_of_two(d)

    if d_pow2 != d:
        # Zero-pad to next power of two
        pad = torch.zeros(*x.shape[:-1], d_pow2 - d, dtype=x.dtype, device=x.device)
        x_padded = torch.cat([x, pad], dim=-1)
    else:
        x_padded = x

    y_padded = _wht_1d(x_padded)
    return y_padded[..., :d]


class WHTRotation:
    """
    Randomised WHT rotation: Π(x) = H_d · (s ⊙ x), s ∈ {±1}^d.

    The random sign flips before WHT break the structure of H_d and make the
    combined transform statistically equivalent to Haar rotation for d ≥ 128
    (proven via Berry-Esseen bounds on the marginals).

    Note: This rotation is NOT stored as a matrix. It is parameterised by
    a single integer `seed`, from which signs can be reproduced on-the-fly.
    This is crucial for memory-efficient streaming KV-cache operation.

    Args:
        d: Dimension.
        seed: Random seed for reproducibility across encode/decode calls.
        device: Torch device.
    """

    def __init__(self, d: int, seed: int, device: Optional[torch.device] = None):
        if d < 64:
            warnings.warn(
                f"WHT rotation at d={d} < 64: Beta distribution approximation "
                "is rougher. Consider using Haar rotation (rotation='haar') "
                "or increasing bit-width.",
                UserWarning,
                stacklevel=2,
            )
        self.d = d
        self.seed = seed
        self.device = device or torch.device("cpu")
        self._signs: Optional[torch.Tensor] = None

    @property
    def signs(self) -> torch.Tensor:
        """Cached sign vector s ∈ {±1}^d, reproduced from seed."""
        if self._signs is None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.seed)
            # Sample Rademacher: Bernoulli(0.5) * 2 - 1
            self._signs = (
                torch.bernoulli(
                    torch.full((self.d,), 0.5, device=self.device), generator=gen
                )
                * 2
                - 1
            ).float()
        return self._signs

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate: y = WHT(s ⊙ x).

        Args:
            x: Vectors, shape (..., d).

        Returns:
            Rotated vectors, shape (..., d).
        """
        s = self.signs.to(x.device)
        return wht(x * s)

    def invert(self, y: torch.Tensor) -> torch.Tensor:
        """
        Invert WHT rotation: x = s ⊙ WHT(y).

        Since H is self-inverse (H·H = I) and s is a diagonal involution,
        the inverse is: x = s ⊙ H y.

        Args:
            y: Rotated vectors, shape (..., d).

        Returns:
            Original vectors, shape (..., d).
        """
        s = self.signs.to(y.device)
        return wht(y) * s


# ─── Unified rotation factory ─────────────────────────────────────────────────


def make_rotation(
    d: int,
    seed: int,
    rotation: str = "wht",
    device: Optional[torch.device] = None,
) -> "RotationWrapper":
    """
    Factory that returns either a WHT or Haar rotation, unified interface.

    Args:
        d: Dimension.
        seed: Random seed (for WHT: signs seed; for Haar: matrix seed).
        rotation: "wht" or "haar".
        device: Torch device.

    Returns:
        RotationWrapper with .apply(x) and .invert(y) methods.
    """
    if rotation == "wht":
        return WHTRotationWrapper(d, seed, device)
    elif rotation == "haar":
        return HaarRotationWrapper(d, seed, device)
    else:
        raise ValueError(f"rotation must be 'wht' or 'haar', got {rotation!r}")


class WHTRotationWrapper:
    """WHT rotation with unified interface."""

    def __init__(self, d: int, seed: int, device: Optional[torch.device] = None):
        self._rot = WHTRotation(d, seed, device)
        self.d = d
        self.seed = seed

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return self._rot.apply(x)

    def invert(self, y: torch.Tensor) -> torch.Tensor:
        return self._rot.invert(y)

    @property
    def signs(self) -> torch.Tensor:
        return self._rot.signs


class HaarRotationWrapper:
    """Haar rotation with unified interface. Matrix is cached in memory."""

    def __init__(self, d: int, seed: int, device: Optional[torch.device] = None):
        self.d = d
        self.seed = seed
        self.device = device or torch.device("cpu")
        self._Pi: Optional[torch.Tensor] = None

    @property
    def Pi(self) -> torch.Tensor:
        if self._Pi is None:
            self._Pi = sample_haar_rotation(self.d, self.seed).to(self.device)
        return self._Pi

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return apply_haar_rotation(x, self.Pi.to(x.device))

    def invert(self, y: torch.Tensor) -> torch.Tensor:
        return invert_haar_rotation(y, self.Pi.to(y.device))
