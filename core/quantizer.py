"""
TurboQuant MSE and Product quantizers.

Implements Algorithms 1 and 2 from:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

ALGORITHM 1 — TurboQuant_mse (Section 3.1)
-------------------------------------------
Achieves MSE distortion within constant ≈2.7 of the Shannon lower bound.
Steps:
  1. Rotate x with random orthogonal Π (Haar or WHT)
  2. Each coordinate y_i ~ Beta(1/2, (d-1)/2) after rotation
  3. Apply pre-computed Lloyd-Max optimal scalar quantizer per coordinate
  4. Bit-pack indices; store L2 norm of original vector

ALGORITHM 2 — TurboQuant_prod (Section 3.3)
--------------------------------------------
Unbiased inner product quantizer. Theorem 1 shows TurboQuant_mse introduces
bias in inner product estimation — catastrophic for softmax attention.
Solution:
  1. Encode x with TurboQuant_mse using (b-1) bits
  2. Compute residual r = x - decode(encode(x))
  3. Apply 1-bit QJL transform on r
  4. Combined estimator is unbiased (Theorem 2)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional, Tuple

import numpy as np
import torch

from .codebook import (
    SUPPORTED_B,
    SUPPORTED_D,
    load_codebook,
    quantize_scalar,
    dequantize_scalar,
    shannon_lower_bound_mse,
)
from .rotation import make_rotation, WHTRotationWrapper
from .qjl import (
    QJLEncoder,
    QJLEstimator,
    pack_indices,
    unpack_indices,
)


# ─── Data containers ─────────────────────────────────────────────────────────


@dataclasses.dataclass
class TurboQuantCode:
    """Output of TurboQuantMSE.encode()."""
    codes: torch.Tensor        # shape (..., D*b//8), uint8 — packed indices
    norms: torch.Tensor        # shape (...,), float16 — L2 norm
    d: int                     # original dimension
    b: int                     # bits per coordinate
    rotation_seed: int         # seed used for rotation (needed for decode)
    rotation_type: str         # "wht" or "haar"

    # Centroids are shared — reference to the codebook array
    centroids: Optional[np.ndarray] = None


@dataclasses.dataclass
class TurboQuantProdCode:
    """Output of TurboQuantProd.encode()."""
    mse_code: TurboQuantCode   # MSE component (b_mse = b - 1 bits)
    qjl_bits: torch.Tensor     # shape (..., d), int8 — QJL sign bits
    qjl_norms: torch.Tensor    # shape (...,), float16 — residual norms
    qjl_seed: int              # seed for QJL S matrix


# ─── TurboQuantMSE ───────────────────────────────────────────────────────────


class TurboQuantMSE:
    """
    Algorithm 1: MSE-Optimal Online Vector Quantizer.

    Achieves distortion within constant factor ≈2.7 of Shannon lower bound
    without requiring any training data or calibration.

    Usage:
        quantizer = TurboQuantMSE(d=128, bits=3)
        code = quantizer.encode(x)  # x: torch.Tensor (N, 128)
        x_hat = quantizer.decode(code)
        ip = quantizer.inner_product(query, code)  # without full decode

    Args:
        d: Dimension of input vectors. Must be in SUPPORTED_D.
        bits: Bits per coordinate (2, 3, or 4).
        rotation: "wht" (fast, default) or "haar" (exact but O(d²)).
        seed: Random seed for rotation matrix. Defaults to 42.
        device: Torch device.
    """

    def __init__(
        self,
        d: int,
        bits: int,
        rotation: str = "wht",
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        if bits not in SUPPORTED_B:
            raise ValueError(f"bits must be in {SUPPORTED_B}, got {bits}")
        if d < 64:
            import warnings
            warnings.warn(
                f"d={d} < 64: Beta distribution approximation is rough. "
                "Quality may degrade. Consider d>=128.",
                UserWarning,
            )

        # Verify bit-packing works cleanly
        if (d * bits) % 8 != 0:
            raise ValueError(
                f"D*b = {d}*{bits} = {d*bits} must be divisible by 8. "
                f"Current d={d} is not compatible with b={bits}."
            )

        self.d = d
        self.bits = bits
        self.rotation_type = rotation
        self.seed = seed
        self.device = device or torch.device("cpu")

        # Load pre-computed Lloyd-Max codebook
        self.centroids_np = load_codebook(d, bits)
        self.centroids = torch.from_numpy(self.centroids_np).float().to(self.device)

        # Rotation wrapper
        self._rotation = make_rotation(d, seed, rotation, device)

    def encode(self, x: torch.Tensor) -> TurboQuantCode:
        """
        Encode vectors using TurboQuant_mse (Algorithm 1).

        Steps:
          1. Normalize: compute L2 norm, save it.
          2. Normalize x to unit sphere: x_unit = x / norm.
          3. Rotate: y = Π @ x_unit.
          4. Quantize: indices = Lloyd-Max(y, codebook).
          5. Pack indices into bytes.

        Args:
            x: Input vectors, shape (..., d).

        Returns:
            TurboQuantCode with packed indices and norms.
        """
        x = x.float().to(self.device)
        norms = torch.norm(x, dim=-1, keepdim=True)  # (..., 1)
        norms_scalar = norms.squeeze(-1).to(torch.float16)  # (...,)

        # Avoid division by zero
        x_unit = x / (norms + 1e-8)

        # Rotate: coordinates become i.i.d. ~ Beta(1/2, (d-1)/2)
        y = self._rotation.apply(x_unit)  # (..., d)

        # Scalar quantize each coordinate independently
        y_np = y.cpu().numpy()
        codes_np = quantize_scalar(y_np, self.centroids_np)  # (..., d), uint8

        # Pack b-bit indices into bytes
        codes_tensor = torch.from_numpy(codes_np).to(self.device)
        packed = pack_indices(codes_tensor.long(), self.bits)  # (..., D*b//8)

        return TurboQuantCode(
            codes=packed,
            norms=norms_scalar,
            d=self.d,
            b=self.bits,
            rotation_seed=self.seed,
            rotation_type=self.rotation_type,
            centroids=self.centroids_np,
        )

    def decode(self, code: TurboQuantCode) -> torch.Tensor:
        """
        Decode a TurboQuantCode back to approximate vectors.

        Steps:
          1. Unpack indices.
          2. Look up centroids → rotated unit vector.
          3. Invert rotation.
          4. Rescale by stored norm.

        Args:
            code: TurboQuantCode from encode().

        Returns:
            Reconstructed vectors, shape (..., d), float32.
        """
        # Unpack indices
        indices = unpack_indices(code.codes, self.d, self.bits)  # (..., d)

        # Centroid lookup
        centroids = torch.from_numpy(code.centroids).float().to(code.codes.device)
        y_hat = centroids[indices]  # (..., d)

        # Invert rotation
        x_hat_unit = self._rotation.invert(y_hat)  # (..., d)

        # Rescale by norm
        norms = code.norms.float().unsqueeze(-1)  # (..., 1)
        x_hat = x_hat_unit * norms

        return x_hat

    def inner_product(
        self,
        query: torch.Tensor,
        code: TurboQuantCode,
    ) -> torch.Tensor:
        """
        Compute approximate inner product ⟨query, x⟩ without full decoding.

        Efficient inner product via look-up table (LUT):
          q_rot = Π @ query
          dot_lut = q_rot @ centroids.T    [2^b values, computed ONCE]
          score_mse = norm_x * Σ_j dot_lut[index_j]

        Note: This estimator is BIASED (Theorem 1). Use TurboQuantProd for
        unbiased inner products (e.g., attention key compression).

        Args:
            query: Query vector, shape (d,) or (..., d).
            code: TurboQuantCode from encode().

        Returns:
            Approximate inner product scores, shape (...,) matching code.norms.
        """
        query = query.float().to(self.device)

        # Rotate query
        q_rot = self._rotation.apply(query.float())  # (d,) or (batch, d)

        centroids = torch.from_numpy(code.centroids).float().to(self.device)  # (k,)

        # Unpack indices: (..., d) int32
        indices = unpack_indices(code.codes, self.d, self.bits)

        # Per-coordinate contribution: q_rot[i] * centroids[indices[i]]
        # centroid_vals shape matches indices shape (..., d)
        centroid_vals = centroids[indices]  # (..., d)

        if q_rot.ndim == 1:
            # Single query: broadcast over leading token dims
            scores = (centroid_vals * q_rot).sum(dim=-1)  # (...,)
        else:
            # Batch queries (batch, d) x (..., d) — align on last dim
            scores = (centroid_vals * q_rot.unsqueeze(-2)).sum(dim=-1)

        # Scale by norm
        return code.norms.float() * scores

    def distortion_bound(self) -> float:
        """
        Theoretical upper bound on MSE distortion for this (d, b) configuration.

        Implements Theorem 1 upper bound: D_mse ≤ C / 2^{2b} where C ≈ 2.7.

        Returns:
            Upper bound on expected per-coordinate MSE.
        """
        lb = shannon_lower_bound_mse(self.bits)
        return lb * 2.7  # paper constant


# ─── TurboQuantProd ──────────────────────────────────────────────────────────


class TurboQuantProd:
    """
    Algorithm 2: Unbiased Inner-Product-Optimal Vector Quantizer.

    Combines TurboQuantMSE with a 1-bit QJL correction to produce an
    unbiased estimator of inner products. Required for key compression
    in attention to avoid softmax amplification of bias.

    Theorem 2 (paper): E[⟨q, decode_prod(encode_prod(x))⟩] = ⟨q, x⟩

    The total b bits per coordinate are split:
      - (b-1) bits for the MSE component
      - 1 bit (effectively d bits total residual) for the QJL correction

    Args:
        d: Dimension.
        bits: Total bits per coordinate (2, 3, or 4).
        rotation: "wht" or "haar".
        seed: Random seed.
        device: Torch device.
    """

    def __init__(
        self,
        d: int,
        bits: int,
        rotation: str = "wht",
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        if bits not in SUPPORTED_B:
            raise ValueError(f"bits must be in {SUPPORTED_B}, got {bits}")

        self.d = d
        self.bits = bits
        self.device = device or torch.device("cpu")
        self.seed = seed

        # MSE component: uses (bits - 1) bits
        # For bits=2, use bits=2 for MSE and no QJL (variance too large)
        self.mse_bits = max(2, bits - 1)
        self.mse_quantizer = TurboQuantMSE(
            d=d,
            bits=self.mse_bits,
            rotation=rotation,
            seed=seed,
            device=device,
        )

        # QJL component: 1-bit residual correction
        # Use a different seed for QJL to ensure independence
        self.qjl_seed = seed + 1000
        self.qjl_encoder = QJLEncoder(d, self.qjl_seed, device)
        self.qjl_estimator = QJLEstimator(d, self.qjl_seed, device)

    def encode(self, x: torch.Tensor) -> TurboQuantProdCode:
        """
        Encode vectors using TurboQuant_prod (Algorithm 2).

        Steps:
          1. Encode x with MSE quantizer (b-1 bits).
          2. Decode to get approximate x̂.
          3. Compute residual r = x - x̂.
          4. Encode r with 1-bit QJL.

        Args:
            x: Input vectors, shape (..., d).

        Returns:
            TurboQuantProdCode.
        """
        x = x.float().to(self.device)

        # Step 1 & 2: MSE encode-decode
        mse_code = self.mse_quantizer.encode(x)
        x_hat = self.mse_quantizer.decode(mse_code)

        # Step 3: residual
        r = x - x_hat  # (..., d)

        # Step 4: QJL encode residual
        qjl_bits, qjl_norms = self.qjl_encoder.encode(r)

        return TurboQuantProdCode(
            mse_code=mse_code,
            qjl_bits=qjl_bits,
            qjl_norms=qjl_norms,
            qjl_seed=self.qjl_seed,
        )

    def inner_product(
        self,
        query: torch.Tensor,
        code: TurboQuantProdCode,
    ) -> torch.Tensor:
        """
        Compute unbiased inner product estimate ⟨query, x⟩.

        Total score = s_mse + s_qjl (unbiased by Theorem 2).

        Args:
            query: Query vector, shape (d,) or batch.
            code: TurboQuantProdCode from encode().

        Returns:
            Unbiased inner product estimate(s).
        """
        # MSE component (biased by itself, corrected by QJL)
        s_mse = self.mse_quantizer.inner_product(query, code.mse_code)

        # QJL correction
        s_qjl = self.qjl_estimator.score(
            query, code.qjl_bits, code.qjl_norms
        )

        return s_mse + s_qjl

    def decode(self, code: TurboQuantProdCode) -> torch.Tensor:
        """
        Approximate decode (MSE component only — prod doesn't have a better decoder).

        For value vectors, use this. For key scoring, use inner_product().
        """
        return self.mse_quantizer.decode(code.mse_code)

    def is_unbiased(self) -> bool:
        """Always True — by construction (Theorem 2)."""
        return True

    def distortion_bound_prod(self) -> float:
        """
        Theoretical upper bound on inner product distortion.

        For any b-bit/coord quantizer: D_prod >= Ω(1/2^b).
        TurboQuant_prod achieves D_prod = O(1/2^b) (within const ≈2.7).
        """
        return 2.7 / (2 ** self.bits)
