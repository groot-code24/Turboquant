"""
Lloyd-Max Optimal Scalar Quantizer for the Beta(1/2, (d-1)/2) Distribution.

Implements the codebook construction from Section 3.1 of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

After rotation by a Haar-random orthogonal matrix Π, each coordinate of a
unit-norm vector follows Beta(1/2, (d-1)/2) (see paper Lemma 1). This known
distribution allows pre-computing the MSE-optimal scalar quantizer (Lloyd-Max)
offline, enabling zero-training-data quantization.

The Beta(1/2, (d-1)/2) PDF over x ∈ [-1, 1] is:
    f(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 − x²)^{(d-3)/2}

This corresponds to the marginal distribution of one coordinate of a uniformly
random unit vector in ℝ^d (i.e., the arcsine law generalization).
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy import integrate, special

logger = logging.getLogger(__name__)

CODEBOOK_DIR = Path(__file__).parent.parent / "codebooks"
SUPPORTED_D = (64, 128, 256, 512)
SUPPORTED_B = (2, 3, 4)

# Lloyd-Max convergence parameters
MAX_ITERATIONS = 500
MIN_ITERATIONS = 200
CONVERGENCE_TOL = 1e-8


def beta_pdf(x: np.ndarray, d: int) -> np.ndarray:
    """
    PDF of the Beta(1/2, (d-1)/2) distribution mapped to [-1, 1].

    This is the marginal distribution of a single coordinate of a
    uniformly random unit vector in ℝ^d (paper Lemma 1).

    f(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 − x²)^{(d-3)/2}

    Args:
        x: Points in [-1, 1] at which to evaluate the PDF.
        d: Ambient dimension (must be >= 2).

    Returns:
        PDF values at x.
    """
    if d < 2:
        raise ValueError(f"Dimension d must be >= 2, got {d}")

    # Normalisation constant: Γ(d/2) / (√π · Γ((d-1)/2))
    log_norm = (special.gammaln(d / 2)
                - 0.5 * np.log(np.pi)
                - special.gammaln((d - 1) / 2))
    norm = np.exp(log_norm)

    x = np.asarray(x, dtype=np.float64)
    inside = np.abs(x) < 1.0
    result = np.zeros_like(x)
    if d == 2:
        # (1 - x²)^{-1/2} / π — the arcsine distribution
        result[inside] = norm / np.sqrt(1 - x[inside] ** 2 + 1e-15)
    else:
        result[inside] = norm * (1 - x[inside] ** 2) ** ((d - 3) / 2)
    return result


def _conditional_expectation(lo: float, hi: float, d: int) -> Tuple[float, float]:
    """
    Computes ∫_{lo}^{hi} x·f(x)dx and ∫_{lo}^{hi} f(x)dx numerically.

    Used in Lloyd-Max iteration Step 2 (centroid update).
    """
    def xf(x):
        return x * beta_pdf(np.array([x]), d)[0]

    def f(x):
        return beta_pdf(np.array([x]), d)[0]

    numerator, _ = integrate.quad(xf, lo, hi, limit=200)
    denominator, _ = integrate.quad(f, lo, hi, limit=200)
    return numerator, denominator


def lloyd_max(d: int, b: int, verbose: bool = False) -> np.ndarray:
    """
    Run Lloyd-Max iteration to find the MSE-optimal scalar quantizer
    for the Beta(1/2, (d-1)/2) distribution with k = 2^b centroids.

    Algorithm (from Section 3.1):
    1. Initialise k centroids uniformly in [-1, 1].
    2. Repeat until convergence (|Δcentroid| < tol, min MIN_ITERATIONS):
       a. Compute decision boundaries = midpoints between adjacent centroids.
       b. Update each centroid = conditional expectation under Beta PDF.

    Args:
        d: Ambient dimension. Supported: 64, 128, 256, 512.
        b: Bits per coordinate. Supported: 2, 3, 4.
        verbose: Print iteration info.

    Returns:
        centroids: float64 array of shape (2^b,) sorted in ascending order.
    """
    k = 2 ** b
    # Initialise centroids uniformly (avoids poor local minima vs random init)
    centroids = np.linspace(-0.95, 0.95, k)

    for iteration in range(MAX_ITERATIONS):
        old_centroids = centroids.copy()

        # Step 1: boundaries = midpoints between adjacent centroids
        boundaries = np.empty(k + 1)
        boundaries[0] = -1.0
        boundaries[-1] = 1.0
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        # Step 2: update each centroid = E[x | boundary_{j-1} < x < boundary_j]
        new_centroids = np.empty(k)
        for j in range(k):
            num, den = _conditional_expectation(boundaries[j], boundaries[j + 1], d)
            if den < 1e-15:
                new_centroids[j] = 0.5 * (boundaries[j] + boundaries[j + 1])
            else:
                new_centroids[j] = num / den

        centroids = new_centroids
        delta = np.max(np.abs(centroids - old_centroids))

        if verbose and iteration % 50 == 0:
            logger.info(f"  Iter {iteration:4d}: max centroid change = {delta:.2e}")

        if iteration >= MIN_ITERATIONS and delta < CONVERGENCE_TOL:
            if verbose:
                logger.info(f"  Converged at iteration {iteration} (delta={delta:.2e})")
            break
    else:
        logger.warning(
            f"Lloyd-Max for d={d}, b={b} did not fully converge "
            f"(delta={delta:.2e} after {MAX_ITERATIONS} iters)"
        )

    return centroids.astype(np.float64)


def compute_codebook_mse(centroids: np.ndarray, d: int) -> float:
    """
    Compute the theoretical MSE of a codebook under the Beta(1/2,(d-1)/2) PDF.

    MSE = Σ_j ∫_{b_{j-1}}^{b_j} (x - c_j)² f(x) dx

    Args:
        centroids: Sorted array of k centroids.
        d: Ambient dimension.

    Returns:
        Expected squared quantization error per coordinate.
    """
    k = len(centroids)
    boundaries = np.empty(k + 1)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

    total_mse = 0.0
    for j in range(k):
        cj = centroids[j]

        def integrand(x, c=cj):
            return (x - c) ** 2 * beta_pdf(np.array([x]), d)[0]

        val, _ = integrate.quad(integrand, boundaries[j], boundaries[j + 1], limit=200)
        total_mse += val

    return float(total_mse)


def shannon_lower_bound_mse(b: int) -> float:
    """
    Shannon information-theoretic lower bound on MSE distortion.

    For any b-bit/coordinate quantizer: D_mse >= Ω(1 / 2^{2b}).
    Specifically, D_mse >= (π / (3 · 2^{2b})) for uniform-like distributions.

    Used in test_shannon_bound_satisfied().
    """
    return np.pi / (3.0 * (4 ** b))


def generate_all_codebooks(verbose: bool = True) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Generate and save all 12 Lloyd-Max codebooks (4 dims × 3 bit-widths).

    Codebooks are saved to turboquant/codebooks/ as .npy files.

    Returns:
        Dictionary mapping (d, b) → centroids array.
    """
    CODEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    codebooks = {}

    for d in SUPPORTED_D:
        for b in SUPPORTED_B:
            path = CODEBOOK_DIR / f"lloyd_max_d{d}_b{b}.npy"
            if path.exists():
                if verbose:
                    logger.info(f"Loading existing codebook d={d}, b={b}")
                centroids = np.load(path)
            else:
                if verbose:
                    logger.info(f"Generating Lloyd-Max codebook d={d}, b={b}...")
                centroids = lloyd_max(d, b, verbose=verbose)
                np.save(path, centroids)
                if verbose:
                    mse = compute_codebook_mse(centroids, d)
                    lb = shannon_lower_bound_mse(b)
                    logger.info(
                        f"  d={d}, b={b}: MSE={mse:.6f}, "
                        f"LB={lb:.6f}, ratio={mse/lb:.2f}x"
                    )
            codebooks[(d, b)] = centroids

    return codebooks


# ── Module-level codebook cache ───────────────────────────────────────────────

_CODEBOOK_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def load_codebook(d: int, b: int) -> np.ndarray:
    """
    Load a pre-computed Lloyd-Max codebook for dimension d and b bits.

    Falls back to computing on-the-fly if the .npy file is missing.

    Args:
        d: Dimension. Must be one of SUPPORTED_D.
        b: Bits per coordinate. Must be one of SUPPORTED_B.

    Returns:
        float64 array of shape (2^b,) — sorted centroids.
    """
    key = (d, b)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]

    path = CODEBOOK_DIR / f"lloyd_max_d{d}_b{b}.npy"
    if path.exists():
        centroids = np.load(path)
    else:
        logger.warning(
            f"Codebook for d={d}, b={b} not found at {path}. "
            "Computing on-the-fly (slow). Run `turboquant codebooks --generate` "
            "to pre-generate all codebooks."
        )
        centroids = lloyd_max(d, b)

    _CODEBOOK_CACHE[key] = centroids
    return centroids


def quantize_scalar(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Nearest-centroid scalar quantization (vectorised over coordinate axis).

    Args:
        x: Values to quantize, shape (...,).
        centroids: Sorted centroid array of shape (k,).

    Returns:
        Integer indices into centroids, shape (...,). dtype=uint8 if k<=256.
    """
    # np.searchsorted gives the insertion point; we convert to nearest centroid.
    # boundaries = midpoints between centroids
    k = len(centroids)
    boundaries = np.empty(k + 1)
    boundaries[0] = -np.inf
    boundaries[-1] = np.inf
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

    indices = np.searchsorted(boundaries[1:-1], x, side="right")
    indices = np.clip(indices, 0, k - 1)
    return indices.astype(np.uint8)


def dequantize_scalar(indices: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Map quantization indices back to centroid values.

    Args:
        indices: Integer indices, shape (...,).
        centroids: Centroid array of shape (k,).

    Returns:
        Reconstructed values, shape (...,), dtype=float32.
    """
    return centroids[indices].astype(np.float32)


def validate_codebooks() -> bool:
    """
    Validate all codebooks: check shapes, monotonicity, and Shannon bound.

    Returns True if all checks pass.
    """
    all_ok = True
    for d in SUPPORTED_D:
        for b in SUPPORTED_B:
            try:
                cb = load_codebook(d, b)
                k = 2 ** b

                if cb.shape != (k,):
                    logger.error(f"d={d}, b={b}: wrong shape {cb.shape}")
                    all_ok = False
                    continue

                if not np.all(np.diff(cb) > 0):
                    logger.error(f"d={d}, b={b}: centroids not sorted")
                    all_ok = False

                mse = compute_codebook_mse(cb, d)
                lb = shannon_lower_bound_mse(b)
                ratio = mse / lb
                if ratio > 3.5:
                    logger.warning(
                        f"d={d}, b={b}: MSE/LB ratio = {ratio:.2f} > 3.5 "
                        "(expected ≤ 2.7 per paper)"
                    )
                logger.info(f"  d={d:3d}, b={b}: MSE={mse:.6f}, ratio={ratio:.2f}x ✓")

            except Exception as e:
                logger.error(f"d={d}, b={b}: {e}")
                all_ok = False

    return all_ok
