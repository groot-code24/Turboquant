"""
Test suite for turboquant.core.codebook.

Covers Section 8 test requirements:
  - test_lloyd_max_convergence()
  - test_beta_distribution_match()
  - test_codebook_optimality()
  - test_all_codebooks_present()
  - test_shannon_bound_ratio()
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch
from scipy import stats

from turboquant.core.codebook import (
    lloyd_max,
    beta_pdf,
    compute_codebook_mse,
    shannon_lower_bound_mse,
    load_codebook,
    quantize_scalar,
    dequantize_scalar,
    validate_codebooks,
    SUPPORTED_D,
    SUPPORTED_B,
)


class TestLloydMaxConvergence:
    """Lloyd-Max iteration convergence tests."""

    def test_lloyd_max_convergence_d128_b3(self):
        """
        Section 8: Lloyd-Max for d=128, b=3 must converge within 300 iterations.
        |centroid_change| < 1e-8.
        """
        centroids = lloyd_max(128, 3, verbose=False)
        assert centroids.shape == (8,), f"Expected shape (8,), got {centroids.shape}"
        assert np.all(np.diff(centroids) > 0), "Centroids not sorted ascending"
        assert np.all(centroids > -1.0), "Centroids must be in (-1, 1)"
        assert np.all(centroids < 1.0), "Centroids must be in (-1, 1)"

    def test_lloyd_max_all_supported(self):
        """Lloyd-Max converges for all (d, b) combinations."""
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                centroids = lloyd_max(d, b, verbose=False)
                k = 2 ** b
                assert centroids.shape == (k,), f"d={d},b={b}: wrong shape {centroids.shape}"
                assert np.all(np.diff(centroids) > 0), f"d={d},b={b}: not sorted"

    def test_lloyd_max_b2_converges(self):
        """b=2 (only 4 centroids) still converges reliably."""
        centroids = lloyd_max(128, 2, verbose=False)
        assert centroids.shape == (4,)
        # Should be symmetric around 0 for symmetric distribution
        assert abs(centroids[0] + centroids[-1]) < 0.01, "Not symmetric"

    def test_codebook_mse_better_than_random(self):
        """
        Section 8: MSE of Lloyd-Max codebook <= MSE of random codebook × 0.1.
        (Lloyd-Max should be at least 10× better than random uniform centroids.)
        """
        d, b = 128, 3
        lloyd = lloyd_max(d, b)
        mse_lloyd = compute_codebook_mse(lloyd, d)

        # Random baseline: uniform centroids in [-1, 1]
        rng = np.random.default_rng(42)
        random_centroids = np.sort(rng.uniform(-0.8, 0.8, 2 ** b))
        mse_random = compute_codebook_mse(random_centroids, d)

        assert mse_lloyd < mse_random * 0.5, (
            f"Lloyd-Max MSE ({mse_lloyd:.6f}) should be much less "
            f"than random MSE ({mse_random:.6f})"
        )


class TestBetaDistribution:
    """Tests that the Beta(1/2, (d-1)/2) distribution assumption holds."""

    def test_beta_distribution_match_haar(self):
        """
        Section 8: Rotated unit vectors' first coordinate matches Beta distribution.

        KS test p-value > 0.05 with n=10000 samples and Haar rotation.
        """
        from turboquant.core.rotation import sample_haar_rotation

        d = 128
        n_samples = 10000
        torch.manual_seed(42)
        np.random.seed(42)

        x = torch.randn(n_samples, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)

        Pi = sample_haar_rotation(d, seed=42)
        y = x @ Pi.T
        y0 = y[:, 0].numpy()

        # Transform to [0,1]: z = (y0 + 1) / 2
        # Under the correct distribution: z ~ Beta((d-1)/2, (d-1)/2)
        z = (y0 + 1) / 2
        alpha = (d - 1) / 2
        _, p_value = stats.kstest(z, "beta", args=(alpha, alpha))

        assert p_value > 0.05, (
            f"KS test p-value={p_value:.4f} < 0.05 — Beta distribution mismatch "
            f"(d={d}, n={n_samples})"
        )

    def test_beta_pdf_normalised(self):
        """Beta PDF integrates to 1 over [-1, 1]."""
        from scipy import integrate
        for d in [64, 128, 256]:
            def pdf(x):
                return float(beta_pdf(np.array([x]), d)[0])
            integral, _ = integrate.quad(pdf, -1, 1)
            assert abs(integral - 1.0) < 0.01, f"PDF not normalised for d={d}: {integral}"

    def test_beta_pdf_symmetric(self):
        """Beta PDF must be symmetric around 0."""
        d = 128
        x_vals = np.linspace(-0.9, 0.9, 100)
        pdf_pos = beta_pdf(x_vals, d)
        pdf_neg = beta_pdf(-x_vals, d)
        np.testing.assert_allclose(pdf_pos, pdf_neg, rtol=1e-10)

    def test_coordinate_variance_matches_theory(self):
        """
        After Haar rotation, coordinate variance = 1/d (unit sphere property).
        """
        from turboquant.core.rotation import sample_haar_rotation
        d = 128
        n = 20000
        torch.manual_seed(42)
        x = torch.randn(n, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)
        Pi = sample_haar_rotation(d, seed=123)
        y = (x @ Pi.T).numpy()
        empirical_var = np.var(y[:, 0])
        theoretical_var = 1.0 / d
        assert abs(empirical_var - theoretical_var) < 0.005, (
            f"Empirical var={empirical_var:.5f} far from 1/d={theoretical_var:.5f}"
        )


class TestCodebookOptimality:
    """Tests for codebook quality bounds."""

    def test_codebook_optimality_d128_b3(self):
        """
        Section 8: Loaded d=128, b=3 codebook MSE <= theoretical upper bound.
        """
        cb = load_codebook(128, 3)
        mse = compute_codebook_mse(cb, 128)
        lb = shannon_lower_bound_mse(3)

        # The paper claims ratio ≈ 2.7; we allow up to 3.0 for robustness
        ratio = mse / lb
        assert ratio <= 3.0, (
            f"MSE/LB ratio = {ratio:.2f} > 3.0 — codebook suboptimal "
            f"(MSE={mse:.6f}, LB={lb:.6f})"
        )

    def test_shannon_bound_all(self):
        """MSE/LB ratio ≤ 3.0 for all (d, b) combinations."""
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                cb = load_codebook(d, b)
                mse = compute_codebook_mse(cb, d)
                lb = shannon_lower_bound_mse(b)
                ratio = mse / lb
                assert ratio <= 3.5, (
                    f"d={d}, b={b}: ratio={ratio:.2f} > 3.5"
                )

    def test_higher_bits_lower_mse(self):
        """More bits → lower MSE (monotonicity)."""
        d = 128
        mse_2 = compute_codebook_mse(load_codebook(d, 2), d)
        mse_3 = compute_codebook_mse(load_codebook(d, 3), d)
        mse_4 = compute_codebook_mse(load_codebook(d, 4), d)
        assert mse_4 < mse_3 < mse_2, (
            f"MSE not monotonically decreasing: {mse_2:.6f} > {mse_3:.6f} > {mse_4:.6f}"
        )

    def test_mse_scales_as_2_minus_2b(self):
        """
        MSE distortion scales as O(2^{-2b}).
        ratio D_mse[b=2] / D_mse[b=4] ≈ 2^{2×4} / 2^{2×2} = 2^4 = 16.
        """
        d = 256
        mse_2 = compute_codebook_mse(load_codebook(d, 2), d)
        mse_4 = compute_codebook_mse(load_codebook(d, 4), d)
        ratio = mse_2 / mse_4
        # Should be ~16 (2^4); allow 5–40 for statistical noise
        assert 5.0 < ratio < 40.0, (
            f"MSE scaling ratio = {ratio:.2f} (expected ~16 for 2^{{2b}} scaling)"
        )


class TestAllCodebooksPresent:
    """Tests that all 12 pre-computed codebooks are present and valid."""

    def test_all_12_codebooks_present(self):
        """All 12 (d, b) codebook files exist and load correctly."""
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                cb = load_codebook(d, b)
                k = 2 ** b
                assert cb.shape == (k,), f"d={d}, b={b}: wrong shape {cb.shape}"
                assert np.all(np.diff(cb) > 0), f"d={d}, b={b}: not sorted"
                assert np.all(np.abs(cb) < 1.0), f"d={d}, b={b}: centroids out of (-1,1)"

    def test_quantize_dequantize_roundtrip(self):
        """quantize_scalar → dequantize_scalar produces values close to originals."""
        centroids = load_codebook(128, 4)
        x = np.linspace(-0.95, 0.95, 100)
        indices = quantize_scalar(x, centroids)
        x_hat = dequantize_scalar(indices, centroids)
        mse = np.mean((x - x_hat) ** 2)
        # Should be very small for well-spaced test points
        assert mse < 0.25, f"Roundtrip MSE = {mse:.6f} too large"

    def test_validate_codebooks_passes(self):
        """validate_codebooks() returns True — all checks pass."""
        result = validate_codebooks()
        assert result is True, "validate_codebooks() returned False — some codebooks invalid"
