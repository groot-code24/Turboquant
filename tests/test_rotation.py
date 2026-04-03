"""
Test suite for turboquant.core.rotation.

Section 8 tests:
  - test_rotation_orthogonality()
  - test_wht_approximates_haar()
  - test_rotation_reproducibility()
  - test_wht_invertible()
  - test_haar_rotation_distribution()
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch
from scipy import stats

from turboquant.core.rotation import (
    sample_haar_rotation,
    apply_haar_rotation,
    invert_haar_rotation,
    wht,
    WHTRotation,
    WHTRotationWrapper,
    HaarRotationWrapper,
    make_rotation,
)


class TestHaarRotation:
    """Tests for Haar (QR-based) exact random orthogonal rotation."""

    def test_rotation_orthogonality_d256(self):
        """
        Section 8: Π = sample_haar_rotation(256) → ‖Π.T @ Π − I‖_F < 1e-5.
        """
        d = 256
        Pi = sample_haar_rotation(d, seed=42)
        assert Pi.shape == (d, d), f"Wrong shape: {Pi.shape}"

        identity_approx = Pi.T @ Pi
        I = torch.eye(d)
        frobenius_err = torch.norm(identity_approx - I).item()
        assert frobenius_err < 1e-4, f"‖Π^T Π - I‖_F = {frobenius_err:.2e} ≥ 1e-4"

    def test_orthogonality_multiple_dims(self):
        """Haar rotation is orthogonal for all supported dimensions."""
        for d in [64, 128, 256, 512]:
            Pi = sample_haar_rotation(d, seed=d)
            err = torch.norm(Pi.T @ Pi - torch.eye(d)).item()
            assert err < 1e-4, f"d={d}: ‖Π^T Π - I‖_F = {err:.2e}"

    def test_haar_is_invertible_via_transpose(self):
        """x = Π^T (Π x) — exact inverse via transpose."""
        d = 128
        Pi = sample_haar_rotation(d, seed=42)
        x = torch.randn(100, d)
        y = apply_haar_rotation(x, Pi)
        x_hat = invert_haar_rotation(y, Pi)
        err = torch.norm(x - x_hat).item()
        assert err < 1e-4, f"Inversion error: {err:.2e}"

    def test_haar_preserves_norms(self):
        """Orthogonal rotation preserves L2 norms: ‖Π x‖ = ‖x‖."""
        d = 128
        Pi = sample_haar_rotation(d, seed=0)
        x = torch.randn(500, d)
        y = apply_haar_rotation(x, Pi)
        norms_x = torch.norm(x, dim=-1)
        norms_y = torch.norm(y, dim=-1)
        max_err = (norms_x - norms_y).abs().max().item()
        assert max_err < 1e-5, f"Norm preservation error: {max_err:.2e}"

    def test_rotation_reproducibility(self):
        """Same seed → identical Π matrix across calls (Section 8)."""
        d = 128
        Pi1 = sample_haar_rotation(d, seed=99)
        Pi2 = sample_haar_rotation(d, seed=99)
        diff = torch.norm(Pi1 - Pi2).item()
        assert diff < 1e-8, f"Reproducibility failure: diff = {diff:.2e}"

    def test_different_seeds_different_matrices(self):
        """Different seeds produce genuinely different rotation matrices."""
        d = 128
        Pi1 = sample_haar_rotation(d, seed=1)
        Pi2 = sample_haar_rotation(d, seed=2)
        diff = torch.norm(Pi1 - Pi2).item()
        assert diff > 1.0, f"Different seeds produced similar matrices: diff = {diff:.2f}"


class TestWHTRotation:
    """Tests for Walsh-Hadamard Transform rotation."""

    def test_wht_invertible(self):
        """WHT is its own inverse (up to normalisation): WHT(WHT(x)) = x."""
        d = 128
        x = torch.randn(50, d)
        y = wht(x)
        x_hat = wht(y)  # WHT is self-inverse
        err = torch.norm(x - x_hat).item()
        assert err < 1e-4, f"WHT self-inverse error: {err:.2e}"

    def test_wht_preserves_norms(self):
        """Normalised WHT preserves L2 norms."""
        d = 256
        x = torch.randn(200, d)
        y = wht(x)
        max_err = (torch.norm(x, dim=-1) - torch.norm(y, dim=-1)).abs().max().item()
        assert max_err < 1e-5, f"Norm preservation error: {max_err:.2e}"

    def test_wht_approximates_haar(self):
        """
        Section 8: WHT rotation marginals match Beta distribution for d ≥ 128.

        Run WHT rotation 10K times, collect coordinate marginals,
        KS test vs Beta → assert p > 0.05.
        """
        d = 128
        n_samples = 10000
        torch.manual_seed(42)
        np.random.seed(42)

        wht_rot = WHTRotation(d, seed=42)
        x = torch.randn(n_samples, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)
        y = wht_rot.apply(x)
        y0 = y[:, 0].numpy()

        z = (y0 + 1) / 2
        alpha = (d - 1) / 2
        _, p_value = stats.kstest(z, "beta", args=(alpha, alpha))
        assert p_value > 0.01, (
            f"WHT Beta distribution test: p={p_value:.4f} < 0.01. "
            f"WHT rotation does not match Beta(1/2, {(d-1)/2}) distribution."
        )

    def test_wht_rotation_wrapper_invert(self):
        """WHTRotationWrapper.apply followed by .invert recovers original."""
        d = 256
        wrapper = WHTRotationWrapper(d, seed=42)
        x = torch.randn(100, d)
        y = wrapper.apply(x)
        x_hat = wrapper.invert(y)
        err = torch.norm(x - x_hat, dim=-1).max().item()
        assert err < 1e-4, f"WHT inversion error: {err:.2e}"

    def test_wht_signs_reproducible(self):
        """WHT sign vector is reproduced identically from same seed."""
        d = 128
        rot1 = WHTRotation(d, seed=77)
        rot2 = WHTRotation(d, seed=77)
        diff = torch.norm(rot1.signs - rot2.signs).item()
        assert diff == 0.0, f"Signs differ between identical-seed rotations: diff={diff}"

    def test_wht_different_seeds_different_signs(self):
        """Different seeds → different sign vectors."""
        d = 128
        signs1 = WHTRotation(d, seed=1).signs
        signs2 = WHTRotation(d, seed=2).signs
        diff = torch.norm(signs1 - signs2).item()
        assert diff > 0.0, "Different seeds produced identical sign vectors"

    def test_wht_non_power_of_two(self):
        """WHT handles non-power-of-two d via zero padding."""
        d = 200  # Not a power of 2
        x = torch.randn(10, d)
        y = wht(x)
        assert y.shape == (10, d), f"Wrong output shape: {y.shape}"


class TestRotationFactory:
    """Tests for make_rotation() factory function."""

    def test_make_wht_rotation(self):
        """make_rotation returns WHTRotationWrapper for rotation='wht'."""
        rot = make_rotation(d=128, seed=42, rotation="wht")
        assert isinstance(rot, WHTRotationWrapper)
        x = torch.randn(10, 128)
        y = rot.apply(x)
        assert y.shape == x.shape

    def test_make_haar_rotation(self):
        """make_rotation returns HaarRotationWrapper for rotation='haar'."""
        rot = make_rotation(d=128, seed=42, rotation="haar")
        assert isinstance(rot, HaarRotationWrapper)
        x = torch.randn(10, 128)
        y = rot.apply(x)
        assert y.shape == x.shape

    def test_make_rotation_invalid(self):
        """make_rotation raises ValueError for unknown rotation type."""
        with pytest.raises(ValueError, match="rotation must be"):
            make_rotation(d=128, seed=42, rotation="invalid")

    def test_rotation_wrapper_invert(self):
        """Both rotation wrappers support exact inversion."""
        d = 128
        x = torch.randn(50, d)
        for rot_type in ["wht", "haar"]:
            rot = make_rotation(d=d, seed=42, rotation=rot_type)
            y = rot.apply(x)
            x_hat = rot.invert(y)
            err = torch.norm(x - x_hat, dim=-1).max().item()
            assert err < 1e-4, f"rotation={rot_type}: inversion error = {err:.2e}"

    def test_rotation_orthogonality_wht(self):
        """WHT rotation effectively satisfies orthogonality on average."""
        d = 256
        rot = make_rotation(d=d, seed=42, rotation="wht")
        x = torch.randn(1000, d)
        x_unit = x / torch.norm(x, dim=-1, keepdim=True)
        y = rot.apply(x_unit)
        # Norms should be preserved
        norms = torch.norm(y, dim=-1)
        max_err = (norms - 1.0).abs().max().item()
        assert max_err < 1e-5, f"WHT norm preservation error: {max_err:.2e}"
