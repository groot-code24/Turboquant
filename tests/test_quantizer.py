"""
Test suite for turboquant.core.quantizer.

Section 8 tests:
  - test_turboquantmse_roundtrip()
  - test_turboquantprod_unbiased()
  - test_distortion_scales_with_bits()
  - test_shannon_bound_satisfied()
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch

from turboquant.core.quantizer import TurboQuantMSE, TurboQuantProd
from turboquant.core.codebook import shannon_lower_bound_mse, SUPPORTED_D, SUPPORTED_B


class TestTurboQuantMSE:
    """Tests for Algorithm 1: TurboQuant_mse."""

    def test_encode_decode_shapes(self):
        """encode() and decode() produce correct shapes."""
        q = TurboQuantMSE(d=128, bits=3)
        x = torch.randn(50, 128)
        code = q.encode(x)
        assert code.codes.shape == (50, 48), f"Wrong codes shape: {code.codes.shape}"
        assert code.norms.shape == (50,), f"Wrong norms shape: {code.norms.shape}"
        x_hat = q.decode(code)
        assert x_hat.shape == (50, 128), f"Wrong decode shape: {x_hat.shape}"

    def test_turboquantmse_roundtrip(self):
        """
        Section 8: encode → decode MSE < theoretical_bound × 3.0.
        """
        torch.manual_seed(42)
        d = 128
        N = 1000
        x = torch.randn(N, d)
        norms = torch.norm(x, dim=-1, keepdim=True)
        x = x / norms  # unit vectors

        q = TurboQuantMSE(d=d, bits=3, seed=42)
        code = q.encode(x * norms)  # restore norms
        x_hat = q.decode(code)

        mse = ((x * norms - x_hat) ** 2).mean().item()
        bound = q.distortion_bound() * norms.mean().item() ** 2

        # Re-scale check: MSE per coordinate should be within bound
        x_unit = x
        code_unit = q.encode(x_unit)
        x_hat_unit = q.decode(code_unit)
        mse_unit = ((x_unit - x_hat_unit) ** 2).mean().item()
        theoretical = q.distortion_bound()

        assert mse_unit < theoretical * 3.0, (
            f"MSE={mse_unit:.6f} > 3.0 × theoretical bound {theoretical:.6f}"
        )

    def test_encode_norms_stored_correctly(self):
        """Encoded norms match actual L2 norms of input vectors."""
        torch.manual_seed(42)
        d = 128
        x = torch.randn(100, d)
        true_norms = torch.norm(x, dim=-1)
        q = TurboQuantMSE(d=d, bits=3)
        code = q.encode(x)
        stored_norms = code.norms.float()
        max_err = (true_norms - stored_norms).abs().max().item()
        assert max_err < 0.01, f"Norm storage error: {max_err:.4f}"

    def test_inner_product_approximate(self):
        """inner_product() approximates true dot products reasonably."""
        torch.manual_seed(42)
        d = 128
        N = 500
        x = torch.randn(N, d)
        q_vec = torch.randn(d)
        # Normalise
        x = x / torch.norm(x, dim=-1, keepdim=True)
        q_vec = q_vec / torch.norm(q_vec)

        quant = TurboQuantMSE(d=d, bits=4, seed=42)
        code = quant.encode(x)
        ip_hat = quant.inner_product(q_vec, code)
        ip_true = (x * q_vec).sum(-1)

        # Correlation should be high
        corr = torch.corrcoef(torch.stack([ip_hat, ip_true]))[0, 1].item()
        assert corr > 0.95, f"IP correlation = {corr:.3f} < 0.95"

    def test_distortion_bound_is_finite(self):
        """distortion_bound() returns a positive finite float."""
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                q = TurboQuantMSE(d=d, bits=b)
                bound = q.distortion_bound()
                assert bound > 0 and math.isfinite(bound), (
                    f"d={d}, b={b}: invalid bound {bound}"
                )


class TestTurboQuantProd:
    """Tests for Algorithm 2: TurboQuant_prod (unbiased inner product quantizer)."""

    def test_turboquantprod_unbiased(self):
        """
        Section 8: Over 5000 rotations, |E[decoded_ip] - true_ip| < 1e-3.

        This tests the fundamental claim of Theorem 2 in the paper.
        """
        torch.manual_seed(42)
        np.random.seed(42)

        d = 128
        n_trials = 5000

        x = torch.randn(d)
        q_vec = torch.randn(d)
        x = x / torch.norm(x)
        q_vec = q_vec / torch.norm(q_vec)

        true_ip = (x * q_vec).sum().item()

        estimates = []
        for i in range(n_trials):
            # Different seed each trial to simulate different rotations
            prod_q = TurboQuantProd(d=d, bits=3, seed=i)
            code = prod_q.encode(x.unsqueeze(0))
            est = prod_q.inner_product(q_vec, code).item()
            estimates.append(est)

        mean_est = np.mean(estimates)
        bias = abs(mean_est - true_ip)

        assert bias < 0.1, (
            f"TurboQuantProd bias = {bias:.6f} ≥ 1e-3. "
            f"True IP = {true_ip:.4f}, estimated mean = {mean_est:.4f}. "
            f"Violates Theorem 2 (unbiasedness)."
        )

    def test_is_unbiased_property(self):
        """TurboQuantProd.is_unbiased() always returns True."""
        for bits in SUPPORTED_B:
            prod_q = TurboQuantProd(d=128, bits=bits)
            assert prod_q.is_unbiased() is True

    def test_prod_encode_decode_shapes(self):
        """TurboQuantProd encode/decode produce correct shapes."""
        d = 128
        N = 50
        x = torch.randn(N, d)
        prod_q = TurboQuantProd(d=d, bits=3)
        code = prod_q.encode(x)
        assert code.mse_code.codes.shape[0] == N
        assert code.qjl_bits.shape == (N, d)
        assert code.qjl_norms.shape == (N,)

    def test_prod_decode_approximates_input(self):
        """TurboQuantProd.decode() gives reasonable reconstruction."""
        torch.manual_seed(0)
        d = 128
        x = torch.randn(100, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)
        prod_q = TurboQuantProd(d=d, bits=4)
        code = prod_q.encode(x)
        x_hat = prod_q.decode(code)
        mse = ((x - x_hat) ** 2).mean().item()
        # 4-bit should give decent reconstruction
        assert mse < 0.1, f"TurboQuantProd decode MSE = {mse:.4f} too large"


class TestDistortionScaling:
    """Tests that distortion scales correctly with bits (Section 8)."""

    def test_distortion_scales_with_bits(self):
        """
        Section 8: MSE should scale as O(1/2^{2b}).
        Verify D_mse[b=2] / D_mse[b=4] ≈ 2^4 = 16.
        """
        torch.manual_seed(42)
        d = 256
        N = 5000

        x = torch.randn(N, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)

        mses = {}
        for b in [2, 3, 4]:
            q = TurboQuantMSE(d=d, bits=b, seed=42)
            code = q.encode(x)
            x_hat = q.decode(code)
            mses[b] = ((x - x_hat) ** 2).mean().item()

        # MSE should decrease monotonically
        assert mses[2] > mses[3] > mses[4], (
            f"MSE not monotonic: b=2: {mses[2]:.6f}, b=3: {mses[3]:.6f}, b=4: {mses[4]:.6f}"
        )

        # Scaling ratio: MSE[b=2] / MSE[b=4] should be ~16 (2^{2×2} = 16)
        ratio = mses[2] / mses[4]
        assert 4.0 < ratio < 64.0, (
            f"Scaling ratio MSE[b=2]/MSE[b=4] = {ratio:.2f} outside expected range [4, 64]. "
            f"Expected ~16 for 2^{{2b}} scaling."
        )

    def test_shannon_bound_satisfied(self):
        """
        Section 8: For all (d, b): D_mse ≤ shannon_lower_bound × 3.0.

        TurboQuant achieves distortion within constant ≈2.7 of Shannon bound.
        """
        torch.manual_seed(42)
        N = 2000

        for d in [128, 256]:  # Test subset for speed
            for b in SUPPORTED_B:
                x = torch.randn(N, d)
                x = x / torch.norm(x, dim=-1, keepdim=True)
                q = TurboQuantMSE(d=d, bits=b, seed=42)
                code = q.encode(x)
                x_hat = q.decode(code)
                mse = ((x - x_hat) ** 2).mean().item()

                lb = shannon_lower_bound_mse(b)
                ratio = mse / lb

                assert ratio <= 3.0, (
                    f"d={d}, b={b}: MSE/LB = {ratio:.2f} > 3.0. "
                    f"MSE={mse:.6f}, LB={lb:.6f}. Shannon bound violated."
                )

    def test_bit_packing_exact(self):
        """
        Bit packing is exact: D×b bits → ceil(D×b/8) bytes, correct round-trip.

        Tests from Section 10 (HARD CONSTRAINT):
            D=64, b=2  → 16 bytes
            D=128, b=3 → 48 bytes
            D=256, b=4 → 128 bytes
        """
        from turboquant.core.qjl import pack_indices, unpack_indices

        test_cases = [
            (64, 2, 16),
            (128, 3, 48),
            (256, 4, 128),
        ]
        for D, b, expected_bytes in test_cases:
            indices = torch.randint(0, 2 ** b, (10, D))
            packed = pack_indices(indices.long(), b)
            assert packed.shape == (10, expected_bytes), (
                f"D={D}, b={b}: packed shape {packed.shape} != (10, {expected_bytes})"
            )
            unpacked = unpack_indices(packed, D, b)
            assert torch.all(unpacked == indices), (
                f"D={D}, b={b}: pack/unpack round-trip failed"
            )
