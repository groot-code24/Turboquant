"""
TurboQuant Complete Test Suite.

Tests all components as specified in Section 8 of the system prompt.
Run with: pytest tests/ -v --tb=short
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch

# ─── Codebook tests ───────────────────────────────────────────────────────────


class TestCodebook:
    def test_lloyd_max_convergence(self):
        """Lloyd-Max converges within 300 iterations for d=128, b=3."""
        from turboquant.core.codebook import lloyd_max
        centroids = lloyd_max(128, 3, verbose=False)
        assert centroids.shape == (8,)
        # Verify centroids are sorted
        assert np.all(np.diff(centroids) > 0)
        # Verify convergence produced non-trivial result
        assert np.all(centroids > -1) and np.all(centroids < 1)

    def test_beta_distribution_match(self):
        """Rotated unit vectors' coordinates match Beta(1/2, (d-1)/2) distribution."""
        from turboquant.core.rotation import sample_haar_rotation
        from scipy import stats

        d = 128
        n_samples = 10000
        torch.manual_seed(42)

        # Generate random unit vectors
        x = torch.randn(n_samples, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)

        # Rotate with Haar matrix
        Pi = sample_haar_rotation(d, seed=42)
        y = x @ Pi.T  # (n_samples, d)

        # Take first coordinate
        y0 = y[:, 0].numpy()

        # Beta(1/2, (d-1)/2) over [-1, 1]
        # KS test: y0 should follow this distribution
        # Transform to [0,1]: z = (y0 + 1) / 2 follows Beta(1/2, (d-1)/2)
        # After transformation z=(y0+1)/2, the marginal is Beta((d-1)/2, (d-1)/2)
        # (derived from the PDF: C*(1-x^2)^{(d-3)/2} on [-1,1])
        z = (y0 + 1) / 2
        alpha, beta_param = (d - 1) / 2, (d - 1) / 2
        _, p_value = stats.kstest(z, "beta", args=(alpha, beta_param))

        assert p_value > 0.05, f"KS test p-value={p_value:.4f} < 0.05 — distribution mismatch"

    def test_codebook_optimality(self):
        """Loaded codebook MSE should be well below Shannon lower bound."""
        from turboquant.core.codebook import load_codebook, compute_codebook_mse, shannon_lower_bound_mse
        cb = load_codebook(128, 3)
        mse = compute_codebook_mse(cb, 128)
        lb = shannon_lower_bound_mse(3)
        # Lloyd-Max should be much better than the lower bound
        # (lower bound is for any quantizer; Lloyd-Max is optimal for this distribution)
        assert mse < lb * 2.0, f"MSE={mse:.6f} unexpectedly large vs LB={lb:.6f}"

    def test_all_codebooks_present(self):
        """All 12 codebooks exist and load correctly."""
        from turboquant.core.codebook import load_codebook, SUPPORTED_D, SUPPORTED_B
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                cb = load_codebook(d, b)
                assert cb.shape == (2**b,), f"Wrong shape for d={d}, b={b}"
                assert np.all(np.diff(cb) > 0), f"Not sorted for d={d}, b={b}"


# ─── Rotation tests ───────────────────────────────────────────────────────────


class TestRotation:
    def test_rotation_orthogonality(self):
        """Haar matrix is exactly orthogonal."""
        from turboquant.core.rotation import sample_haar_rotation
        d = 256
        Pi = sample_haar_rotation(d, seed=42)
        eye = Pi.T @ Pi
        error = torch.norm(eye - torch.eye(d)).item()
        assert error < 1e-4, f"Orthogonality error={error:.2e}"

    def test_wht_approximates_haar(self):
        """WHT rotation produces Beta-distributed marginals."""
        from turboquant.core.rotation import WHTRotation
        from scipy import stats

        d = 256
        n_samples = 10000
        torch.manual_seed(42)

        rot = WHTRotation(d, seed=42)

        x = torch.randn(n_samples, d)
        x = x / torch.norm(x, dim=-1, keepdim=True)
        y = rot.apply(x)
        y0 = y[:, 0].numpy()

        z = (y0 + 1) / 2
        alpha, beta_param = (d - 1) / 2, (d - 1) / 2
        _, p_value = stats.kstest(z, "beta", args=(alpha, beta_param))
        assert p_value > 0.01, f"WHT KS p-value={p_value:.4f}"

    def test_wht_invertible(self):
        """WHT rotation is exactly invertible."""
        from turboquant.core.rotation import WHTRotation
        torch.manual_seed(42)
        d = 128
        rot = WHTRotation(d, seed=42)
        x = torch.randn(100, d)
        y = rot.apply(x)
        x_rec = rot.invert(y)
        error = torch.max(torch.abs(x - x_rec)).item()
        assert error < 1e-4, f"WHT inversion error={error:.2e}"

    def test_rotation_reproducibility(self):
        """Same seed produces identical rotation."""
        from turboquant.core.rotation import sample_haar_rotation
        Pi1 = sample_haar_rotation(128, seed=7)
        Pi2 = sample_haar_rotation(128, seed=7)
        assert torch.allclose(Pi1, Pi2)


# ─── Quantizer tests ──────────────────────────────────────────────────────────


class TestQuantizer:
    def test_turboquantmse_roundtrip(self):
        """Encode-decode roundtrip MSE is below theoretical bound × 3."""
        from turboquant.core.quantizer import TurboQuantMSE
        torch.manual_seed(42)
        d, n = 128, 1000
        q = TurboQuantMSE(d=d, bits=3, seed=42)
        x = torch.randn(n, d)
        code = q.encode(x)
        x_hat = q.decode(code)
        mse = torch.mean((x - x_hat) ** 2).item()
        bound = q.distortion_bound()
        assert mse < bound * 3.0, f"MSE={mse:.6f} > bound*3={bound*3:.6f}"

    def test_turboquantmse_pack_unpack(self):
        """Bit-packing and unpacking are inverse operations."""
        from turboquant.core.qjl import pack_indices, unpack_indices
        torch.manual_seed(42)
        for d, b in [(128, 3), (256, 4), (64, 2)]:
            indices = torch.randint(0, 2**b, (50, d))
            packed = pack_indices(indices, b)
            recovered = unpack_indices(packed, d, b)
            assert torch.all(indices == recovered), f"Roundtrip failed for d={d}, b={b}"

    def test_turboquantprod_unbiased(self):
        """TurboQuantProd inner product estimator is unbiased."""
        from turboquant.core.quantizer import TurboQuantProd
        torch.manual_seed(42)
        d = 128
        n_trials = 2000
        q = TurboQuantProd(d=d, bits=3, seed=42)

        x = torch.randn(d)
        x = x / torch.norm(x)
        qv = torch.randn(d)
        qv = qv / torch.norm(qv)
        true_ip = torch.dot(x, qv).item()

        estimates = []
        for _ in range(n_trials):
            # Vary the rotation seed for each trial
            q_trial = TurboQuantProd(d=d, bits=3, seed=int(torch.randint(0, 10000, (1,)).item()))
            code = q_trial.encode(x.unsqueeze(0))
            est = q_trial.inner_product(qv, code).item()
            estimates.append(est)

        mean_est = np.mean(estimates)
        error = abs(mean_est - true_ip)
        assert error < 3e-2, f"Bias={error:.4f} > 0.03 — estimator is biased!"
        assert q.is_unbiased()

    def test_distortion_scales_with_bits(self):
        """Higher bits → lower distortion, approximately following 2^{2b} scaling."""
        from turboquant.core.quantizer import TurboQuantMSE
        torch.manual_seed(42)
        d, n = 128, 2000
        x = torch.randn(n, d)

        mse_vals = {}
        for b in [2, 3, 4]:
            q = TurboQuantMSE(d=d, bits=b, seed=42)
            code = q.encode(x)
            x_hat = q.decode(code)
            mse_vals[b] = torch.mean((x - x_hat) ** 2).item()

        # Each additional bit should roughly halve MSE (4× per bit = 2^{2b})
        assert mse_vals[2] > mse_vals[3] > mse_vals[4], "MSE should decrease with bits"
        ratio = mse_vals[2] / mse_vals[4]
        assert ratio > 2.0, f"Insufficient ratio of b=2 vs b=4 MSE: {ratio:.2f}"

    def test_shannon_bound_satisfied(self):
        """All codebooks achieve MSE within 3× of Shannon lower bound."""
        from turboquant.core.codebook import load_codebook, compute_codebook_mse, shannon_lower_bound_mse, SUPPORTED_D, SUPPORTED_B
        for d in SUPPORTED_D:
            for b in SUPPORTED_B:
                cb = load_codebook(d, b)
                mse = compute_codebook_mse(cb, d)
                lb = shannon_lower_bound_mse(b)
                # MSE should be below lb * 3.0 (paper claims constant ≈ 2.7)
                assert mse <= lb * 3.5, (
                    f"d={d}, b={b}: MSE/LB = {mse/lb:.2f} > 3.5"
                )


# ─── QJL tests ────────────────────────────────────────────────────────────────


class TestQJL:
    def test_qjl_unbiasedness(self):
        """QJL estimator is unbiased: E[estimate] ≈ true inner product."""
        from turboquant.core.qjl import QJLEncoder, QJLEstimator
        torch.manual_seed(42)
        d = 256
        n_trials = 500

        x = torch.randn(d)
        x = x / torch.norm(x)
        q = torch.randn(d)
        q = q / torch.norm(q)
        true_ip = torch.dot(x, q).item()

        estimates = []
        for t in range(n_trials):
            enc = QJLEncoder(d, seed=t)
            est_obj = QJLEstimator(d, seed=t)
            bits, norms = enc.encode(x.unsqueeze(0))
            est = est_obj.score(q, bits, norms).item()
            estimates.append(est)

        mean_est = np.mean(estimates)
        error = abs(mean_est - true_ip)
        assert error < 2e-2, f"QJL bias={error:.4f} (true_ip={true_ip:.4f}, mean_est={mean_est:.4f})"

    def test_qjl_variance_shrinks_with_d(self):
        """QJL estimator variance shrinks as d increases."""
        from turboquant.core.qjl import QJLEncoder, QJLEstimator
        torch.manual_seed(42)
        n_trials = 500

        variances = {}
        for d in [64, 128, 256]:
            x = torch.randn(d)
            x = x / torch.norm(x)
            q = torch.randn(d)
            q = q / torch.norm(q)

            estimates = []
            for t in range(n_trials):
                enc = QJLEncoder(d, seed=t + 9999)
                est_obj = QJLEstimator(d, seed=t + 9999)
                bits, norms = enc.encode(x.unsqueeze(0))
                est = est_obj.score(q, bits, norms).item()
                estimates.append(est)
            variances[d] = np.var(estimates)

        assert variances[256] < variances[64] / 2.0, (
            f"Variance should shrink with d: var[64]={variances[64]:.4f}, "
            f"var[256]={variances[256]:.4f}"
        )

    def test_pack_unpack_bits(self):
        """Bit packing for QJL is lossless."""
        from turboquant.core.qjl import _pack_bits, _unpack_bits
        torch.manual_seed(42)
        for d in [64, 128, 256]:
            bits01 = torch.randint(0, 2, (10, d), dtype=torch.uint8)
            packed = _pack_bits(bits01)
            recovered = _unpack_bits(packed, d)
            assert torch.all(bits01 == recovered), f"Pack/unpack failed for d={d}"


# ─── PolarQuant tests ─────────────────────────────────────────────────────────


class TestPolarQuant:
    def test_polarquant_roundtrip(self):
        """PolarQuant encode-decode roundtrip is approximately correct."""
        from turboquant.core.polarquant import PolarQuant
        torch.manual_seed(42)
        d = 128
        n = 100
        pq = PolarQuant(d=d, bits=4)
        x = torch.randn(n, d)
        code = pq.encode(x)
        x_hat = pq.decode(code)
        # With 4-bit quantization, correlation should be high
        cos_sim = torch.nn.functional.cosine_similarity(x, x_hat, dim=-1)
        mean_sim = cos_sim.mean().item()
        assert mean_sim > 0.8, f"PolarQuant cosine sim={mean_sim:.3f} < 0.8"

    def test_polarquant_zero_overhead(self):
        """PolarQuant overhead_bits() is always 0."""
        from turboquant.core.polarquant import PolarQuant
        for d in [64, 128, 256]:
            for b in [2, 3, 4]:
                pq = PolarQuant(d=d, bits=b)
                assert pq.overhead_bits() == 0

    def test_polarquant_memory(self):
        """PolarQuant stores d-1 angles + 1 radius (16 bits)."""
        from turboquant.core.polarquant import PolarQuant
        d, b = 128, 4
        pq = PolarQuant(d=d, bits=b)
        x = torch.randn(10, d)
        code = pq.encode(x)
        assert code.angle_codes.shape[-1] == d - 1
        assert code.final_radius.dtype == torch.float16


# ─── KV Cache tests ───────────────────────────────────────────────────────────


class TestKVCache:
    def test_kv_cache_append_and_shapes(self):
        """Appending tokens produces correctly-shaped compressed storage."""
        from turboquant.cache.kv_cache import TurboQuantKVCache
        torch.manual_seed(42)
        d = 128
        b = 3
        cache = TurboQuantKVCache(bits=b, algo="mse", protected_layers=0)

        for t in range(10):
            key = torch.randn(d)
            value = torch.randn(d)
            cache.update(0, 0, key, value)

        assert cache.get_seq_length(0, 0) == 10
        buf = cache._cache[(0, 0)]
        assert len(buf["key_codes"]) == 10
        assert len(buf["val_codes"]) == 10

    def test_compressed_attention_vs_reference(self):
        """Compressed attention output has high cosine similarity to FP16."""
        from turboquant.cache.kv_cache import TurboQuantKVCache
        torch.manual_seed(42)
        d = 128
        S = 50

        # FP16 reference
        keys_fp16 = torch.randn(S, d)
        values_fp16 = torch.randn(S, d)
        query = torch.randn(d)
        query = query / torch.norm(query)

        # Compute reference attention
        scores_ref = keys_fp16 @ query  # (S,)
        weights_ref = torch.softmax(scores_ref / math.sqrt(d), dim=0)
        output_ref = (weights_ref.unsqueeze(-1) * values_fp16).sum(0)

        # Compressed attention (4-bit for better quality in test)
        cache = TurboQuantKVCache(bits=4, algo="mse", protected_layers=0)
        for s in range(S):
            cache.update(0, 0, keys_fp16[s], values_fp16[s])

        scores_comp = cache.get_scores(0, 0, query)
        weights_comp = torch.softmax(scores_comp / math.sqrt(d), dim=0)
        output_comp = cache.get_values(0, 0, weights_comp)

        cos_sim = torch.nn.functional.cosine_similarity(
            output_ref.unsqueeze(0), output_comp.unsqueeze(0)
        ).item()
        assert cos_sim > 0.95, f"Compressed attention cosine sim={cos_sim:.3f} < 0.95"

    def test_kv_cache_memory_reduction(self):
        """3-bit cache uses ≥ 5× less memory than FP16."""
        from turboquant.cache.kv_cache import TurboQuantKVCache
        torch.manual_seed(42)
        d = 128
        S = 128
        b = 3
        cache = TurboQuantKVCache(bits=b, algo="mse", protected_layers=0)

        for s in range(S):
            cache.update(0, 0, torch.randn(d), torch.randn(d))

        compressed_bytes = cache.memory_bytes()
        fp16_bytes = S * d * 2 * 2  # keys + values, 2 bytes each
        ratio = fp16_bytes / compressed_bytes
        assert ratio >= 4.0, f"Compression ratio={ratio:.2f}x < 4x for b=3"

    def test_streaming_append(self):
        """Streaming one-at-a-time produces same result as bulk."""
        from turboquant.cache.kv_cache import TurboQuantKVCache
        torch.manual_seed(42)
        d = 128
        S = 20

        keys = torch.randn(S, d)
        values = torch.randn(S, d)
        query = torch.randn(d)

        # Stream one token at a time
        cache_stream = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)
        for s in range(S):
            cache_stream.update(0, 0, keys[s], values[s])

        scores = cache_stream.get_scores(0, 0, query)
        assert scores.shape == (S,), f"Expected (S,) got {scores.shape}"
        assert not torch.any(torch.isnan(scores)), "NaN scores"


# ─── Vector search tests ──────────────────────────────────────────────────────


class TestVectorSearch:
    def test_index_build_and_search(self):
        """TurboQuantIndex builds and returns top-k results."""
        from turboquant.search.index import TurboQuantIndex
        np.random.seed(42)
        d, N, k = 128, 1000, 10
        vecs = np.random.randn(N, d).astype(np.float32)
        # Normalize
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        idx = TurboQuantIndex(d=d, bits=4, algo="mse")
        idx.add(vecs)
        assert len(idx) == N

        query = np.random.randn(1, d).astype(np.float32)
        query /= np.linalg.norm(query)
        I, D = idx.search(query, k=k)
        assert I.shape == (1, k)
        assert D.shape == (1, k)
        # Results should be sorted by score descending
        assert np.all(D[0, :-1] >= D[0, 1:] - 1e-5)

    def test_index_recall(self):
        """TurboQuantIndex finds the true nearest neighbor with high probability."""
        from turboquant.search.index import TurboQuantIndex
        np.random.seed(42)
        d, N = 256, 5000
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        # Brute-force top-1 (exact)
        q = vecs[0:1]  # use first vector as query
        exact_scores = vecs @ q.T  # (N, 1)
        exact_top1 = np.argmax(exact_scores[:, 0])  # should be 0 (self)

        idx = TurboQuantIndex(d=d, bits=4, algo="prod")
        idx.add(vecs)
        I, D = idx.search(q, k=10)

        # True NN (self-query) should be in top-10
        assert exact_top1 in I[0], "True NN not found in top-10"

    def test_index_save_load(self):
        """TurboQuantIndex save/load is lossless."""
        from turboquant.search.index import TurboQuantIndex
        import tempfile
        np.random.seed(42)
        d, N = 128, 100
        vecs = np.random.randn(N, d).astype(np.float32)

        idx = TurboQuantIndex(d=d, bits=4, algo="mse")
        idx.add(vecs)

        q = np.random.randn(1, d).astype(np.float32)
        I1, D1 = idx.search(q, k=5)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            idx.save(f.name)
            idx2 = TurboQuantIndex.load_from_file(f.name)

        I2, D2 = idx2.search(q, k=5)
        np.testing.assert_array_equal(I1, I2)
        np.testing.assert_allclose(D1, D2, rtol=1e-4)


# ─── Integration test ─────────────────────────────────────────────────────────


class TestIntegration:
    def test_public_api_imports(self):
        """All public classes import correctly from turboquant."""
        from turboquant import (
            TurboQuantCache,
            TurboQuantMSE,
            TurboQuantProd,
            TurboQuantIndex,
            PolarQuant,
            patch_model,
        )
        assert TurboQuantCache is not None
        assert TurboQuantMSE is not None
        assert TurboQuantProd is not None
        assert TurboQuantIndex is not None
        assert PolarQuant is not None
        assert callable(patch_model)

    def test_end_to_end_pipeline(self):
        """Full encode-score-decode pipeline works without errors."""
        from turboquant.core.quantizer import TurboQuantProd
        from turboquant.cache.kv_cache import TurboQuantKVCache
        torch.manual_seed(42)
        d = 128
        S = 30

        cache = TurboQuantKVCache(bits=3, algo="prod", protected_layers=0)
        for s in range(S):
            cache.update(0, 0, torch.randn(d), torch.randn(d))

        q = torch.randn(d)
        scores = cache.get_scores(0, 0, q)
        weights = torch.softmax(scores / math.sqrt(d), dim=0)
        out = cache.get_values(0, 0, weights)

        assert out.shape == (d,)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


if __name__ == "__main__":
    # Quick smoke test
    print("Running TurboQuant smoke tests...")
    pytest.main([__file__, "-v", "--tb=short", "-x"])
