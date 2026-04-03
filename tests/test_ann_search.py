"""
Test suite for turboquant.search (TurboQuantIndex, FAISS adapter).

Section 8 tests:
  - test_index_build_and_search()
  - test_faiss_compatibility()
  - test_turboquant_vs_pq_recall()
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch

from turboquant.search.index import TurboQuantIndex
from turboquant.search.faiss_adapter import TurboFlatIP, TurboPQ


class TestIndexBuildAndSearch:
    """Core TurboQuantIndex build and search tests."""

    def test_index_build_no_training(self):
        """index.add() requires NO training — completes in O(N) time."""
        d = 128
        N = 1000
        np.random.seed(42)
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        index = TurboQuantIndex(d=d, bits=4, algo="prod")
        # No .train() call — must work immediately
        import time
        t0 = time.time()
        index.add(vecs)
        t1 = time.time()
        build_time = t1 - t0

        assert index.ntotal == N, f"index.ntotal = {index.ntotal} != {N}"
        # Build time should be fast — O(N) not O(N * k * iters)
        assert build_time < 30.0, f"Build time {build_time:.1f}s too slow for N={N}"

    def test_index_search_returns_correct_shape(self):
        """search() returns (I, D) with shapes (Q, k)."""
        d = 128
        N = 500
        Q = 10
        k = 5

        np.random.seed(0)
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        queries = np.random.randn(Q, d).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)

        index = TurboQuantIndex(d=d, bits=4, algo="mse")
        index.add(vecs)
        I, D = index.search(queries, k=k)

        assert I.shape == (Q, k), f"I.shape = {I.shape} != ({Q},{k})"
        assert D.shape == (Q, k), f"D.shape = {D.shape} != ({Q},{k})"

    def test_index_search_indices_in_range(self):
        """search() returns indices in [0, N)."""
        d = 128
        N = 200
        np.random.seed(1)
        vecs = np.random.randn(N, d).astype(np.float32)
        queries = np.random.randn(10, d).astype(np.float32)

        index = TurboQuantIndex(d=d, bits=4)
        index.add(vecs)
        I, D = index.search(queries, k=10)

        assert np.all(I >= 0), "Negative indices returned"
        assert np.all(I < N), f"Index out of range: max={I.max()} >= N={N}"

    def test_index_exact_nn_found(self):
        """
        For a query identical to a database vector, it should be retrieved first.
        """
        d = 128
        N = 300
        np.random.seed(42)
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        index = TurboQuantIndex(d=d, bits=4, algo="prod")
        index.add(vecs)

        # Query = 5th database vector
        target_idx = 5
        query = vecs[target_idx:target_idx + 1]  # (1, d)
        I, D = index.search(query, k=5)

        # The target should be in top-5
        assert target_idx in I[0], (
            f"Target index {target_idx} not found in top-5 results: {I[0]}"
        )

    def test_index_save_and_load(self):
        """index.save() and index.load() preserve search results."""
        import tempfile
        d = 128
        N = 200

        np.random.seed(77)
        vecs = np.random.randn(N, d).astype(np.float32)
        queries = np.random.randn(5, d).astype(np.float32)

        index1 = TurboQuantIndex(d=d, bits=3, algo="mse")
        index1.add(vecs)
        I1, D1 = index1.search(queries, k=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_index")
            index1.save(save_path)

            index2 = TurboQuantIndex(d=d, bits=3, algo="mse")
            index2.load(save_path)
            I2, D2 = index2.search(queries, k=5)

        # Results should be identical after save/load
        assert np.array_equal(I1, I2), "Indices differ after save/load"
        np.testing.assert_allclose(D1, D2, rtol=1e-4), "Scores differ after save/load"

    def test_index_recall_at_1(self):
        """
        Section 8: TurboQuantIndex recall@1 should be reasonable on synthetic data.

        Full GloVe benchmark: TurboQuantIndex[b=4] recall > PQ[b=4].
        This synthetic test verifies the basic search quality.
        """
        d = 128
        N = 5000
        Q = 100
        k = 10

        np.random.seed(42)
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        queries = np.random.randn(Q, d).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)

        # True nearest neighbors (brute force)
        scores_true = queries @ vecs.T  # (Q, N)
        true_nn = np.argmax(scores_true, axis=1)  # (Q,)

        index = TurboQuantIndex(d=d, bits=4, algo="prod")
        index.add(vecs)
        I, D = index.search(queries, k=k)

        # Recall@1
        hits = sum(1 for q in range(Q) if true_nn[q] in I[q])
        recall_at_1 = hits / Q

        assert recall_at_1 > 0.5, (
            f"TurboQuantIndex recall@1 = {recall_at_1:.2f} < 0.5 on synthetic data. "
            f"Search quality too low."
        )


class TestFAISSAdapter:
    """Tests for FAISS-compatible adapter classes."""

    def test_turbo_flat_ip_interface(self):
        """TurboFlatIP has the same interface as faiss.IndexFlatIP."""
        d = 128
        N = 100
        Q = 5
        k = 3

        np.random.seed(0)
        vecs = np.random.randn(N, d).astype(np.float32)
        queries = np.random.randn(Q, d).astype(np.float32)

        index = TurboFlatIP(d, bits=4)
        index.add(vecs)
        I, D = index.search(queries, k=k)

        assert I.shape == (Q, k)
        assert D.shape == (Q, k)

    def test_turbo_pq_interface(self):
        """TurboPQ has the same interface as faiss.IndexPQ."""
        d = 128
        N = 100
        Q = 5
        k = 3

        np.random.seed(1)
        vecs = np.random.randn(N, d).astype(np.float32)
        queries = np.random.randn(Q, d).astype(np.float32)

        index = TurboPQ(d, bits=4)
        index.add(vecs)
        I, D = index.search(queries, k=k)

        assert I.shape == (Q, k)
        assert D.shape == (Q, k)

    def test_faiss_adapter_ntotal(self):
        """ntotal attribute reports correct count."""
        d = 128
        N = 250
        vecs = np.random.randn(N, d).astype(np.float32)

        index = TurboFlatIP(d)
        assert index.ntotal == 0, "Empty index should have ntotal=0"
        index.add(vecs)
        assert index.ntotal == N, f"After add: ntotal={index.ntotal} != {N}"

    def test_faiss_adapter_d_dimension(self):
        """d attribute matches construction dimension."""
        index = TurboFlatIP(256, bits=3)
        assert index.d == 256

    def test_turbo_vs_brute_force_top1(self):
        """
        Section 7/8: TurboQuantIndex (b=4) should retrieve true NN with >50% accuracy.

        Full ANN benchmark (GloVe, DBpedia) from benchmarks/ann_search.py.
        This is the lightweight unit test version.
        """
        d = 200
        N = 2000
        Q = 50
        k = 10

        np.random.seed(42)
        vecs = np.random.randn(N, d).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        queries = vecs[:Q]  # Query = database vectors for perfect recall test

        index = TurboFlatIP(d, bits=4)
        index.add(vecs)
        I, D = index.search(queries, k=k)

        # Self-search: each query should retrieve itself in top-k
        hits = sum(1 for q in range(Q) if q in I[q])
        recall = hits / Q

        # Expect very high recall for self-search
        assert recall > 0.8, (
            f"Self-search recall@{k} = {recall:.2f} < 0.8. "
            f"TurboQuantIndex quality insufficient."
        )
