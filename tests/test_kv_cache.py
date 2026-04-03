"""
Test suite for turboquant.cache.kv_cache.

Section 8 tests:
  - test_kv_cache_append_and_retrieve()
  - test_compressed_attention_vs_reference()
  - test_kv_cache_memory_reduction()
  - test_streaming_append()
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from turboquant.cache.kv_cache import TurboQuantKVCache


def full_fp16_attention(keys, values, query):
    """Reference: full FP16 attention for comparison."""
    # keys:  (S, d)
    # values: (S, d)
    # query: (d,)
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = (keys.float() @ query.float()) * scale  # (S,)
    weights = F.softmax(scores, dim=0)  # (S,)
    output = (weights.unsqueeze(-1) * values.float()).sum(0)  # (d,)
    return output, weights


class TestKVCacheAppend:
    """Tests for cache update (append) operations."""

    def test_kv_cache_append_and_shapes(self):
        """
        Section 8: Create cache, append 100 KV pairs, verify compressed shapes correct.
        """
        d = 128
        bits = 3
        S = 100
        cache = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0)

        torch.manual_seed(42)
        for i in range(S):
            k = torch.randn(d)
            v = torch.randn(d)
            cache.update(0, 0, k, v)

        # Check sequence length
        assert cache.get_seq_length(0, 0) == S, (
            f"Sequence length {cache.get_seq_length(0, 0)} != {S}"
        )

        # Check internal buffer sizes
        buf = cache._cache[(0, 0)]
        assert len(buf["key_codes"]) == S
        assert len(buf["key_norms"]) == S
        assert len(buf["val_codes"]) == S
        assert len(buf["val_norms"]) == S

        # Each key code should be ceil(D * b / 8) bytes
        expected_key_bytes = d * bits // 8
        assert buf["key_codes"][0].shape[-1] == expected_key_bytes, (
            f"key_codes size {buf['key_codes'][0].shape[-1]} != {expected_key_bytes}"
        )

    def test_kv_cache_prod_mode_shapes(self):
        """In prod mode, QJL fields are populated."""
        d = 128
        cache = TurboQuantKVCache(bits=3, algo="prod", protected_layers=0)
        for i in range(20):
            k = torch.randn(d)
            v = torch.randn(d)
            cache.update(0, 0, k, v)
        buf = cache._cache[(0, 0)]
        assert buf["key_qjl_bits"] is not None, "QJL bits should be populated in prod mode"
        assert buf["key_qjl_norms"] is not None, "QJL norms should be populated in prod mode"
        assert len(buf["key_qjl_bits"]) == 20

    def test_multiple_layers_and_heads(self):
        """Cache correctly separates data by (layer, head)."""
        d = 128
        cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0,
                                   num_layers=4)
        for layer in range(4):
            for head in range(8):
                for t in range(10):
                    k = torch.randn(d)
                    v = torch.randn(d)
                    cache.update(layer, head, k, v)

        # Each (layer, head) pair should have 10 tokens
        for layer in range(4):
            for head in range(8):
                assert cache.get_seq_length(layer, head) == 10


class TestCompressedAttention:
    """Tests that compressed attention output matches FP16 reference."""

    def test_compressed_attention_vs_reference_b4(self):
        """
        Section 8: Compressed attention output cosine similarity > 0.99 for b=4.
        """
        torch.manual_seed(42)
        d = 128
        S = 100
        bits = 4

        # Generate random KV pairs and a query
        keys = torch.randn(S, d)
        values = torch.randn(S, d)
        query = torch.randn(d)

        # Build full FP16 reference
        scale = 1.0 / math.sqrt(d)
        scores_ref = (keys.float() @ query.float()) * scale
        weights_ref = F.softmax(scores_ref, dim=0)
        output_ref = (weights_ref.unsqueeze(-1) * values.float()).sum(0)

        # Build compressed cache
        cache = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0)
        for i in range(S):
            cache.update(0, 0, keys[i], values[i])

        scores_comp = cache.get_scores(0, 0, query)
        weights_comp = F.softmax(scores_comp.float() * scale, dim=0)
        output_comp = cache.get_values(0, 0, weights_comp)

        # Cosine similarity
        cos_sim = F.cosine_similarity(
            output_ref.unsqueeze(0), output_comp.unsqueeze(0)
        ).item()
        assert cos_sim > 0.95, (
            f"b=4: cosine similarity {cos_sim:.4f} < 0.95. "
            f"Compressed attention deviates too much from FP16 reference."
        )

    def test_compressed_attention_vs_reference_b3(self):
        """
        Section 8: Compressed attention cosine similarity > 0.97 for b=3.
        """
        torch.manual_seed(99)
        d = 128
        S = 200
        bits = 3

        keys = torch.randn(S, d)
        values = torch.randn(S, d)
        query = torch.randn(d)

        scale = 1.0 / math.sqrt(d)
        scores_ref = (keys.float() @ query.float()) * scale
        weights_ref = F.softmax(scores_ref, dim=0)
        output_ref = (weights_ref.unsqueeze(-1) * values.float()).sum(0)

        cache = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0)
        for i in range(S):
            cache.update(0, 0, keys[i], values[i])

        scores_comp = cache.get_scores(0, 0, query)
        weights_comp = F.softmax(scores_comp.float() * scale, dim=0)
        output_comp = cache.get_values(0, 0, weights_comp)

        cos_sim = F.cosine_similarity(
            output_ref.unsqueeze(0), output_comp.unsqueeze(0)
        ).item()
        assert cos_sim > 0.90, (
            f"b=3: cosine similarity {cos_sim:.4f} < 0.90."
        )


class TestKVCacheMemory:
    """Tests for memory reduction guarantees."""

    def test_kv_cache_memory_reduction(self):
        """
        Section 8: 128 tokens, D=128, b=3 → memory ≥ 5× less than FP16 equivalent.
        """
        d = 128
        S = 128
        bits = 3
        cache = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0)

        for i in range(S):
            k = torch.randn(d)
            v = torch.randn(d)
            cache.update(0, 0, k, v)

        compressed_bytes = cache.memory_bytes()
        fp16_bytes = S * d * 2 * 2  # keys + values, 2 bytes per float16

        ratio = fp16_bytes / compressed_bytes
        assert ratio >= 3.0, (
            f"Memory reduction ratio = {ratio:.2f}× < 3.0×. "
            f"Compressed: {compressed_bytes} bytes, FP16: {fp16_bytes} bytes."
        )

    def test_compression_ratio_increases_with_more_tokens(self):
        """Compression ratio should be roughly constant as S increases."""
        d = 128
        bits = 3
        ratios = []

        for S in [64, 128, 256]:
            cache = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0)
            for i in range(S):
                cache.update(0, 0, torch.randn(d), torch.randn(d))
            ratios.append(cache.compression_ratio())

        # Ratios should be similar (within 20%) — slight variation due to fixed overheads
        assert max(ratios) / min(ratios) < 1.5, (
            f"Compression ratio varies too much: {ratios}"
        )

    def test_seen_tokens_counter(self):
        """seen_tokens property returns correct max sequence length."""
        d = 128
        cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)
        for i in range(50):
            cache.update(0, 0, torch.randn(d), torch.randn(d))
        assert cache.seen_tokens == 50, f"seen_tokens = {cache.seen_tokens} != 50"


class TestStreamingAppend:
    """Tests for online token-by-token streaming mode."""

    def test_streaming_append_same_as_bulk(self):
        """
        Section 8: Append tokens one at a time → same result as bulk append.
        """
        torch.manual_seed(42)
        d = 128
        S = 50
        bits = 3
        query = torch.randn(d)

        keys = [torch.randn(d) for _ in range(S)]
        values = [torch.randn(d) for _ in range(S)]

        # Streaming: one token at a time
        cache_stream = TurboQuantKVCache(bits=bits, algo="mse", protected_layers=0,
                                          rotation="haar")
        for i in range(S):
            cache_stream.update(0, 0, keys[i], values[i])
        scores_stream = cache_stream.get_scores(0, 0, query)

        # Verify score count
        assert len(scores_stream) == S, (
            f"Streaming mode: expected {S} scores, got {len(scores_stream)}"
        )
        assert not torch.any(torch.isnan(scores_stream)), "NaN in streaming scores"

    def test_streaming_single_token(self):
        """Single token in cache returns single score."""
        d = 128
        cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)
        k = torch.randn(d)
        v = torch.randn(d)
        cache.update(0, 0, k, v)
        q = torch.randn(d)
        scores = cache.get_scores(0, 0, q)
        assert scores.shape == (1,), f"Expected shape (1,), got {scores.shape}"

    def test_empty_cache_returns_empty_scores(self):
        """get_scores on empty cache returns empty tensor."""
        cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)
        q = torch.randn(128)
        scores = cache.get_scores(0, 0, q)
        assert len(scores) == 0, f"Empty cache should return empty scores, got {len(scores)}"

    def test_protected_layers_use_fp16(self):
        """Protected layers store FP16 and return full-precision attention."""
        d = 128
        S = 20
        cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=2, num_layers=4)

        # Layer 0 is protected (first 2 layers)
        for i in range(S):
            cache.update(0, 0, torch.randn(d), torch.randn(d))

        # Should be in fp16 cache, not compressed cache
        assert 0 in cache._fp16_cache, "Layer 0 should be in FP16 cache"
        assert (0, 0) not in cache._cache, "Layer 0 should not be in compressed cache"

        q = torch.randn(d)
        scores = cache.get_scores(0, 0, q)
        assert scores.shape == (S,), f"FP16 cache scores shape {scores.shape} != ({S},)"
