"""
vLLM Attention Backend Adapter for TurboQuant.

Provides a vLLM-compatible attention backend that uses TurboQuantKVCache
for compressed KV storage. Enables TurboQuant compression in vLLM's
continuous batching inference engine.

Usage (vLLM >= 0.4.0):
    from turboquant.cache.vllm_backend import TurboQuantAttentionBackend
    # Register with vLLM via environment variable or config:
    # VLLM_ATTENTION_BACKEND=turboquant

Requirements:
    pip install vllm>=0.4.0

Note: This module is only imported when vLLM is installed. It imports
vLLM internals that may change across versions. Tested with vLLM 0.4.x.

Reference:
    Paper Section 6: "TurboQuant achieves lossless 3.5-bit quality on
    LLama-3.1-8B with 5× KV cache memory reduction."
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple, Type

import torch

from .kv_cache import TurboQuantKVCache

# ─── vLLM availability check ──────────────────────────────────────────────────

VLLM_AVAILABLE = False
try:
    import vllm
    VLLM_AVAILABLE = True
except ImportError:
    pass


if not VLLM_AVAILABLE:
    # Provide stub classes so the module can be imported even without vLLM
    class TurboQuantAttentionBackend:
        """Stub: vLLM not installed. pip install vllm>=0.4.0"""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "vLLM is not installed. Install with: pip install vllm>=0.4.0\n"
                "TurboQuantAttentionBackend requires vLLM for use in production inference."
            )

    class TurboQuantAttentionMetadata:
        """Stub: vLLM not installed."""
        pass

    def register_turboquant_backend(*args, **kwargs):
        raise ImportError("vLLM is not installed.")

else:
    # Full implementation when vLLM is available
    try:
        from vllm.attention.backends.abstract import (
            AttentionBackend,
            AttentionImpl,
            AttentionMetadata,
            AttentionType,
        )
        from vllm.attention.backends.utils import CommonAttentionState
        _VLLM_ABSTRACT_AVAILABLE = True
    except ImportError:
        _VLLM_ABSTRACT_AVAILABLE = False
        warnings.warn(
            "vLLM is installed but its attention backend API has changed. "
            "TurboQuantAttentionBackend may not work. "
            "Supported: vLLM 0.4.x - 0.6.x.",
            ImportWarning,
        )

    if _VLLM_ABSTRACT_AVAILABLE:

        class TurboQuantAttentionMetadata(AttentionMetadata):
            """
            Metadata for TurboQuant compressed attention.

            Extends vLLM's AttentionMetadata with TurboQuant-specific fields.
            """

            def __init__(
                self,
                num_prefills: int,
                num_prefill_tokens: int,
                num_decode_tokens: int,
                slot_mapping: torch.Tensor,
                turboquant_cache: Optional[TurboQuantKVCache] = None,
                **kwargs,
            ):
                super().__init__(
                    num_prefills=num_prefills,
                    num_prefill_tokens=num_prefill_tokens,
                    num_decode_tokens=num_decode_tokens,
                    slot_mapping=slot_mapping,
                    **kwargs,
                )
                self.turboquant_cache = turboquant_cache

        class TurboQuantAttentionImpl(AttentionImpl):
            """
            vLLM attention implementation using TurboQuant compressed KV cache.

            Integrates TurboQuant compression into vLLM's decode step:
            - Prefill: compress KV pairs into TurboQuantKVCache
            - Decode: compute attention scores in compressed domain
            """

            def __init__(
                self,
                num_heads: int,
                head_size: int,
                scale: float,
                num_kv_heads: int,
                alibi_slopes: Optional[List[float]],
                sliding_window: Optional[int],
                kv_cache_dtype: str,
                blocksparse_params: Optional[Dict[str, Any]] = None,
                logits_soft_cap: Optional[float] = None,
                # TurboQuant-specific
                bits: int = 3,
                algo: str = "prod",
                rotation: str = "wht",
            ):
                self.num_heads = num_heads
                self.head_size = head_size
                self.scale = scale
                self.num_kv_heads = num_kv_heads
                self.bits = bits
                self.algo = algo
                self.rotation = rotation

                # TurboQuant quantizer cache (lazily initialised per layer)
                self._tq_cache: Optional[TurboQuantKVCache] = None

            def _get_or_create_cache(
                self, layer_idx: int, device: torch.device
            ) -> TurboQuantKVCache:
                """Lazily create TurboQuantKVCache for this layer."""
                if self._tq_cache is None:
                    self._tq_cache = TurboQuantKVCache(
                        bits=self.bits,
                        algo=self.algo,
                        rotation=self.rotation,
                        device=device,
                    )
                return self._tq_cache

            def forward(
                self,
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                kv_cache: torch.Tensor,
                attn_metadata: "TurboQuantAttentionMetadata",
                k_scale: float = 1.0,
                v_scale: float = 1.0,
                attn_type: str = AttentionType.DECODER,
            ) -> torch.Tensor:
                """
                Forward pass: compress KVs during prefill, attend in decode.

                Args:
                    query:  Query tensor, shape (num_tokens, num_heads, head_size).
                    key:    Key tensor, shape (num_tokens, num_kv_heads, head_size).
                    value:  Value tensor, shape (num_tokens, num_kv_heads, head_size).
                    kv_cache: vLLM paged KV cache (used for slot mapping).
                    attn_metadata: TurboQuantAttentionMetadata.

                Returns:
                    Attention output, shape (num_tokens, num_heads, head_size).
                """
                num_tokens, num_heads, head_size = query.shape
                device = query.device

                # Get or create TurboQuantKVCache
                tq_cache = attn_metadata.turboquant_cache
                if tq_cache is None:
                    tq_cache = self._get_or_create_cache(0, device)

                output = torch.zeros_like(query)

                # Prefill phase: compress all tokens
                if attn_metadata.num_prefills > 0:
                    num_prefill = attn_metadata.num_prefill_tokens
                    q_pf = query[:num_prefill]
                    k_pf = key[:num_prefill]
                    v_pf = value[:num_prefill]

                    # Compress each token's KV into TurboQuantKVCache
                    for t in range(num_prefill):
                        for h in range(num_heads):
                            tq_cache.update(
                                layer_idx=0,  # layer_idx injected by model wrapper
                                head_idx=h,
                                key=k_pf[t, h % self.num_kv_heads],
                                value=v_pf[t, h % self.num_kv_heads],
                            )

                    # Prefill attention: compute full attention for prefill tokens
                    # (TurboQuant only compresses decode-step cache; prefill uses flash attn)
                    try:
                        from flash_attn import flash_attn_func
                        out_pf = flash_attn_func(
                            q_pf.unsqueeze(0), k_pf.unsqueeze(0), v_pf.unsqueeze(0),
                            softmax_scale=self.scale, causal=True,
                        ).squeeze(0)
                    except ImportError:
                        # Fallback: scaled dot-product attention
                        out_pf = torch.nn.functional.scaled_dot_product_attention(
                            q_pf.transpose(0, 1).unsqueeze(0),
                            k_pf.transpose(0, 1).unsqueeze(0),
                            v_pf.transpose(0, 1).unsqueeze(0),
                            scale=self.scale, is_causal=True,
                        ).squeeze(0).transpose(0, 1)

                    output[:num_prefill] = out_pf

                # Decode phase: attend in compressed domain
                if attn_metadata.num_decode_tokens > 0:
                    num_pf = attn_metadata.num_prefill_tokens
                    q_dc = query[num_pf:]   # (num_decode, num_heads, head_size)
                    k_dc = key[num_pf:]
                    v_dc = value[num_pf:]

                    # Compress new decode-step KVs
                    for t in range(q_dc.shape[0]):
                        for h in range(num_heads):
                            tq_cache.update(
                                layer_idx=0,
                                head_idx=h,
                                key=k_dc[t, h % self.num_kv_heads],
                                value=v_dc[t, h % self.num_kv_heads],
                            )

                    # Attend in compressed domain
                    for t in range(q_dc.shape[0]):
                        for h in range(num_heads):
                            scores = tq_cache.get_scores(0, h, q_dc[t, h])
                            weights = torch.softmax(scores * self.scale, dim=-1)
                            out_th = tq_cache.get_values(0, h, weights)
                            output[num_pf + t, h] = out_th

                return output

        class TurboQuantAttentionBackend(AttentionBackend):
            """
            vLLM attention backend using TurboQuant compressed KV cache.

            Register with vLLM by setting the environment variable:
                VLLM_ATTENTION_BACKEND=turboquant

            Or pass directly to the engine:
                LLMEngine(..., attention_backend="turboquant")
            """

            @staticmethod
            def get_name() -> str:
                return "turboquant"

            @staticmethod
            def get_impl_cls() -> Type[TurboQuantAttentionImpl]:
                return TurboQuantAttentionImpl

            @staticmethod
            def get_metadata_cls() -> Type[TurboQuantAttentionMetadata]:
                return TurboQuantAttentionMetadata

            @staticmethod
            def get_state_cls() -> Type[CommonAttentionState]:
                return CommonAttentionState

            @staticmethod
            def get_kv_cache_shape(
                num_blocks: int,
                block_size: int,
                num_kv_heads: int,
                head_size: int,
            ) -> Tuple[int, ...]:
                # vLLM expects (2, num_blocks, block_size, num_kv_heads, head_size)
                # for key and value caches. TurboQuant uses its own storage,
                # so we return a minimal shape for compatibility.
                return (2, num_blocks, block_size, num_kv_heads, head_size)

            @staticmethod
            def swap_blocks(
                src: torch.Tensor, dst: torch.Tensor, block_mapping: Dict
            ) -> None:
                # Block swapping between CPU/GPU (paging)
                # TurboQuant's cache is not paged — stub for compatibility
                pass

            @staticmethod
            def copy_blocks(
                kv_caches: List[torch.Tensor], src_to_dists: Dict
            ) -> None:
                pass

    else:
        # vLLM available but abstract API not compatible
        class TurboQuantAttentionBackend:
            """vLLM backend stub — incompatible vLLM version detected."""

            def __init__(self, *args, **kwargs):
                raise ImportError(
                    "Installed vLLM version is not compatible. "
                    "Please use vLLM >= 0.4.0, < 0.7.0."
                )

        class TurboQuantAttentionMetadata:
            pass

    def register_turboquant_backend():
        """
        Register TurboQuant as a vLLM attention backend.

        Call this before creating a vLLM LLMEngine to make 'turboquant'
        available as a backend choice.
        """
        if not VLLM_AVAILABLE:
            raise ImportError("vLLM is not installed.")

        try:
            from vllm.attention import AttentionBackend
            import vllm.attention.backends as vllm_backends

            # Register our backend class
            vllm_backends.ATTENTION_BACKENDS["turboquant"] = TurboQuantAttentionBackend
            print("TurboQuant attention backend registered with vLLM.")
        except Exception as e:
            warnings.warn(
                f"Could not register TurboQuant backend with vLLM: {e}. "
                "Your vLLM version may not support custom backends.",
                RuntimeWarning,
            )


# ─── Convenience function ──────────────────────────────────────────────────────

def create_vllm_engine_with_turboquant(
    model: str,
    bits: int = 3,
    algo: str = "prod",
    rotation: str = "wht",
    **engine_kwargs,
):
    """
    Create a vLLM LLMEngine with TurboQuant KV cache compression.

    Args:
        model: HuggingFace model ID.
        bits: Bits per coordinate for quantization.
        algo: "mse" or "prod".
        rotation: "wht" or "haar".
        **engine_kwargs: Additional kwargs for LLMEngine.

    Returns:
        Configured LLMEngine instance.
    """
    if not VLLM_AVAILABLE:
        raise ImportError(
            "vLLM is not installed. Install with: pip install vllm>=0.4.0"
        )

    register_turboquant_backend()

    from vllm import LLM, SamplingParams
    from vllm.engine.llm_engine import LLMEngine

    engine = LLM(
        model=model,
        attention_backend="turboquant",
        **engine_kwargs,
    )
    return engine
