"""
TurboQuant: Near-optimal Online Vector Quantization.

Implements TurboQuant (ICLR 2026) and PolarQuant (AISTATS 2026):
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
Zandieh, Daliri, Hadian, Mirrokni — Google Research (arXiv:2504.19874)

Public API:
    TurboQuantMSE      — Algorithm 1: MSE-optimal quantizer
    TurboQuantProd     — Algorithm 2: Unbiased inner-product quantizer
    PolarQuant         — Algorithm 3: Zero-overhead polar quantizer
    TurboQuantCache    — Compressed KV cache for transformer attention
    TurboQuantIndex    — Compressed ANN search index
    patch_model        — HuggingFace model patcher

Quick start:
    >>> from turboquant import TurboQuantCache, patch_model
    >>> cache = TurboQuantCache(bits=3, algo="prod")
    >>> patch_model(model, bits=3)  # zero-config drop-in
"""

__version__ = "0.1.0"
__author__ = "TurboQuant Contributors"

from .core.quantizer import TurboQuantMSE, TurboQuantProd
from .core.polarquant import PolarQuant
from .cache.kv_cache import TurboQuantKVCache as TurboQuantCache
from .cache.hf_patch import patch_model
from .search.index import TurboQuantIndex

__all__ = [
    "TurboQuantMSE",
    "TurboQuantProd",
    "PolarQuant",
    "TurboQuantCache",
    "TurboQuantIndex",
    "patch_model",
    "__version__",
]
