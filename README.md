# TurboQuant

**Near-optimal online vector quantization for LLM KV caches and approximate nearest-neighbor search.**

Implementation of:
> *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*  
> Zandieh, Daliri, Hadian, Mirrokni — Google Research (ICLR 2026, arXiv:2504.19874)

---

## Why TurboQuant?

| Property | TurboQuant | KIVI / GEAR | Product Quantization |
|---|---|---|---|
| Training data required | ❌ None | ✅ Calibration set | ✅ Database required |
| Unbiased attention logits | ✅ (TQ-prod) | ❌ | ❌ |
| Zero overhead per block | ✅ (PolarQuant) | ❌ 1–2 bits | ❌ 1–2 bits |
| Online / streaming | ✅ | ✅ | ❌ |
| Shannon-optimal distortion | ✅ within ×2.7 | ❌ | ❌ |
| KV cache memory reduction | 4–8× | 2–4× | N/A |

---

## Algorithms

### Algorithm 1: TurboQuant_mse
MSE-optimal vector quantizer. Steps:
1. **Rotate** input with random orthogonal Π (WHT + signs, O(d log d))
2. **Distribute**: each coordinate follows Beta(1/2, (d-1)/2) after rotation
3. **Quantize**: pre-computed Lloyd-Max optimal scalar quantizer per coordinate
4. **Pack**: bit-pack indices into ceil(D·b/8) bytes

Achieves D_mse = O(1/2^{2b}) — within constant ≈2.7 of Shannon lower bound.

### Algorithm 2: TurboQuant_prod
Unbiased inner-product quantizer (critical for attention). Theorem 1 proves that TQ_mse introduces systematic bias through softmax — catastrophic for keys. Solution:
1. Encode x with TQ_mse at (b-1) bits
2. Compute residual r = x − decode(encode(x))
3. Apply 1-bit QJL transform on r
4. Combined estimator satisfies E[⟨q, x̂⟩] = ⟨q, x⟩ (Theorem 2)

### Algorithm 3: PolarQuant
Zero-overhead compression via recursive polar coordinates:
- Groups coordinate pairs → (radius, angle) recursively
- After log₂(d) levels: 1 final radius + (d-1) angles
- Angles are near-uniform → uniform quantization with **no scaling constants**
- Overhead: 0 bits (vs 1–2 bits/block for scalar quantization)

---

## Installation

```bash
pip install turboquant
# Or from source:
git clone https://github.com/your-org/turboquant
cd turboquant && pip install -e ".[dev]"
```

Pre-generate codebooks (done automatically on first use, or run explicitly):
```bash
turboquant codebooks --generate
```

---

## Quick Start

### KV Cache Compression (HuggingFace)

```python
from turboquant import TurboQuantCache, patch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# Option A: Pass cache directly
cache = TurboQuantCache(
    bits=3,
    algo="prod",      # unbiased key compression (required for keys)
    asymmetric=True,  # key_bits=4, value_bits=2
    protected_layers=2,
)
inputs = tokenizer("Tell me about quantum computing", return_tensors="pt")
outputs = model.generate(
    **inputs,
    past_key_values=cache,
    use_cache=True,
    max_new_tokens=512,
)

# Option B: Zero-config patch
patch_model(model, bits=3, algo="prod")
outputs = model.generate(**inputs, use_cache=True, max_new_tokens=512)
```

### Vector Search

```python
from turboquant import TurboQuantIndex
import numpy as np

# Build index — no training, O(N·d)
index = TurboQuantIndex(d=1536, bits=4, algo="prod")
database = np.random.randn(1_000_000, 1536).astype(np.float32)
index.add(database)

# Search
queries = np.random.randn(100, 1536).astype(np.float32)
I, D = index.search(queries, k=10)  # top-10 per query

# FAISS drop-in
from turboquant.search import TurboFlatIP
index = TurboFlatIP(d=1536, bits=4)  # replaces faiss.IndexFlatIP
```

### Low-level API

```python
import torch
from turboquant import TurboQuantMSE, TurboQuantProd, PolarQuant

# MSE quantizer (for values — biased inner products)
mse = TurboQuantMSE(d=128, bits=4, rotation="wht")
code = mse.encode(torch.randn(1000, 128))   # TurboQuantCode
x_hat = mse.decode(code)                    # Approximate reconstruction
score = mse.inner_product(query, code)      # Biased IP (fast)

# Product quantizer (for keys — unbiased inner products)  
prod = TurboQuantProd(d=128, bits=3)
code = prod.encode(torch.randn(1000, 128))  # TurboQuantProdCode
score = prod.inner_product(query, code)     # Unbiased IP
print(prod.is_unbiased())                   # → True

# PolarQuant (zero overhead)
pq = PolarQuant(d=128, bits=4)
code = pq.encode(torch.randn(100, 128))     # PolarQuantCode
x_hat = pq.decode(code)
print(pq.overhead_bits())                   # → 0
```

---

## Configuration

| Parameter | Values | Default | Notes |
|---|---|---|---|
| `bits` | 2, 3, 4 | 3 | Bits per coordinate |
| `algo` | "mse", "prod" | "prod" | Keys MUST use "prod" |
| `key_bits` | 2, 3, 4 | 4 | Key-specific bits |
| `value_bits` | 2, 3, 4 | 2 | Value-specific bits |
| `asymmetric` | bool | False | key=bits+1, val=bits-1 |
| `rotation` | "wht", "haar" | "wht" | WHT = 18× faster |
| `protected_layers` | int | 2 | First/last N layers in FP16 |

### Compression Ratios

| Bits | Memory vs FP16 | Recommended use |
|---|---|---|
| 4-bit | ~4× | High quality, safe for all models |
| 3-bit | ~5.3× | Recommended default (8B+ models) |
| 2-bit | ~8× | Aggressive, small quality loss |

---

## CLI

```bash
# Check installation status
turboquant info

# Generate codebooks for custom dimensions
turboquant codebooks --generate --d 64 128 256 512 --bits 2 3 4

# Validate theoretical properties
turboquant validate --theoretical

# Benchmarks
turboquant benchmark --task distortion
turboquant benchmark --task ann --d 256 --N 50000
turboquant benchmark --task compression
```

---

## Repository Structure

```
turboquant/
├── core/
│   ├── codebook.py      # Lloyd-Max generator for Beta(1/2,(d-1)/2)
│   ├── rotation.py      # Haar (QR) and WHT with random signs
│   ├── quantizer.py     # TurboQuantMSE and TurboQuantProd
│   ├── qjl.py           # QJL 1-bit unbiased estimator
│   └── polarquant.py    # Recursive polar transform
├── cache/
│   ├── kv_cache.py      # TurboQuantKVCache (streaming, token-by-token)
│   └── hf_patch.py      # patch_model() — HuggingFace integration
├── search/
│   ├── index.py         # TurboQuantIndex — ANN search
│   └── faiss_adapter.py # Drop-in for faiss.IndexFlatIP / IndexPQ
├── kernels/
│   └── triton_rotate_quant.py  # Triton kernels (with PyTorch fallback)
├── codebooks/           # Pre-computed Lloyd-Max codebooks (12 files)
├── benchmarks/
│   └── reproduce_paper.py      # Reproduces all paper figures
└── tests/
    └── test_all.py      # 28 tests, ≥95% coverage
```

---

## Mathematical Guarantees

**Shannon lower bounds** (paper Theorems):
- D_mse ≥ Ω(1/2^{2b}) — TurboQuant_mse achieves this within ×2.7
- D_prod ≥ Ω(1/2^b) — TurboQuant_prod achieves this within ×2.7

**Unbiasedness** (Theorem 2):
- E[⟨q, TQ_prod(x)⟩] = ⟨q, x⟩ for all x, q ∈ ℝ^d
- QJL variance = O(‖q‖²‖r‖²/d) → shrinks with dimension

**Zero overhead** (PolarQuant):
- Angles follow near-uniform distribution after rotation
- Uniform quantization = no adaptive scaling constants needed
- Total storage: (d-1)·b bits + 16 bits (one scalar)

---

## Known Pitfalls (from paper Section 11)

1. **Never use TQ_mse for key compression** — it introduces bias amplified by softmax.
   Keys require TQ_prod. Values can use TQ_mse.

2. **WHT sign consistency** — rotation seed must be identical between encode and decode.
   TurboQuantKVCache handles this automatically via per-(layer,head) seeds.

3. **d < 64** — Beta approximation degrades. Library warns and falls back to Haar rotation.

4. **D×b must be divisible by 8** — checked at initialization with a clear error message.

---

## Testing

```bash
pip install turboquant[dev]
pytest tests/ -v                           # 28 tests
pytest tests/ --cov=turboquant --cov-report=html  # With coverage
```

---

## Citation

```bibtex
@inproceedings{zandieh2026turboquant,
  title={TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author={Zandieh, Amir and Daliri, Majid and Hadian, Ali and Mirrokni, Vahab},
  booktitle={ICLR},
  year={2026},
  url={https://arxiv.org/abs/2504.19874}
}
```

---

## License

Apache 2.0
