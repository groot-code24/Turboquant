"""
pytest configuration for TurboQuant test suite.

Section 10 hard constraint: "Every benchmark and test must be seeded.
torch.manual_seed(42) + numpy.random.seed(42) at the start of every
benchmark script. Results must be identical across runs on the same
hardware within ±0.1%."
"""

import numpy as np
import pytest
import torch


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow (skip with -m 'not slow')")
    config.addinivalue_line("markers", "gpu: marks tests requiring CUDA GPU")
    config.addinivalue_line("markers", "network: marks tests requiring internet access")


@pytest.fixture(autouse=True)
def set_random_seeds():
    """
    Automatically seed all RNGs before each test for reproducibility.

    This satisfies Section 10 hard constraint on reproducibility.
    Seeds are reset to 42 before every test function.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    yield
    # No teardown needed — seeds are reset at the start of each test


@pytest.fixture
def cpu_device():
    """Return CPU torch device."""
    return torch.device("cpu")


@pytest.fixture
def cuda_device():
    """Return CUDA device, skip test if unavailable."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


@pytest.fixture
def d128_codebooks():
    """Pre-loaded codebooks for d=128, all bit widths."""
    from turboquant.core.codebook import load_codebook
    return {b: load_codebook(128, b) for b in [2, 3, 4]}


@pytest.fixture
def wht_rotation_d128():
    """WHT rotation wrapper for d=128, seed=42."""
    from turboquant.core.rotation import WHTRotationWrapper
    return WHTRotationWrapper(128, seed=42)


@pytest.fixture
def haar_rotation_d128():
    """Haar rotation wrapper for d=128, seed=42."""
    from turboquant.core.rotation import HaarRotationWrapper
    return HaarRotationWrapper(128, seed=42)


@pytest.fixture
def turboquant_mse_d128_b3():
    """TurboQuantMSE instance for d=128, bits=3."""
    from turboquant.core.quantizer import TurboQuantMSE
    return TurboQuantMSE(d=128, bits=3, seed=42)


@pytest.fixture
def turboquant_prod_d128_b3():
    """TurboQuantProd instance for d=128, bits=3."""
    from turboquant.core.quantizer import TurboQuantProd
    return TurboQuantProd(d=128, bits=3, seed=42)


@pytest.fixture
def empty_kv_cache():
    """Empty TurboQuantKVCache with default settings."""
    from turboquant.cache.kv_cache import TurboQuantKVCache
    return TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)


@pytest.fixture
def populated_kv_cache():
    """TurboQuantKVCache populated with 50 random KV pairs."""
    from turboquant.cache.kv_cache import TurboQuantKVCache
    cache = TurboQuantKVCache(bits=3, algo="mse", protected_layers=0)
    for i in range(50):
        cache.update(0, 0, torch.randn(128), torch.randn(128))
    return cache
