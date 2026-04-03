"""
setup.py for TurboQuant.

Handles optional Triton/CUDA extension compilation and post-install
codebook generation. The package is fully functional without compilation;
Triton and CUDA extensions are optional performance optimizations.

Post-install hook:
    After `pip install turboquant`, this script pre-generates all 12
    Lloyd-Max codebooks (turboquant/codebooks/*.npy) if they are missing.
    Generation takes ~30s on a modern CPU and only runs once.
"""

import os
import sys
from pathlib import Path
from setuptools import setup, find_packages
from setuptools.command.install import install
from setuptools.command.develop import develop


def generate_codebooks_if_missing():
    """Pre-generate Lloyd-Max codebooks after installation."""
    codebook_dir = Path(__file__).parent / "turboquant" / "codebooks"
    codebook_dir.mkdir(parents=True, exist_ok=True)

    dims = [64, 128, 256, 512]
    bits = [2, 3, 4]

    missing = [
        (d, b)
        for d in dims
        for b in bits
        if not (codebook_dir / f"lloyd_max_d{d}_b{b}.npy").exists()
    ]

    if not missing:
        print("[turboquant] All codebooks present — skipping generation.")
        return

    print(f"[turboquant] Generating {len(missing)} Lloyd-Max codebooks...")
    print("  (This runs once and takes ~30s. Codebooks are cached for future use.)")

    try:
        import numpy as np
        from scipy import integrate, special

        # Inline minimal Lloyd-Max to avoid circular imports during install
        def beta_pdf_scalar(x, d):
            from math import lgamma, log, pi, sqrt, exp
            log_norm = lgamma(d/2) - 0.5*log(pi) - lgamma((d-1)/2)
            norm = exp(log_norm)
            if abs(x) >= 1.0:
                return 0.0
            if d == 2:
                return norm / sqrt(max(1 - x**2, 1e-15))
            return norm * (1 - x**2) ** ((d-3)/2)

        def lloyd_max_simple(d, b, tol=1e-8, max_iter=500, min_iter=200):
            k = 2**b
            centroids = np.linspace(-0.95, 0.95, k)
            for it in range(max_iter):
                old = centroids.copy()
                bounds = np.empty(k+1)
                bounds[0], bounds[-1] = -1.0, 1.0
                bounds[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])
                new = np.empty(k)
                for j in range(k):
                    def xf(x): return x * beta_pdf_scalar(x, d)
                    def f(x): return beta_pdf_scalar(x, d)
                    num, _ = integrate.quad(xf, bounds[j], bounds[j+1], limit=200)
                    den, _ = integrate.quad(f, bounds[j], bounds[j+1], limit=200)
                    new[j] = num/den if den > 1e-15 else 0.5*(bounds[j]+bounds[j+1])
                centroids = new
                delta = np.max(np.abs(centroids - old))
                if it >= min_iter and delta < tol:
                    break
            return centroids.astype(np.float64)

        for d, b in missing:
            path = codebook_dir / f"lloyd_max_d{d}_b{b}.npy"
            print(f"  Generating d={d}, b={b}...", end="", flush=True)
            centroids = lloyd_max_simple(d, b)
            np.save(path, centroids)
            print(f" done ({len(centroids)} centroids)")

        print("[turboquant] Codebook generation complete ✓")

    except Exception as e:
        print(f"[turboquant] WARNING: Codebook generation failed: {e}")
        print("  Run `turboquant codebooks --generate` after installation.")


class PostInstallCommand(install):
    """Post-install: generate codebooks."""
    def run(self):
        install.run(self)
        self.execute(generate_codebooks_if_missing, [], msg="Generating TurboQuant codebooks")


class PostDevelopCommand(develop):
    """Post-develop: generate codebooks."""
    def run(self):
        develop.run(self)
        self.execute(generate_codebooks_if_missing, [], msg="Generating TurboQuant codebooks")


# Read package metadata from pyproject.toml (setuptools >= 61)
# setup() here only adds the custom commands.
setup(
    cmdclass={
        "install": PostInstallCommand,
        "develop": PostDevelopCommand,
    },
)
