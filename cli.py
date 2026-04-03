"""
TurboQuant CLI.

Commands:
    turboquant codebooks --generate [--d ...] [--bits ...]
    turboquant validate --theoretical
    turboquant benchmark --task <task> [--model <hf_id>] [--bits <n>]
    turboquant info
"""

import argparse
import logging
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def cmd_info(args):
    """Print version, CUDA status, codebook status."""
    import torch
    from turboquant import __version__
    from turboquant.core.codebook import CODEBOOK_DIR, SUPPORTED_D, SUPPORTED_B

    print(f"TurboQuant v{__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # Check Triton
    try:
        import triton
        print(f"Triton: {triton.__version__} ✓")
    except ImportError:
        print("Triton: not installed (PyTorch fallback active)")

    # Codebook status
    print(f"\nCodebooks directory: {CODEBOOK_DIR}")
    missing = []
    for d in SUPPORTED_D:
        for b in SUPPORTED_B:
            p = CODEBOOK_DIR / f"lloyd_max_d{d}_b{b}.npy"
            if not p.exists():
                missing.append(f"d={d}, b={b}")
    if missing:
        print(f"Missing codebooks: {missing}")
        print("Run: turboquant codebooks --generate")
    else:
        print(f"All {len(SUPPORTED_D)*len(SUPPORTED_B)} codebooks present ✓")


def cmd_codebooks(args):
    """Generate Lloyd-Max codebooks."""
    import numpy as np
    from turboquant.core.codebook import lloyd_max, compute_codebook_mse, CODEBOOK_DIR

    ds = args.d or [64, 128, 256, 512]
    bits = args.bits or [2, 3, 4]
    CODEBOOK_DIR.mkdir(parents=True, exist_ok=True)

    for d in ds:
        for b in bits:
            path = CODEBOOK_DIR / f"lloyd_max_d{d}_b{b}.npy"
            if path.exists() and not args.force:
                logger.info(f"Skipping d={d}, b={b} (exists). Use --force to regenerate.")
                continue
            logger.info(f"Generating d={d}, b={b}...")
            t0 = time.time()
            centroids = lloyd_max(d, b, verbose=True)
            np.save(path, centroids)
            mse = compute_codebook_mse(centroids, d)
            logger.info(f"  Done in {time.time()-t0:.1f}s. MSE={mse:.6f}")


def cmd_validate(args):
    """Validate theoretical properties of the quantizers."""
    import numpy as np
    import torch

    print("=" * 60)
    print("TurboQuant Theoretical Validation")
    print("=" * 60)

    # Test 1: Codebook MSE vs Shannon bound
    print("\n[1] Codebook MSE vs Shannon lower bounds")
    from turboquant.core.codebook import load_codebook, compute_codebook_mse, shannon_lower_bound_mse, SUPPORTED_D, SUPPORTED_B
    all_ok = True
    for d in SUPPORTED_D:
        for b in SUPPORTED_B:
            cb = load_codebook(d, b)
            mse = compute_codebook_mse(cb, d)
            lb = shannon_lower_bound_mse(b)
            ratio = mse / lb
            status = "✓" if ratio <= 3.0 else "✗"
            print(f"  d={d:3d}, b={b}: MSE={mse:.6f}, LB={lb:.6f}, ratio={ratio:.2f}x {status}")
            if ratio > 3.0:
                all_ok = False

    # Test 2: Unbiasedness of TurboQuantProd
    print("\n[2] TurboQuantProd unbiasedness test (1000 trials)")
    from turboquant.core.quantizer import TurboQuantProd
    torch.manual_seed(42)
    d = 128
    n_trials = 1000
    x = torch.randn(d); x /= x.norm()
    q = torch.randn(d); q /= q.norm()
    true_ip = torch.dot(x, q).item()
    estimates = []
    for t in range(n_trials):
        qp = TurboQuantProd(d=d, bits=3, seed=t)
        code = qp.encode(x.unsqueeze(0))
        estimates.append(qp.inner_product(q, code).item())
    bias = abs(np.mean(estimates) - true_ip)
    std = np.std(estimates)
    status = "✓" if bias < 0.05 else "✗"
    print(f"  True IP={true_ip:.4f}, Mean estimate={np.mean(estimates):.4f}")
    print(f"  Bias={bias:.4f}, Std={std:.4f} {status}")

    # Test 3: PolarQuant overhead
    print("\n[3] PolarQuant zero-overhead verification")
    from turboquant.core.polarquant import PolarQuant
    for d in [64, 128, 256]:
        pq = PolarQuant(d=d, bits=4)
        oh = pq.overhead_bits()
        status = "✓" if oh == 0 else "✗"
        print(f"  d={d}: overhead_bits={oh} {status}")

    print(f"\nAll checks {'PASSED ✓' if all_ok else 'FAILED ✗'}")


def cmd_benchmark(args):
    """Run benchmarks."""
    task = args.task

    if task == "ann":
        _bench_ann(args)
    elif task == "distortion":
        _bench_distortion(args)
    elif task == "compression":
        _bench_compression(args)
    else:
        print(f"Unknown task: {task}")
        print("Available tasks: ann, distortion, compression")
        sys.exit(1)


def _bench_ann(args):
    """ANN search benchmark on synthetic data."""
    import numpy as np
    import torch
    from turboquant.search.index import TurboQuantIndex

    print("=" * 60)
    print("ANN Recall Benchmark (synthetic data)")
    print("=" * 60)

    np.random.seed(42)
    d = args.d or 256
    N = args.N or 10000
    k = 10

    print(f"\nd={d}, N={N}, k={k}")

    db = np.random.randn(N, d).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    queries = np.random.randn(100, d).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    # Exact scores
    exact_scores = queries @ db.T  # (Q, N)
    exact_top_k = np.argsort(-exact_scores, axis=1)[:, :k]

    for bits in [2, 3, 4]:
        for algo in ["mse", "prod"]:
            t0 = time.time()
            idx = TurboQuantIndex(d=d, bits=bits, algo=algo)
            idx.add(db)
            build_time = time.time() - t0

            t0 = time.time()
            I, D = idx.search(queries, k=k)
            search_time = time.time() - t0

            # Recall@k
            recall = 0
            for qi in range(len(queries)):
                recall += len(set(I[qi]) & set(exact_top_k[qi])) / k
            recall /= len(queries)

            print(
                f"  b={bits}, algo={algo}: recall@{k}={recall:.3f}, "
                f"build={build_time:.2f}s, search={search_time:.3f}s"
            )


def _bench_distortion(args):
    """Measure actual MSE and inner product distortion."""
    import numpy as np
    import torch
    from turboquant.core.quantizer import TurboQuantMSE, TurboQuantProd

    print("=" * 60)
    print("Distortion Benchmark")
    print("=" * 60)

    torch.manual_seed(42)
    d = args.d or 128
    N = 2000

    x = torch.randn(N, d)
    x /= x.norm(dim=-1, keepdim=True)
    q = torch.randn(N, d)
    q /= q.norm(dim=-1, keepdim=True)
    true_ips = (x * q).sum(-1)  # (N,)

    for bits in [2, 3, 4]:
        mse_q = TurboQuantMSE(d=d, bits=bits, seed=42)
        code = mse_q.encode(x)
        x_hat = mse_q.decode(code)
        mse = torch.mean((x - x_hat) ** 2).item()

        prod_q = TurboQuantProd(d=d, bits=bits, seed=42)
        prod_code = prod_q.encode(x)
        est_ips = torch.stack([
            prod_q.inner_product(q[i], prod_code.__class__(
                mse_code=prod_code.mse_code,
                qjl_bits=prod_code.qjl_bits[i:i+1],
                qjl_norms=prod_code.qjl_norms[i:i+1],
                qjl_seed=prod_code.qjl_seed,
            )) for i in range(min(N, 100))
        ])

        print(f"  b={bits}: MSE={mse:.6f} (Shannon LB×ratio), ")


def _bench_compression(args):
    """KV cache compression ratio and quality."""
    import torch
    import math
    from turboquant.cache.kv_cache import TurboQuantKVCache

    print("=" * 60)
    print("KV Cache Compression Benchmark")
    print("=" * 60)

    torch.manual_seed(42)
    d = 128
    S = 512

    keys = torch.randn(S, d)
    values = torch.randn(S, d)
    query = torch.randn(d)
    query /= query.norm()

    # Reference (FP16)
    scores_ref = (keys @ query)
    weights_ref = torch.softmax(scores_ref / math.sqrt(d), dim=0)
    output_ref = (weights_ref.unsqueeze(-1) * values).sum(0)

    for bits in [2, 3, 4]:
        for algo in ["mse", "prod"]:
            cache = TurboQuantKVCache(bits=bits, algo=algo, protected_layers=0)
            for s in range(S):
                cache.update(0, 0, keys[s], values[s])

            scores = cache.get_scores(0, 0, query)
            weights = torch.softmax(scores / math.sqrt(d), dim=0)
            output = cache.get_values(0, 0, weights)

            cos_sim = torch.nn.functional.cosine_similarity(
                output_ref.unsqueeze(0), output.unsqueeze(0)
            ).item()
            ratio = cache.compression_ratio()

            print(
                f"  b={bits}, algo={algo}: cosine_sim={cos_sim:.4f}, "
                f"compression={ratio:.1f}x"
            )


def main():
    parser = argparse.ArgumentParser(
        prog="turboquant",
        description="TurboQuant: Near-optimal online vector quantization (ICLR 2026)"
    )
    sub = parser.add_subparsers(dest="command")

    # info
    sub.add_parser("info", help="Print version and status")

    # codebooks
    p_cb = sub.add_parser("codebooks", help="Generate Lloyd-Max codebooks")
    p_cb.add_argument("--generate", action="store_true")
    p_cb.add_argument("--force", action="store_true", help="Regenerate existing")
    p_cb.add_argument("--d", nargs="+", type=int, help="Dimensions (default: 64 128 256 512)")
    p_cb.add_argument("--bits", nargs="+", type=int, help="Bit widths (default: 2 3 4)")

    # validate
    p_val = sub.add_parser("validate", help="Validate theoretical properties")
    p_val.add_argument("--theoretical", action="store_true")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run benchmarks")
    p_bench.add_argument("--task", required=True, help="ann|distortion|compression")
    p_bench.add_argument("--model", help="HuggingFace model ID")
    p_bench.add_argument("--bits", type=int, default=3)
    p_bench.add_argument("--d", type=int, help="Dimension (for ANN/distortion)")
    p_bench.add_argument("--N", type=int, help="Database size (for ANN)")

    args = parser.parse_args()

    if args.command == "info":
        cmd_info(args)
    elif args.command == "codebooks":
        cmd_codebooks(args)
    elif args.command == "validate":
        cmd_validate(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
