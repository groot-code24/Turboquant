"""
ANN Search Recall Benchmark.

Reproduces Section 5 vector search results from:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

Paper claims (Table 3):
  GloVe-200 (d=200, 1.2M vectors):
    TurboQuantIndex [b=4]: 1@10 recall > PQ [b=4]
    TurboQuantIndex [b=3]: 1@10 recall > PQ [b=3]
    Build time: <5s (vs PQ which requires k-means training)

  DBpedia (OpenAI embeddings, d=1536, 100K vectors):
    TurboQuantProd: unbiased (mean error < 1e-4 vs true inner product)
    TurboQuantMSE: biased (measurable non-zero mean error at low bits)

Usage:
    python benchmarks/ann_search.py --dataset glove
    python benchmarks/ann_search.py --dataset dbpedia
    python benchmarks/ann_search.py --dataset synthetic --d 256 --n 50000
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

torch.manual_seed(42)
np.random.seed(42)

# ─── Dataset loaders ──────────────────────────────────────────────────────────

def load_glove(path: Optional[str] = None, d: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load GloVe vectors. Downloads from ann-benchmarks if path not provided.

    Returns:
        (train_vectors, query_vectors) both unit-normalised.
    """
    if path and Path(path).exists():
        data = np.load(path)
        train = data["train"].astype(np.float32)
        queries = data["test"].astype(np.float32)
    else:
        print(f"Loading GloVe-{d} from ann-benchmarks...")
        try:
            import h5py
            glove_path = Path(f"glove-{d}-angular.hdf5")
            if not glove_path.exists():
                import urllib.request
                url = (f"http://ann-benchmarks.com/glove-{d}-angular.hdf5")
                print(f"  Downloading {url} ...")
                urllib.request.urlretrieve(url, glove_path)
            with h5py.File(glove_path) as f:
                train = np.array(f["train"]).astype(np.float32)
                queries = np.array(f["test"]).astype(np.float32)
        except Exception as e:
            print(f"  Failed to load GloVe: {e}. Using synthetic data.")
            return _make_synthetic(1_200_000, d, n_queries=1000)

    # Unit-normalise (angular distance = inner product distance)
    train /= np.linalg.norm(train, axis=1, keepdims=True) + 1e-8
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8
    print(f"  GloVe-{d}: {len(train):,} train, {len(queries):,} queries")
    return train, queries


def load_dbpedia(path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load DBpedia OpenAI embeddings (d=1536).
    """
    if path and Path(path).exists():
        data = np.load(path)
        train = data["train"].astype(np.float32)
        queries = data["test"].astype(np.float32)
    else:
        print("DBpedia dataset not found locally.")
        print("Using synthetic d=1536 data as proxy.")
        return _make_synthetic(100_000, d=1536, n_queries=1000)

    print(f"  DBpedia: {len(train):,} train, {len(queries):,} queries")
    return train, queries


def _make_synthetic(n: int, d: int, n_queries: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic unit-normalised vectors."""
    np.random.seed(42)
    train = np.random.randn(n, d).astype(np.float32)
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    queries = np.random.randn(n_queries, d).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    print(f"  Synthetic: {n:,} train, {n_queries:,} queries (d={d})")
    return train, queries


# ─── Ground truth computation ─────────────────────────────────────────────────

def compute_true_neighbours(
    train: np.ndarray,
    queries: np.ndarray,
    k: int = 100,
    batch_size: int = 100,
) -> np.ndarray:
    """
    Compute exact top-k neighbours for all queries (brute-force).

    Returns:
        I: True neighbour indices, shape (Q, k).
    """
    Q = queries.shape[0]
    I = np.zeros((Q, k), dtype=np.int64)

    print(f"  Computing {Q} x {len(train):,} brute-force scores...")
    for qi in range(0, Q, batch_size):
        q_batch = queries[qi:qi + batch_size]  # (bsz, d)
        scores = q_batch @ train.T             # (bsz, N)
        top_k = np.argsort(-scores, axis=1)[:, :k]
        I[qi:qi + len(q_batch)] = top_k

    return I


def recall_at_k(I_pred: np.ndarray, I_true: np.ndarray, k: int = 1) -> float:
    """Compute Recall@k: fraction of queries where true NN is in top-k predictions."""
    Q = I_pred.shape[0]
    hits = sum(
        1 for qi in range(Q)
        if I_true[qi, 0] in I_pred[qi, :k]
    )
    return hits / Q


# ─── TurboQuant index benchmark ───────────────────────────────────────────────

def benchmark_turboquant_index(
    train: np.ndarray,
    queries: np.ndarray,
    true_nn: np.ndarray,
    bits: int,
    algo: str = "prod",
    k: int = 100,
) -> Dict:
    """Benchmark TurboQuantIndex: build time, search time, recall."""
    from turboquant.search import TurboQuantIndex

    d = train.shape[1]

    # Build
    print(f"  Building TurboQuantIndex (d={d}, bits={bits}, algo={algo})...")
    t0 = time.perf_counter()
    index = TurboQuantIndex(d=d, bits=bits, algo=algo)
    index.add(train)
    build_time = time.perf_counter() - t0
    print(f"    Build time: {build_time:.2f}s")

    # Search
    Q = len(queries)
    print(f"  Searching {Q} queries (k={k})...")
    t0 = time.perf_counter()
    I_pred, D_pred = index.search(queries, k=k)
    search_time = (time.perf_counter() - t0) / Q * 1000  # ms/query

    # Recall
    r1  = recall_at_k(I_pred, true_nn, k=1)
    r10 = recall_at_k(I_pred, true_nn, k=10)
    r100 = recall_at_k(I_pred, true_nn, k=min(k, 100))

    return {
        "bits": bits,
        "algo": algo,
        "build_time_s": build_time,
        "search_time_ms": search_time,
        "recall@1": r1,
        "recall@10": r10,
        "recall@100": r100,
    }


def benchmark_faiss_pq(
    train: np.ndarray,
    queries: np.ndarray,
    true_nn: np.ndarray,
    bits: int,
    k: int = 100,
) -> Optional[Dict]:
    """Benchmark faiss.IndexPQ for comparison (optional)."""
    try:
        import faiss
    except ImportError:
        print("  faiss not installed — skipping PQ baseline")
        return None

    d = train.shape[1]
    M = d // 4  # subquantizers

    print(f"  Building faiss.IndexPQ (d={d}, M={M}, bits={bits})...")
    t0 = time.perf_counter()
    index = faiss.IndexPQ(d, M, bits)
    index.train(train)
    index.add(train)
    build_time = time.perf_counter() - t0
    print(f"    Build time: {build_time:.2f}s (includes k-means training)")

    Q = len(queries)
    t0 = time.perf_counter()
    D_pred, I_pred = index.search(queries, k)
    search_time = (time.perf_counter() - t0) / Q * 1000

    r1  = recall_at_k(I_pred, true_nn, k=1)
    r10 = recall_at_k(I_pred, true_nn, k=10)
    r100 = recall_at_k(I_pred, true_nn, k=min(k, 100))

    return {
        "bits": bits,
        "algo": "faiss-pq",
        "build_time_s": build_time,
        "search_time_ms": search_time,
        "recall@1": r1,
        "recall@10": r10,
        "recall@100": r100,
    }


# ─── IP distortion benchmark (DBpedia) ───────────────────────────────────────

def benchmark_ip_distortion(
    train: np.ndarray,
    queries: np.ndarray,
    bits: int,
    n_pairs: int = 5000,
) -> Dict:
    """
    Measure inner product distortion bias for MSE vs Prod quantizers.

    Paper claim: TurboQuantMSE has measurable bias; TurboQuantProd is unbiased
    (mean error < 1e-4).
    """
    from turboquant.core.quantizer import TurboQuantMSE, TurboQuantProd

    d = train.shape[1]
    np.random.seed(42)
    torch.manual_seed(42)

    idx = np.random.choice(len(train), size=n_pairs, replace=False)
    x_batch = torch.from_numpy(train[idx]).float()
    q_batch = torch.from_numpy(queries[:min(n_pairs, len(queries))]).float()

    # Pad query batch if needed
    if len(q_batch) < n_pairs:
        q_batch = q_batch.repeat((n_pairs // len(q_batch) + 1), 1)[:n_pairs]

    true_ips = (x_batch * q_batch).sum(-1).numpy()  # (n_pairs,)

    results = {}
    for algo_name, quantizer_cls, algo_bits in [
        ("mse", TurboQuantMSE, bits),
        ("prod", TurboQuantProd, bits),
    ]:
        print(f"  Benchmarking TurboQuant_{algo_name} (bits={algo_bits})...")
        q_obj = quantizer_cls(d=d, bits=algo_bits, seed=42)
        code = q_obj.encode(x_batch)
        if algo_name == "mse":
            est_ips = q_obj.inner_product(q_batch, code).numpy()
        else:
            est_ips = q_obj.inner_product(q_batch, code).detach().numpy()

        errors = est_ips - true_ips
        results[algo_name] = {
            "mean_error": float(np.mean(errors)),
            "mean_abs_error": float(np.mean(np.abs(errors))),
            "std_error": float(np.std(errors)),
            "bias": float(np.abs(np.mean(errors))),
        }
        print(f"    Mean error: {results[algo_name]['mean_error']:.6f}  "
              f"Std: {results[algo_name]['std_error']:.4f}  "
              f"Bias: {results[algo_name]['bias']:.6f}")

    # Paper claim: prod bias < mse bias
    if results["prod"]["bias"] < results["mse"]["bias"]:
        print(f"  ✓ TurboQuantProd is less biased than TurboQuantMSE")
    else:
        print(f"  ⚠ Expected prod_bias < mse_bias (prod={results['prod']['bias']:.4f}, mse={results['mse']['bias']:.4f})")

    return results


# ─── Main ──────────────────────────────────────────────────────────────────────

def print_results_table(all_results: List[Dict], title: str):
    """Print formatted results table."""
    print(f"\n{'='*70}")
    print(f"{title}")
    print(f"{'='*70}")
    header = f"{'Method':>20} {'bits':>5} {'Build(s)':>10} {'R@1':>8} {'R@10':>8} {'R@100':>8}"
    print(header)
    print("-" * len(header))
    for r in all_results:
        if r is None:
            continue
        method = f"TurboQuant-{r['algo']}" if r['algo'] != 'faiss-pq' else "FAISS-PQ"
        print(f"{method:>20} {r['bits']:>5} {r['build_time_s']:>10.2f} "
              f"{r['recall@1']:>8.3f} {r['recall@10']:>8.3f} {r['recall@100']:>8.3f}")


def main():
    parser = argparse.ArgumentParser(description="ANN search benchmark")
    parser.add_argument("--dataset", default="synthetic",
                        choices=["glove", "dbpedia", "synthetic"])
    parser.add_argument("--d", type=int, default=256,
                        help="Dimension for synthetic dataset")
    parser.add_argument("--n", type=int, default=50_000,
                        help="N vectors for synthetic dataset")
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--k", type=int, default=100,
                        help="Number of neighbours to retrieve")
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--no-faiss", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # Load dataset
    if args.dataset == "glove":
        train, queries = load_glove(args.data_path)
    elif args.dataset == "dbpedia":
        train, queries = load_dbpedia(args.data_path)
    else:
        train, queries = _make_synthetic(args.n, args.d, n_queries=args.n_queries)

    # Subsample queries for speed
    queries = queries[:args.n_queries]

    print(f"\nDataset: {args.dataset} | N={len(train):,} | d={train.shape[1]} | Q={len(queries)}")

    # Ground truth
    print("\nComputing ground truth nearest neighbours...")
    true_nn = compute_true_neighbours(train, queries, k=args.k, batch_size=50)

    all_results = []

    # TurboQuant benchmarks
    for bits in args.bits:
        for algo in ["mse", "prod"]:
            r = benchmark_turboquant_index(train, queries, true_nn, bits=bits, algo=algo, k=args.k)
            all_results.append(r)

        # FAISS-PQ baseline
        if not args.no_faiss:
            r = benchmark_faiss_pq(train, queries, true_nn, bits=bits, k=args.k)
            if r:
                all_results.append(r)

    print_results_table(all_results, f"{args.dataset.upper()} ANN Recall Benchmark")

    # IP distortion analysis (especially relevant for DBpedia)
    if args.dataset in ["dbpedia", "synthetic"]:
        print("\n--- Inner Product Distortion Analysis ---")
        distortion_results = benchmark_ip_distortion(
            train, queries, bits=args.bits[0], n_pairs=2000
        )

    if args.output:
        import json
        with open(args.output, "w") as f:
            json.dump({"recall_results": all_results,
                       "dataset": args.dataset}, f, indent=2)
        print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
