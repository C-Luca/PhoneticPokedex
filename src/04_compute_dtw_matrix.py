"""Step 04: Compute and cache symmetric length-normalized pairwise DTW distance matrix."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def _compute_row_chunk(
    row_indices: list[int],
    seqs: list[np.ndarray],
    metric: str,
) -> list[tuple[int, np.ndarray]]:
    """Compute upper-triangular length-normalized DTW distances for a chunk of rows."""
    n = len(seqs)
    results: list[tuple[int, np.ndarray]] = []
    for i in row_indices:
        seq_i = seqs[i]
        row_dists = np.empty(n - i - 1, dtype=np.float64)
        for offset, j in enumerate(range(i + 1, n)):
            d_mat, wp = librosa.sequence.dtw(X=seq_i, Y=seqs[j], metric=metric)
            row_dists[offset] = float(d_mat[-1, -1]) / float(len(wp))
        results.append((i, row_dists))
    return results


def validate_distance_matrix(dist_matrix: np.ndarray, n_expected: int) -> None:
    """Assert exact shape, symmetry, zero diagonal, non-negativity, and finiteness."""
    assert dist_matrix.shape == (n_expected, n_expected), (
        f"Expected shape {(n_expected, n_expected)}, got {dist_matrix.shape}"
    )
    assert np.allclose(dist_matrix, dist_matrix.T, atol=1e-12), "DTW matrix is not symmetric"
    assert np.all(np.diag(dist_matrix) == 0.0), "DTW matrix diagonal must be exact zero"
    assert np.all(dist_matrix >= 0.0), "DTW matrix contains negative distances"
    assert np.all(np.isfinite(dist_matrix)), "DTW matrix contains NaN or Inf values"


def build_dtw_log(
    dist_matrix: np.ndarray,
    species_ids: np.ndarray,
    names: list[str],
    elapsed_sec: float,
    from_cache: bool,
) -> dict:
    """Summarize DTW distance distribution and sample nearest neighbors."""
    tri_idx = np.triu_indices(len(species_ids), k=1)
    off_diag = dist_matrix[tri_idx]

    name_to_idx = {name: idx for idx, name in enumerate(names)}
    sample_targets = ["Pikachu", "Pichu", "Bulbasaur", "Snorlax", "Charizard"]
    sample_neighbors: dict[str, list[dict]] = {}
    for target in sample_targets:
        if target not in name_to_idx:
            continue
        idx = name_to_idx[target]
        dists = dist_matrix[idx].copy()
        dists[idx] = np.inf
        top5 = np.argsort(dists)[:5]
        sample_neighbors[target] = [
            {
                "species_id": int(species_ids[j]),
                "name": names[j],
                "dtw_distance": round(float(dists[j]), 6),
            }
            for j in top5
        ]

    return {
        "n_species": int(len(species_ids)),
        "metric": f"{config.DTW_METRIC}_on_cmvn_13mfcc",
        "length_normalized": True,
        "from_cache": from_cache,
        "elapsed_sec": round(float(elapsed_sec), 3),
        "off_diagonal_stats": {
            "min": float(np.min(off_diag)),
            "p05": float(np.percentile(off_diag, 5)),
            "median": float(np.median(off_diag)),
            "p95": float(np.percentile(off_diag, 95)),
            "max": float(np.max(off_diag)),
        },
        "sample_nearest_neighbors": sample_neighbors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pairwise length-normalized DTW matrix.")
    parser.add_argument("--force", action="store_true", help="Recompute DTW matrix even if cached.")
    args = parser.parse_args()

    config.set_global_seed()
    config.ensure_directories()

    features_df = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv")
    features_df = features_df.sort_values("species_id").reset_index(drop=True)
    species_ids = features_df["species_id"].to_numpy(dtype=np.int64)
    names = features_df["name"].astype(str).tolist()
    n = len(species_ids)

    matrix_path = config.DATA_PROCESSED_DIR / "dtw_distance_matrix.npy"
    ids_path = config.DATA_PROCESSED_DIR / "dtw_species_ids.npy"
    log_path = config.RESULTS_METRICS_DIR / "dtw_matrix_log.json"

    t0 = time.perf_counter()
    from_cache = False
    if matrix_path.exists() and ids_path.exists() and not args.force:
        cached_ids = np.load(ids_path)
        if np.array_equal(cached_ids, species_ids):
            dist_matrix = np.load(matrix_path)
            validate_distance_matrix(dist_matrix, n)
            from_cache = True
            print(f"Loaded cached DTW distance matrix: {matrix_path} ({dist_matrix.shape})")

    if not from_cache:
        print(f"Computing {n * (n - 1) // 2:,} pairwise DTW alignments ({config.DTW_METRIC}, length-normalized)...")
        with np.load(config.DATA_PROCESSED_DIR / "mfcc_sequences.npz") as npz:
            seqs = [np.asarray(npz[str(sid)], dtype=np.float32) for sid in species_ids]

        n_chunks = 64
        chunks = [list(range(k, n - 1, n_chunks)) for k in range(n_chunks)]
        chunks = [c for c in chunks if c]

        chunk_outputs = Parallel(n_jobs=-1, verbose=5)(
            delayed(_compute_row_chunk)(chunk, seqs, config.DTW_METRIC) for chunk in chunks
        )

        dist_matrix = np.zeros((n, n), dtype=np.float64)
        for chunk_res in chunk_outputs:
            for i, row_dists in chunk_res:
                dist_matrix[i, i + 1 :] = row_dists
                dist_matrix[i + 1 :, i] = row_dists

        validate_distance_matrix(dist_matrix, n)
        np.save(matrix_path, dist_matrix)
        np.save(ids_path, species_ids)
        print(f"Saved DTW distance matrix: {matrix_path} ({dist_matrix.shape})")
        print(f"Saved DTW species IDs: {ids_path}")

    elapsed = time.perf_counter() - t0
    dtw_log = build_dtw_log(dist_matrix, species_ids, names, elapsed, from_cache)
    log_path.write_text(json.dumps(dtw_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved DTW log: {log_path} (elapsed={elapsed:.1f}s)")


if __name__ == "__main__":
    main()
