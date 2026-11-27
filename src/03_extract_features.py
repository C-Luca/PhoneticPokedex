"""Step 03: Extract symbolic (canonical IPA/ARPAbet) and acoustic (librosa) features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from feature_utils import (
    extract_acoustic_from_audio_path,
    extract_symbolic_features_from_arpabet,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def extract_single_acoustic(species_id: int, name: str) -> tuple[int, dict[str, float], np.ndarray, bool]:
    """Load audio, trim silence, and extract summary acoustic descriptors + CMVN MFCC sequence."""
    path = config.audio_path_for(species_id, name)
    features, mfcc_znorm, short_guard = extract_acoustic_from_audio_path(path)
    return int(species_id), features, mfcc_znorm, short_guard


def compute_top_correlations(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    top_k: int = 5,
) -> list[dict]:
    """Compute top exploratory point-biserial correlations against a binary task target."""
    sub = df[df[target_col].notna()].copy()
    y = sub[target_col].astype(float).to_numpy()
    corrs: list[dict] = []
    for col in feature_cols:
        x = sub[col].astype(float).to_numpy()
        valid = np.isfinite(x)
        if valid.sum() < 10 or np.std(x[valid]) == 0:
            continue
        r_val, p_val = pearsonr(x[valid], y[valid])
        corrs.append(
            {
                "feature": col,
                "r": float(r_val),
                "p_value": float(p_val),
                "n": int(valid.sum()),
            }
        )
    corrs.sort(key=lambda item: abs(item["r"]), reverse=True)
    return corrs[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract symbolic canonical IPA and acoustic features.")
    parser.add_argument(
        "--recompute-acoustic",
        action="store_true",
        help="Re-run librosa acoustic extraction and overwrite mfcc_sequences.npz instead of preserving existing ac_* columns bit-for-bit.",
    )
    args = parser.parse_args()

    config.set_global_seed()
    config.ensure_directories()

    clean_csv = config.DATA_PROCESSED_DIR / "pokemon_clean.csv"
    clean_df = pd.read_csv(clean_csv, encoding="utf-8").sort_values("species_id").reset_index(drop=True)

    # 1. Symbolic IPA/ARPAbet feature extraction from canonical ground-truth table
    if not config.CANONICAL_PRONUNCIATIONS_CSV.exists():
        raise FileNotFoundError(
            f"Missing canonical pronunciations file: {config.CANONICAL_PRONUNCIATIONS_CSV}. Run 02b_fetch_canonical_pronunciations.py first."
        )

    canon_df = (
        pd.read_csv(config.CANONICAL_PRONUNCIATIONS_CSV, encoding="utf-8")
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    assert np.array_equal(
        clean_df["species_id"].to_numpy(dtype=np.int64),
        canon_df["species_id"].to_numpy(dtype=np.int64),
    ), "Species ID mismatch between pokemon_clean.csv and canonical_pronunciations.csv"
    assert list(clean_df["name"]) == list(canon_df["name"]), (
        "Name mismatch between pokemon_clean.csv and canonical_pronunciations.csv"
    )

    print("Extracting symbolic features from canonical IPA -> ARPAbet (Feature Set A)...")
    ipa_rows: list[dict] = []
    for r in tqdm(canon_df.itertuples(index=False), total=len(canon_df), desc="Canonical IPA features", unit="species"):
        tokens = str(r.canonical_arpabet).split()
        sym_feats = extract_symbolic_features_from_arpabet(tokens)
        ipa_rows.append(
            {
                "ipa_transcription": str(r.canonical_ipa),
                "arpabet_transcription": str(r.canonical_arpabet),
                "pronunciation_source": str(r.pronunciation_source),
                **sym_feats,
            }
        )
    ipa_df = pd.DataFrame(ipa_rows)

    # 2. Acoustic features (Feature Set B): reuse bit-for-bit unless --recompute-acoustic
    out_csv = config.DATA_PROCESSED_DIR / "features_all.csv"
    out_npz = config.DATA_PROCESSED_DIR / "mfcc_sequences.npz"
    baseline_csv = config.BACKUP_G2P_METRICS_DIR / "features_all_g2p_baseline.csv"
    reuse_source = out_csv if out_csv.exists() else (baseline_csv if baseline_csv.exists() else None)

    short_guards: list[dict] = []
    if not args.recompute_acoustic and reuse_source is not None and out_npz.exists():
        print(f"Preserving existing acoustic features bit-for-bit from {reuse_source.name} (audio & DTW untouched)...")
        prev_df = pd.read_csv(reuse_source, encoding="utf-8").sort_values("species_id").reset_index(drop=True)
        assert np.array_equal(
            clean_df["species_id"].to_numpy(dtype=np.int64),
            prev_df["species_id"].to_numpy(dtype=np.int64),
        ), "Species ID mismatch with existing features_all.csv"
        ac_df = prev_df[config.ACOUSTIC_FEATURE_COLS].copy()
        if baseline_csv.exists():
            base_df = pd.read_csv(baseline_csv, encoding="utf-8").sort_values("species_id").reset_index(drop=True)
            for col in config.ACOUSTIC_FEATURE_COLS:
                assert np.array_equal(
                    ac_df[col].to_numpy(dtype=float),
                    base_df[col].to_numpy(dtype=float),
                    equal_nan=True,
                ), f"Bit-for-bit acoustic mismatch detected on column {col}"

        with np.load(out_npz) as npz_data:
            frame_lengths = [int(npz_data[str(int(sid))].shape[1]) for sid in clean_df["species_id"]]
        prev_log = config.RESULTS_METRICS_DIR / "feature_extraction_log.json"
        if prev_log.exists():
            short_guards = json.loads(prev_log.read_text(encoding="utf-8")).get("short_signal_guards", [])
    else:
        print("Extracting acoustic features & MFCC sequences (Feature Set B)...")
        pairs = [(int(r.species_id), str(r.name)) for r in clean_df[["species_id", "name"]].itertuples(index=False)]
        ac_results = Parallel(n_jobs=-1)(
            delayed(extract_single_acoustic)(sid, name) for sid, name in pairs
        )

        ac_by_sid: dict[int, dict[str, float]] = {}
        mfcc_seqs: dict[str, np.ndarray] = {}
        for sid, feat_dict, seq, guard in ac_results:
            ac_by_sid[sid] = feat_dict
            mfcc_seqs[str(sid)] = seq
            if guard:
                name_val = clean_df.loc[clean_df["species_id"] == sid, "name"].iloc[0]
                short_guards.append({"species_id": sid, "name": str(name_val), "duration_sec": feat_dict["ac_duration_sec"]})

        ac_rows = [ac_by_sid[int(sid)] for sid in clean_df["species_id"]]
        ac_df = pd.DataFrame(ac_rows)[config.ACOUSTIC_FEATURE_COLS]
        np.savez_compressed(out_npz, **mfcc_seqs)
        frame_lengths = [int(seq.shape[1]) for seq in mfcc_seqs.values()]
        print(f"Saved MFCC sequences: {out_npz} ({len(mfcc_seqs)} sequences)")

    # 3. Combine into unified features_all.csv
    features_df = pd.concat(
        [
            clean_df,
            ipa_df[["ipa_transcription", "arpabet_transcription", "pronunciation_source"] + config.IPA_FEATURE_COLS],
            ac_df,
        ],
        axis=1,
    )
    features_df = features_df.sort_values("species_id").reset_index(drop=True)

    # 4. Comprehensive sanity checks
    all_feat_cols = config.HYBRID_FEATURE_COLS
    numeric_matrix = features_df[all_feat_cols].to_numpy(dtype=float)
    inf_count = int(np.isinf(numeric_matrix).sum())
    assert inf_count == 0, f"Found {inf_count} +/-Inf values in extracted features"

    nan_counts = {
        col: int(features_df[col].isna().sum())
        for col in all_feat_cols
        if features_df[col].isna().sum() > 0
    }
    ipa_nans = {col: cnt for col, cnt in nan_counts.items() if col.startswith("ipa_")}
    assert not ipa_nans, f"Unexpected NaNs in symbolic IPA features: {ipa_nans}"

    zero_var_cols = [
        col for col in all_feat_cols if float(features_df[col].dropna().std()) == 0.0
    ]

    dur_series = features_df["ac_duration_sec"]
    outliers_mask = (dur_series < config.MIN_TRIMMED_DUR_SEC) | (dur_series > config.MAX_TRIMMED_DUR_SEC)
    duration_outliers = [
        {
            "species_id": int(row.species_id),
            "name": str(row.name),
            "ac_duration_sec": float(row.ac_duration_sec),
        }
        for row in features_df.loc[outliers_mask, ["species_id", "name", "ac_duration_sec"]].itertuples(index=False)
    ]

    iconic_names = [
        "Bulbasaur", "Charizard", "Pikachu", "Pichu", "Mew",
        "Snorlax", "Wailord", "Scyther", "Golem", "Jigglypuff",
    ]
    sample_transcriptions = [
        {
            "species_id": int(row.species_id),
            "name": str(row.name),
            "ipa_transcription": str(row.ipa_transcription),
            "arpabet_transcription": str(row.arpabet_transcription),
            "pronunciation_source": str(row.pronunciation_source),
            "ac_duration_sec": round(float(row.ac_duration_sec), 3),
        }
        for row in features_df[features_df["name"].isin(iconic_names)]
        .sort_values("species_id")[
            ["species_id", "name", "ipa_transcription", "arpabet_transcription", "pronunciation_source", "ac_duration_sec"]
        ]
        .itertuples(index=False)
    ]

    exploratory_corrs = {
        "task_evolution": {
            "ipa_top5": compute_top_correlations(features_df, "task_evolution", config.IPA_FEATURE_COLS),
            "acoustic_top5": compute_top_correlations(features_df, "task_evolution", config.ACOUSTIC_FEATURE_COLS),
        },
        "task_weight_extreme": {
            "ipa_top5": compute_top_correlations(features_df, "task_weight_extreme", config.IPA_FEATURE_COLS),
            "acoustic_top5": compute_top_correlations(features_df, "task_weight_extreme", config.ACOUSTIC_FEATURE_COLS),
        },
    }

    # 5. Save outputs
    out_log = config.RESULTS_METRICS_DIR / "feature_extraction_log.json"
    features_df.to_csv(out_csv, index=False, encoding="utf-8")

    source_counts = features_df["pronunciation_source"].value_counts().to_dict()
    extraction_log = {
        "n_rows": int(len(features_df)),
        "n_ipa_features": len(config.IPA_FEATURE_COLS),
        "n_acoustic_features": len(config.ACOUSTIC_FEATURE_COLS),
        "n_hybrid_features": len(config.HYBRID_FEATURE_COLS),
        "acoustic_features_preserved_bit_for_bit": not args.recompute_acoustic,
        "pronunciation_source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "short_signal_guard_count": len(short_guards),
        "short_signal_guards": short_guards,
        "trimmed_duration_stats": {
            "min": float(dur_series.min()),
            "p05": float(dur_series.quantile(0.05)),
            "median": float(dur_series.median()),
            "p95": float(dur_series.quantile(0.95)),
            "max": float(dur_series.max()),
        },
        "duration_outliers": duration_outliers,
        "nan_counts_per_feature": nan_counts,
        "inf_counts_total": inf_count,
        "zero_variance_features": zero_var_cols,
        "mfcc_seq_frame_length_stats": {
            "n_sequences": len(frame_lengths),
            "min": int(min(frame_lengths)),
            "median": float(np.median(frame_lengths)),
            "max": int(max(frame_lengths)),
        },
        "sample_transcriptions": sample_transcriptions,
        "exploratory_point_biserial_top5": exploratory_corrs,
    }
    out_log.write_text(json.dumps(extraction_log, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved feature matrix: {out_csv} ({features_df.shape[0]} rows x {features_df.shape[1]} cols)")
    print(f"Saved extraction log: {out_log}")
    print(
        f"Trimmed duration range: [{dur_series.min():.3f}s, {dur_series.max():.3f}s] "
        f"(median={dur_series.median():.3f}s, outliers={len(duration_outliers)})"
    )
    print(f"NaN feature counts: {nan_counts if nan_counts else 'none'}; zero-variance: {zero_var_cols if zero_var_cols else 'none'}")


if __name__ == "__main__":
    main()
