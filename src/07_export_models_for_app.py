"""Step 07: Export fitted production models, KNN acoustic index, presets, and Chart.js."""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from feature_utils import (
    ensure_nltk_resources,
    extract_acoustic_from_audio_path,
    extract_ipa_features,
    render_spectrogram_png,
    synthesize_tts_to_path,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CHART_JS_URL = "https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"

FEATURE_MAP: dict[str, list[str]] = {
    "IPA": config.IPA_FEATURE_COLS,
    "Acoustic": config.ACOUSTIC_FEATURE_COLS,
    "Hybrid": config.HYBRID_FEATURE_COLS,
}

CLASSIFICATION_TASKS: list[tuple[str, str]] = [
    ("evolution", "task_evolution"),
    ("weight_extreme", "task_weight_extreme"),
]

REGRESSION_TARGETS: list[str] = ["log10_weight", "base_stat_total"]


def pick_representative_param(fold_dicts: dict[str, dict], param_key: str):
    """Select mode hyperparameter across CV folds; tie-break numeric params by median."""
    vals = [d[param_key] for d in fold_dicts.values()]
    counts = Counter(vals)
    max_freq = max(counts.values())
    modes = [v for v, c in counts.items() if c == max_freq]
    if len(modes) == 1:
        return modes[0]
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        med = float(np.median(vals))
        return min(modes, key=lambda x: (abs(float(x) - med), float(x)))
    return modes[0]


def build_classifier_pipeline(model_name: str, fold_hp: dict[str, dict]) -> tuple[Pipeline, dict]:
    """Instantiate exact matching classification pipeline with representative CV params."""
    if model_name == "LogisticRegression":
        best_c = float(pick_representative_param(fold_hp, "clf__C"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=best_c,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        )
        return pipe, {"clf__C": best_c}

    if model_name == "GaussianNB":
        best_vs = float(pick_representative_param(fold_hp, "clf__var_smoothing"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("power", PowerTransformer(method="yeo-johnson")),
                ("clf", GaussianNB(var_smoothing=best_vs)),
            ]
        )
        return pipe, {"clf__var_smoothing": best_vs}

    if model_name == "NCA_KNN":
        best_nc = int(pick_representative_param(fold_hp, "nca__n_components"))
        best_k = int(pick_representative_param(fold_hp, "knn__n_neighbors"))
        best_metric = str(pick_representative_param(fold_hp, "knn__metric"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "nca",
                    NeighborhoodComponentsAnalysis(
                        n_components=best_nc,
                        max_iter=200,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
                (
                    "knn",
                    KNeighborsClassifier(
                        n_neighbors=best_k,
                        metric=best_metric,
                        weights="distance",
                    ),
                ),
            ]
        )
        return pipe, {
            "nca__n_components": best_nc,
            "knn__n_neighbors": best_k,
            "knn__metric": best_metric,
        }

    if model_name == "SVC_RBF":
        best_c = float(pick_representative_param(fold_hp, "clf__C"))
        best_gamma_raw = pick_representative_param(fold_hp, "clf__gamma")
        best_gamma = float(best_gamma_raw) if isinstance(best_gamma_raw, (int, float)) else str(best_gamma_raw)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=best_c,
                        gamma=best_gamma,
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        )
        return pipe, {"clf__C": best_c, "clf__gamma": best_gamma}

    if model_name == "RandomForest":
        best_depth = int(pick_representative_param(fold_hp, "clf__max_depth"))
        best_leaf = int(pick_representative_param(fold_hp, "clf__min_samples_leaf"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=best_depth,
                        min_samples_leaf=best_leaf,
                        class_weight="balanced",
                        random_state=config.RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        return pipe, {"clf__max_depth": best_depth, "clf__min_samples_leaf": best_leaf}

    raise ValueError(f"Unsupported classifier model: {model_name}")


def build_regressor_pipeline(model_name: str, fold_hp: dict[str, dict]) -> tuple[Pipeline, dict]:
    """Instantiate exact matching regression pipeline with representative CV params."""
    if model_name == "Ridge":
        best_alpha = float(pick_representative_param(fold_hp, "reg__alpha"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=best_alpha, random_state=config.RANDOM_STATE)),
            ]
        )
        return pipe, {"reg__alpha": best_alpha}

    if model_name == "SVR_RBF":
        best_c = float(pick_representative_param(fold_hp, "reg__C"))
        best_eps = float(pick_representative_param(fold_hp, "reg__epsilon"))
        best_gamma_raw = pick_representative_param(fold_hp, "reg__gamma")
        best_gamma = float(best_gamma_raw) if isinstance(best_gamma_raw, (int, float)) else str(best_gamma_raw)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", SVR(C=best_c, epsilon=best_eps, gamma=best_gamma, kernel="rbf")),
            ]
        )
        return pipe, {"reg__C": best_c, "reg__epsilon": best_eps, "reg__gamma": best_gamma}

    if model_name == "RandomForestRegressor":
        best_depth = int(pick_representative_param(fold_hp, "reg__max_depth"))
        best_leaf = int(pick_representative_param(fold_hp, "reg__min_samples_leaf"))
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=best_depth,
                        min_samples_leaf=best_leaf,
                        random_state=config.RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        return pipe, {"reg__max_depth": best_depth, "reg__min_samples_leaf": best_leaf}

    raise ValueError(f"Unsupported regressor model: {model_name}")


def vendor_chart_js() -> Path:
    """Download Chart.js UMD bundle locally so interactive charts work offline."""
    dest = config.APP_STATIC_VENDOR_DIR / "chart.umd.min.js"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Chart.js already vendored: {dest}")
        return dest
    print(f"Downloading Chart.js from {CHART_JS_URL}...")
    resp = requests.get(CHART_JS_URL, timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    assert dest.stat().st_size > 100_000, f"Chart.js download unexpectedly small: {dest.stat().st_size}"
    print(f"Saved Chart.js: {dest} ({dest.stat().st_size:,} bytes)")
    return dest


async def precache_fossil_presets() -> list[dict]:
    """Pre-synthesize and validate the 4 Fossil Lab preset names + spectrograms."""
    ensure_nltk_resources()
    from g2p_en import G2p

    g2p_model = G2p()
    preset_info: list[dict] = []

    for name in config.FOSSIL_PRESETS:
        slug = name.lower()
        audio_path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}{config.AUDIO_EXT}"
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            await synthesize_tts_to_path(name, audio_path)
        ipa_dict = extract_ipa_features(name, g2p_model)
        ac_dict, _, _ = extract_acoustic_from_audio_path(audio_path)

        spec_path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}_spec.png"
        if not spec_path.exists() or spec_path.stat().st_size == 0:
            render_spectrogram_png(audio_path, spec_path, title=f"Fossil Preset: {name}")

        preset_info.append(
            {
                "name": name,
                "slug": slug,
                "ipa": str(ipa_dict["ipa_transcription"]),
                "arpabet": str(ipa_dict["arpabet_transcription"]),
                "pronunciation_source": "g2p_en (OOV Neural Estimator)",
                "ac_duration_sec": round(float(ac_dict["ac_duration_sec"]), 3),
                "audio_file": str(audio_path.name),
                "spectrogram_file": str(spec_path.name),
            }
        )
        print(
            f"  Preset ready: {name:10s} -> {ipa_dict['ipa_transcription']} "
            f"[{ipa_dict['arpabet_transcription']}] ({ac_dict['ac_duration_sec']:.3f}s)"
        )
    return preset_info


def main() -> None:
    config.set_global_seed()
    config.ensure_directories()

    features_df = (
        pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv")
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    clf_summary = pd.read_csv(config.RESULTS_METRICS_DIR / "classification_summary.csv")
    reg_summary = pd.read_csv(config.RESULTS_METRICS_DIR / "regression_summary.csv")
    hp_data = json.loads((config.RESULTS_METRICS_DIR / "best_hyperparams.json").read_text(encoding="utf-8"))

    manifest: dict = {"classification": {}, "regression": {}, "presets": []}

    # 1. Export winning classification models across task x feature_set
    print("Exporting fitted classification models...")
    for task_name, target_col in CLASSIFICATION_TASKS:
        sub = features_df[features_df[target_col].notna()].copy().reset_index(drop=True)
        y = sub[target_col].to_numpy(dtype=int)
        task_manifest: dict = {}

        for fset_name, feat_cols in FEATURE_MAP.items():
            winner = (
                clf_summary[(clf_summary["task"] == task_name) & (clf_summary["feature_set"] == fset_name)]
                .sort_values("roc_auc_mean", ascending=False)
                .iloc[0]
            )
            model_name = str(winner["model"])
            fold_hp = hp_data["classification"][task_name][f"{fset_name}::{model_name}"]
            pipe, chosen_params = build_classifier_pipeline(model_name, fold_hp)
            x_mat = sub[feat_cols].to_numpy(dtype=float)
            pipe.fit(x_mat, y)

            out_path = config.MODELS_DIR / f"{task_name}_{fset_name}.joblib"
            joblib.dump(
                {
                    "pipeline": pipe,
                    "task": task_name,
                    "feature_set": fset_name,
                    "model_name": model_name,
                    "feature_cols": feat_cols,
                    "params": chosen_params,
                },
                out_path,
            )
            task_manifest[fset_name] = {
                "model_name": model_name,
                "params": chosen_params,
                "cv_roc_auc_mean": float(winner["roc_auc_mean"]),
                "cv_roc_auc_std": float(winner["roc_auc_std"]),
                "cv_roc_auc_oof": float(winner["roc_auc_oof"]),
                "artifact": out_path.name,
            }
            print(f"  Saved {out_path.name} ({model_name}, params={chosen_params})")

        manifest["classification"][task_name] = task_manifest

    # 2. Export winning Hybrid regression models for log10_weight & base_stat_total
    print("Exporting fitted regression models...")
    for target_col in REGRESSION_TARGETS:
        winner = (
            reg_summary[(reg_summary["target"] == target_col) & (reg_summary["feature_set"] == "Hybrid")]
            .sort_values("r2_mean", ascending=False)
            .iloc[0]
        )
        model_name = str(winner["model"])
        fold_hp = hp_data["regression"][target_col][f"Hybrid::{model_name}"]
        pipe, chosen_params = build_regressor_pipeline(model_name, fold_hp)
        x_mat = features_df[config.HYBRID_FEATURE_COLS].to_numpy(dtype=float)
        y = features_df[target_col].to_numpy(dtype=float)
        pipe.fit(x_mat, y)

        out_path = config.MODELS_DIR / f"reg_{target_col}_Hybrid.joblib"
        joblib.dump(
            {
                "pipeline": pipe,
                "target": target_col,
                "feature_set": "Hybrid",
                "model_name": model_name,
                "feature_cols": config.HYBRID_FEATURE_COLS,
                "params": chosen_params,
            },
            out_path,
        )
        manifest["regression"][target_col] = {
            "model_name": model_name,
            "feature_set": "Hybrid",
            "params": chosen_params,
            "cv_r2_mean": float(winner["r2_mean"]),
            "cv_r2_std": float(winner["r2_std"]),
            "artifact": out_path.name,
        }
        print(f"  Saved {out_path.name} ({model_name}, params={chosen_params})")

    # 3. Export NCA Acoustic KNN Neighbor Index across all 982 Pokémon
    print("Building and exporting app_knn_index.joblib...")
    nca_hp = hp_data["classification"]["weight_extreme"]["Acoustic::NCA_KNN"]
    nca_nc = int(pick_representative_param(nca_hp, "nca__n_components"))
    nca_metric = str(pick_representative_param(nca_hp, "knn__metric"))

    wt_sub = features_df[features_df["task_weight_extreme"].notna()].copy().reset_index(drop=True)
    nca_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "nca",
                NeighborhoodComponentsAnalysis(
                    n_components=nca_nc,
                    max_iter=200,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )
    nca_pipe.fit(
        wt_sub[config.ACOUSTIC_FEATURE_COLS].to_numpy(dtype=float),
        wt_sub["task_weight_extreme"].to_numpy(dtype=int),
    )
    all_embeddings = nca_pipe.transform(features_df[config.ACOUSTIC_FEATURE_COLS].to_numpy(dtype=float))
    median_dist = float(np.median(pdist(all_embeddings, metric=nca_metric)))

    knn_index_path = config.DATA_PROCESSED_DIR / "app_knn_index.joblib"
    joblib.dump(
        {
            "pipeline": nca_pipe,
            "n_components": nca_nc,
            "metric": nca_metric,
            "embeddings": all_embeddings.astype(np.float64),
            "species_ids": features_df["species_id"].to_numpy(dtype=np.int64),
            "chain_ids": features_df["evolution_chain_id"].to_numpy(dtype=np.int64),
            "median_dist": median_dist,
        },
        knn_index_path,
    )
    print(f"  Saved {knn_index_path} (nc={nca_nc}, metric={nca_metric}, median_dist={median_dist:.4f})")

    # 4. Pre-cache Fossil Lab presets & vendor Chart.js
    print("Pre-caching Fossil Lab preset audio and spectrograms...")
    manifest["presets"] = asyncio.run(precache_fossil_presets())
    vendor_chart_js()

    manifest_path = config.MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved model manifest: {manifest_path}")


if __name__ == "__main__":
    main()
