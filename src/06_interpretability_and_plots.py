"""Step 06: Linguistic interpretability, error analysis, OOF KNN neighbors, and 300 DPI plots."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    }
)

TASK_LABELS: dict[str, dict] = {
    "evolution": {
        "title": "Task 1: Evolution Stage (Unevolved vs. Evolved)",
        "target_col": "task_evolution",
        "pos_label": "Evolved (Bouba/Complex)",
        "neg_label": "Unevolved (Kiki/Simple)",
    },
    "weight_extreme": {
        "title": "Task 2: Weight Extremes (Bottom 30% Light vs. Top 30% Heavy)",
        "target_col": "task_weight_extreme",
        "pos_label": "Heavy / Bouba (Top 30%)",
        "neg_label": "Light / Kiki (Bottom 30%)",
    },
}

FEATURE_SETS: list[tuple[str, list[str]]] = [
    ("IPA", config.IPA_FEATURE_COLS),
    ("Acoustic", config.ACOUSTIC_FEATURE_COLS),
    ("Hybrid", config.HYBRID_FEATURE_COLS),
]

PALETTE = {
    "IPA": "#1b9e77",
    "Acoustic": "#d95f02",
    "Hybrid": "#7570b3",
    "Acoustic_Seq": "#e7298a",
    "Baseline": "#666666",
}


def pick_representative_param(fold_dicts: dict[str, dict], param_key: str):
    """Select mode hyperparameter across CV folds, tie-broken closest to median."""
    vals = [d[param_key] for d in fold_dicts.values()]
    counts = Counter(vals)
    max_freq = max(counts.values())
    modes = [v for v, c in counts.items() if c == max_freq]
    if len(modes) == 1:
        return modes[0]
    med = float(np.median(vals))
    return min(modes, key=lambda x: (abs(float(x) - med), float(x)))


def export_interpretability(features_df: pd.DataFrame, hp_data: dict) -> dict[tuple[str, str], pd.DataFrame]:
    """Refit LogisticRegression and RandomForest on full task data and export feature tables."""
    coef_tables: dict[tuple[str, str], pd.DataFrame] = {}
    clf_hp = hp_data["classification"]

    for task_name, meta in TASK_LABELS.items():
        sub = features_df[features_df[meta["target_col"]].notna()].copy().reset_index(drop=True)
        y = sub[meta["target_col"]].to_numpy(dtype=int)

        for set_name, feat_cols in FEATURE_SETS:
            x_mat = sub[feat_cols].to_numpy(dtype=float)

            # Logistic Regression standardized coefficients
            lr_folds = clf_hp[task_name][f"{set_name}::LogisticRegression"]
            best_c = float(pick_representative_param(lr_folds, "clf__C"))
            lr_pipe = Pipeline(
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
            lr_pipe.fit(x_mat, y)
            coefs = lr_pipe.named_steps["clf"].coef_[0]
            coef_df = pd.DataFrame(
                {
                    "feature": feat_cols,
                    "coefficient": coefs,
                    "abs_coefficient": np.abs(coefs),
                    "odds_ratio": np.exp(coefs),
                    "direction": np.where(coefs >= 0, meta["pos_label"], meta["neg_label"]),
                    "tuned_C": best_c,
                }
            ).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
            coef_df.to_csv(
                config.RESULTS_ERROR_DIR / f"logreg_coefficients_{task_name}_{set_name}.csv",
                index=False,
            )
            coef_tables[(task_name, set_name)] = coef_df

            # Random Forest feature importances
            rf_folds = clf_hp[task_name][f"{set_name}::RandomForest"]
            best_depth = int(pick_representative_param(rf_folds, "clf__max_depth"))
            best_leaf = int(pick_representative_param(rf_folds, "clf__min_samples_leaf"))
            rf_pipe = Pipeline(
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
            rf_pipe.fit(x_mat, y)
            rf_df = pd.DataFrame(
                {
                    "feature": feat_cols,
                    "importance": rf_pipe.named_steps["clf"].feature_importances_,
                    "tuned_max_depth": best_depth,
                    "tuned_min_samples_leaf": best_leaf,
                }
            ).sort_values("importance", ascending=False).reset_index(drop=True)
            rf_df.to_csv(
                config.RESULTS_ERROR_DIR / f"rf_importances_{task_name}_{set_name}.csv",
                index=False,
            )

    return coef_tables


def export_error_analysis(
    features_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> dict[str, dict[str, str]]:
    """Export top FP/FN errors and IPA vs. Acoustic disagreement tables."""
    meta_cols = [
        "species_id",
        "ipa_transcription",
        "arpabet_transcription",
        "pronunciation_source",
        "weight",
        "evolution_stage",
        "primary_type",
        "ac_duration_sec",
        "ac_centroid_mean",
        "ac_f0_median",
    ]
    meta_df = features_df[meta_cols].copy()
    best_models_by_task: dict[str, dict[str, str]] = {}

    for task_name in TASK_LABELS:
        task_sum = summary_df[summary_df["task"] == task_name]
        best_models = {}
        for fset in ("IPA", "Acoustic", "Hybrid"):
            best_models[fset] = str(
                task_sum[task_sum["feature_set"] == fset]
                .sort_values("roc_auc_mean", ascending=False)
                .iloc[0]["model"]
            )
        best_models["Acoustic_Seq"] = "DTW_KNN"
        best_models_by_task[task_name] = best_models

        oof_df = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task_name}.csv")

        for fset in ("IPA", "Acoustic"):
            model_name = best_models[fset]
            sub_oof = (
                oof_df[(oof_df["feature_set"] == fset) & (oof_df["model"] == model_name)]
                .merge(meta_df, on="species_id", how="left")
            )
            fps = (
                sub_oof[(sub_oof["y_true"] == 0) & (sub_oof["y_pred"] == 1)]
                .sort_values("y_prob", ascending=False)
                .head(15)
                .assign(error_type="False_Positive")
            )
            fns = (
                sub_oof[(sub_oof["y_true"] == 1) & (sub_oof["y_pred"] == 0)]
                .sort_values("y_prob", ascending=True)
                .head(15)
                .assign(error_type="False_Negative")
            )
            err_df = pd.concat([fps, fns], ignore_index=True)
            err_df.to_csv(
                config.RESULTS_ERROR_DIR / f"errors_{task_name}_{fset}.csv",
                index=False,
            )

        # Disagreements between best IPA and best Acoustic
        ipa_oof = oof_df[
            (oof_df["feature_set"] == "IPA") & (oof_df["model"] == best_models["IPA"])
        ][["species_id", "name", "fold", "y_true", "y_pred", "y_prob"]].rename(
            columns={"y_pred": "y_pred_ipa", "y_prob": "y_prob_ipa"}
        )
        ac_oof = oof_df[
            (oof_df["feature_set"] == "Acoustic") & (oof_df["model"] == best_models["Acoustic"])
        ][["species_id", "y_pred", "y_prob"]].rename(
            columns={"y_pred": "y_pred_acoustic", "y_prob": "y_prob_acoustic"}
        )
        merged = ipa_oof.merge(ac_oof, on="species_id", how="inner").merge(meta_df, on="species_id", how="left")
        merged["ipa_model"] = best_models["IPA"]
        merged["acoustic_model"] = best_models["Acoustic"]

        ac_win = merged[
            (merged["y_pred_acoustic"] == merged["y_true"])
            & (merged["y_pred_ipa"] != merged["y_true"])
        ].copy()
        ac_win["winner_confidence"] = np.abs(ac_win["y_prob_acoustic"] - 0.5)
        ac_win["disagreement_type"] = "acoustic_right_ipa_wrong"
        ac_win = ac_win.sort_values("winner_confidence", ascending=False).head(15)

        ipa_win = merged[
            (merged["y_pred_ipa"] == merged["y_true"])
            & (merged["y_pred_acoustic"] != merged["y_true"])
        ].copy()
        ipa_win["winner_confidence"] = np.abs(ipa_win["y_prob_ipa"] - 0.5)
        ipa_win["disagreement_type"] = "ipa_right_acoustic_wrong"
        ipa_win = ipa_win.sort_values("winner_confidence", ascending=False).head(15)

        disagree_df = pd.concat([ac_win, ipa_win], ignore_index=True)
        disagree_df.to_csv(config.RESULTS_ERROR_DIR / f"disagreements_{task_name}.csv", index=False)

    return best_models_by_task


def export_oof_knn_neighbors(
    features_df: pd.DataFrame,
    dtw_full: np.ndarray,
    dtw_sid_to_idx: dict[int, int],
    hp_data: dict,
) -> None:
    """Export strictly out-of-fold top-5 nearest neighbors under NCA_KNN and DTW_KNN."""
    clf_hp = hp_data["classification"]

    for task_name, meta in TASK_LABELS.items():
        sub = features_df[features_df[meta["target_col"]].notna()].copy().reset_index(drop=True)
        splits_df = pd.read_csv(config.RESULTS_METRICS_DIR / f"outer_splits_{task_name}.csv")
        sub = sub.merge(splits_df[["species_id", "fold"]], on="species_id", how="inner")
        sub = sub.sort_values("species_id").reset_index(drop=True)

        oof_df = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task_name}.csv")
        nca_oof = oof_df[
            (oof_df["feature_set"] == "Acoustic") & (oof_df["model"] == "NCA_KNN")
        ][["species_id", "y_pred", "y_prob"]].rename(
            columns={"y_pred": "pred_nca", "y_prob": "prob_nca"}
        )
        dtw_oof = oof_df[
            (oof_df["feature_set"] == "Acoustic_Seq") & (oof_df["model"] == "DTW_KNN")
        ][["species_id", "y_pred", "y_prob"]].rename(
            columns={"y_pred": "pred_dtw", "y_prob": "prob_dtw"}
        )

        pool = sub.merge(nca_oof, on="species_id").merge(dtw_oof, on="species_id")
        pool["y_true"] = pool[meta["target_col"]].astype(int)
        pool["nca_correct"] = pool["pred_nca"] == pool["y_true"]
        pool["dtw_correct"] = pool["pred_dtw"] == pool["y_true"]
        pool["comb_conf"] = np.abs(pool["prob_nca"] - 0.5) + np.abs(pool["prob_dtw"] - 0.5)
        pool["nca_conf"] = np.abs(pool["prob_nca"] - 0.5)

        # Select 5 prototypical correct predictions (balanced across classes)
        both_ok = pool[pool["nca_correct"] & pool["dtw_correct"]].sort_values("comb_conf", ascending=False)
        c1_ok = both_ok[both_ok["y_true"] == 1].head(3)
        c0_ok = both_ok[both_ok["y_true"] == 0].head(2)
        selected_ok = pd.concat([c1_ok, c0_ok], ignore_index=True)
        if len(selected_ok) < 5:
            extra = pool[pool["nca_correct"] & ~pool["species_id"].isin(selected_ok["species_id"])].sort_values(
                "nca_conf", ascending=False
            ).head(5 - len(selected_ok))
            selected_ok = pd.concat([selected_ok, extra], ignore_index=True)
        selected_ok["selection_role"] = "prototypical_correct"

        # Select 5 interesting misclassifications (balanced across FP/FN)
        err_pool = pool[~pool["nca_correct"]].sort_values("nca_conf", ascending=False)
        fps_err = err_pool[err_pool["y_true"] == 0].head(3)
        fns_err = err_pool[err_pool["y_true"] == 1].head(2)
        selected_err = pd.concat([fps_err, fns_err], ignore_index=True)
        if len(selected_err) < 5:
            extra_err = pool[
                (~pool["nca_correct"] | ~pool["dtw_correct"])
                & ~pool["species_id"].isin(selected_err["species_id"])
            ].sort_values("comb_conf", ascending=False).head(5 - len(selected_err))
            selected_err = pd.concat([selected_err, extra_err], ignore_index=True)
        selected_err["selection_role"] = "misclassified_case"

        targets_df = pd.concat([selected_ok, selected_err], ignore_index=True)
        assert len(targets_df) == 10, f"Expected 10 illustrative targets, got {len(targets_df)}"

        x_ac = pool[config.ACOUSTIC_FEATURE_COLS].to_numpy(dtype=float)
        y_all = pool["y_true"].to_numpy(dtype=int)
        folds_all = pool["fold"].to_numpy(dtype=int)
        chains_all = pool["evolution_chain_id"].to_numpy(dtype=int)
        sids_all = pool["species_id"].to_numpy(dtype=int)
        names_all = pool["name"].astype(str).tolist()
        ipas_all = pool["ipa_transcription"].astype(str).tolist()
        arpas_all = pool["arpabet_transcription"].astype(str).tolist()

        dtw_idx = np.array([dtw_sid_to_idx[int(sid)] for sid in sids_all], dtype=int)
        d_task = dtw_full[np.ix_(dtw_idx, dtw_idx)]

        sid_to_row = {int(sid): idx for idx, sid in enumerate(sids_all)}
        nca_hp_folds = clf_hp[task_name]["Acoustic::NCA_KNN"]

        neighbor_rows: list[dict] = []
        for trow in targets_df.itertuples(index=False):
            t_idx = sid_to_row[int(trow.species_id)]
            t_fold = int(trow.fold)
            t_chain = int(trow.evolution_chain_id)

            train_indices = np.where(folds_all != t_fold)[0]
            assert t_chain not in set(chains_all[train_indices]), (
                f"Chain leakage detected for {trow.name} in fold {t_fold}"
            )

            # 1. NCA_KNN (Acoustic) strictly refitted on outer training fold
            f_params = nca_hp_folds[f"fold_{t_fold}"]
            n_comp = int(f_params["nca__n_components"])
            metric = str(f_params["knn__metric"])

            nca_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "nca",
                        NeighborhoodComponentsAnalysis(
                            n_components=n_comp,
                            max_iter=200,
                            random_state=config.RANDOM_STATE,
                        ),
                    ),
                ]
            )
            z_train = nca_pipe.fit_transform(x_ac[train_indices], y_all[train_indices])
            z_target = nca_pipe.transform(x_ac[t_idx : t_idx + 1])
            nca_dists = cdist(z_target, z_train, metric=metric)[0]
            top5_nca = np.argsort(nca_dists)[:5]

            for rank, local_j in enumerate(top5_nca, start=1):
                nb_idx = int(train_indices[local_j])
                assert chains_all[nb_idx] != t_chain
                neighbor_rows.append(
                    {
                        "task": task_name,
                        "selection_role": trow.selection_role,
                        "target_species_id": int(trow.species_id),
                        "target_name": str(trow.name),
                        "target_ipa": str(trow.ipa_transcription),
                        "target_arpabet": str(trow.arpabet_transcription),
                        "target_fold": t_fold,
                        "target_y_true": int(trow.y_true),
                        "target_pred_nca": int(trow.pred_nca),
                        "target_prob_nca": round(float(trow.prob_nca), 4),
                        "target_pred_dtw": int(trow.pred_dtw),
                        "target_prob_dtw": round(float(trow.prob_dtw), 4),
                        "neighbor_model": f"NCA_KNN_Acoustic(nc={n_comp},{metric})",
                        "neighbor_rank": rank,
                        "neighbor_species_id": int(sids_all[nb_idx]),
                        "neighbor_name": names_all[nb_idx],
                        "neighbor_ipa": ipas_all[nb_idx],
                        "neighbor_arpabet": arpas_all[nb_idx],
                        "neighbor_y_true": int(y_all[nb_idx]),
                        "distance": round(float(nca_dists[local_j]), 6),
                    }
                )

            # 2. DTW_KNN strictly from outer training fold
            dtw_dists = d_task[t_idx, train_indices]
            top5_dtw = np.argsort(dtw_dists)[:5]
            for rank, local_j in enumerate(top5_dtw, start=1):
                nb_idx = int(train_indices[local_j])
                assert chains_all[nb_idx] != t_chain
                neighbor_rows.append(
                    {
                        "task": task_name,
                        "selection_role": trow.selection_role,
                        "target_species_id": int(trow.species_id),
                        "target_name": str(trow.name),
                        "target_ipa": str(trow.ipa_transcription),
                        "target_arpabet": str(trow.arpabet_transcription),
                        "target_fold": t_fold,
                        "target_y_true": int(trow.y_true),
                        "target_pred_nca": int(trow.pred_nca),
                        "target_prob_nca": round(float(trow.prob_nca), 4),
                        "target_pred_dtw": int(trow.pred_dtw),
                        "target_prob_dtw": round(float(trow.prob_dtw), 4),
                        "neighbor_model": "DTW_KNN",
                        "neighbor_rank": rank,
                        "neighbor_species_id": int(sids_all[nb_idx]),
                        "neighbor_name": names_all[nb_idx],
                        "neighbor_ipa": ipas_all[nb_idx],
                        "neighbor_arpabet": arpas_all[nb_idx],
                        "neighbor_y_true": int(y_all[nb_idx]),
                        "distance": round(float(dtw_dists[local_j]), 6),
                    }
                )

        pd.DataFrame(neighbor_rows).to_csv(
            config.RESULTS_ERROR_DIR / f"knn_neighbors_{task_name}.csv",
            index=False,
        )


def plot_auc_comparisons(summary_df: pd.DataFrame) -> None:
    """Create grouped ROC-AUC comparison bar charts per classification task."""
    tabular_models = ["LogisticRegression", "GaussianNB", "NCA_KNN", "SVC_RBF", "RandomForest"]
    tabular_sets = ["IPA", "Acoustic", "Hybrid"]

    for task_name, meta in TASK_LABELS.items():
        tsum = summary_df[summary_df["task"] == task_name]
        dummy_auc = float(tsum[tsum["model"] == "DummyClassifier"].iloc[0]["roc_auc_mean"])
        dtw_row = tsum[tsum["model"] == "DTW_KNN"].iloc[0]

        fig, ax = plt.subplots(figsize=(11.0, 5.6))
        x = np.arange(len(tabular_models))
        width = 0.25

        for idx, fset in enumerate(tabular_sets):
            means = []
            stds = []
            for m in tabular_models:
                row = tsum[(tsum["feature_set"] == fset) & (tsum["model"] == m)].iloc[0]
                means.append(float(row["roc_auc_mean"]))
                stds.append(float(row["roc_auc_std"]))
            bars = ax.bar(
                x + (idx - 1) * width,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=fset,
                color=PALETTE[fset],
                alpha=0.92,
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, mean_v, std_v in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mean_v + std_v + 0.006,
                    f"{mean_v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        # Standalone DTW_KNN bar at index len(tabular_models)
        dtw_x = len(tabular_models)
        dtw_mean = float(dtw_row["roc_auc_mean"])
        dtw_std = float(dtw_row["roc_auc_std"])
        dtw_bar = ax.bar(
            [dtw_x],
            [dtw_mean],
            width=0.38,
            yerr=[dtw_std],
            capsize=4,
            label="DTW_KNN (Acoustic Seq)",
            color=PALETTE["Acoustic_Seq"],
            alpha=0.92,
            edgecolor="#222222",
            linewidth=0.6,
        )
        ax.text(
            dtw_bar[0].get_x() + dtw_bar[0].get_width() / 2.0,
            dtw_mean + dtw_std + 0.006,
            f"{dtw_mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

        ax.axhline(
            dummy_auc,
            color="#444444",
            linestyle="--",
            linewidth=1.3,
            label=f"Dummy Chance ({dummy_auc:.2f})",
        )
        ax.set_xticks(list(x) + [dtw_x])
        ax.set_xticklabels(tabular_models + ["DTW_KNN"], fontweight="bold")
        ax.set_ylabel("5-Fold Grouped Outer ROC-AUC (Mean ± SD)")
        ax.set_title(f"{meta['title']} — Model & Feature Representation Comparison", pad=12)
        y_max = max(float((tsum["roc_auc_mean"] + tsum["roc_auc_std"]).max()) + 0.11, 0.85)
        ax.set_ylim(0.42, min(1.02, y_max))
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", ncol=2, frameon=True)

        fig.tight_layout()
        fig.savefig(config.RESULTS_PLOTS_DIR / f"auc_comparison_{task_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_roc_curves(best_models_by_task: dict[str, dict[str, str]]) -> None:
    """Plot overlaid pooled out-of-fold ROC curves for top representations per task."""
    for task_name, meta in TASK_LABELS.items():
        oof_df = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task_name}.csv")
        best_map = best_models_by_task[task_name]

        fig, ax = plt.subplots(figsize=(6.8, 6.2))
        specs = [
            ("IPA", best_map["IPA"], "IPA (Symbolic)"),
            ("Acoustic", best_map["Acoustic"], "Acoustic (Tabular)"),
            ("Hybrid", best_map["Hybrid"], "Hybrid (IPA + Acoustic)"),
            ("Acoustic_Seq", "DTW_KNN", "Acoustic Sequence"),
        ]
        for fset, model_name, label_prefix in specs:
            sub = oof_df[(oof_df["feature_set"] == fset) & (oof_df["model"] == model_name)]
            y_true = sub["y_true"].to_numpy(dtype=int)
            y_prob = sub["y_prob"].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc_val = float(roc_auc_score(y_true, y_prob))
            ax.plot(
                fpr,
                tpr,
                linewidth=2.2,
                color=PALETTE[fset],
                label=f"{label_prefix} — {model_name} (OOF AUC = {auc_val:.3f})",
            )

        ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, label="Chance (AUC = 0.500)")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title(f"{meta['title']}\nPooled Out-of-Fold ROC Curves", pad=10)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(alpha=0.45, linestyle=":")
        ax.legend(loc="lower right", frameon=True)

        fig.tight_layout()
        fig.savefig(config.RESULTS_PLOTS_DIR / f"roc_curves_{task_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_logreg_coefficients(coef_tables: dict[tuple[str, str], pd.DataFrame]) -> None:
    """Plot diverging standardized LogisticRegression coefficient charts for IPA and Acoustic."""
    for task_name, meta in TASK_LABELS.items():
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

        for ax, (fset, top_n) in zip(axes, [("IPA", 12), ("Acoustic", 14)]):
            cdf = coef_tables[(task_name, fset)].head(top_n).iloc[::-1]
            vals = cdf["coefficient"].to_numpy()
            labels = cdf["feature"].tolist()
            colors = ["#c51b7d" if v >= 0 else "#2166ac" for v in vals]

            ax.barh(range(len(vals)), vals, color=colors, edgecolor="#222222", linewidth=0.5, alpha=0.9)
            ax.axvline(0.0, color="#222222", linewidth=1.0)
            ax.set_yticks(range(len(vals)))
            ax.set_yticklabels(labels, fontsize=9)
            ax.set_xlabel("Standardized Logistic Regression Coefficient")
            ax.set_title(f"{fset} Features (Top {len(vals)} by |coef|)")
            ax.grid(axis="x", linestyle=":", alpha=0.55)

            # Symmetric x-margin so labels never clip
            max_abs = max(0.15, float(np.max(np.abs(vals)))) * 1.18
            ax.set_xlim(-max_abs, max_abs)

        fig.suptitle(
            f"{meta['title']}\nDirection: Negative = {meta['neg_label']} | Positive = {meta['pos_label']}",
            fontsize=12.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(
            config.RESULTS_PLOTS_DIR / f"logreg_coefficients_{task_name}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def plot_acoustic_case_study(features_df: pd.DataFrame) -> None:
    """Plot side-by-side waveform and Mel-spectrogram + centroid comparing Pichu vs. Snorlax."""
    pichu = features_df[features_df["name"] == "Pichu"].iloc[0]
    snorlax = features_df[features_df["name"] == "Snorlax"].iloc[0]
    assert int(pichu["task_weight_extreme"]) == 0, "Expected Pichu in Light/Kiki (0) class"
    assert int(snorlax["task_weight_extreme"]) == 1, "Expected Snorlax in Heavy/Bouba (1) class"

    cases = [
        ("Light / Kiki Prototype", pichu, "#2166ac"),
        ("Heavy / Bouba Prototype", snorlax, "#c51b7d"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), gridspec_kw={"height_ratios": [1.0, 1.4]})

    # Preload both trimmed signals to share waveform y-limits and max time window cleanly
    loaded = []
    max_dur = 0.0
    max_amp = 0.0
    for title_prefix, row, color in cases:
        path = config.audio_path_for(int(row["species_id"]), str(row["name"]))
        y_raw, sr = librosa.load(str(path), sr=config.SAMPLE_RATE, mono=True)
        y, _ = librosa.effects.trim(y_raw, top_db=config.TRIM_TOP_DB)
        dur = len(y) / sr
        max_dur = max(max_dur, dur)
        max_amp = max(max_amp, float(np.max(np.abs(y))))
        loaded.append((title_prefix, row, color, y, sr, dur))

    last_img = None
    for col_idx, (title_prefix, row, color, y, sr, dur) in enumerate(loaded):
        ax_wave = axes[0, col_idx]
        ax_spec = axes[1, col_idx]

        times = np.arange(len(y)) / sr
        ax_wave.plot(times, y, color=color, linewidth=0.8)
        ax_wave.set_xlim(0.0, max_dur * 1.03)
        ax_wave.set_ylim(-max_amp * 1.12, max_amp * 1.12)
        ax_wave.set_ylabel("Amplitude" if col_idx == 0 else "")
        ax_wave.set_xlabel("Time (s)")
        weight_kg = float(row["weight"]) / 10.0
        ax_wave.set_title(
            f"{title_prefix}: {row['name']} ({weight_kg:.1f} kg)\n"
            f"IPA: {row['ipa_transcription']}  |  ARPAbet: [{row['arpabet_transcription']}]",
            pad=8,
            fontsize=10.5,
        )
        ax_wave.grid(alpha=0.4, linestyle=":")

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=sr / 2)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        last_img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=512,
            x_axis="time",
            y_axis="mel",
            fmax=sr / 2,
            ax=ax_spec,
            cmap="magma",
        )
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        cent_times = librosa.times_like(centroid, sr=sr, hop_length=512)
        ax_spec.plot(cent_times, centroid, color="#00ffff", linewidth=2.0, label="Spectral Centroid (Hz)")
        ax_spec.set_xlim(0.0, max_dur * 1.03)
        ax_spec.set_xlabel("Time (s)")
        ax_spec.set_ylabel("Frequency (Hz)" if col_idx == 0 else "")
        ax_spec.legend(loc="upper right", frameon=True, facecolor="#111111", labelcolor="white", framealpha=0.75)

        summary_txt = (
            f"Dur: {row['ac_duration_sec']:.2f}s | F0 med: {row['ac_f0_median']:.1f} Hz\n"
            f"Centroid: {row['ac_centroid_mean']:.0f} Hz | Harm ratio: {row['ac_harmonic_energy_ratio']:.2f}"
        )
        ax_spec.text(
            0.03,
            0.05,
            summary_txt,
            transform=ax_spec.transAxes,
            fontsize=8.5,
            color="white",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#111111", alpha=0.78, edgecolor="#555555"),
        )

    fig.subplots_adjust(right=0.91, wspace=0.18, hspace=0.34)
    cbar_ax = fig.add_axes([0.925, 0.11, 0.015, 0.36])
    fig.colorbar(last_img, cax=cbar_ax, format="%+2.0f dB", label="Mel Power (dB)")
    fig.suptitle(
        "Acoustic Case Study: Trimmed TTS Waveform & Mel-Spectrogram with Spectral Centroid",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(config.RESULTS_PLOTS_DIR / "acoustic_case_study.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_regression_r2(reg_summary_df: pd.DataFrame) -> None:
    """Plot 2-panel R^2 comparison across feature sets and regressors."""
    targets = [
        ("log10_weight", "Continuous Target: log10(Weight)"),
        ("base_stat_total", "Continuous Target: Base Stat Total"),
    ]
    models = ["Ridge", "SVR_RBF", "RandomForestRegressor"]
    sets = ["IPA", "Acoustic", "Hybrid"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=False)
    for ax, (target_col, title) in zip(axes, targets):
        sub = reg_summary_df[reg_summary_df["target"] == target_col]
        dummy_r2 = float(sub[sub["model"] == "DummyRegressor"].iloc[0]["r2_mean"])

        x = np.arange(len(models))
        width = 0.25
        for idx, fset in enumerate(sets):
            means = []
            stds = []
            for m in models:
                row = sub[(sub["feature_set"] == fset) & (sub["model"] == m)].iloc[0]
                means.append(float(row["r2_mean"]))
                stds.append(float(row["r2_std"]))
            bars = ax.bar(
                x + (idx - 1) * width,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=fset,
                color=PALETTE[fset],
                alpha=0.92,
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, mean_v, std_v in zip(bars, means, stds):
                y_pos = (mean_v + std_v + 0.003) if mean_v >= 0 else (mean_v - std_v - 0.005)
                va = "bottom" if mean_v >= 0 else "top"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{mean_v:.3f}",
                    ha="center",
                    va=va,
                    fontsize=7.5,
                )

        max_top = float((sub[sub["feature_set"] != "Baseline"]["r2_mean"] + sub[sub["feature_set"] != "Baseline"]["r2_std"]).max())
        ax.axhline(dummy_r2, color="#444444", linestyle="--", linewidth=1.2, label=f"Dummy ({dummy_r2:.3f})")
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontweight="bold")
        ax.set_ylabel("5-Fold Grouped Outer R² (Mean ± SD)")
        ax.set_title(title, pad=10)
        ax.set_ylim(dummy_r2 - 0.008, max_top * 1.25)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        if target_col == "log10_weight":
            ax.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Secondary Regression Benchmark across Feature Sets (N = 982 Pokémon)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(config.RESULTS_PLOTS_DIR / "regression_r2_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config.set_global_seed()
    config.ensure_directories()

    features_df = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv").sort_values("species_id").reset_index(drop=True)
    clf_summary_df = pd.read_csv(config.RESULTS_METRICS_DIR / "classification_summary.csv")
    reg_summary_df = pd.read_csv(config.RESULTS_METRICS_DIR / "regression_summary.csv")
    hp_data = json.loads((config.RESULTS_METRICS_DIR / "best_hyperparams.json").read_text(encoding="utf-8"))

    dtw_full = np.load(config.DATA_PROCESSED_DIR / "dtw_distance_matrix.npy")
    dtw_ids = np.load(config.DATA_PROCESSED_DIR / "dtw_species_ids.npy")
    assert np.array_equal(dtw_ids, features_df["species_id"].to_numpy(dtype=np.int64))
    dtw_sid_to_idx = {int(sid): idx for idx, sid in enumerate(dtw_ids)}

    print("Exporting LogisticRegression coefficients and RandomForest importances...")
    coef_tables = export_interpretability(features_df, hp_data)

    print("Exporting error analysis and IPA vs. Acoustic disagreement tables...")
    best_models_by_task = export_error_analysis(features_df, clf_summary_df)

    print("Exporting strictly out-of-fold KNN neighbor tables...")
    export_oof_knn_neighbors(features_df, dtw_full, dtw_sid_to_idx, hp_data)

    print("Generating 300 DPI publication-ready plots...")
    plot_auc_comparisons(clf_summary_df)
    plot_roc_curves(best_models_by_task)
    plot_logreg_coefficients(coef_tables)
    plot_acoustic_case_study(features_df)
    plot_regression_r2(reg_summary_df)

    print("Step 06 complete. All interpretability tables and plots saved.")


if __name__ == "__main__":
    main()
