"""Step 05: Leakage-free nested grouped CV training, evaluation, and statistical tests."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC, SVR
from statsmodels.stats.contingency_tables import mcnemar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

CLASSIFICATION_TASKS: list[tuple[str, str]] = [
    ("evolution", "task_evolution"),
    ("weight_extreme", "task_weight_extreme"),
]

REGRESSION_TASKS: list[str] = ["log10_weight", "base_stat_total"]

FEATURE_SETS: list[tuple[str, list[str]]] = [
    ("IPA", config.IPA_FEATURE_COLS),
    ("Acoustic", config.ACOUSTIC_FEATURE_COLS),
    ("Hybrid", config.HYBRID_FEATURE_COLS),
]


def assert_no_group_leakage(
    splits: list[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray,
    label: str,
    y: np.ndarray | None = None,
) -> None:
    """Verify strict group disjointness across every train/test split."""
    for fold_idx, (tr, te) in enumerate(splits):
        overlap = set(groups[tr]).intersection(set(groups[te]))
        assert not overlap, f"Group leakage in {label} fold {fold_idx}: {overlap}"
        if y is not None:
            assert len(np.unique(y[tr])) == 2, f"Single class in {label} train fold {fold_idx}"
            assert len(np.unique(y[te])) == 2, f"Single class in {label} test fold {fold_idx}"


def build_classifier_specs(n_features: int) -> list[tuple[str, Pipeline, dict]]:
    """Return classification pipeline templates and hyperparameter grids."""
    nca_components = [c for c in (4, 8, 12) if c <= n_features]
    if not nca_components:
        nca_components = [min(4, n_features)]

    return [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=config.RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "GaussianNB",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("power", PowerTransformer(method="yeo-johnson")),
                    ("clf", GaussianNB()),
                ]
            ),
            {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
        ),
        (
            "NCA_KNN",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "nca",
                        NeighborhoodComponentsAnalysis(
                            max_iter=200,
                            random_state=config.RANDOM_STATE,
                        ),
                    ),
                    ("knn", KNeighborsClassifier(weights="distance")),
                ]
            ),
            {
                "nca__n_components": nca_components,
                "knn__n_neighbors": [5, 9, 15],
                "knn__metric": ["euclidean", "cosine"],
            },
        ),
        (
            "SVC_RBF",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=config.RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        (
            "RandomForest",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            class_weight="balanced",
                            random_state=config.RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {"clf__max_depth": [3, 5, 7], "clf__min_samples_leaf": [3, 5, 10]},
        ),
    ]


def build_regressor_specs() -> list[tuple[str, Pipeline, dict]]:
    """Return regression pipeline templates and hyperparameter grids."""
    return [
        (
            "Ridge",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(random_state=config.RANDOM_STATE)),
                ]
            ),
            {"reg__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        (
            "SVR_RBF",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("reg", SVR(kernel="rbf")),
                ]
            ),
            {
                "reg__C": [0.1, 1.0, 10.0],
                "reg__gamma": ["scale", 0.01, 0.1],
                "reg__epsilon": [0.05, 0.1, 0.2],
            },
        ),
        (
            "RandomForestRegressor",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "reg",
                        RandomForestRegressor(
                            n_estimators=300,
                            random_state=config.RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {"reg__max_depth": [3, 5, 7], "reg__min_samples_leaf": [3, 5, 10]},
        ),
    ]


def _serialize_params(params: dict) -> dict:
    """Convert NumPy scalars inside hyperparameter dicts into JSON-safe Python types."""
    out: dict = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def run_classification_benchmarks(
    features_df: pd.DataFrame,
    dtw_full: np.ndarray,
    dtw_sid_to_idx: dict[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Run nested StratifiedGroupKFold classification benchmarks across tasks and feature sets."""
    fold_records: list[dict] = []
    summary_records: list[dict] = []
    oof_tables: dict[str, pd.DataFrame] = {}
    hyperparams_log: dict[str, dict] = {}

    for task_name, target_col in CLASSIFICATION_TASKS:
        print(f"\n=== Classification Task: {task_name} ({target_col}) ===")
        sub = features_df[features_df[target_col].notna()].copy().reset_index(drop=True)
        y = sub[target_col].to_numpy(dtype=int)
        groups = sub["evolution_chain_id"].to_numpy(dtype=int)
        species_ids = sub["species_id"].to_numpy(dtype=int)
        names = sub["name"].astype(str).tolist()

        dtw_indices = np.array([dtw_sid_to_idx[int(sid)] for sid in species_ids], dtype=int)
        d_task = dtw_full[np.ix_(dtw_indices, dtw_indices)]

        outer_cv = StratifiedGroupKFold(
            n_splits=config.OUTER_SPLITS,
            shuffle=True,
            random_state=config.RANDOM_STATE,
        )
        outer_splits = list(outer_cv.split(np.zeros(len(y)), y, groups))
        assert_no_group_leakage(outer_splits, groups, f"{task_name}/outer", y=y)

        # Save outer split assignments for downstream OOF neighbor checks
        split_rows = []
        for fold_idx, (_, te) in enumerate(outer_splits):
            for idx in te:
                split_rows.append(
                    {
                        "species_id": int(species_ids[idx]),
                        "name": names[idx],
                        "evolution_chain_id": int(groups[idx]),
                        "y_true": int(y[idx]),
                        "fold": int(fold_idx),
                    }
                )
        split_df = pd.DataFrame(split_rows).sort_values("species_id").reset_index(drop=True)
        split_df.to_csv(config.RESULTS_METRICS_DIR / f"outer_splits_{task_name}.csv", index=False)

        # Precompute inner splits per outer fold
        inner_splits_by_fold: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for fold_idx, (tr, _) in enumerate(outer_splits):
            inner_cv = StratifiedGroupKFold(
                n_splits=config.INNER_SPLITS,
                shuffle=True,
                random_state=config.RANDOM_STATE + fold_idx,
            )
            in_splits = list(inner_cv.split(np.zeros(len(tr)), y[tr], groups[tr]))
            assert_no_group_leakage(in_splits, groups[tr], f"{task_name}/inner_fold{fold_idx}", y=y[tr])
            inner_splits_by_fold.append(in_splits)

        task_oof_rows: list[dict] = []
        task_hp: dict[str, dict] = {}

        def _record_model_oof(
            feature_set_name: str,
            model_name: str,
            fold_metrics: list[dict],
            oof_pred: np.ndarray,
            oof_prob: np.ndarray,
            oof_fold: np.ndarray,
            hp_folds: list[dict],
        ) -> None:
            fold_records.extend(fold_metrics)
            aucs = [m["roc_auc"] for m in fold_metrics]
            f1s = [m["f1_macro"] for m in fold_metrics]
            accs = [m["accuracy"] for m in fold_metrics]
            oof_auc = float(roc_auc_score(y, oof_prob))
            summary_records.append(
                {
                    "task": task_name,
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "n_samples": int(len(y)),
                    "roc_auc_mean": float(np.mean(aucs)),
                    "roc_auc_std": float(np.std(aucs, ddof=1)),
                    "roc_auc_oof": oof_auc,
                    "f1_macro_mean": float(np.mean(f1s)),
                    "f1_macro_std": float(np.std(f1s, ddof=1)),
                    "accuracy_mean": float(np.mean(accs)),
                    "accuracy_std": float(np.std(accs, ddof=1)),
                }
            )
            task_hp[f"{feature_set_name}::{model_name}"] = {
                f"fold_{i}": p for i, p in enumerate(hp_folds)
            }
            for i in range(len(y)):
                task_oof_rows.append(
                    {
                        "task": task_name,
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "species_id": int(species_ids[i]),
                        "name": names[i],
                        "evolution_chain_id": int(groups[i]),
                        "fold": int(oof_fold[i]),
                        "y_true": int(y[i]),
                        "y_pred": int(oof_pred[i]),
                        "y_prob": float(oof_prob[i]),
                    }
                )
            print(
                f"  [{feature_set_name:12s} | {model_name:18s}] "
                f"AUC={np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f} "
                f"(OOF={oof_auc:.4f}), F1={np.mean(f1s):.4f}"
            )

        # 1. DummyClassifier baseline (once per task)
        oof_pred = np.empty(len(y), dtype=int)
        oof_prob = np.empty(len(y), dtype=float)
        oof_fold = np.empty(len(y), dtype=int)
        dummy_fold_metrics: list[dict] = []
        dummy_x = np.zeros((len(y), 1), dtype=float)
        for fold_idx, (tr, te) in enumerate(outer_splits):
            dummy = DummyClassifier(strategy="most_frequent")
            dummy.fit(dummy_x[tr], y[tr])
            pred = dummy.predict(dummy_x[te])
            prob = dummy.predict_proba(dummy_x[te])[:, 1]
            oof_pred[te] = pred
            oof_prob[te] = prob
            oof_fold[te] = fold_idx
            dummy_fold_metrics.append(
                {
                    "task": task_name,
                    "feature_set": "Baseline",
                    "model": "DummyClassifier",
                    "fold": fold_idx,
                    "n_train": int(len(tr)),
                    "n_test": int(len(te)),
                    "roc_auc": float(roc_auc_score(y[te], prob)),
                    "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0)),
                    "accuracy": float(accuracy_score(y[te], pred)),
                }
            )
        _record_model_oof(
            "Baseline",
            "DummyClassifier",
            dummy_fold_metrics,
            oof_pred,
            oof_prob,
            oof_fold,
            [{"strategy": "most_frequent"} for _ in range(config.OUTER_SPLITS)],
        )

        # 2. Tabular models across IPA, Acoustic, Hybrid
        for feat_set_name, feat_cols in FEATURE_SETS:
            x_mat = sub[feat_cols].to_numpy(dtype=float)
            for model_name, pipe, param_grid in build_classifier_specs(len(feat_cols)):
                oof_pred = np.empty(len(y), dtype=int)
                oof_prob = np.empty(len(y), dtype=float)
                oof_fold = np.empty(len(y), dtype=int)
                m_fold_metrics: list[dict] = []
                hp_folds: list[dict] = []

                for fold_idx, (tr, te) in enumerate(outer_splits):
                    gs = GridSearchCV(
                        estimator=pipe,
                        param_grid=param_grid,
                        cv=inner_splits_by_fold[fold_idx],
                        scoring="roc_auc",
                        refit=True,
                        n_jobs=-1,
                    )
                    gs.fit(x_mat[tr], y[tr])
                    best_est = gs.best_estimator_
                    pred = best_est.predict(x_mat[te])
                    prob = best_est.predict_proba(x_mat[te])[:, 1]
                    oof_pred[te] = pred
                    oof_prob[te] = prob
                    oof_fold[te] = fold_idx
                    hp_folds.append(_serialize_params(gs.best_params_))
                    m_fold_metrics.append(
                        {
                            "task": task_name,
                            "feature_set": feat_set_name,
                            "model": model_name,
                            "fold": fold_idx,
                            "n_train": int(len(tr)),
                            "n_test": int(len(te)),
                            "roc_auc": float(roc_auc_score(y[te], prob)),
                            "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0)),
                            "accuracy": float(accuracy_score(y[te], pred)),
                        }
                    )

                _record_model_oof(
                    feat_set_name,
                    model_name,
                    m_fold_metrics,
                    oof_pred,
                    oof_prob,
                    oof_fold,
                    hp_folds,
                )

        # 3. Sequence model: DTW_KNN on exact same outer & inner splits
        k_grid = [3, 5, 7, 11, 15]
        oof_pred = np.empty(len(y), dtype=int)
        oof_prob = np.empty(len(y), dtype=float)
        oof_fold = np.empty(len(y), dtype=int)
        dtw_fold_metrics: list[dict] = []
        dtw_hp_folds: list[dict] = []

        for fold_idx, (tr, te) in enumerate(outer_splits):
            d_train = d_task[np.ix_(tr, tr)]
            y_train = y[tr]
            best_k = k_grid[0]
            best_inner_auc = -np.inf

            for k in k_grid:
                inner_aucs = []
                for in_tr, in_va in inner_splits_by_fold[fold_idx]:
                    knn_in = KNeighborsClassifier(n_neighbors=k, metric="precomputed", weights="distance")
                    knn_in.fit(d_train[np.ix_(in_tr, in_tr)], y_train[in_tr])
                    prob_va = knn_in.predict_proba(d_train[np.ix_(in_va, in_tr)])[:, 1]
                    inner_aucs.append(float(roc_auc_score(y_train[in_va], prob_va)))
                mean_in_auc = float(np.mean(inner_aucs))
                if mean_in_auc > best_inner_auc:
                    best_inner_auc = mean_in_auc
                    best_k = k

            knn_out = KNeighborsClassifier(n_neighbors=best_k, metric="precomputed", weights="distance")
            knn_out.fit(d_train, y_train)
            d_test_train = d_task[np.ix_(te, tr)]
            pred = knn_out.predict(d_test_train)
            prob = knn_out.predict_proba(d_test_train)[:, 1]
            oof_pred[te] = pred
            oof_prob[te] = prob
            oof_fold[te] = fold_idx
            dtw_hp_folds.append({"n_neighbors": int(best_k), "inner_roc_auc": round(best_inner_auc, 6)})
            dtw_fold_metrics.append(
                {
                    "task": task_name,
                    "feature_set": "Acoustic_Seq",
                    "model": "DTW_KNN",
                    "fold": fold_idx,
                    "n_train": int(len(tr)),
                    "n_test": int(len(te)),
                    "roc_auc": float(roc_auc_score(y[te], prob)),
                    "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0)),
                    "accuracy": float(accuracy_score(y[te], pred)),
                }
            )

        _record_model_oof(
            "Acoustic_Seq",
            "DTW_KNN",
            dtw_fold_metrics,
            oof_pred,
            oof_prob,
            oof_fold,
            dtw_hp_folds,
        )

        oof_df = pd.DataFrame(task_oof_rows)
        oof_df.to_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task_name}.csv", index=False)
        oof_tables[task_name] = oof_df
        hyperparams_log[task_name] = task_hp

    summary_df = pd.DataFrame(summary_records)
    folds_df = pd.DataFrame(fold_records)
    return summary_df, folds_df, oof_tables, hyperparams_log


def run_regression_benchmarks(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run nested GroupKFold continuous regression benchmarks for log10_weight & base_stat_total."""
    fold_records: list[dict] = []
    summary_records: list[dict] = []
    reg_hp: dict[str, dict] = {}

    groups = features_df["evolution_chain_id"].to_numpy(dtype=int)

    for target_col in REGRESSION_TASKS:
        print(f"\n=== Regression Task: {target_col} ===")
        y = features_df[target_col].to_numpy(dtype=float)

        outer_cv = GroupKFold(
            n_splits=config.OUTER_SPLITS,
            shuffle=True,
            random_state=config.RANDOM_STATE,
        )
        outer_splits = list(outer_cv.split(np.zeros(len(y)), y, groups))
        assert_no_group_leakage(outer_splits, groups, f"reg_{target_col}/outer")

        inner_splits_by_fold: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for fold_idx, (tr, _) in enumerate(outer_splits):
            inner_cv = GroupKFold(
                n_splits=config.INNER_SPLITS,
                shuffle=True,
                random_state=config.RANDOM_STATE + fold_idx,
            )
            in_splits = list(inner_cv.split(np.zeros(len(tr)), y[tr], groups[tr]))
            assert_no_group_leakage(in_splits, groups[tr], f"reg_{target_col}/inner_fold{fold_idx}")
            inner_splits_by_fold.append(in_splits)

        task_hp: dict[str, dict] = {}

        def _record_reg(
            feat_set_name: str,
            model_name: str,
            m_folds: list[dict],
            oof_pred: np.ndarray,
            hp_folds: list[dict],
        ) -> None:
            fold_records.extend(m_folds)
            r2s = [m["r2"] for m in m_folds]
            rmses = [m["rmse"] for m in m_folds]
            maes = [m["mae"] for m in m_folds]
            r2_oof = float(r2_score(y, oof_pred))
            summary_records.append(
                {
                    "target": target_col,
                    "feature_set": feat_set_name,
                    "model": model_name,
                    "n_samples": int(len(y)),
                    "r2_mean": float(np.mean(r2s)),
                    "r2_std": float(np.std(r2s, ddof=1)),
                    "r2_oof": r2_oof,
                    "rmse_mean": float(np.mean(rmses)),
                    "rmse_std": float(np.std(rmses, ddof=1)),
                    "mae_mean": float(np.mean(maes)),
                    "mae_std": float(np.std(maes, ddof=1)),
                }
            )
            task_hp[f"{feat_set_name}::{model_name}"] = {
                f"fold_{i}": p for i, p in enumerate(hp_folds)
            }
            print(
                f"  [{feat_set_name:10s} | {model_name:21s}] "
                f"R2={np.mean(r2s):+.4f}±{np.std(r2s, ddof=1):.4f} "
                f"(OOF={r2_oof:+.4f}), RMSE={np.mean(rmses):.4f}"
            )

        # DummyRegressor baseline
        dummy_x = np.zeros((len(y), 1), dtype=float)
        oof_pred = np.empty(len(y), dtype=float)
        dummy_folds: list[dict] = []
        for fold_idx, (tr, te) in enumerate(outer_splits):
            dummy = DummyRegressor(strategy="mean")
            dummy.fit(dummy_x[tr], y[tr])
            pred = dummy.predict(dummy_x[te])
            oof_pred[te] = pred
            dummy_folds.append(
                {
                    "target": target_col,
                    "feature_set": "Baseline",
                    "model": "DummyRegressor",
                    "fold": fold_idx,
                    "r2": float(r2_score(y[te], pred)),
                    "rmse": float(root_mean_squared_error(y[te], pred)),
                    "mae": float(mean_absolute_error(y[te], pred)),
                }
            )
        _record_reg(
            "Baseline",
            "DummyRegressor",
            dummy_folds,
            oof_pred,
            [{"strategy": "mean"} for _ in range(config.OUTER_SPLITS)],
        )

        # Tabular regressors across IPA, Acoustic, Hybrid
        for feat_set_name, feat_cols in FEATURE_SETS:
            x_mat = features_df[feat_cols].to_numpy(dtype=float)
            for model_name, pipe, param_grid in build_regressor_specs():
                oof_pred = np.empty(len(y), dtype=float)
                m_folds: list[dict] = []
                hp_folds: list[dict] = []

                for fold_idx, (tr, te) in enumerate(outer_splits):
                    gs = GridSearchCV(
                        estimator=pipe,
                        param_grid=param_grid,
                        cv=inner_splits_by_fold[fold_idx],
                        scoring="r2",
                        refit=True,
                        n_jobs=-1,
                    )
                    gs.fit(x_mat[tr], y[tr])
                    pred = gs.best_estimator_.predict(x_mat[te])
                    oof_pred[te] = pred
                    hp_folds.append(_serialize_params(gs.best_params_))
                    m_folds.append(
                        {
                            "target": target_col,
                            "feature_set": feat_set_name,
                            "model": model_name,
                            "fold": fold_idx,
                            "r2": float(r2_score(y[te], pred)),
                            "rmse": float(root_mean_squared_error(y[te], pred)),
                            "mae": float(mean_absolute_error(y[te], pred)),
                        }
                    )
                _record_reg(feat_set_name, model_name, m_folds, oof_pred, hp_folds)

        reg_hp[target_col] = task_hp

    return pd.DataFrame(summary_records), pd.DataFrame(fold_records), reg_hp


def compute_mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Run paired McNemar test on binary OOF predictions."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n00 = int(np.sum(a_ok & b_ok))
    n01 = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    n10 = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n11 = int(np.sum(~a_ok & ~b_ok))
    discordant = n01 + n10
    if discordant == 0:
        return {
            "mcnemar_exact": True,
            "mcnemar_b_a_right_b_wrong": n01,
            "mcnemar_c_a_wrong_b_right": n10,
            "mcnemar_stat": 0.0,
            "mcnemar_p": 1.0,
        }
    use_exact = discordant < 25
    res = mcnemar([[n00, n01], [n10, n11]], exact=use_exact, correction=not use_exact)
    return {
        "mcnemar_exact": bool(use_exact),
        "mcnemar_b_a_right_b_wrong": n01,
        "mcnemar_c_a_wrong_b_right": n10,
        "mcnemar_stat": float(res.statistic),
        "mcnemar_p": float(res.pvalue),
    }


def _compute_midrank_delong_stats(
    preds_pos_first: np.ndarray,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong AUC and covariance calculation."""
    k, total = preds_pos_first.shape
    n = total - m
    aucs = np.empty(k, dtype=np.float64)
    v01 = np.empty((k, m), dtype=np.float64)
    v10 = np.empty((k, n), dtype=np.float64)

    for r in range(k):
        row = preds_pos_first[r]
        tx = rankdata(row[:m], method="average")
        ty = rankdata(row[m:], method="average")
        tz = rankdata(row, method="average")
        aucs[r] = (np.sum(tz[:m]) - m * (m + 1) / 2.0) / (m * n)
        v01[r, :] = (tz[:m] - tx) / n
        v10[r, :] = 1.0 - (tz[m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def compute_delong_paired_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> dict:
    """Compute correlated paired DeLong test comparing AUC(B) - AUC(A)."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    m = len(pos_idx)
    preds = np.vstack([prob_a, prob_b])
    preds_ordered = np.hstack([preds[:, pos_idx], preds[:, neg_idx]])

    aucs, cov = _compute_midrank_delong_stats(preds_ordered, m)
    assert abs(aucs[0] - roc_auc_score(y_true, prob_a)) < 1e-10, "DeLong AUC_A mismatch"
    assert abs(aucs[1] - roc_auc_score(y_true, prob_b)) < 1e-10, "DeLong AUC_B mismatch"

    diff = float(aucs[1] - aucs[0])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-18:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / float(np.sqrt(var_diff))
        p_val = float(2.0 * norm.sf(abs(z_stat)))

    return {
        "auc_a_oof": float(aucs[0]),
        "auc_b_oof": float(aucs[1]),
        "delta_auc_b_minus_a": diff,
        "delong_z": float(z_stat),
        "delong_p": p_val,
    }


def compute_bootstrap_paired_auc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Compute 5,000-resample paired bootstrap test for AUC(B) - AUC(A)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_resamples, dtype=np.float64)
    count = 0
    while count < n_resamples:
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        deltas[count] = roc_auc_score(yb, prob_b[idx]) - roc_auc_score(yb, prob_a[idx])
        count += 1

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_left = (np.sum(deltas <= 0.0) + 1.0) / (n_resamples + 1.0)
    p_right = (np.sum(deltas >= 0.0) + 1.0) / (n_resamples + 1.0)
    p_val = float(min(1.0, 2.0 * min(p_left, p_right)))

    return {
        "bootstrap_n": int(n_resamples),
        "bootstrap_ci95_low": float(ci_low),
        "bootstrap_ci95_high": float(ci_high),
        "bootstrap_p": p_val,
    }


def run_statistical_tests(
    summary_df: pd.DataFrame,
    oof_tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Run paired McNemar, DeLong, and Bootstrap tests across feature representations."""
    records: list[dict] = []

    for task_name, _ in CLASSIFICATION_TASKS:
        task_sum = summary_df[summary_df["task"] == task_name]
        oof_df = oof_tables[task_name]

        def _get_oof(feat_set: str, model_name: str) -> pd.DataFrame:
            sub = oof_df[(oof_df["feature_set"] == feat_set) & (oof_df["model"] == model_name)]
            return sub.sort_values("species_id").reset_index(drop=True)

        def _compare(label: str, set_a: str, mod_a: str, set_b: str, mod_b: str) -> None:
            df_a = _get_oof(set_a, mod_a)
            df_b = _get_oof(set_b, mod_b)
            assert np.array_equal(df_a["species_id"].to_numpy(), df_b["species_id"].to_numpy())
            y_true = df_a["y_true"].to_numpy(dtype=int)
            pred_a = df_a["y_pred"].to_numpy(dtype=int)
            pred_b = df_b["y_pred"].to_numpy(dtype=int)
            prob_a = df_a["y_prob"].to_numpy(dtype=float)
            prob_b = df_b["y_prob"].to_numpy(dtype=float)

            mc = compute_mcnemar_test(y_true, pred_a, pred_b)
            dl = compute_delong_paired_test(y_true, prob_a, prob_b)
            bs = compute_bootstrap_paired_auc_test(y_true, prob_a, prob_b)

            records.append(
                {
                    "task": task_name,
                    "comparison_group": label,
                    "model_a": f"{set_a}::{mod_a}",
                    "model_b": f"{set_b}::{mod_b}",
                    "n_samples": int(len(y_true)),
                    **dl,
                    **bs,
                    **mc,
                }
            )

        best_ipa = task_sum[task_sum["feature_set"] == "IPA"].sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
        best_ac = task_sum[task_sum["feature_set"] == "Acoustic"].sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]
        best_hyb = task_sum[task_sum["feature_set"] == "Hybrid"].sort_values("roc_auc_mean", ascending=False).iloc[0]["model"]

        # Top-model pairwise comparisons
        _compare("best_model", "IPA", best_ipa, "Acoustic", best_ac)
        _compare("best_model", "IPA", best_ipa, "Hybrid", best_hyb)
        _compare("best_model", "Acoustic", best_ac, "Hybrid", best_hyb)
        _compare("best_vs_dtw", "Acoustic", best_ac, "Acoustic_Seq", "DTW_KNN")
        _compare("best_vs_dtw", "IPA", best_ipa, "Acoustic_Seq", "DTW_KNN")

        # Matched model family comparisons
        for model_name in ["LogisticRegression", "GaussianNB", "NCA_KNN", "SVC_RBF", "RandomForest"]:
            _compare("matched_family", "IPA", model_name, "Acoustic", model_name)
            _compare("matched_family", "IPA", model_name, "Hybrid", model_name)
            _compare("matched_family", "Acoustic", model_name, "Hybrid", model_name)

    return pd.DataFrame(records)


def main() -> None:
    t0 = time.perf_counter()
    config.set_global_seed()
    config.ensure_directories()

    features_df = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv")
    features_df = features_df.sort_values("species_id").reset_index(drop=True)

    dtw_full = np.load(config.DATA_PROCESSED_DIR / "dtw_distance_matrix.npy")
    dtw_ids = np.load(config.DATA_PROCESSED_DIR / "dtw_species_ids.npy")
    assert np.array_equal(dtw_ids, features_df["species_id"].to_numpy(dtype=np.int64)), (
        "Species ID mismatch between features_all.csv and dtw_species_ids.npy"
    )
    dtw_sid_to_idx = {int(sid): idx for idx, sid in enumerate(dtw_ids)}

    clf_summary, clf_folds, oof_tables, clf_hp = run_classification_benchmarks(
        features_df, dtw_full, dtw_sid_to_idx
    )
    reg_summary, reg_folds, reg_hp = run_regression_benchmarks(features_df)
    stats_df = run_statistical_tests(clf_summary, oof_tables)

    clf_summary.to_csv(config.RESULTS_METRICS_DIR / "classification_summary.csv", index=False)
    clf_folds.to_csv(config.RESULTS_METRICS_DIR / "classification_folds.csv", index=False)
    reg_summary.to_csv(config.RESULTS_METRICS_DIR / "regression_summary.csv", index=False)
    reg_folds.to_csv(config.RESULTS_METRICS_DIR / "regression_folds.csv", index=False)
    stats_df.to_csv(config.RESULTS_METRICS_DIR / "statistical_tests.csv", index=False)

    all_hp = {"classification": clf_hp, "regression": reg_hp}
    (config.RESULTS_METRICS_DIR / "best_hyperparams.json").write_text(
        json.dumps(all_hp, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nStep 05 complete in {elapsed:.1f}s. Saved all metrics, OOF predictions, and statistical tests.")


if __name__ == "__main__":
    main()
