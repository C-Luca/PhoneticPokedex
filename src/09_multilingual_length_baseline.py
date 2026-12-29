"""Step 09: Does phonology predict Pokémon traits beyond name length, in each language?

Feature sets (steps 08 schema):
  Length   segment / syllable / consonant / long-segment counts
  Quality  length-normalised segment-class proportions and word-initial class
  Full     Length + Quality
The headline test is Full - Length. Classification reuses the outer folds of step 05, so the English
length baseline is also compared, species by species, with the stored step-05 predictions.
Extra variants, not part of the corrected test family: en_g2p (English with automatic transcription),
reinvented (fr/de names spelled differently from English), and ko_laryngeal (adds Korean tense and
aspirated consonants; exploratory, introduced after the shared schema showed no Korean effect).
All intervals and p-values come from a bootstrap that resamples whole evolution families.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

FEATURE_SETS = {
    "Length": config.ML_LENGTH_COLS,
    "Quality": config.ML_QUALITY_COLS,
    "Full": config.ML_FEATURE_COLS,
}
CLASSIFICATION_TASKS = ["evolution", "weight_extreme"]
REGRESSION_TASKS = ["log10_weight", "base_stat_total"]
VARIANTS = [*config.ML_LANGUAGE_IDS, "en_g2p", "ko_laryngeal"]
# Fixed primary models: no best-of-N selection before testing. RandomForest is a non-linear check.
PRIMARY_MODELS = ("LogisticRegression", "Ridge")


def build_model(name: str):
    seed = config.RANDOM_STATE
    if name == "LogisticRegression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        return make_pipeline(StandardScaler(), clf), {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}, "roc_auc"
    if name == "RandomForest":
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1)
        return clf, {"max_depth": [3, 6], "min_samples_leaf": [3, 10]}, "roc_auc"
    return make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]}, "r2"


def nested_oof(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: np.ndarray, model: str) -> np.ndarray:
    """Out-of-fold scores with hyperparameters tuned on grouped inner folds."""
    oof = np.empty(len(y))
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        assert not set(groups[train]) & set(groups[test]), "Evolution family leaked across folds"
        splitter = GroupKFold if model == "Ridge" else StratifiedGroupKFold
        inner = splitter(n_splits=config.INNER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE + int(fold))
        estimator, grid, scoring = build_model(model)
        search = GridSearchCV(estimator, grid, cv=inner, scoring=scoring, n_jobs=1)
        search.fit(x[train], y[train], groups=groups[train])
        oof[test] = search.predict(x[test]) if model == "Ridge" else search.predict_proba(x[test])[:, 1]
    return oof


def resampled_metric(y: np.ndarray, score: np.ndarray, weights: np.ndarray, regression: bool) -> np.ndarray:
    """Weighted R2 or tie-aware ROC-AUC, one value per row of `weights` (resamples x samples)."""
    if regression:
        total = weights.sum(axis=1)
        mean = weights @ y / total
        return 1.0 - weights @ (y - score) ** 2 / (weights @ y**2 - total * mean**2)
    values, tie_group = np.unique(score, return_inverse=True)
    to_group = np.zeros((len(y), len(values)))
    to_group[np.arange(len(y)), tie_group] = 1.0
    positives = (weights * (y == 1)) @ to_group
    negatives = (weights * (y == 0)) @ to_group
    negatives_below = np.cumsum(negatives, axis=1) - negatives
    wins = (positives * (negatives_below + 0.5 * negatives)).sum(axis=1)
    return wins / (positives.sum(axis=1) * negatives.sum(axis=1))


def family_bootstrap(
    y: np.ndarray, groups: np.ndarray, score: np.ndarray, reference: np.ndarray | None, regression: bool
) -> dict:
    """CI and two-sided p for metric(score) - metric(reference), resampling evolution families.

    Without a reference, tests the score against chance (AUC 0.5 or R2 0).
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = config.BOOTSTRAP_RESAMPLES
    families, codes = np.unique(groups, return_inverse=True)
    n_families = len(families)
    draws = np.array([np.bincount(rng.integers(0, n_families, n_families), minlength=n_families) for _ in range(n)])
    # Row 0 is the original sample; the others weight each species by how often its family was drawn.
    weights = np.vstack([np.ones(len(y)), draws[:, codes]]).astype(float)

    deltas = resampled_metric(y, score, weights, regression)
    if reference is None:
        deltas = deltas - (0.0 if regression else 0.5)
    else:
        deltas = deltas - resampled_metric(y, reference, weights, regression)
    observed, deltas = deltas[0], deltas[1:]
    p = 2 * min((np.sum(deltas <= 0) + 1) / (n + 1), (np.sum(deltas >= 0) + 1) / (n + 1))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": observed, "ci95_low": low, "ci95_high": high, "p": min(1.0, p)}


def holm(p_values: pd.Series) -> pd.Series:
    order = p_values.sort_values()
    stepped = (order * np.arange(len(order), 0, -1)).cummax().clip(upper=1.0)
    return stepped.reindex(p_values.index)


def load_tasks(species: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One frame per task with species_id, evolution_chain_id, y and outer fold."""
    tasks = {}
    for task in CLASSIFICATION_TASKS:
        splits = pd.read_csv(config.RESULTS_METRICS_DIR / f"outer_splits_{task}.csv")
        tasks[task] = splits.rename(columns={"y_true": "y"})[["species_id", "evolution_chain_id", "y", "fold"]]
    for task in REGRESSION_TASKS:
        frame = species[["species_id", "evolution_chain_id"]].assign(y=species[task], fold=-1)
        cv = GroupKFold(n_splits=config.OUTER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
        for fold, (_, test) in enumerate(cv.split(frame, groups=frame["evolution_chain_id"])):
            frame.loc[frame.index[test], "fold"] = fold
        tasks[task] = frame
    return tasks


def select_rows(data: pd.DataFrame, frame: pd.DataFrame, language: str, subset: str) -> pd.DataFrame:
    source = data[data["language"] == language.removesuffix("_laryngeal")]
    merged = frame.merge(source, on="species_id", validate="one_to_one")
    return merged[~merged["same_spelling_as_english"]] if subset == "reinvented" else merged


def fit_feature_set(merged: pd.DataFrame, language: str, model: str, feature_set: str) -> np.ndarray:
    cols = FEATURE_SETS[feature_set]
    if language == "ko_laryngeal" and feature_set != "Length":
        cols = cols + config.ML_LARYNGEAL_COLS
    y, groups, folds = (merged[c].to_numpy() for c in ("y", "evolution_chain_id", "fold"))
    return nested_oof(merged[cols].to_numpy(float), y, groups, folds, model)


def score_job(
    merged: pd.DataFrame, task: str, language: str, subset: str, model: str, oof: dict[str, np.ndarray]
) -> list[dict]:
    """Bootstrap every comparison for one language / task / model."""
    regression = task in REGRESSION_TASKS
    y, groups = merged["y"].to_numpy(), merged["evolution_chain_id"].to_numpy()
    key = {"task": task, "language": language, "subset": subset, "model": model, "n_samples": len(y)}
    metric_name = "r2" if regression else "roc_auc"
    metric = r2_score if regression else roc_auc_score
    rows = []
    for name, score in oof.items():
        rows.append({**key, "metric": metric_name, "comparison": f"{name} vs chance", "score": metric(y, score),
                     **family_bootstrap(y, groups, score, None, regression)})
    rows.append({**key, "metric": metric_name, "comparison": "Full vs Length", "score": metric(y, oof["Full"]),
                 **family_bootstrap(y, groups, oof["Full"], oof["Length"], regression)})
    if language == "en" and not regression:
        stored = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task}.csv")
        wanted = [(fs, model) for fs in ("IPA", "Acoustic", "Hybrid")]
        if model == "LogisticRegression":
            wanted.append(("Acoustic_Seq", "DTW_KNN"))
        for feature_set, stored_model in wanted:
            sub = stored[(stored["feature_set"] == feature_set) & (stored["model"] == stored_model)]
            aligned = merged[["species_id", "y"]].merge(sub, on="species_id", validate="one_to_one")
            assert len(aligned) == len(y) and (aligned["y"] == aligned["y_true"]).all()
            score = aligned["y_prob"].to_numpy()
            rows.append({**key, "metric": metric_name, "comparison": f"step05 {feature_set}::{stored_model} vs Length",
                         "score": metric(y, score), **family_bootstrap(y, groups, score, oof["Length"], False)})
    return rows


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    data = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV)
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id")
    tasks = load_tasks(species.reset_index(drop=True))

    jobs = []
    for task in tasks:
        models = ["Ridge"] if task in REGRESSION_TASKS else ["LogisticRegression", "RandomForest"]
        for model in models:
            jobs += [(task, language, "all", model) for language in VARIANTS]
            # Names spelled as in English cannot be independent evidence for French or German.
            jobs += [(task, language, "reinvented", model) for language in ("fr", "de")]
    workers = max(1, cpu_count() // 2)
    rows_of = {job: select_rows(data, tasks[job[0]], job[1], job[2]) for job in jobs}
    # Slowest fits (forests on the full schema) go first so that no worker is left with a long tail.
    fits = sorted(((job, fs) for job in jobs for fs in FEATURE_SETS), key=lambda f: (f[0][3] != "RandomForest", f[1] == "Length"))
    with Parallel(n_jobs=workers, batch_size=1) as parallel:
        scores = parallel(delayed(fit_feature_set)(rows_of[job], job[1], job[3], fs) for job, fs in fits)
        oof = dict(zip(fits, scores))
        results = parallel(
            delayed(score_job)(rows_of[job], *job, {fs: oof[job, fs] for fs in FEATURE_SETS}) for job in jobs
        )
    table = pd.DataFrame([row for rows in results for row in rows])

    # Holm correction over the pre-specified family: 5 languages x 4 tasks, primary models, all names.
    primary = (
        (table["comparison"] == "Full vs Length")
        & table["model"].isin(PRIMARY_MODELS)
        & table["language"].isin(list(config.ML_LANGUAGE_IDS))
        & (table["subset"] == "all")
    )
    table["p_holm"] = holm(table.loc[primary, "p"])
    out_csv = config.RESULTS_METRICS_DIR / "multilingual_length_baseline.csv"
    table.to_csv(out_csv, index=False)

    view = table[table["model"].isin(PRIMARY_MODELS)]
    scores = view[view["comparison"].str.endswith("vs chance")].assign(
        feature_set=lambda d: d["comparison"].str.split().str[0]
    )
    pivot = scores.pivot(index=["task", "subset", "language"], columns="feature_set", values="score")
    print(pivot[list(FEATURE_SETS)].round(3).to_string())
    columns = ["task", "language", "subset", "comparison", "delta", "ci95_low", "ci95_high", "p", "p_holm"]
    print(view.loc[~view["comparison"].str.endswith("vs chance"), columns].round(4).to_string(index=False))
    print(f"Saved {out_csv} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
