"""Step 16: Does a pretrained speech model beat name length and our hand-made features? (English)

Rule, set before the first run: HuBERT counts as better on a task only if its AUC beats BOTH the Length
baseline and the step 05 Hybrid features (same classifier, logistic regression), each with Holm-corrected
p < .05 over the 4 tests (evolution and weight x two references).
Layer (13) and C are tuned together on inner folds. Outer folds are those of step 05, or of step 13 for types.

Secondary, uncorrected: mean AUC over the 18 types; the untrained network; an equal-weight average of the
HuBERT and Hybrid rankings; AUC per layer. Probe checks confirm that the embeddings carry the names' sounds.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

step09 = importlib.import_module("09_multilingual_length_baseline")
step10 = importlib.import_module("10_cross_lingual_transfer")
step13 = importlib.import_module("13_predict_types")

C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAIN_TASKS = step09.CLASSIFICATION_TASKS


def fit_scores(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c_values: list[float]) -> list[np.ndarray]:
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", warm_start=True)
    return [model.set_params(C=c).fit(x_train, y_train).predict_proba(x_test)[:, 1] for c in c_values]


def fit_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: np.ndarray, fold: int, per_layer: bool) -> dict:
    """Tune layer and C on inner folds, then score the outer fold. x is species x layer x dimension."""
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    assert not set(groups[train]) & set(groups[test]), "Evolution family leaked across folds"
    inner = StratifiedGroupKFold(config.INNER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE + int(fold))
    splits = list(inner.split(train, y[train], groups[train]))
    auc = np.array([[[roc_auc_score(y[train[va]], s) for s in fit_scores(x[train[tr], layer], y[train[tr]], x[train[va], layer], C_GRID)]
                     for tr, va in splits] for layer in range(x.shape[1])]).mean(axis=1)
    layer, c = np.unravel_index(auc.argmax(), auc.shape)
    result = {"test": test, "layer": int(layer), "C": C_GRID[c],
              "score": fit_scores(x[train, layer], y[train], x[test, layer], [C_GRID[c]])[0]}
    if per_layer:
        result["layers"] = np.array([fit_scores(x[train, k], y[train], x[test, k], [C_GRID[auc[k].argmax()]])[0]
                                     for k in range(x.shape[1])])
    return result


def fold_ranks(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    return pd.Series(score).groupby(folds).rank(pct=True).to_numpy()


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    species, types, _, type_folds, inputs = step13.load_inputs()
    stored = np.load(config.DATA_PROCESSED_DIR / "hubert_embeddings.npz")
    assert (stored["species_id"] == species["species_id"]).all()
    embeddings = {"HuBERT": stored["hubert"], "Untrained": stored["random"]}
    features = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv").set_index("species_id").loc[species["species_id"]]
    row_of = pd.Series(range(len(species)), index=species["species_id"])
    english = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV).query("language == 'en'").set_index("species_id").loc[species["species_id"]]

    # task -> (rows of the embedding matrix, labels, families, outer folds)
    tasks = {}
    for name, frame in step09.load_tasks(species).items():
        if name in MAIN_TASKS:
            tasks[name] = (row_of[frame["species_id"]].to_numpy(), frame["y"].to_numpy(int),
                           frame["evolution_chain_id"].to_numpy(), frame["fold"].to_numpy())
    everyone, chains = np.arange(len(species)), species["evolution_chain_id"].to_numpy()
    for t in types.columns:
        tasks[f"type_{t}"] = (everyone, types[t].to_numpy(), chains, type_folds)
    tasks["probe_voiced_initial"] = (everyone, english["ml_init_voiced_obstruent"].to_numpy(int), chains, type_folds)
    tasks["probe_long_name"] = (everyone, (english["ml_n_syllables"] >= 3).to_numpy(int), chains, type_folds)

    jobs = [(kind, task, fold) for task in tasks for kind in embeddings if kind == "HuBERT" or not task.startswith("type_")
            for fold in range(config.OUTER_SPLITS)]
    subset = {(kind, task): embeddings[kind][tasks[task][0]] for kind, task, _ in jobs}
    baselines = [(name, task) for task in tasks if not task.startswith("probe_") for name in ("Length", "Hybrid")]
    with Parallel(n_jobs=max(1, cpu_count() // 2), batch_size=1) as parallel:
        fitted = dict(zip(jobs, parallel(
            delayed(fit_fold)(subset[kind, task], *tasks[task][1:], fold, task in MAIN_TASKS) for kind, task, fold in jobs)))
        print(f"Speech models fitted after {time.perf_counter() - start:.0f}s", flush=True)
        columns = {"Length": english[config.ML_LENGTH_COLS].to_numpy(float), "Hybrid": features[config.HYBRID_FEATURE_COLS].to_numpy(float)}
        base = dict(zip(baselines, parallel(
            delayed(step09.nested_oof)(columns[name][tasks[task][0]], *tasks[task][1:], "LogisticRegression") for name, task in baselines)))

    scores, choices, layers = {**base}, [], []
    for kind, task in subset:
        parts = [fitted[kind, task, fold] for fold in range(config.OUTER_SPLITS)]
        oof = np.empty(len(tasks[task][1]))
        for part in parts:
            oof[part["test"]] = part["score"]
            choices.append({"model": kind, "task": task, "layer": part["layer"], "C": part["C"]})
        scores[kind, task] = oof
        if task in MAIN_TASKS:
            for k in range(13):
                for part in parts:
                    oof[part["test"]] = part["layers"][k]
                layers.append({"model": kind, "task": task, "layer": k, "roc_auc": roc_auc_score(tasks[task][1], oof)})
            for part in parts:  # restore: the loop above reused the buffer
                oof[part["test"]] = part["score"]

    rows = []
    comparisons = [(m, None) for m in ("Length", "Hybrid", "HuBERT", "Untrained", "Average")]
    comparisons += [("HuBERT", "Length"), ("HuBERT", "Hybrid"), ("HuBERT", "Untrained"), ("Average", "Hybrid")]
    for task in MAIN_TASKS:
        _, y, groups, folds = tasks[task]
        published = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task}.csv").query(
            "feature_set == 'Hybrid' and model == 'LogisticRegression'").set_index("species_id")["y_prob"]
        published = published.loc[species["species_id"].to_numpy()[tasks[task][0]]].to_numpy()
        print(f"{task}: Hybrid AUC refit {roc_auc_score(y, scores['Hybrid', task]):.4f}, step 05 {roc_auc_score(y, published):.4f}")
        scores["Hybrid", task] = published  # the published predictions are the reference
        scores["Average", task] = (fold_ranks(scores["HuBERT", task], folds) + fold_ranks(published, folds)) / 2
        for name, reference in comparisons:
            other = scores[reference, task] if reference else None
            rows.append({"task": task, "comparison": f"{name} vs {reference or 'chance'}", "score": roc_auc_score(y, scores[name, task]),
                         **step09.family_bootstrap(y, groups, scores[name, task], other, False)})

    weights = step10.family_weights(chains)
    macro = {name: np.mean([step13.bootstrap_aucs(types[t].to_numpy(), fold_ranks(scores[name, f"type_{t}"], type_folds), weights)
                            for t in types.columns], axis=0) for name in ("Length", "Hybrid", "HuBERT")}
    for name, reference in [(m, None) for m in macro] + [("HuBERT", "Length"), ("HuBERT", "Hybrid")]:
        s = step13.summarise(macro[name] - (macro[reference] if reference else 0.5), 0.0)
        rows.append({"task": "types_mean", "comparison": f"{name} vs {reference or 'chance'}", "score": macro[name][0],
                     "delta": s.pop("estimate"), **s})
    for kind, task in subset:
        if task.startswith("probe_"):
            rows.append({"task": task, "comparison": f"{kind} vs chance", "score": roc_auc_score(tasks[task][1], scores[kind, task])})

    table = pd.DataFrame(rows)
    primary = table["task"].isin(MAIN_TASKS) & table["comparison"].isin(["HuBERT vs Length", "HuBERT vs Hybrid"])
    assert primary.sum() == 4
    table["p_holm"] = step09.holm(table.loc[primary, "p"])
    table.to_csv(config.RESULTS_METRICS_DIR / "speech_model_test.csv", index=False)
    layers = pd.DataFrame(layers)
    layers.to_csv(config.RESULTS_METRICS_DIR / "speech_model_layers.csv", index=False)

    print(table.round(4).to_string(index=False))
    print(layers.pivot(index="layer", columns=["task", "model"], values="roc_auc").round(3).to_string())
    choices = pd.DataFrame(choices)
    print(choices[choices["task"].isin(MAIN_TASKS)].to_string(index=False))
    for task in MAIN_TASKS:
        wins = table[primary & (table["task"] == task)]
        print(f"{task}: HuBERT better by the rule: {bool(((wins['delta'] > 0) & (wins['p_holm'] < 0.05)).all())}")
    print(f"Done in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
