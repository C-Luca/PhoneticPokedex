"""Step 13: Can a Pokémon's type be predicted from the sound of its name?

Each of the 18 types is a yes/no task (primary or secondary type), run separately in five languages.
Outer folds are shared by all types and languages and never split an evolution family.

Feature sets (steps 08 schema):
  Length, Quality, Full       as in step 09
  LengthTraits, FullTraits    the same plus weight, evolution stage and evolution-line length, because
                              types differ in both (Steel is heavy) and names carry those traits too
  Ngram                       phoneme 1-3-grams. These can pick up meaningful word parts ("char", "geo"),
                              so they measure how predictable type is, not sound symbolism.

Tests, set before the first run (logistic regression, family bootstrap):
  1. Macro AUC per language: Quality vs 0.5, Full vs Length, FullTraits vs LengthTraits (Holm, 15 tests)
  2. Per type, Quality AUC averaged over the five languages vs 0.5                     (Holm, 18 tests)
  3. Per type and language, Quality AUC vs 0.5                                         (Holm, 90 tests)
Everything else is descriptive. Test 2 is not five independent replications: many names are borrowed.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

step09 = importlib.import_module("09_multilingual_length_baseline")
step10 = importlib.import_module("10_cross_lingual_transfer")

LANGUAGES = list(config.ML_LANGUAGE_IDS)
TRAITS = ["log10_weight", "evolution_stage", "chain_size"]
FEATURE_SETS = {
    "Length": config.ML_LENGTH_COLS,
    "Quality": config.ML_QUALITY_COLS,
    "Full": config.ML_FEATURE_COLS,
    "LengthTraits": config.ML_LENGTH_COLS + TRAITS,
    "FullTraits": config.ML_FEATURE_COLS + TRAITS,
    "Ngram": ["segments"],
}
COMPARISONS = [("Length", None), ("Quality", None), ("Full", None), ("Ngram", None),
               ("Full", "Length"), ("FullTraits", "LengthTraits"), ("Ngram", "Full")]
MACRO_TESTS = ["Quality vs chance", "Full vs Length", "FullTraits vs LengthTraits"]


def load_types(species: pd.DataFrame) -> pd.DataFrame:
    """Species x type indicator matrix (default form, either type slot)."""
    pokemon = pd.read_csv(config.DATA_RAW_DIR / "pokemon.csv")
    names = pd.read_csv(config.DATA_RAW_DIR / "types.csv").set_index("id")["identifier"]
    slots = pd.read_csv(config.DATA_RAW_DIR / "pokemon_types.csv").merge(
        pokemon.loc[pokemon["is_default"] == 1, ["id", "species_id"]], left_on="pokemon_id", right_on="id"
    )
    table = pd.crosstab(slots["species_id"], slots["type_id"].map(names)).reindex(species["species_id"])
    assert table.notna().all().all() and table.sum(axis=1).between(1, 2).all() and table.shape[1] == 18
    return table.astype(int)


def make_estimator(feature_set: str, multiclass: bool):
    weight = None if multiclass else "balanced"
    clf = LogisticRegression(max_iter=2000, class_weight=weight)
    if feature_set == "Ngram":
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        return make_pipeline(vectorizer, clf)
    return make_pipeline(StandardScaler(), clf)


def fit_oof(x, y: np.ndarray, groups: np.ndarray, folds: np.ndarray, feature_set: str, multiclass: bool) -> np.ndarray:
    """Out-of-fold output with C tuned on grouped inner folds.

    Binary: percentile rank of the score inside its fold. Each fold's model has its own intercept, which
    tracks the training base rate and would otherwise push pooled AUCs of rare types away from 0.5.
    Multiclass: probability matrix with columns in sorted class order.
    """
    n_classes = len(np.unique(y))
    oof = np.zeros((len(y), n_classes)) if multiclass else np.empty(len(y))
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        assert not set(groups[train]) & set(groups[test]), "Evolution family leaked across folds"
        inner = StratifiedGroupKFold(config.INNER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE + int(fold))
        search = GridSearchCV(
            make_estimator(feature_set, multiclass),
            {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
            cv=inner, scoring="neg_log_loss" if multiclass else "roc_auc", error_score="raise",
        )
        search.fit(x[train], y[train], groups=groups[train])
        if multiclass:
            assert len(search.classes_) == n_classes
            oof[test] = search.predict_proba(x[test])
        else:
            oof[test] = pd.Series(search.decision_function(x[test])).rank(pct=True).to_numpy()
    return oof


def bootstrap_aucs(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return step09.resampled_metric(y, score, weights, False)


def summarise(values: np.ndarray, null: float) -> dict:
    """Row 0 is the observed value, the rest are bootstrap resamples."""
    draws, n = values[1:], len(values) - 1
    p = 2 * min((np.sum(draws <= null) + 1) / (n + 1), (np.sum(draws >= null) + 1) / (n + 1))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": values[0], "ci95_low": low, "ci95_high": high, "p": min(1.0, p)}


def guess_accuracy(prob: np.ndarray, types: np.ndarray, folds: np.ndarray, weights: np.ndarray) -> dict:
    """Share of species whose guessed type is one of its types, against always guessing the commonest type."""
    hit = np.take_along_axis(types, prob.argmax(axis=1)[:, None], axis=1)[:, 0]
    top3 = np.take_along_axis(types, np.argsort(-prob, axis=1)[:, :3], axis=1).max(axis=1)
    base, base3 = np.empty(len(types)), np.empty(len(types))
    for fold in np.unique(folds):
        test = folds == fold
        common = np.argsort(-types[~test].sum(axis=0))[:3]
        base[test], base3[test] = types[test][:, common[0]], types[test][:, common].max(axis=1)
    gain = weights @ (hit - base) / weights.sum(axis=1)
    return {"accuracy": hit.mean(), "baseline": base.mean(), "top3": top3.mean(), "top3_baseline": base3.mean(),
            **{f"gain_{k}": v for k, v in summarise(gain, 0.0).items()}}


def plot(table: pd.DataFrame) -> None:
    rows = table[(table["comparison"] == "Quality vs chance") & (table["type"] != "macro")]
    mean = rows[rows["language"] == "mean"].set_index("type")
    order = mean["estimate"].sort_values(ascending=False).index
    columns = ["mean", *LANGUAGES]
    grid = rows.pivot(index="type", columns="language", values="estimate").reindex(index=order, columns=columns)
    p_holm = rows.pivot(index="type", columns="language", values="p_holm").reindex(index=order, columns=columns)
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#efefef", "#dc3c3d"])
    fig, ax = plt.subplots(figsize=(7.6, 8.4), layout="constrained")
    image = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(0.5, 0.3, 0.7), aspect="auto")
    for i, j in np.ndindex(grid.shape):
        strong = p_holm.iat[i, j] < 0.05
        ax.text(j, i, f"{grid.iat[i, j]:.2f}" + ("*" if strong else ""), ha="center", va="center", color="#191919",
                fontweight="bold" if strong else "normal")
    ax.set_xticks(range(6), ["Average", *(step10.LANGUAGE_LABELS[lang] for lang in LANGUAGES)])
    counts = mean["n_positive"]
    ax.set_yticks(range(len(order)), [f"{t.capitalize()} ({int(counts[t])})" for t in order])
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, 6), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.axvline(0.5, color="#ffffff", linewidth=8)
    ax.tick_params(which="both", length=0, colors="#191919")
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.5, label="ROC-AUC from sounds only (0.5 = chance)")
    bar.outline.set_visible(False)
    fig.supxlabel("Number of species in brackets.  * p < .05 after Holm correction (average: 18 tests; languages: 90)",
                  fontsize=9, color="#666666")
    fig.savefig(config.RESULTS_PLOTS_DIR / "type_prediction.png", dpi=300, facecolor="#ffffff")
    plt.close(fig)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Species, type indicators, primary type index, shared outer folds, and features per (language, set)."""
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id").reset_index(drop=True)
    data = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV)
    types = load_types(species)
    type_names, y = list(types.columns), types.to_numpy()
    groups = species["evolution_chain_id"].to_numpy()
    primary = species["primary_type"].map({t: i for i, t in enumerate(type_names)}).to_numpy()
    assert (y[np.arange(len(y)), primary] == 1).all()

    folds = np.empty(len(species), int)
    cv = StratifiedGroupKFold(config.OUTER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    for fold, (_, test) in enumerate(cv.split(species, primary, groups)):
        folds[test] = fold
        assert y[test].sum(axis=0).min() > 0, "A type is missing from an outer fold"

    inputs = {}
    for lang in LANGUAGES:
        frame = species.merge(data[data["language"] == lang], on="species_id", validate="one_to_one")
        assert (frame["species_id"] == species["species_id"]).all()
        for name, cols in FEATURE_SETS.items():
            inputs[lang, name] = frame["segments"].to_numpy(object) if name == "Ngram" else frame[cols].to_numpy(float)
    return species, types, primary, folds, inputs


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    species, types, primary, folds, inputs = load_inputs()
    type_names, y = list(types.columns), types.to_numpy()
    groups = species["evolution_chain_id"].to_numpy()
    # Sanity check: with names shuffled between species the macro AUC must sit at 0.5.
    shuffled = np.random.default_rng(config.RANDOM_STATE).permutation(len(species))
    for lang in LANGUAGES:
        inputs[lang, "Shuffled"] = inputs[lang, "Quality"][shuffled]

    weights = step10.family_weights(groups)
    jobs = [(lang, name, t) for lang, name in inputs for t in range(18)]
    guesses = [(lang, name) for lang in LANGUAGES for name in ("Length", "Full", "Ngram")]
    with Parallel(n_jobs=max(1, cpu_count() // 2), batch_size=1) as parallel:
        # One queue, slowest fits first, so that no worker is left with a long tail.
        fits = [(lang, name, None) for lang, name in guesses] + jobs
        fits.sort(key=lambda f: (f[2] is not None, f[1] != "Ngram"))
        output = dict(zip(fits, parallel(
            delayed(fit_oof)(inputs[lang, name], primary if t is None else y[:, t], groups, folds, name, t is None)
            for lang, name, t in fits
        )))
        print(f"Models fitted after {time.perf_counter() - start:.0f}s", flush=True)
        guess_oof = [output[lang, name, None] for lang, name in guesses]
        scores = [output[job] for job in jobs]
        aucs = dict(zip(jobs, parallel(delayed(bootstrap_aucs)(y[:, t], s, weights) for (_, _, t), s in zip(jobs, scores))))

    rows = []
    def add(comparison: str, language: str, type_name: str, values: np.ndarray, null: float) -> None:
        n_positive = int(types[type_name].sum()) if type_name != "macro" else np.nan
        rows.append({"comparison": comparison, "language": language, "type": type_name, "n_positive": n_positive,
                     **summarise(values, null)})

    for name, reference in [*COMPARISONS, ("Shuffled", None)]:
        label, null = f"{name} vs {reference or 'chance'}", 0.0 if reference else 0.5
        cube = np.array([[aucs[lang, name, t] - (aucs[lang, reference, t] if reference else 0) for t in range(18)]
                         for lang in LANGUAGES])
        for i, lang in enumerate(LANGUAGES):
            add(label, lang, "macro", cube[i].mean(axis=0), null)
            for t, type_name in enumerate(type_names):
                add(label, lang, type_name, cube[i, t], null)
        for t, type_name in enumerate(type_names):
            add(label, "mean", type_name, cube[:, t].mean(axis=0), null)
        add(label, "mean", "macro", cube.mean(axis=(0, 1)), null)
    table = pd.DataFrame(rows)

    macro, average = table["type"] == "macro", table["language"] == "mean"
    quality = table["comparison"] == "Quality vs chance"
    families = [macro & ~average & table["comparison"].isin(MACRO_TESTS), quality & ~macro & average, quality & ~macro & ~average]
    assert [int(f.sum()) for f in families] == [15, 18, 90]
    table["p_holm"] = np.nan
    for family in families:
        table.loc[family, "p_holm"] = step09.holm(table.loc[family, "p"])
    table.to_csv(config.RESULTS_METRICS_DIR / "type_prediction.csv", index=False)

    accuracy = pd.DataFrame([{"language": lang, "feature_set": name, **guess_accuracy(prob, y, folds, weights)}
                             for (lang, name), prob in zip(guesses, guess_oof)])
    accuracy.to_csv(config.RESULTS_METRICS_DIR / "type_guess_accuracy.csv", index=False)
    plot(table)

    print(table[macro].drop(columns=["type", "n_positive"]).round(4).to_string(index=False))
    for label in ("Quality vs chance", "Full vs Length", "FullTraits vs LengthTraits", "Ngram vs chance"):
        view = table[(table["comparison"] == label) & average & ~macro]
        print(label, "\n", view.sort_values("estimate", ascending=False).iloc[:, 2:].round(4).to_string(index=False))
    print(table[families[2] & (table["p_holm"] < 0.05)].round(4).to_string(index=False))
    print(accuracy.round(3).to_string(index=False))
    print(f"Done in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
