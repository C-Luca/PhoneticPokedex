"""Step 10: Cross-lingual transfer of sound symbolism (train on one language, test on another).

Leakage control: step 05 outer folds are shared by all languages, so an evolution family that is
tested in the target language is never seen in training in any language.

Name-relatedness control: borrowed names (Pikachu / ピカチュウ / 피카츄) make transfer trivial. Each
language pair is therefore also evaluated on `unrelated` species only, in training and test, whose
two names are spelled differently and no more similar than names of different species (threshold
from mismatched pairs). `unrelated_strict` uses a wider similarity threshold as a sensitivity check.

Pre-specified tests (logistic regression, family bootstrap):
  1. Mean sound-only transfer AUC over the 20 ordered pairs vs 0.5, unrelated names  (headline)
  2. Per-pair sound-only transfer AUC vs 0.5, unrelated names                         (Holm, 40 tests)
  3. Between-language difference in the gain of sounds over length, within language   (Holm, 20 tests)
Everything else in the output is descriptive or exploratory. In particular, length_matched_auc was
added after the first run: it compares only target names with equal segment and syllable counts, so
it shows whether a sound-only score is more than a proxy for name length.
"""

from __future__ import annotations

import importlib
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from multilingual_g2p import VOWELS

step09 = importlib.import_module("09_multilingual_length_baseline")

LANGUAGES = list(config.ML_LANGUAGE_IDS)
LANGUAGE_LABELS = {"en": "English", "ja": "Japanese", "fr": "French", "de": "German", "ko": "Korean"}
TASK_LABELS = {"evolution": "Evolved vs. unevolved", "weight_extreme": "Heavy vs. light"}
SUBSETS = ("all", "unrelated", "unrelated_strict")
MODEL = "LogisticRegression"
# A pair is "related" if it is closer than 99% (strict: 95%) of mismatched pairs.
RELATED_QUANTILES = {"unrelated": 0.01, "unrelated_strict": 0.05}
N_MISMATCHED = 5000

# Coarse consonant classes in the spirit of Dolgopolsky (1964): changes within a class are typical
# of loanword adaptation, changes between classes are not.
_CONSONANT_CLASSES = {
    "P": "p b f v ɸ pʰ p͈", "T": "t d θ ð tʰ t͈", "S": "s s͈ z ʃ ʒ ɕ ts tʃ dʒ tɕ dʑ tɕʰ t͈ɕ",
    "K": "k ɡ x ç h kʰ k͈", "M": "m", "N": "n ŋ ɴ", "R": "l ɹ ʁ ɾ", "W": "w", "J": "j ɥ",
}
SEGMENT_CLASS = {seg: cls for cls, segs in _CONSONANT_CLASSES.items() for seg in segs.split()}
SEGMENT_CLASS.update(dict.fromkeys(VOWELS, "V"))


def name_distance(a: list[str], b: list[str]) -> float:
    """Class-based edit distance in [0, 1]; vowel changes are cheap because loans often add them."""
    indel_a = [0.5 if SEGMENT_CLASS[s] == "V" else 1.0 for s in a]
    indel_b = [0.5 if SEGMENT_CLASS[s] == "V" else 1.0 for s in b]
    row = [0.0, *np.cumsum(indel_b).tolist()]
    for i, seg_a in enumerate(a):
        previous, row = row, [row[0] + indel_a[i]]
        for j, seg_b in enumerate(b):
            if seg_a == seg_b:
                cost = 0.0
            else:
                cost = 0.25 if SEGMENT_CLASS[seg_a] == SEGMENT_CLASS[seg_b] else 1.5
            row.append(min(previous[j] + cost, previous[j + 1] + indel_a[i], row[j] + indel_b[j]))
    return row[-1] / (sum(indel_a) + sum(indel_b))


def relate_pair(
    segments: pd.DataFrame, spelling: pd.DataFrame, a: str, b: str, families: np.ndarray, seed: int
) -> pd.DataFrame:
    """Flag species whose names in languages a and b are related."""
    names_a, names_b = segments[a].tolist(), segments[b].tolist()
    rng = np.random.default_rng(seed)
    left, right = rng.integers(0, len(names_a), (2, N_MISMATCHED))
    keep = families[left] != families[right]
    null = [name_distance(names_a[i], names_b[j]) for i, j in zip(left[keep], right[keep])]
    thresholds = {name: float(np.quantile(null, q)) for name, q in RELATED_QUANTILES.items()}
    identical = (spelling[a].str.lower() == spelling[b].str.lower()).to_numpy()
    distance = np.array([name_distance(x, y) for x, y in zip(names_a, names_b)])
    return pd.DataFrame(
        {"species_id": segments.index, "language_a": a, "language_b": b, "distance": distance,
         "threshold": thresholds["unrelated"], "related": identical | (distance <= thresholds["unrelated"]),
         "threshold_strict": thresholds["unrelated_strict"],
         "related_strict": identical | (distance <= thresholds["unrelated_strict"])}
    )


def transfer_oof(x_source, x_target, y, groups, folds) -> np.ndarray:
    """Tune and fit on source-language training families, score target-language test families.

    Each language is z-scored with its own training-fold statistics (no target labels are used), so
    a feature value means "high for this language" in both.
    """
    oof = np.empty(len(y))
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        assert not set(groups[train]) & set(groups[test]), "Evolution family leaked across folds"
        inner = StratifiedGroupKFold(
            n_splits=config.INNER_SPLITS, shuffle=True, random_state=config.RANDOM_STATE + int(fold)
        )
        estimator, grid, scoring = step09.build_model(MODEL)
        search = GridSearchCV(estimator, grid, cv=inner, scoring=scoring, n_jobs=1)
        search.fit(x_source[train], y[train], groups=groups[train])
        classifier = search.best_estimator_[-1]
        target_scaler = StandardScaler().fit(x_target[train])
        oof[test] = classifier.predict_proba(target_scaler.transform(x_target[test]))[:, 1]
    return oof


def family_weights(groups: np.ndarray) -> np.ndarray:
    """Row 0: original sample. Other rows: how often each species' family was drawn."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    _, codes = np.unique(groups, return_inverse=True)
    n = codes.max() + 1
    draws = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(config.BOOTSTRAP_RESAMPLES)]
    return np.vstack([np.ones(len(groups)), np.array(draws)[:, codes]]).astype(float)


def length_matched_auc(y: np.ndarray, score: np.ndarray, strata: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUC over positive/negative pairs that fall in the same name-length stratum."""
    wins = pairs = 0.0
    for stratum in np.unique(strata):
        inside = strata == stratum
        y_in, w_in = y[inside], weights[:, inside]
        if y_in.min() == y_in.max():
            continue
        n_pairs = (w_in @ (y_in == 1)) * (w_in @ (y_in == 0))
        with np.errstate(invalid="ignore"):  # a resample can empty a stratum, which then has no pairs
            auc = step09.resampled_metric(y_in, score[inside], w_in, False)
        wins = wins + np.where(n_pairs > 0, auc, 0.0) * n_pairs
        pairs = pairs + n_pairs
    return wins / pairs


def auc_distribution(
    frame: pd.DataFrame, x: dict[str, np.ndarray], strata: np.ndarray, source: str, target: str, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(AUC, length-matched AUC) on the original sample and every family resample, for species in `mask`."""
    y, groups, folds = (frame.loc[mask, c].to_numpy() for c in ("y", "evolution_chain_id", "fold"))
    oof = transfer_oof(x[source][mask], x[target][mask], y, groups, folds)
    # Families are drawn from the full task, so draws are paired across languages and subsets.
    weights = family_weights(frame["evolution_chain_id"].to_numpy())[:, mask]
    return step09.resampled_metric(y, oof, weights, False), length_matched_auc(y, oof, strata[mask], weights)


def summarise(values: np.ndarray, null: float) -> dict:
    observed, resamples = values[0], values[1:]
    n = len(resamples)
    p = 2 * min((np.sum(resamples <= null) + 1) / (n + 1), (np.sum(resamples >= null) + 1) / (n + 1))
    low, high = np.percentile(resamples, [2.5, 97.5])
    return {"estimate": observed, "ci95_low": low, "ci95_high": high, "p": min(1.0, p)}


def plot_heatmaps(table: pd.DataFrame) -> None:
    sound = table[(table["test"] == "transfer_auc") & (table["feature_set"] == "Quality")]
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#efefef", "#dc3c3d"])
    norm = TwoSlopeNorm(vcenter=0.5, vmin=0.3, vmax=0.7)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2), layout="constrained")
    for row, task in enumerate(TASK_LABELS):
        for col, subset in enumerate(("all", "unrelated")):
            ax = axes[row, col]
            sub = sound[(sound["task"] == task) & (sound["subset"] == subset)]
            grid = sub.pivot(index="source", columns="target", values="estimate").reindex(
                index=LANGUAGES, columns=LANGUAGES
            )
            image = ax.imshow(grid, cmap=cmap, norm=norm)
            for i, j in np.ndindex(grid.shape):
                value = grid.iat[i, j]
                ax.text(j, i, "–" if np.isnan(value) else f"{value:.2f}", ha="center", va="center", color="#191919",
                        fontweight="bold" if i == j else "normal")
            labels = [LANGUAGE_LABELS[lang] for lang in LANGUAGES]
            ax.set_xticks(range(5), labels)
            ax.set_yticks(range(5), labels)
            ax.set_xticks(np.arange(-0.5, 5), minor=True)
            ax.set_yticks(np.arange(-0.5, 5), minor=True)
            ax.grid(which="minor", color="#ffffff", linewidth=2)
            ax.tick_params(which="both", length=0, colors="#191919")
            ax.spines[:].set_visible(False)
            ax.set_xlabel("Tested on", color="#666666")
            ax.set_ylabel("Trained on", color="#666666")
            title = "all species" if subset == "all" else "phonetically unrelated names only"
            ax.set_title(f"{TASK_LABELS[task]}: {title}", fontsize=10, color="#191919")
    bar = fig.colorbar(image, ax=axes, shrink=0.5, label="ROC-AUC from sounds only (0.5 = chance)")
    bar.outline.set_visible(False)
    fig.savefig(config.RESULTS_PLOTS_DIR / "cross_lingual_transfer.png", dpi=300, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    data = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV)
    data = data[data["language"].isin(LANGUAGES)]
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id")
    tasks = {t: f for t, f in step09.load_tasks(species.reset_index(drop=True)).items() if t in TASK_LABELS}

    with Parallel(n_jobs=max(1, cpu_count() // 2), batch_size=1) as parallel:
        segments = data.pivot(index="species_id", columns="language", values="segments")
        segments = segments.map(lambda s: s.replace("ː", "").split())  # length is not marked in every language
        spelling = data.pivot(index="species_id", columns="language", values="name")
        families = species.set_index("species_id")["evolution_chain_id"].loc[segments.index].to_numpy()
        related = pd.concat(
            parallel(
                delayed(relate_pair)(segments, spelling, a, b, families, config.RANDOM_STATE + i)
                for i, (a, b) in enumerate(combinations(LANGUAGES, 2))
            )
        )
        related.to_csv(config.DATA_PROCESSED_DIR / "name_relatedness.csv", index=False)
        flags = {(a, b): g.set_index("species_id") for (a, b), g in related.groupby(["language_a", "language_b"])}

        keys, calls = [], []
        for task, frame in tasks.items():
            by_language = {
                lang: frame[["species_id"]].merge(data[data["language"] == lang], on="species_id", validate="one_to_one")
                for lang in LANGUAGES
            }
            everything = np.ones(len(frame), dtype=bool)
            # (subset, source, target, mask); "within" rows retrain the target on the pair's own species.
            runs = [("all", a, b, "", everything) for a in LANGUAGES for b in LANGUAGES]
            for a, b in permutations(LANGUAGES, 2):
                pair = (flags[a, b] if (a, b) in flags else flags[b, a]).loc[frame["species_id"]]
                for subset, column in (("unrelated", "related"), ("unrelated_strict", "related_strict")):
                    mask = ~pair[column].to_numpy()
                    runs += [(subset, a, b, "", mask), (subset, b, b, f"within:{a}", mask)]
            strata = {
                lang: table.groupby(["ml_n_segments", "ml_n_syllables"]).ngroup().to_numpy()
                for lang, table in by_language.items()
            }
            for feature_set, cols in step09.FEATURE_SETS.items():
                x = {lang: by_language[lang][cols].to_numpy(float) for lang in LANGUAGES}
                for subset, a, b, note, mask in runs:
                    keys.append((task, subset, a, b, note, feature_set))
                    calls.append((frame, x, strata[b], a, b, mask))
        outputs = parallel(delayed(auc_distribution)(*call) for call in calls)
        dist = {key: auc for key, (auc, _) in zip(keys, outputs)}
        matched = {key: auc for key, (_, auc) in zip(keys, outputs)}
        sizes = {key[:5]: int(call[5].sum()) for key, call in zip(keys, calls)}

    rows: list[dict] = []
    pairs = list(permutations(LANGUAGES, 2))
    for (task, subset, a, b, note, feature_set), values in dist.items():
        if note:
            continue
        base = {"task": task, "subset": subset, "source": a, "target": b, "n_samples": sizes[task, subset, a, b, note]}
        rows.append({**base, "test": "transfer_auc", "feature_set": feature_set, **summarise(values, 0.5)})
        if feature_set == "Quality":
            rows.append({**base, "test": "length_matched_auc", "feature_set": "Quality",
                         **summarise(matched[task, subset, a, b, note, "Quality"], 0.5)})
        if feature_set == "Full":
            gain = values - dist[task, subset, a, b, note, "Length"]
            rows.append({**base, "test": "gain_over_length", "feature_set": "Full", **summarise(gain, 0.0)})
        if a != b:
            within = dist[task, subset, b, b, f"within:{a}" if subset != "all" else "", feature_set]
            rows.append({**base, "test": "transfer_minus_within", "feature_set": feature_set,
                         **summarise(values - within, 0.0)})
    for task in tasks:
        for subset in SUBSETS:
            base = {"task": task, "subset": subset, "source": "mean", "target": "mean"}
            mean = {fs: np.mean([dist[task, subset, a, b, "", fs] for a, b in pairs], axis=0) for fs in step09.FEATURE_SETS}
            for feature_set, values in mean.items():
                rows.append({**base, "test": "mean_transfer_auc", "feature_set": feature_set, **summarise(values, 0.5)})
            matched_mean = np.mean([matched[task, subset, a, b, "", "Quality"] for a, b in pairs], axis=0)
            rows.append({**base, "test": "mean_length_matched_auc", "feature_set": "Quality",
                         **summarise(matched_mean, 0.5)})
            no_korean = [matched[task, subset, a, b, "", "Quality"] for a, b in pairs if "ko" not in (a, b)]
            rows.append({**base, "test": "mean_length_matched_auc_without_ko", "feature_set": "Quality",
                         **summarise(np.mean(no_korean, axis=0), 0.5)})
            rows.append({**base, "test": "mean_gain_over_length", "feature_set": "Full",
                         **summarise(mean["Full"] - mean["Length"], 0.0)})
        gains = {l: dist[task, "all", l, l, "", "Full"] - dist[task, "all", l, l, "", "Length"] for l in LANGUAGES}
        for a, b in combinations(LANGUAGES, 2):
            rows.append({"task": task, "subset": "all", "source": a, "target": b, "test": "gain_difference",
                         "feature_set": "Full", **summarise(gains[a] - gains[b], 0.0)})
    table = pd.DataFrame(rows)

    per_pair = (
        (table["test"] == "transfer_auc") & (table["feature_set"] == "Quality")
        & (table["subset"] == "unrelated") & (table["source"] != table["target"])
    )
    differences = table["test"] == "gain_difference"
    assert per_pair.sum() == 40 and differences.sum() == 20
    table["p_holm"] = pd.concat([step09.holm(table.loc[per_pair, "p"]), step09.holm(table.loc[differences, "p"])])
    table.to_csv(config.RESULTS_METRICS_DIR / "cross_lingual_transfer.csv", index=False)
    plot_heatmaps(table)

    print(related.groupby(["language_a", "language_b"])[["related", "related_strict"]].sum())
    show = ["task", "subset", "source", "target", "n_samples", "feature_set", "estimate", "ci95_low", "ci95_high", "p", "p_holm"]
    for label, mask in (
        ("Mean over pairs", table["test"].str.startswith("mean_")),
        ("Per pair, sounds only, unrelated names", per_pair),
        ("Difference in gain over length", differences),
    ):
        print(f"\n== {label}\n" + table.loc[mask, (["test"] if "Mean" in label else []) + show].round(4).to_string(index=False))
    print(f"Step 10 complete in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
