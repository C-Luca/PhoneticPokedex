"""Step 11: Which sounds carry the cross-lingual effect?

Effect of a feature in one language: length-matched AUC, i.e. for two names with equal segment and
syllable counts, the probability that the evolved / heavy Pokémon has the higher feature value
(0.5 = no association). It is model-free, so correlated features do not distort each other.

`independent` names: going through ja, en, fr, de, ko, a name is dropped if it is related (step 10)
to a name already kept for that species, so that a borrowed name is counted once.

Pre-specified tests (independent names, family bootstrap): mean effect over languages for the 13
shared sound features x 2 tasks, Holm-corrected. p_heterogeneity tests whether languages differ.
Finer sound classes, single languages and the `all` subset are exploratory.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from multilingual_g2p import VOWELS

step09 = importlib.import_module("09_multilingual_length_baseline")
step10 = importlib.import_module("10_cross_lingual_transfer")

PRIORITY = ["ja", "en", "fr", "de", "ko"]  # original names first, then the main international version
SUBSETS = ("independent", "all")
FEATURE_LABELS = {
    "ml_prop_voiced_obstruents": "Voiced obstruents (b d g z ...)",
    "ml_prop_voiced_stops": "Voiced stops (b d g)",
    "ml_prop_voiceless_obstruents": "Voiceless obstruents (p t k s ...)",
    "ml_prop_voiceless_stops": "Voiceless stops (p t k)",
    "ml_prop_sibilants": "Sibilants (s z sh ch ...)",
    "ml_prop_sonorants": "Sonorants (m n l r w j)",
    "ml_prop_high_vowels": "High vowels (i u)",
    "ml_prop_front_vowels": "Front vowels (i e)",
    "ml_prop_back_vowels": "Back vowels (u o)",
    "ml_prop_low_vowels": "Low vowels (a)",
    "ml_init_voiced_obstruent": "Starts with voiced obstruent",
    "ml_init_voiceless_obstruent": "Starts with voiceless obstruent",
    "ml_init_sonorant": "Starts with sonorant",
}
# Finer classes: (segments, share of vowels or consonants)
FINE_CLASSES = {
    "fine_nasals": ("m n ŋ ɴ", "C"), "fine_liquids": ("l ɹ ʁ ɾ", "C"), "fine_glides": ("w j ɥ", "C"),
    "fine_labials": ("p b f v ɸ pʰ p͈ m w", "C"), "fine_dorsals": ("k ɡ x ŋ kʰ k͈", "C"),
    "fine_vowel_i": ("i ɪ y ʏ", "V"), "fine_vowel_e": ("e ɛ ø œ ɛ̃ œ̃ eɪ", "V"), "fine_vowel_a": ("a ɑ æ ɑ̃ aɪ aʊ", "V"),
    "fine_vowel_o": ("o ɔ ɔ̃ oʊ ɔɪ ɔø", "V"), "fine_vowel_u": ("u ʊ ɯ", "V"),
}


def fine_features(segments: pd.Series) -> pd.DataFrame:
    rows = []
    for text in segments:
        bases = text.replace("ː", "").split()
        pools = {"V": [b for b in bases if b in VOWELS], "C": [b for b in bases if b not in VOWELS]}
        rows.append({
            name: sum(b in members.split() for b in pools[kind]) / max(1, len(pools[kind]))
            for name, (members, kind) in FINE_CLASSES.items()
        })
    return pd.DataFrame(rows, index=segments.index)


def independent_names(related: pd.DataFrame) -> pd.DataFrame:
    """Boolean species x language table marking names not borrowed from an earlier kept language."""
    flags = {frozenset(k): g.set_index("species_id")["related"] for k, g in related.groupby(["language_a", "language_b"])}
    keep = pd.DataFrame(index=next(iter(flags.values())).index)
    for i, lang in enumerate(PRIORITY):
        borrowed = np.zeros(len(keep), dtype=bool)
        for earlier in PRIORITY[:i]:
            borrowed |= (keep[earlier] & flags[frozenset((lang, earlier))].loc[keep.index]).to_numpy()
        keep[lang] = ~borrowed
    return keep


def feature_effect(frame: pd.DataFrame, values: np.ndarray, strata: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Length-matched AUC on the original sample and all family resamples; None if the feature is constant."""
    if np.ptp(values[mask]) == 0:
        return None
    weights = step10.family_weights(frame["evolution_chain_id"].to_numpy())[:, mask]
    return step10.length_matched_auc(frame["y"].to_numpy()[mask], values[mask], strata[mask], weights)


def heterogeneity_p(effects: np.ndarray) -> float:
    """Bootstrap Cochran's Q: do languages (rows) differ by more than resampling noise?"""
    observed, resamples = effects[:, :1], effects[:, 1:]
    precision = 1 / resamples.var(axis=1, ddof=1, keepdims=True)

    def q(values: np.ndarray) -> np.ndarray:
        centre = (precision * values).sum(axis=0) / precision.sum()
        return (precision * (values - centre) ** 2).sum(axis=0)

    return float((np.sum(q(resamples - observed) >= q(observed)[0]) + 1) / (resamples.shape[1] + 1))


def plot_effects(table: pd.DataFrame) -> None:
    columns = [*step10.LANGUAGES, "mean"]
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#efefef", "#dc3c3d"])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.6), sharey=True, layout="constrained")
    for ax, (task, title) in zip(axes, step10.TASK_LABELS.items()):
        sub = table[(table["task"] == task) & (table["subset"] == "independent")]
        grid = sub.pivot(index="feature", columns="language", values="estimate").reindex(FEATURE_LABELS)[columns]
        holm_p = sub[sub["language"] == "mean"].set_index("feature")["p_holm"]
        image = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(0.5, 0.35, 0.65), aspect="auto")
        for i, j in np.ndindex(grid.shape):
            value = grid.iat[i, j]
            strong = columns[j] == "mean" and holm_p[grid.index[i]] < 0.05
            text = "–" if np.isnan(value) else f"{value:.2f}" + ("*" if strong else "")
            ax.text(j, i, text, ha="center", va="center", color="#191919", fontweight="bold" if strong else "normal")
        ax.set_xticks(range(6), [*(step10.LANGUAGE_LABELS[lang] for lang in step10.LANGUAGES), "Mean"])
        ax.set_yticks(range(len(grid)), [FEATURE_LABELS[f] for f in grid.index])
        ax.set_xticks(np.arange(-0.5, 6), minor=True)
        ax.set_yticks(np.arange(-0.5, len(grid)), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=2)
        ax.axvline(4.5, color="#ffffff", linewidth=8)
        ax.tick_params(which="both", length=0, colors="#191919")
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11, color="#191919")
    bar = fig.colorbar(image, ax=axes, shrink=0.6)
    bar.set_label("More of this sound in:  light / unevolved  (<0.5)   |   heavy / evolved  (>0.5)", fontsize=8.5)
    bar.outline.set_visible(False)
    fig.supxlabel("Length-matched AUC, independent names. * = mean differs from 0.5 after Holm correction.",
                  fontsize=9, color="#666666")
    fig.savefig(config.RESULTS_PLOTS_DIR / "shared_sound_effects.png", dpi=300, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    data = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV)
    data = data[data["language"].isin(step10.LANGUAGES)].reset_index(drop=True)
    data = data.join(fine_features(data["segments"]))
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id")
    tasks = {t: f for t, f in step09.load_tasks(species.reset_index(drop=True)).items() if t in step10.TASK_LABELS}
    keep = independent_names(pd.read_csv(config.DATA_PROCESSED_DIR / "name_relatedness.csv"))
    features = [*config.ML_QUALITY_COLS, *FINE_CLASSES]
    assert set(FEATURE_LABELS) == set(config.ML_QUALITY_COLS)

    keys, calls, context = [], [], {}
    for task, frame in tasks.items():
        for lang in step10.LANGUAGES:
            merged = frame[["species_id"]].merge(data[data["language"] == lang], on="species_id", validate="one_to_one")
            strata = merged.groupby(["ml_n_segments", "ml_n_syllables"]).ngroup().to_numpy()
            for subset in SUBSETS:
                mask = keep[lang].loc[frame["species_id"]].to_numpy() if subset == "independent" else np.ones(len(frame), bool)
                y = frame["y"].to_numpy()
                for feature in features:
                    values = merged[feature].to_numpy(float)
                    key = (task, subset, feature, lang)
                    keys.append(key)
                    calls.append((frame, values, strata, mask))
                    context[key] = {"n_samples": int(mask.sum()), "raw_mean_class0": values[mask & (y == 0)].mean(),
                                    "raw_mean_class1": values[mask & (y == 1)].mean()}
    with Parallel(n_jobs=max(1, cpu_count() // 2)) as parallel:
        dist = dict(zip(keys, parallel(delayed(feature_effect)(*call) for call in calls)))

    rows = []
    for task in tasks:
        for subset in SUBSETS:
            for feature in features:
                base = {"task": task, "subset": subset, "feature": feature}
                available = {}
                for lang in step10.LANGUAGES:
                    values = dist[task, subset, feature, lang]
                    if values is None:
                        continue
                    available[lang] = values
                    rows.append({**base, "language": lang, **context[task, subset, feature, lang],
                                 **step10.summarise(values, 0.5)})
                effects = np.array(list(available.values()))
                sign = np.sign(effects[:, 0].mean() - 0.5)
                leave_one_out = [np.delete(effects[:, 0], i).mean() for i in range(len(effects))]
                rows.append({**base, "language": "mean", **step10.summarise(effects.mean(axis=0), 0.5),
                             "n_languages": len(effects),
                             "n_same_direction": int((np.sign(effects[:, 0] - 0.5) == sign).sum()),
                             "leave_one_out_min": min(leave_one_out), "leave_one_out_max": max(leave_one_out),
                             "p_heterogeneity": heterogeneity_p(effects)})
    table = pd.DataFrame(rows)
    primary = (
        (table["language"] == "mean") & (table["subset"] == "independent") & table["feature"].isin(config.ML_QUALITY_COLS)
    )
    assert primary.sum() == 26
    table["p_holm"] = step09.holm(table.loc[primary, "p"])
    table.to_csv(config.RESULTS_METRICS_DIR / "shared_sound_effects.csv", index=False)
    plot_effects(table)

    print("Independent names kept:", keep.sum().to_dict())
    for task in tasks:
        for label, mask in (("shared features", primary), ("finer classes (exploratory)", (table["language"] == "mean")
                             & (table["subset"] == "independent") & table["feature"].isin(FINE_CLASSES))):
            sub = table[mask & (table["task"] == task)].set_index("feature")
            wide = table[(table["task"] == task) & (table["subset"] == "independent")].pivot(
                index="feature", columns="language", values="estimate")[step10.LANGUAGES]
            print(f"\n== {task}: {label}")
            print(wide.loc[sub.index].join(sub[["estimate", "ci95_low", "ci95_high", "p", "p_holm", "n_same_direction",
                  "n_languages", "p_heterogeneity"]]).round(3).to_string())
    print(f"Step 11 complete in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
