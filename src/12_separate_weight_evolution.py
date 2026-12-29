"""Step 12: Are the evolution effects of step 11 really weight effects, or the reverse?

Effects are matched AUCs over (positive, negative) species pairs with equal name length, as in step
11 (independent names, mean over languages), restricted further to pairs that agree on the other trait:
  evolution       | log10 weights differ by at most a caliper
  weight_extreme  | same evolution stage, and both or neither from a single-stage family
Pre-specified tests: the effects that were significant in step 11, re-tested under the main control
and Holm-corrected together. `change` is adjusted minus unadjusted, on the same bootstrap draws.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

step09 = importlib.import_module("09_multilingual_length_baseline")
step10 = importlib.import_module("10_cross_lingual_transfer")
step11 = importlib.import_module("11_shared_sound_effects")

MAIN_CALIPER = 0.15  # log10 units: weights within a factor of 1.41
CALIPERS = (0.10, MAIN_CALIPER, 0.30)
MAIN_CONTROL = {"evolution": f"weight_caliper_{MAIN_CALIPER:.2f}", "weight_extreme": "same_stage"}


def pair_controls(task: str, positive: pd.DataFrame, negative: pd.DataFrame) -> dict[str, np.ndarray]:
    """Positive x negative boolean matrices of admissible pairs, all requiring equal name length."""

    def equal(column: str) -> np.ndarray:
        return positive[column].to_numpy()[:, None] == negative[column].to_numpy()[None, :]

    length = equal("ml_n_segments") & equal("ml_n_syllables")
    if task == "weight_extreme":
        return {"none": length, "same_stage": length & equal("evolution_stage") & equal("single_stage")}
    gap = np.abs(positive["log10_weight"].to_numpy()[:, None] - negative["log10_weight"].to_numpy()[None, :])
    return {"none": length, **{f"weight_caliper_{c:.2f}": length & (gap <= c) for c in CALIPERS}}


def language_effects(task: str, table: pd.DataFrame, weights: np.ndarray, features: list[str]) -> tuple[dict, dict]:
    """Matched AUC distributions per (control, feature), and matching diagnostics per control."""
    is_positive = table["y"].to_numpy() == 1
    positive, negative = table[is_positive], table[~is_positive]
    w_pos, w_neg = weights[:, is_positive], weights[:, ~is_positive]
    effects, diagnostics = {}, {}
    for control, allowed in pair_controls(task, positive, negative).items():
        n_pairs = ((w_pos @ allowed) * w_neg).sum(axis=1)
        gap = positive["log10_weight"].to_numpy()[:, None] - negative["log10_weight"].to_numpy()[None, :]
        diagnostics[control] = {"n_pairs": int(allowed.sum()), "mean_log10_weight_gap": float(gap[allowed].mean())}
        for feature in features:
            a, b = positive[feature].to_numpy(float)[:, None], negative[feature].to_numpy(float)[None, :]
            if table[feature].nunique() == 1:
                continue
            wins = ((a > b) + 0.5 * (a == b)) * allowed
            effects[control, feature] = ((w_pos @ wins) * w_neg).sum(axis=1) / n_pairs
    return effects, diagnostics


def plot_comparison(table: pd.DataFrame) -> None:
    titles = {"evolution": "Evolved vs. unevolved", "weight_extreme": "Heavy vs. light"}
    legends = {"evolution": "Also matched on weight", "weight_extreme": "Also matched on evolution stage"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4), sharex=True, layout="constrained")
    for ax, task in zip(axes, titles):
        sub = table[(table["task"] == task) & table["tested"]]
        order = sub[sub["control"] == MAIN_CONTROL[task]].sort_values("unadjusted", ascending=False)["feature"].tolist()
        for control, offset, color, marker, label in (
            ("none", -0.14, "#666666", "o", "Matched on name length"),
            (MAIN_CONTROL[task], 0.14, "#2a78d6", "s", legends[task]),
        ):
            rows = sub[sub["control"] == control].set_index("feature").loc[order]
            y = np.arange(len(order)) + offset
            ax.hlines(y, rows["ci95_low"], rows["ci95_high"], color=color, linewidth=2)
            ax.plot(rows["estimate"], y, marker, color=color, markersize=8, markeredgecolor="#ffffff", label=label)
        ax.axvline(0.5, color="#191919", linewidth=1)
        ax.set_yticks(range(len(order)), [step11.FEATURE_LABELS[f] for f in order])
        ax.invert_yaxis()
        ax.set_title(titles[task], fontsize=11, color="#191919")
        ax.set_xlabel("Mean matched AUC (0.5 = no effect)", color="#666666")
        ax.grid(axis="x", color="#e4e4e4", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=1, frameon=False)
    fig.savefig(config.RESULTS_PLOTS_DIR / "weight_evolution_separated.png", dpi=300, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    features = config.ML_QUALITY_COLS
    data = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV)
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id").reset_index(drop=True)
    # Family size on the full species list: some relatives were dropped from pokemon_clean.
    full = pd.read_csv(config.DATA_RAW_DIR / "pokemon_species.csv")
    family_size = full.groupby("evolution_chain_id")["id"].transform("size").set_axis(full["id"])
    species["single_stage"] = species["species_id"].map(family_size) == 1
    traits = species[["species_id", "log10_weight", "evolution_stage", "single_stage"]]
    tasks = {t: f for t, f in step09.load_tasks(species).items() if t in MAIN_CONTROL}
    keep = step11.independent_names(pd.read_csv(config.DATA_PROCESSED_DIR / "name_relatedness.csv"))

    keys, calls = [], []
    for task, frame in tasks.items():
        weights = step10.family_weights(frame["evolution_chain_id"].to_numpy())
        for lang in step10.LANGUAGES:
            table = frame.merge(traits, on="species_id", validate="one_to_one").merge(
                data[data["language"] == lang], on="species_id", validate="one_to_one"
            )
            mask = keep[lang].loc[frame["species_id"]].to_numpy()
            keys.append((task, lang))
            calls.append((task, table[mask], weights[:, mask], features))
    results = dict(zip(keys, Parallel(n_jobs=min(len(calls), max(1, cpu_count() // 2)))(
        delayed(language_effects)(*call) for call in calls)))

    previous = pd.read_csv(config.RESULTS_METRICS_DIR / "shared_sound_effects.csv")
    previous = previous[(previous["subset"] == "independent") & (previous["language"] == "mean")].set_index(["task", "feature"])
    rows = []
    for task in tasks:
        by_language = {lang: results[task, lang] for lang in step10.LANGUAGES}
        for control in by_language["en"][1]:
            info = {"n_pairs": sum(d[control]["n_pairs"] for _, d in by_language.values()),
                    "mean_log10_weight_gap": np.mean([d[control]["mean_log10_weight_gap"] for _, d in by_language.values()])}
            for feature in features:
                stack = {l: e[control, feature] for l, (e, _) in by_language.items() if (control, feature) in e}
                adjusted = np.mean(list(stack.values()), axis=0)
                raw = np.mean([by_language[l][0]["none", feature] for l in stack], axis=0)
                if control == "none":  # must reproduce step 11
                    assert abs(adjusted[0] - previous.at[(task, feature), "estimate"]) < 1e-9
                change = step10.summarise(adjusted - raw, 0.0)
                rows.append({
                    "task": task, "control": control, "feature": feature,
                    "tested": previous.at[(task, feature), "p_holm"] < 0.05, **info,
                    **step10.summarise(adjusted, 0.5), "unadjusted": raw[0],
                    **{f"change_{k}": v for k, v in change.items()},
                    **{f"estimate_{l}": v[0] for l, v in stack.items()},
                })
    table = pd.DataFrame(rows)
    primary = table["tested"] & (table["control"] == table["task"].map(MAIN_CONTROL))
    table["p_holm"] = step09.holm(table.loc[primary, "p"])
    table.to_csv(config.RESULTS_METRICS_DIR / "weight_evolution_separated.csv", index=False)
    plot_comparison(table)

    print(table.drop_duplicates(["task", "control"])[["task", "control", "n_pairs", "mean_log10_weight_gap"]].to_string(index=False))
    columns = ["task", "feature", "unadjusted", "estimate", "ci95_low", "ci95_high", "p", "p_holm",
               "change_estimate", "change_ci95_low", "change_ci95_high", "change_p"]
    print("\n== Main control\n" + table.loc[primary, columns].round(3).to_string(index=False))
    print("\n== All controls, tested features\n" + table[table["tested"]].pivot(
        index=["task", "feature"], columns="control", values="estimate").round(3).to_string())
    print(f"Step 12 complete in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
