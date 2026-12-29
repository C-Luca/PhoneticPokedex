"""Step 18: Does the HuBERT gain on weight repeat in a second voice? (English)

Step 16 suggested, as an uncorrected secondary result, that averaging HuBERT with the Hybrid features improves
weight prediction. Rule, set before the second voice was generated, one test: with audio, acoustic features and
embeddings all from voice 2, the fold-ranked average of HuBERT and Hybrid must beat fold-ranked Hybrid (p < .05).

Everything else is secondary: the same comparison in voice 1, HuBERT against the baselines, both voices
together, and models trained on one voice and tested on the other. The species are the same in both voices,
so this checks that the effect does not depend on the speaker, not that it holds for new names.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

step09 = importlib.import_module("09_multilingual_length_baseline")
step16 = importlib.import_module("16_speech_model_test")

TASK = "weight_extreme"


def cross_voice(x_from: np.ndarray, x_to: np.ndarray, y, folds, fold: int, layer: int, c: float) -> tuple:
    """Train on one voice, test on the other. Each voice is standardised with its own training folds."""
    train, test = folds != fold, folds == fold
    a, b = x_from[:, layer], x_to[:, layer]
    a_train = (a[train] - a[train].mean(axis=0)) / a[train].std(axis=0)
    b_test = (b[test] - b[train].mean(axis=0)) / b[train].std(axis=0)
    return test, step16.fit_scores(a_train, y[train], b_test, [c])[0]


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id").reset_index(drop=True)
    frame = step09.load_tasks(species)[TASK]
    ids, y, groups, folds = (frame[c].to_numpy() for c in ("species_id", "y", "evolution_chain_id", "fold"))
    y = y.astype(int)
    english = pd.read_csv(config.MULTILINGUAL_FEATURES_CSV).query("language == 'en'").set_index("species_id").loc[ids]
    first = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv").set_index("species_id").loc[ids]
    second = pd.read_csv(config.DATA_PROCESSED_DIR / "acoustic_features_voice2.csv").set_index("species_id").loc[ids]

    x, hybrid = {}, {}
    for voice, file, acoustic in ((1, "hubert_embeddings.npz", first), (2, "hubert_embeddings_voice2.npz", second)):
        stored = np.load(config.DATA_PROCESSED_DIR / file)
        x[voice] = stored["hubert"][pd.Series(range(len(stored["species_id"])), index=stored["species_id"])[ids].to_numpy()]
        hybrid[voice] = np.hstack([first[config.IPA_FEATURE_COLS], acoustic[config.ACOUSTIC_FEATURE_COLS]]).astype(float)
        assert np.isfinite(hybrid[voice]).all()

    jobs = [(voice, fold) for voice in (1, 2) for fold in range(config.OUTER_SPLITS)]
    raw = {}
    with Parallel(n_jobs=10, batch_size=1) as parallel:
        fits = dict(zip(jobs, parallel(delayed(step16.fit_fold)(x[v], y, groups, folds, f, False) for v, f in jobs)))
        base = parallel(delayed(step09.nested_oof)(m, y, groups, folds, "LogisticRegression")
                        for m in (english[config.ML_LENGTH_COLS].to_numpy(float), hybrid[1], hybrid[2]))
        crossed = dict(zip(jobs, parallel(
            delayed(cross_voice)(x[v], x[3 - v], y, folds, f, fits[v, f]["layer"], fits[v, f]["C"]) for v, f in jobs)))
    raw["Length"], raw["Hybrid v1"], raw["Hybrid v2"] = base
    for v in (1, 2):
        raw[f"HuBERT v{v}"], raw[f"HuBERT trained v{v}, tested v{3 - v}"] = np.empty(len(y)), np.empty(len(y))
        for f in range(config.OUTER_SPLITS):
            raw[f"HuBERT v{v}"][fits[v, f]["test"]] = fits[v, f]["score"]
            raw[f"HuBERT trained v{v}, tested v{3 - v}"][crossed[v, f][0]] = crossed[v, f][1]
    scores = {name: step16.fold_ranks(s, folds) for name, s in raw.items()}  # one scale for every model
    for v in (1, 2):
        scores[f"Average v{v}"] = (scores[f"HuBERT v{v}"] + scores[f"Hybrid v{v}"]) / 2
    scores["HuBERT both"] = (scores["HuBERT v1"] + scores["HuBERT v2"]) / 2
    scores["Hybrid both"] = (scores["Hybrid v1"] + scores["Hybrid v2"]) / 2
    scores["Average both"] = (scores["HuBERT both"] + scores["Hybrid both"]) / 2

    comparisons = [("Average v2", "Hybrid v2"), ("Average v1", "Hybrid v1"), ("Average both", "Hybrid both")]
    comparisons += [(f"HuBERT {v}", r) for v in ("v1", "v2", "both") for r in ("Length", f"Hybrid {v}")]
    comparisons += [(name, None) for name in scores]
    table = pd.DataFrame([{"comparison": f"{a} vs {b or 'chance'}", "role": "main" if i == 0 else "secondary",
                           "score": roc_auc_score(y, scores[a]),
                           **step09.family_bootstrap(y, groups, scores[a], scores[b] if b else None, False)}
                          for i, (a, b) in enumerate(comparisons)])
    table.to_csv(config.RESULTS_METRICS_DIR / "second_voice_test.csv", index=False)
    print(table.round(4).to_string(index=False))
    for kind in ("HuBERT", "Hybrid"):
        print(f"{kind}: rank correlation between voices {spearmanr(scores[f'{kind} v1'], scores[f'{kind} v2'])[0]:.2f}")
    print("Layers and C, voice 2:", [(fits[2, f]["layer"], fits[2, f]["C"]) for f in range(config.OUTER_SPLITS)])
    main_row = table.iloc[0]
    print(f"Main test passed: {bool(main_row['delta'] > 0 and main_row['p'] < 0.05)}. Done in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
