"""Step 14: What drives the type predictions of step 13? Exploratory, planned after seeing step 13.

  trait_matched   Sounds-only AUC of each type, averaged over languages, comparing only species in the same
                  evolution stage and weight quintile. If a type effect is just the known weight / evolution
                  effect, it falls to 0.5 here. (Step 13's added-features test loses power to overfitting.)
  sound           AUC of each single sound feature for the types that passed the per-type test in step 13.
  ngram           Phoneme sequences with the largest weight for each type, with the names containing them.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

step09 = importlib.import_module("09_multilingual_length_baseline")
step10 = importlib.import_module("10_cross_lingual_transfer")
step13 = importlib.import_module("13_predict_types")


def main() -> None:
    config.set_global_seed()
    species, types, _, folds, inputs = step13.load_inputs()
    groups, y = species["evolution_chain_id"].to_numpy(), types.to_numpy()
    weights = step10.family_weights(groups)
    quintile = pd.qcut(species["log10_weight"], 5, labels=False).to_numpy()
    strata = quintile * 10 + species["evolution_stage"].to_numpy(int)
    stored = pd.read_csv(config.RESULTS_METRICS_DIR / "type_prediction.csv")
    stored = stored[(stored["comparison"] == "Quality vs chance") & (stored["type"] != "macro")]
    passed = stored.loc[(stored["language"] == "mean") & (stored["p_holm"] < 0.05), "type"].tolist()
    jobs = [(lang, t) for lang in step13.LANGUAGES for t in types.columns]

    with Parallel(n_jobs=max(1, cpu_count() // 2), batch_size=1) as parallel:
        scores = dict(zip(jobs, parallel(
            delayed(step13.fit_oof)(inputs[lang, "Quality"], types[t].to_numpy(), groups, folds, "Quality", False)
            for lang, t in jobs)))
        matched = dict(zip(jobs, parallel(
            delayed(step10.length_matched_auc)(types[t].to_numpy(), scores[lang, t], strata, weights) for lang, t in jobs)))
        sound_jobs = [(lang, t, j) for lang in step13.LANGUAGES for t in passed for j in range(len(config.ML_QUALITY_COLS))]
        single = dict(zip(sound_jobs, parallel(
            delayed(step13.bootstrap_aucs)(types[t].to_numpy(), inputs[lang, "Quality"][:, j], weights)
            for lang, t, j in sound_jobs)))
    check = stored.set_index(["language", "type"])["estimate"]
    for lang, t in jobs:
        auc = step13.bootstrap_aucs(types[t].to_numpy(), scores[lang, t], weights[:1])[0]
        assert np.isclose(auc, check[lang, t]), "Refit differs from step 13"

    rows = []
    for t in types.columns:
        mean = np.mean([matched[lang, t] for lang in step13.LANGUAGES], axis=0)
        rows.append({"analysis": "trait_matched", "type": t, "feature": "all sounds", **step13.summarise(mean, 0.5)})
    for t in passed:
        for j, feature in enumerate(config.ML_QUALITY_COLS):
            each = [single[lang, t, j] for lang in step13.LANGUAGES]
            rows.append({"analysis": "sound", "type": t, "feature": feature, **step13.summarise(np.mean(each, axis=0), 0.5),
                         **{lang: e[0] for lang, e in zip(step13.LANGUAGES, each)}})
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby("analysis")["p"].transform(step09.holm)
    table.to_csv(config.RESULTS_METRICS_DIR / "type_sound_profile.csv", index=False)

    names = species["name"].to_numpy()
    grams = []
    for t, type_name in enumerate(types.columns):
        model = step13.make_estimator("Ngram", False).fit(inputs["en", "Ngram"], y[:, t])
        vectorizer, clf = model[0], model[-1]
        present = vectorizer.transform(inputs["en", "Ngram"]).toarray() > 0
        for k in np.argsort(-clf.coef_[0])[:5]:
            hit = present[:, k]
            grams.append({"type": type_name, "sequence": vectorizer.get_feature_names_out()[k], "n_names": hit.sum(),
                          "share_with_type": y[hit, t].mean(), "base_rate": y[:, t].mean(),
                          "n_families_with_type": len(set(groups[hit & (y[:, t] == 1)])),
                          "examples": ", ".join(names[hit & (y[:, t] == 1)][:6])})
    grams = pd.DataFrame(grams)
    grams.to_csv(config.RESULTS_METRICS_DIR / "type_name_pieces_en.csv", index=False)

    print(table[table["analysis"] == "trait_matched"].sort_values("estimate", ascending=False).iloc[:, 1:8].round(4).to_string(index=False))
    sounds = table[(table["analysis"] == "sound") & (table["p"] < 0.05)]
    print(sounds.sort_values(["type", "p", "estimate"]).iloc[:, 1:].round(3).to_string(index=False))
    print(grams.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
