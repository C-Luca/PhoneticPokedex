"""Step 08: Transcribe the 982 species names in en/ja/fr/de/ko and extract shared IPA features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import multilingual_g2p as g2p

REVIEW_SAMPLE_PER_LANGUAGE = 40

# Hand-derived expectations covering each kana / Hangul rule.
RULE_CHECKS: list[tuple[str, str, str]] = [
    ("ja", "リザードン", "ɾ i z aː d o ɴ"),
    ("ja", "フシギソウ", "ɸ ɯ ɕ i ɡ i s oː"),
    ("ja", "ピカチュウ", "p i k a tɕ ɯː"),
    ("ja", "カメックス", "k a m e kː ɯ s ɯ"),
    ("ja", "キャタピー", "k j a t a p iː"),
    ("ko", "피카츄", "pʰ i kʰ a tɕʰ u"),
    ("ko", "거북왕", "k ʌ p u k w a ŋ"),       # liaison
    ("ko", "식스테일", "s i k s͈ ɯ tʰ e i l"),  # tensing after an obstruent coda
    ("ko", "잠만보", "tɕ a m m a n p o"),
    ("ko", "늪짱이", "n ɯ p t͈ɕ a ŋ i"),        # ㅇ coda does not resyllabify
    ("ko", "불꽃숭이", "p u l k͈ o t s͈ u ŋ i"),
]


def check_rules() -> None:
    convert = {"ja": g2p.katakana_to_segments, "ko": g2p.hangul_to_segments}
    for language, name, expected in RULE_CHECKS:
        actual = " ".join(convert[language](name))
        assert actual == expected, f"{language} {name}: expected [{expected}], got [{actual}]"


def build_dataset() -> tuple[pd.DataFrame, dict]:
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv", usecols=["species_id", "name"])
    english = pd.read_csv(config.CANONICAL_PRONUNCIATIONS_CSV).set_index("species_id")["canonical_arpabet"]
    g2p_en = pd.read_csv(config.BACKUP_G2P_METRICS_DIR / "features_all_g2p_baseline.csv").set_index("species_id")[
        "ipa_phonemes_raw"
    ]
    names = pd.read_csv(config.DATA_RAW_DIR / "pokemon_species_names.csv").pivot(
        index="pokemon_species_id", columns="local_language_id", values="name"
    )
    overrides = json.loads(config.MULTILINGUAL_IPA_OVERRIDES_PATH.read_text(encoding="utf-8"))
    espeak = g2p.Espeak()

    rows: list[dict] = []
    used_overrides: set[tuple[str, str]] = set()
    for sid, english_name in species.itertuples(index=False):
        for language, language_id in config.ML_LANGUAGE_IDS.items():
            name = names.at[sid, language_id]
            if language == "en":
                segments, source = g2p.arpabet_to_segments(english[sid]), "canonical"
            elif language == "ja":
                segments, source = g2p.katakana_to_segments(name), "kana_rules"
            elif language == "ko":
                segments, source = g2p.hangul_to_segments(name), "hangul_rules"
            elif name in overrides[language]:
                segments, source = g2p.segment_ipa(overrides[language][name]), "manual_override"
                used_overrides.add((language, name))
            else:
                segments, source = g2p.segment_ipa(espeak.transcribe(name, language)), "espeak-ng"
            rows.append(_row(sid, language, name, english_name, segments, source))
        # Control: English with automatic G2P, to gauge how much curated transcriptions matter.
        rows.append(
            _row(sid, "en_g2p", english_name, english_name, g2p.arpabet_to_segments(g2p_en[sid]), "g2p_en")
        )

    unused = {(lang, n) for lang in ("fr", "de") for n in overrides[lang]} - used_overrides
    assert not unused, f"Overrides that match no species: {sorted(unused)}"

    data = pd.DataFrame(rows)
    variants = [*config.ML_LANGUAGE_IDS, "en_g2p"]
    assert (data.groupby("language")["species_id"].nunique() == len(species)).all()
    assert len(data) == len(species) * len(variants)
    assert not data.isna().any().any()

    grouped = data.groupby("language")
    log = {
        "n_species": len(species),
        "espeak_ng_version": espeak.version,
        "source_counts": {k: v["g2p_source"].value_counts().to_dict() for k, v in grouped},
        "same_spelling_as_english": grouped["same_spelling_as_english"].sum().astype(int).to_dict(),
        "mean_length_features": grouped[config.ML_LENGTH_COLS].mean().round(3).to_dict("index"),
        "segment_inventory": {
            k: v["segments"].str.split().explode().value_counts().to_dict() for k, v in grouped
        },
    }
    return data, log


def _row(sid: int, language: str, name: str, english_name: str, segments: list[str], source: str) -> dict:
    return {
        "species_id": sid,
        "language": language,
        "name": name,
        "segments": " ".join(segments),
        "g2p_source": source,
        "same_spelling_as_english": name.lower() == english_name.lower(),
        **g2p.extract_features(segments),
    }


def main() -> None:
    config.set_global_seed()
    config.ensure_directories()
    check_rules()
    data, log = build_dataset()
    data.to_csv(config.MULTILINGUAL_FEATURES_CSV, index=False, encoding="utf-8")
    (config.RESULTS_METRICS_DIR / "multilingual_dataset_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    review_csv = config.RESULTS_ERROR_DIR / "multilingual_transcription_review.csv"
    if not review_csv.exists():  # never overwrite a reviewer's annotations
        sample = data[data["language"].isin(["ja", "fr", "de", "ko"])].groupby("language").sample(
            REVIEW_SAMPLE_PER_LANGUAGE, random_state=config.RANDOM_STATE
        )
        sample = sample[["language", "species_id", "name", "segments", "g2p_source"]]
        sample.assign(correct="", corrected_ipa="").to_csv(review_csv, index=False, encoding="utf-8-sig")

    print(f"Saved {len(data)} rows ({log['n_species']} species x {data['language'].nunique()} variants)")
    print(pd.DataFrame(log["mean_length_features"]).T.to_string())


if __name__ == "__main__":
    main()
