# Symbolic (IPA) vs. Acoustic Phonetics in Pokémon Sound Symbolism

Computational phonetics and machine learning pipeline comparing symbolic articulatory features (`IPA`), continuous acoustic features (`Acoustic`), concatenated features (`Hybrid`), and pairwise frame-level `DTW-KNN` on Pokémon names.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Execution Order

Run all pipeline stages sequentially from the project root:

```powershell
python src/01_fetch_and_prepare_data.py
python src/02_generate_tts.py
python src/02b_fetch_canonical_pronunciations.py
python src/03_extract_features.py
python src/04_compute_dtw_matrix.py
python src/05_train_and_evaluate.py
python src/06_interpretability_and_plots.py
```

Optional flags:
- `python src/01_fetch_and_prepare_data.py --force` - re-download raw PokéAPI CSVs.
- `python src/02_generate_tts.py --force` - re-synthesize cached MP3 audio files.
- `python src/04_compute_dtw_matrix.py --force` - recompute the cached pairwise DTW matrix.

## Multilingual Extension

Compares the same 982 species in English, Japanese, French, German and Korean, and tests whether phonology predicts traits beyond name length. Step 09 needs the step 05 outputs.

```powershell
python src/08_build_multilingual_dataset.py
python src/09_multilingual_length_baseline.py
python src/10_cross_lingual_transfer.py
python src/11_shared_sound_effects.py
python src/12_separate_weight_evolution.py
python src/13_predict_types.py
python src/14_type_sound_profile.py
```

- `src/multilingual_g2p.py` - Broad IPA per language (curated ARPAbet, katakana rules, Hangul rules, `espeak-ng` for French/German) and one shared feature schema.
- `data/raw/multilingual_ipa_overrides.json` - Hand-written French/German fixes where `espeak-ng` applies English reading rules. Not yet checked by native speakers.
- `data/processed/multilingual_features.csv` - One row per species and language.
- `results/error_analysis/multilingual_transcription_review.csv` - 40 random names per language for manual checking (`correct`, `corrected_ipa`). Never overwritten once created.
- `results/metrics/multilingual_length_baseline.csv` - Length / Quality / Full scores with evolution-family bootstrap intervals.
- `data/processed/name_relatedness.csv` - Phonetic distance between the two names of each species for every language pair, with borrowed/related flags.
- `results/metrics/cross_lingual_transfer.csv`, `results/plots/cross_lingual_transfer.png` - Train-on-one, test-on-another scores, with and without related names.
- `results/metrics/shared_sound_effects.csv`, `results/plots/shared_sound_effects.png` - Length-matched effect of each sound class per language and on average.
- `results/metrics/weight_evolution_separated.csv`, `results/plots/weight_evolution_separated.png` - Evolution effects among species of similar weight, and weight effects within the same evolution stage.
- `results/metrics/type_prediction.csv`, `results/plots/type_prediction.png` - ROC-AUC for each of the 18 types from length, sounds, traits and phoneme sequences.
- `results/metrics/type_guess_accuracy.csv` - How often a single type guess is right, against always guessing the commonest type.
- `results/metrics/type_sound_profile.csv`, `results/metrics/type_name_pieces_en.csv` - Type effects among species of similar weight and stage, single-sound effects, and the English name pieces most tied to each type (exploratory).

### Pretrained speech model (English)

Tests whether frozen HuBERT embeddings of the name audio beat name length and the Hybrid features. Steps 15 and 17 need PyTorch, best kept in its own environment; steps 16 and 18 run in the normal one.

```powershell
pip install -r requirements.txt -r requirements-speech.txt
python src/15_extract_speech_embeddings.py
python src/16_speech_model_test.py
python src/17_second_voice.py
python src/18_second_voice_test.py
```

- `data/processed/hubert_embeddings.npz` - 13 layers x 768 values per name, trained and untrained network (73 MB, not tracked by git; rebuild with step 15).
- `results/metrics/speech_model_test.csv`, `results/metrics/speech_model_layers.csv` - Comparisons with the baselines, and ROC-AUC per layer.
- `data/audio_voice2/` - The same names spoken by `en-US-JennyNeural` (step 17, which also needs PyTorch and an internet connection).
- `data/processed/acoustic_features_voice2.csv`, `data/processed/hubert_embeddings_voice2.npz` - Features of the second voice (the embeddings are not tracked by git).
- `results/metrics/second_voice_test.csv` - Whether the weight result repeats in the second voice, and across voices.

## Interactive Web App (`The Phonetic Pokédex`)

1. Export the fitted production models, acoustic KNN index, offline presets, and vendored `Chart.js`:

```powershell
python src/07_export_models_for_app.py
```

2. Start the local FastAPI server and open `http://127.0.0.1:8000`:

```powershell
python run_app.py
```

Or launch directly with auto-reload during development:

```powershell
uvicorn app.server:app --reload
```

## Project & Output Map

- `src/config.py` - Global paths, `RANDOM_STATE = 42`, TTS/audio settings, and feature schemas (`18` IPA, `40` Acoustic, `58` Hybrid).
- `src/01_fetch_and_prepare_data.py` - Downloads PokéAPI CSVs, filters canonical `^[A-Za-z]+$` English names, computes evolution stages and targets.
- `src/02_generate_tts.py` - Synthesizes single-voice neural TTS (`en-US-GuyNeural`) via `edge-tts` and validates audio loading.
- `src/02b_fetch_canonical_pronunciations.py` - Collects curated IPA pronunciations and converts them to ARPAbet.
- `src/03_extract_features.py` - Extracts `g2p_en` ARPAbet symbolic features, `librosa` acoustic features (after `top_db=25` silence trimming), and CMVN-normalized MFCC sequences.
- `src/04_compute_dtw_matrix.py` - Computes and caches the symmetric, length-normalized $982 \times 982$ pairwise DTW distance matrix.
- `src/05_train_and_evaluate.py` - Runs leakage-free nested grouped CV (`StratifiedGroupKFold` / `GroupKFold` by `evolution_chain_id`) and McNemar, DeLong, and paired bootstrap tests.
- `src/06_interpretability_and_plots.py` - Exports standardized `LogisticRegression` coefficients, `RandomForest` importances, error/disagreement tables, out-of-fold KNN neighbors, and 300 DPI plots.
