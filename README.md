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
python src/03_extract_features.py
python src/04_compute_dtw_matrix.py
python src/05_train_and_evaluate.py
python src/06_interpretability_and_plots.py
```

Optional flags:
- `python src/01_fetch_and_prepare_data.py --force` - re-download raw PokéAPI CSVs.
- `python src/02_generate_tts.py --force` - re-synthesize cached MP3 audio files.
- `python src/04_compute_dtw_matrix.py --force` - recompute the cached pairwise DTW matrix.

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
- `src/03_extract_features.py` - Extracts `g2p_en` ARPAbet symbolic features, `librosa` acoustic features (after `top_db=25` silence trimming), and CMVN-normalized MFCC sequences.
- `src/04_compute_dtw_matrix.py` - Computes and caches the symmetric, length-normalized $982 \times 982$ pairwise DTW distance matrix.
- `src/05_train_and_evaluate.py` - Runs leakage-free nested grouped CV (`StratifiedGroupKFold` / `GroupKFold` by `evolution_chain_id`) and McNemar, DeLong, and paired bootstrap tests.
- `src/06_interpretability_and_plots.py` - Exports standardized `LogisticRegression` coefficients, `RandomForest` importances, error/disagreement tables, out-of-fold KNN neighbors, and 300 DPI plots.
