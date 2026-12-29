"""Central configuration, constants, paths, and feature schemas for the pipeline."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

RANDOM_STATE: int = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Set global deterministic random seeds across Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# Directory structure
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_RAW_PRONUNCIATIONS_DIR: Path = DATA_RAW_DIR / "pronunciations"
MANUAL_IPA_OVERRIDES_PATH: Path = DATA_RAW_DIR / "manual_ipa_overrides.json"
DATA_AUDIO_DIR: Path = PROJECT_ROOT / "data" / "audio"
DATA_AUDIO_VOICE2_DIR: Path = PROJECT_ROOT / "data" / "audio_voice2"
DATA_AUDIO_CUSTOM_DIR: Path = PROJECT_ROOT / "data" / "audio_custom"
DATA_SPECTROGRAM_CACHE_DIR: Path = PROJECT_ROOT / "data" / "spectrograms_cache"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
CANONICAL_PRONUNCIATIONS_CSV: Path = DATA_PROCESSED_DIR / "canonical_pronunciations.csv"
MULTILINGUAL_IPA_OVERRIDES_PATH: Path = DATA_RAW_DIR / "multilingual_ipa_overrides.json"
MULTILINGUAL_FEATURES_CSV: Path = DATA_PROCESSED_DIR / "multilingual_features.csv"
RESULTS_METRICS_DIR: Path = PROJECT_ROOT / "results" / "metrics"
BACKUP_G2P_METRICS_DIR: Path = RESULTS_METRICS_DIR / "backup_g2p_baseline"
PRONUNCIATION_AUDIT_JSON: Path = RESULTS_METRICS_DIR / "pronunciation_audit.json"
RESULTS_ERROR_DIR: Path = PROJECT_ROOT / "results" / "error_analysis"
RESULTS_PLOTS_DIR: Path = PROJECT_ROOT / "results" / "plots"
MODELS_DIR: Path = PROJECT_ROOT / "models"
APP_DIR: Path = PROJECT_ROOT / "app"
APP_STATIC_DIR: Path = APP_DIR / "static"
APP_STATIC_VENDOR_DIR: Path = APP_STATIC_DIR / "vendor"

FOSSIL_PRESETS: list[str] = ["Kipix", "Moluna", "Gorgadon", "Zippit"]


def ensure_directories() -> None:
    """Create all expected data, model, app, and results directories if absent."""
    for directory in (
        DATA_RAW_DIR,
        DATA_RAW_PRONUNCIATIONS_DIR,
        DATA_AUDIO_DIR,
        DATA_AUDIO_CUSTOM_DIR,
        DATA_SPECTROGRAM_CACHE_DIR,
        DATA_PROCESSED_DIR,
        RESULTS_METRICS_DIR,
        BACKUP_G2P_METRICS_DIR,
        RESULTS_ERROR_DIR,
        RESULTS_PLOTS_DIR,
        MODELS_DIR,
        APP_STATIC_VENDOR_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# PokéAPI CSV acquisition settings
POKEAPI_CSV_BASE_URL: str = (
    "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/"
)
POKEAPI_CSV_FILES: list[str] = [
    "pokemon.csv",
    "pokemon_species.csv",
    "pokemon_stats.csv",
    "pokemon_types.csv",
    "types.csv",
    "pokemon_species_names.csv",
]
ENGLISH_LANGUAGE_ID: int = 9
SPEED_STAT_ID: int = 6
BASE_STAT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

# Neural TTS synthesis settings
TTS_VOICE: str = "en-US-GuyNeural"
TTS_VOICE_2: str = "en-US-JennyNeural"  # replication voice (steps 17-18)
TTS_RATE: str = "+0%"
TTS_PITCH: str = "+0Hz"
TTS_CONCURRENCY: int = 5
TTS_MAX_RETRIES: int = 5
TTS_BASE_BACKOFF_SEC: float = 1.0
AUDIO_EXT: str = ".mp3"


def audio_path_for(species_id: int, name: str) -> Path:
    """Return canonical cached audio path for a Pokémon species."""
    return DATA_AUDIO_DIR / f"{int(species_id)}_{name}{AUDIO_EXT}"


# Audio & acoustic feature extraction constants
SAMPLE_RATE: int = 22050
TRIM_TOP_DB: int = 25
N_MFCC: int = 13
F0_FMIN: float = 50.0
F0_FMAX: float = 500.0
F0_VALID_MIN: float = 55.0
F0_VALID_MAX: float = 480.0
MIN_TRIMMED_DUR_SEC: float = 0.05
MAX_TRIMMED_DUR_SEC: float = 2.5

# Task definitions, DTW, and CV settings
WEIGHT_LOW_Q: float = 0.30
WEIGHT_HIGH_Q: float = 0.70
DTW_METRIC: str = "euclidean"
OUTER_SPLITS: int = 5
INNER_SPLITS: int = 3
BOOTSTRAP_RESAMPLES: int = 5000

# Canonical ordered feature schemas
IPA_FEATURE_COLS: list[str] = [
    "ipa_n_phonemes",
    "ipa_n_syllables",
    "ipa_n_stressed_syllables",
    "ipa_n_consonants",
    "ipa_n_vowels",
    "ipa_prop_voiced_obstruents",
    "ipa_prop_voiceless_obstruents",
    "ipa_prop_voiceless_stops",
    "ipa_prop_voiced_stops",
    "ipa_prop_sibilants",
    "ipa_prop_sonorants",
    "ipa_prop_front_high_vowels",
    "ipa_prop_back_round_vowels",
    "ipa_prop_low_vowels",
    "ipa_voiced_to_voiceless_ratio",
    "ipa_init_voiced_obstruent",
    "ipa_init_voiceless_stop",
    "ipa_init_sonorant",
]

ACOUSTIC_FEATURE_COLS: list[str] = (
    [
        "ac_duration_sec",
        "ac_rms_mean",
        "ac_rms_std",
        "ac_zcr_mean",
        "ac_zcr_std",
        "ac_centroid_mean",
        "ac_centroid_std",
        "ac_bandwidth_mean",
        "ac_bandwidth_std",
        "ac_rolloff_mean",
        "ac_flatness_mean",
        "ac_harmonic_energy_ratio",
        "ac_f0_median",
        "ac_f0_iqr",
    ]
    + [f"ac_mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"ac_mfcc_{i}_std" for i in range(1, N_MFCC + 1)]
)

HYBRID_FEATURE_COLS: list[str] = IPA_FEATURE_COLS + ACOUSTIC_FEATURE_COLS

# Multilingual extension (steps 08-09): PokéAPI language ids and language-neutral feature schema
ML_LANGUAGE_IDS: dict[str, int] = {"en": 9, "ja": 1, "fr": 5, "de": 6, "ko": 3}

ML_LENGTH_COLS: list[str] = ["ml_n_segments", "ml_n_syllables", "ml_n_consonants", "ml_n_long"]

ML_QUALITY_COLS: list[str] = [
    "ml_prop_voiced_obstruents",
    "ml_prop_voiceless_obstruents",
    "ml_prop_voiced_stops",
    "ml_prop_voiceless_stops",
    "ml_prop_sibilants",
    "ml_prop_sonorants",
    "ml_prop_high_vowels",
    "ml_prop_front_vowels",
    "ml_prop_back_vowels",
    "ml_prop_low_vowels",
    "ml_init_voiced_obstruent",
    "ml_init_voiceless_obstruent",
    "ml_init_sonorant",
]

ML_FEATURE_COLS: list[str] = ML_LENGTH_COLS + ML_QUALITY_COLS

# Korean three-way laryngeal contrast (exploratory `ko_laryngeal` variant only)
ML_LARYNGEAL_COLS: list[str] = ["ml_prop_aspirated", "ml_prop_tense", "ml_init_aspirated", "ml_init_tense"]
