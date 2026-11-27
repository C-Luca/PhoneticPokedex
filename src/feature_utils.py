"""Shared single-sample phonetic, acoustic, spectrogram, and TTS extraction helpers."""

from __future__ import annotations

import asyncio
import os
import random
import re
import sys
import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import edge_tts
import librosa
import librosa.display
import matplotlib.pyplot as plt
import nltk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# Canonical ARPAbet sets (all 39 standard symbols)
VOWELS = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
})
VOICED_OBSTRUENTS = frozenset({"B", "D", "G", "V", "DH", "Z", "ZH", "JH"})
VOICELESS_OBSTRUENTS = frozenset({"P", "T", "K", "F", "TH", "S", "SH", "CH"})
VOICELESS_STOPS = frozenset({"P", "T", "K"})
VOICED_STOPS = frozenset({"B", "D", "G"})
SIBILANTS = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})
SONORANTS = frozenset({"M", "N", "NG", "L", "R", "W", "Y"})

VOICED_CONSONANTS = VOICED_OBSTRUENTS | SONORANTS  # 15 consonants
VOICELESS_CONSONANTS = VOICELESS_OBSTRUENTS | frozenset({"HH"})  # 9 consonants
ALL_CONSONANTS = VOICED_CONSONANTS | VOICELESS_CONSONANTS  # 24 consonants
ALL_ARPABET = VOWELS | ALL_CONSONANTS

FRONT_HIGH_VOWELS = frozenset({"IY", "IH", "EY", "EH"})
BACK_ROUND_VOWELS = frozenset({"UW", "UH", "OW", "AO"})
LOW_VOWELS = frozenset({"AE", "AA", "AH"})

ARPABET_TOKEN_RE = re.compile(r"^[A-Z]+[012]?$")
_PLOT_LOCK = threading.Lock()

# IPA <-> ARPAbet conversion tables
_IPA_VOWEL_CHARS = frozenset("iɪɛæɑaɒɔʊuʌəɝɚɜeo")
_IPA_STRIP_CHARS = ("/", "[", "]", "\u02d0", "\u02d1", ".", "\u0361", "\u035c", " ", "\t", "\r", "\n")

_IPA_3CHAR_RHOTICS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("ɪər", ("IH", "R")),
    ("ɛər", ("EH", "R")),
    ("ʊər", ("UH", "R")),
    ("ɔər", ("AO", "R")),
)

_IPA_2CHAR_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tʃ", ("CH",)),
    ("dʒ", ("JH",)),
    ("aɪ", ("AY",)),
    ("aʊ", ("AW",)),
    ("ɔɪ", ("OY",)),
    ("eɪ", ("EY",)),
    ("oʊ", ("OW",)),
    ("ɪə", ("IH", "AH0")),
    ("ɛə", ("EH", "AH0")),
    ("ʊə", ("UH", "AH0")),
    ("ɔə", ("AO", "AH0")),
    ("ɜr", ("ER",)),
)

_IPA_1CHAR_MAP: dict[str, str] = {
    # Consonants
    "p": "P",
    "b": "B",
    "t": "T",
    "d": "D",
    "k": "K",
    "g": "G",
    "f": "F",
    "v": "V",
    "θ": "TH",
    "ð": "DH",
    "s": "S",
    "z": "Z",
    "ʃ": "SH",
    "ʒ": "ZH",
    "h": "HH",
    "m": "M",
    "n": "N",
    "ŋ": "NG",
    "l": "L",
    "r": "R",
    "w": "W",
    "j": "Y",
    # Vowels
    "i": "IY",
    "ɪ": "IH",
    "ɛ": "EH",
    "æ": "AE",
    "ɑ": "AA",
    "a": "AA",
    "ɒ": "AA",
    "ɔ": "AO",
    "ʊ": "UH",
    "u": "UW",
    "ʌ": "AH",
    "ə": "AH",
    "ɝ": "ER",
    "ɚ": "ER",
    "ɜ": "ER",
    "e": "EY",
    "o": "OW",
}

_ARPABET_BASE_TO_IPA: dict[str, str] = {
    "P": "p",
    "B": "b",
    "T": "t",
    "D": "d",
    "K": "k",
    "G": "ɡ",
    "CH": "tʃ",
    "JH": "dʒ",
    "F": "f",
    "V": "v",
    "TH": "θ",
    "DH": "ð",
    "S": "s",
    "Z": "z",
    "SH": "ʃ",
    "ZH": "ʒ",
    "HH": "h",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "L": "l",
    "R": "ɹ",
    "W": "w",
    "Y": "j",
    "AA": "ɑː",
    "AE": "æ",
    "AO": "ɔː",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "iː",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "uː",
}

_VALID_2C_ONSETS: frozenset[tuple[str, str]] = frozenset({
    ("P", "L"), ("P", "R"), ("T", "R"), ("D", "R"), ("K", "L"), ("K", "R"),
    ("G", "L"), ("G", "R"), ("B", "L"), ("B", "R"), ("F", "L"), ("F", "R"),
    ("TH", "R"), ("SH", "R"),
    ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"), ("S", "L"),
    ("S", "W"), ("S", "F"),
    ("T", "W"), ("D", "W"), ("K", "W"), ("G", "W"), ("TH", "W"),
    ("P", "Y"), ("B", "Y"), ("T", "Y"), ("D", "Y"), ("K", "Y"), ("G", "Y"),
    ("F", "Y"), ("V", "Y"), ("M", "Y"), ("N", "Y"), ("HH", "Y"),
})


def ipa_to_arpabet(ipa_str: str) -> list[str]:
    """Deterministically convert a General American IPA transcription into CMU ARPAbet tokens."""
    if not ipa_str or not str(ipa_str).strip():
        raise ValueError("Empty IPA string cannot be converted to ARPAbet.")

    s = str(ipa_str).strip()
    s = (
        s.replace("\u0261", "g")   # Latin small letter script g -> g
        .replace("\u0279", "r")    # Alveolar approximant -> r
        .replace("\u027e", "t")    # Alveolar tap (intervocalic flapped /t/) -> t
        .replace("\u026b", "l")    # Velarized l -> l
    )
    for ch in _IPA_STRIP_CHARS:
        s = s.replace(ch, "")

    # Normalize combining vertical line below (typo for secondary stress in e.g. Hydreigon)
    if s.startswith("\u0329"):
        s = "\u02cc" + s[1:]
    s = s.replace("\u0329", "")

    tokens: list[str] = []
    pending_stress: str | None = None
    i = 0

    def _consume_stress() -> str:
        nonlocal pending_stress
        val = pending_stress if pending_stress is not None else "0"
        pending_stress = None
        return val

    while i < len(s):
        ch = s[i]
        if ch == "\u02c8":  # ˈ primary stress
            pending_stress = "1"
            i += 1
            continue
        if ch == "\u02cc":  # ˌ secondary stress
            pending_stress = "2"
            i += 1
            continue
        if ch == "\u0294":  # ʔ glottal stop
            # Hiatus marker before stressed vowel (e.g. Zeraora /ˌzɛɹəʔˈɔːɹə/) is skipped;
            # coda/intervocalic glottalization (e.g. Cottonee, Heatmor) maps to /t/.
            if i + 1 < len(s) and s[i + 1] in ("\u02c8", "\u02cc"):
                i += 1
                continue
            tokens.append("T")
            i += 1
            continue

        matched = False
        # 1. 3-character rhotic centering sequences (e.g. Chandelure /ʃændəˈlʊəɹ/)
        for pat, (vow, rhot) in _IPA_3CHAR_RHOTICS:
            if s.startswith(pat, i):
                tokens.append(vow + _consume_stress())
                tokens.append(rhot)
                i += len(pat)
                matched = True
                break
        if matched:
            continue

        # 2. Context-aware coda rhotic 'ər' (only when NOT followed by vowel or stress mark)
        if s.startswith("ər", i):
            next_ch = s[i + 2] if i + 2 < len(s) else ""
            if next_ch not in _IPA_VOWEL_CHARS and next_ch not in ("\u02c8", "\u02cc"):
                tokens.append("ER" + _consume_stress())
                i += 2
                continue

        # 3. 2-character affricates, diphthongs, centering vowels, and stressed rhotic
        for pat, seq in _IPA_2CHAR_MAP:
            if s.startswith(pat, i):
                first = seq[0]
                if first in VOWELS:
                    tokens.append(first + _consume_stress())
                    tokens.extend(seq[1:])
                else:
                    tokens.extend(seq)
                i += len(pat)
                matched = True
                break
        if matched:
            continue

        # 4. Single IPA symbols (raises strictly on unknown characters)
        if ch in _IPA_1CHAR_MAP:
            arpa = _IPA_1CHAR_MAP[ch]
            if arpa in VOWELS:
                tokens.append(arpa + _consume_stress())
            else:
                tokens.append(arpa)
            i += 1
            continue

        raise ValueError(f"Unrecognized IPA symbol {ch!r} (U+{ord(ch):04X}) in {ipa_str!r}")

    if not tokens:
        raise ValueError(f"IPA transcription produced zero ARPAbet tokens: {ipa_str!r}")

    # Promote monosyllabic unstressed transcriptions (e.g. /spɔɪŋk/) to primary stress 1
    vowel_indices = [idx for idx, tok in enumerate(tokens) if tok.rstrip("012") in VOWELS]
    if len(vowel_indices) == 1 and tokens[vowel_indices[0]].endswith("0"):
        tokens[vowel_indices[0]] = tokens[vowel_indices[0]][:-1] + "1"

    for tok in tokens:
        if not ARPABET_TOKEN_RE.match(tok) or tok.rstrip("012") not in ALL_ARPABET:
            raise ValueError(f"Invalid generated ARPAbet token {tok!r} from {ipa_str!r}")

    return tokens


def arpabet_token_to_ipa_glyph(token: str) -> str:
    """Map a single ARPAbet token (optionally stress-marked) to its General American IPA glyph."""
    tok = str(token).strip()
    if not ARPABET_TOKEN_RE.match(tok):
        raise ValueError(f"Invalid ARPAbet token: {token!r}")
    stress = tok[-1] if tok[-1] in ("0", "1", "2") else None
    base = tok.rstrip("012")
    if base not in ALL_ARPABET:
        raise ValueError(f"Unknown ARPAbet phoneme: {token!r}")
    if base == "AH":
        return "ʌ" if stress in ("1", "2") else "ə"
    if base == "ER":
        return "ɝ" if stress in ("1", "2") else "ɚ"
    return _ARPABET_BASE_TO_IPA[base]


def _maximal_onset_len(consonants: list[str]) -> int:
    """Return maximal valid English syllable onset length from a consonant cluster."""
    n = len(consonants)
    if n >= 3:
        c0, c1, c2 = consonants[-3], consonants[-2], consonants[-1]
        if (
            c0 == "S"
            and c1 in ("P", "T", "K")
            and c2 in ("R", "L", "W", "Y")
            and (c1, c2) not in (("T", "L"), ("P", "W"), ("T", "W"))
        ):
            return 3
    if n >= 2 and (consonants[-2], consonants[-1]) in _VALID_2C_ONSETS:
        return 2
    if n >= 1 and consonants[-1] != "NG":
        return 1
    return 0


def arpabet_to_ipa(arpabet_tokens: list[str] | str) -> str:
    """Convert CMU ARPAbet tokens into slash-delimited General American Unicode IPA."""
    tokens = arpabet_tokens.split() if isinstance(arpabet_tokens, str) else list(arpabet_tokens)
    if not tokens:
        raise ValueError("Empty ARPAbet token sequence cannot be converted to IPA.")

    bases = [tok.rstrip("012") for tok in tokens]
    for tok, base in zip(tokens, bases):
        if not ARPABET_TOKEN_RE.match(tok) or base not in ALL_ARPABET:
            raise ValueError(f"Invalid ARPAbet token {tok!r} in {tokens!r}")

    glyphs = [arpabet_token_to_ipa_glyph(tok) for tok in tokens]
    stress_before: dict[int, str] = {}
    prev_vowel_idx: int | None = None

    for idx, (tok, base) in enumerate(zip(tokens, bases)):
        if base not in VOWELS:
            continue
        stress = tok[-1] if tok[-1] in ("0", "1", "2") else "0"
        if stress in ("1", "2"):
            mark = "\u02c8" if stress == "1" else "\u02cc"
            if prev_vowel_idx is None:
                insert_idx = 0
            else:
                inter = bases[prev_vowel_idx + 1 : idx]
                insert_idx = idx - _maximal_onset_len(inter)
            stress_before[insert_idx] = mark
        prev_vowel_idx = idx

    parts: list[str] = []
    for idx, g in enumerate(glyphs):
        if idx in stress_before:
            parts.append(stress_before[idx])
        parts.append(g)

    return "/" + "".join(parts) + "/"


def extract_symbolic_features_from_arpabet(arpabet_tokens: list[str]) -> dict[str, float | int]:
    """Compute the 18 symbolic articulatory features from validated ARPAbet tokens."""
    if not arpabet_tokens:
        raise ValueError("Empty ARPAbet token list passed to feature extractor.")

    for tok in arpabet_tokens:
        if not ARPABET_TOKEN_RE.match(tok):
            raise ValueError(f"Malformed ARPAbet token {tok!r} in {arpabet_tokens!r}")

    base_phonemes = [tok.rstrip("012") for tok in arpabet_tokens]
    unknown = [p for p in base_phonemes if p not in ALL_ARPABET]
    if unknown:
        raise ValueError(f"Unexpected ARPAbet symbol(s) {unknown} in {arpabet_tokens!r}")

    n_phonemes = len(base_phonemes)
    n_vowels = sum(p in VOWELS for p in base_phonemes)
    n_syllables = n_vowels
    n_stressed_syllables = sum(tok[-1] in ("1", "2") for tok in arpabet_tokens)
    n_consonants = sum(p in ALL_CONSONANTS for p in base_phonemes)

    n_voiced_obs = sum(p in VOICED_OBSTRUENTS for p in base_phonemes)
    n_voiceless_obs = sum(p in VOICELESS_OBSTRUENTS for p in base_phonemes)
    n_voiceless_stops = sum(p in VOICELESS_STOPS for p in base_phonemes)
    n_voiced_stops = sum(p in VOICED_STOPS for p in base_phonemes)
    n_sibilants = sum(p in SIBILANTS for p in base_phonemes)
    n_sonorants = sum(p in SONORANTS for p in base_phonemes)

    n_voiced_cons = sum(p in VOICED_CONSONANTS for p in base_phonemes)
    n_voiceless_cons = sum(p in VOICELESS_CONSONANTS for p in base_phonemes)

    n_front_high = sum(p in FRONT_HIGH_VOWELS for p in base_phonemes)
    n_back_round = sum(p in BACK_ROUND_VOWELS for p in base_phonemes)
    n_low = sum(p in LOW_VOWELS for p in base_phonemes)

    cons_denom = float(n_consonants) if n_consonants > 0 else 1.0
    vow_denom = float(n_vowels) if n_vowels > 0 else 1.0
    first_phoneme = base_phonemes[0]

    return {
        "ipa_n_phonemes": int(n_phonemes),
        "ipa_n_syllables": int(n_syllables),
        "ipa_n_stressed_syllables": int(n_stressed_syllables),
        "ipa_n_consonants": int(n_consonants),
        "ipa_n_vowels": int(n_vowels),
        "ipa_prop_voiced_obstruents": n_voiced_obs / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_voiceless_obstruents": n_voiceless_obs / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_voiceless_stops": n_voiceless_stops / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_voiced_stops": n_voiced_stops / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_sibilants": n_sibilants / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_sonorants": n_sonorants / cons_denom if n_consonants > 0 else 0.0,
        "ipa_prop_front_high_vowels": n_front_high / vow_denom if n_vowels > 0 else 0.0,
        "ipa_prop_back_round_vowels": n_back_round / vow_denom if n_vowels > 0 else 0.0,
        "ipa_prop_low_vowels": n_low / vow_denom if n_vowels > 0 else 0.0,
        "ipa_voiced_to_voiceless_ratio": (n_voiced_cons + 0.5) / (n_voiceless_cons + 0.5),
        "ipa_init_voiced_obstruent": int(first_phoneme in VOICED_OBSTRUENTS),
        "ipa_init_voiceless_stop": int(first_phoneme in VOICELESS_STOPS),
        "ipa_init_sonorant": int(first_phoneme in SONORANTS),
    }


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora and taggers if not already installed."""
    required = [
        ("corpora/cmudict", "cmudict"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for resource_path, package_name in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"Downloading missing NLTK resource: {package_name}")
            nltk.download(package_name, quiet=True)


def extract_ipa_features(name: str, g2p_model) -> dict[str, float | int | str]:
    """Transcribe an OOV name via g2p_en to ARPAbet + IPA and compute symbolic features."""
    raw_output = g2p_model(name)
    raw_tokens = [tok for tok in raw_output if ARPABET_TOKEN_RE.match(tok)]
    if not raw_tokens:
        raise ValueError(f"Empty g2p_en transcription for name='{name}': {raw_output}")

    symbolic_feats = extract_symbolic_features_from_arpabet(raw_tokens)
    return {
        "ipa_transcription": arpabet_to_ipa(raw_tokens),
        "arpabet_transcription": " ".join(raw_tokens),
        **symbolic_feats,
    }


def annotate_phoneme_tokens(arpabet_str: str) -> list[dict]:
    """Annotate space-separated ARPAbet tokens with IPA glyph, articulatory class, and Bouba/Kiki lean."""
    if not arpabet_str:
        return []
    annotated: list[dict] = []
    for tok in str(arpabet_str).split():
        stress = tok[-1] if tok and tok[-1] in ("0", "1", "2") else None
        base = tok.rstrip("012")
        ipa_glyph = arpabet_token_to_ipa_glyph(tok)
        if base in VOWELS:
            category = "vowel"
            if base in FRONT_HIGH_VOWELS:
                art_class, lean, hint = "Front High Vowel", "kiki", "Small oral cavity, higher F2 resonance -> Kiki"
            elif base in BACK_ROUND_VOWELS:
                art_class, lean, hint = "Back Rounded Vowel", "bouba", "Rounded lips, lower F2 resonance -> Bouba"
            elif base in LOW_VOWELS:
                art_class, lean, hint = "Low Open Vowel", "bouba", "Wide vocal tract opening, lower pitch tendency -> Bouba"
            else:
                art_class, lean, hint = "Diphthong / R-colored", "neutral", "Dynamic vowel glide / rhotic nucleus"
        else:
            category = "consonant"
            if base in VOICED_STOPS:
                art_class, lean, hint = "Voiced Stop", "bouba", "Low-frequency voicing bar + closure -> Bouba"
            elif base in VOICED_OBSTRUENTS:
                art_class, lean, hint = "Voiced Obstruent", "bouba", "Vocal fold vibration during constriction -> Bouba"
            elif base in SONORANTS:
                art_class, lean, hint = "Sonorant", "bouba", "Continuous periodic resonance (nasal/liquid/glide) -> Bouba"
            elif base in VOICELESS_STOPS:
                art_class, lean, hint = "Voiceless Stop", "kiki", "Sharp acoustic burst without voicing -> Kiki"
            elif base in VOICELESS_OBSTRUENTS:
                art_class, lean, hint = "Voiceless Fricative/Affricate", "kiki", "High-frequency aperiodic turbulence -> Kiki"
            else:
                art_class, lean, hint = "Glottal Fricative", "neutral", "Aspirated voiceless glottal transition"

        annotated.append(
            {
                "token": tok,
                "base": base,
                "stress": stress,
                "ipa_glyph": ipa_glyph,
                "category": category,
                "articulatory_class": art_class,
                "bouba_kiki_lean": lean,
                "hint": hint,
            }
        )
    return annotated


def extract_acoustic_from_audio_path(audio_path: Path) -> tuple[dict[str, float], np.ndarray, bool]:
    """Load audio, trim silence (top_db=25), and compute 40 acoustic descriptors + CMVN MFCCs."""
    y_raw, sr = librosa.load(str(audio_path), sr=config.SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y_raw, top_db=config.TRIM_TOP_DB)

    if len(y) == 0:
        raise ValueError(f"Trimmed waveform is empty for {audio_path}")

    dur_sec = float(len(y) / sr)
    short_guard = len(y) < 2048
    n_fft = min(2048, len(y)) if short_guard else 2048
    hop_length = min(512, max(1, n_fft // 4)) if short_guard else 512

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]

    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = float(np.sum(y_harm**2))
    perc_energy = float(np.sum(y_perc**2))
    harm_ratio = harm_energy / (harm_energy + perc_energy + 1e-10)

    f0 = librosa.yin(
        y,
        fmin=config.F0_FMIN,
        fmax=config.F0_FMAX,
        sr=sr,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    valid_f0 = f0[(f0 > config.F0_VALID_MIN) & (f0 < config.F0_VALID_MAX)]
    if len(valid_f0) > 0:
        f0_median = float(np.median(valid_f0))
        f0_iqr = float(np.percentile(valid_f0, 75) - np.percentile(valid_f0, 25))
    else:
        f0_median = float("nan")
        f0_iqr = float("nan")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=config.N_MFCC, n_fft=n_fft, hop_length=hop_length)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    features: dict[str, float] = {
        "ac_duration_sec": dur_sec,
        "ac_rms_mean": float(np.mean(rms)),
        "ac_rms_std": float(np.std(rms)),
        "ac_zcr_mean": float(np.mean(zcr)),
        "ac_zcr_std": float(np.std(zcr)),
        "ac_centroid_mean": float(np.mean(centroid)),
        "ac_centroid_std": float(np.std(centroid)),
        "ac_bandwidth_mean": float(np.mean(bandwidth)),
        "ac_bandwidth_std": float(np.std(bandwidth)),
        "ac_rolloff_mean": float(np.mean(rolloff)),
        "ac_flatness_mean": float(np.mean(flatness)),
        "ac_harmonic_energy_ratio": float(harm_ratio),
        "ac_f0_median": f0_median,
        "ac_f0_iqr": f0_iqr,
    }
    for idx in range(config.N_MFCC):
        features[f"ac_mfcc_{idx + 1}_mean"] = float(mfcc_means[idx])
    for idx in range(config.N_MFCC):
        features[f"ac_mfcc_{idx + 1}_std"] = float(mfcc_stds[idx])

    seq_mean = np.mean(mfcc, axis=1, keepdims=True)
    seq_std = np.std(mfcc, axis=1, keepdims=True)
    mfcc_znorm = ((mfcc - seq_mean) / (seq_std + 1e-8)).astype(np.float32)

    if mfcc_znorm.shape[0] != config.N_MFCC or mfcc_znorm.shape[1] < 1:
        raise ValueError(f"Invalid MFCC sequence shape {mfcc_znorm.shape} for {audio_path}")
    if not np.all(np.isfinite(mfcc_znorm)):
        raise ValueError(f"Non-finite MFCC sequence values for {audio_path}")

    return features, mfcc_znorm, short_guard


async def synthesize_tts_to_path(
    text: str,
    out_path: Path,
    max_retries: int = 3,
    base_backoff: float = 0.8,
) -> Path:
    """Synthesize a single word via edge-tts and write atomically to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(".mp3.part")
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=config.TTS_VOICE,
                rate=config.TTS_RATE,
                pitch=config.TTS_PITCH,
            )
            await communicate.save(str(part_path))
            if not part_path.exists() or part_path.stat().st_size == 0:
                raise RuntimeError(f"Empty TTS output for '{text}'")
            os.replace(part_path, out_path)
            return out_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
        if attempt + 1 < max_retries:
            await asyncio.sleep(base_backoff * (2**attempt) + random.uniform(0.0, 0.3))

    raise RuntimeError(f"Failed TTS synthesis for '{text}': {last_error}")


def render_spectrogram_png(audio_path: Path, out_path: Path, title: str | None = None) -> Path:
    """Render a clean Mel-spectrogram + spectral centroid PNG with thread-safe Agg lock."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_raw, sr = librosa.load(str(audio_path), sr=config.SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y_raw, top_db=config.TRIM_TOP_DB)
    if len(y) == 0:
        y = y_raw

    short_guard = len(y) < 2048
    n_fft = min(2048, len(y)) if short_guard else 2048
    hop_length = min(512, max(1, n_fft // 4)) if short_guard else 512

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=64, n_fft=n_fft, hop_length=hop_length, fmax=sr / 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    cent_times = librosa.times_like(centroid, sr=sr, hop_length=hop_length)

    part_path = out_path.with_name(f"{out_path.stem}.part.png")
    with _PLOT_LOCK:
        fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=150)
        fig.patch.set_facecolor("#FFFDF8")
        img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmax=sr / 2,
            ax=ax,
            cmap="magma",
        )
        ax.plot(cent_times, centroid, color="#2DD4F7", linewidth=2.0, label="Spectral Centroid (Hz)")
        ax.set_xlabel("Trimmed Time (s)", fontsize=9, color="#1F242D")
        ax.set_ylabel("Frequency (Hz)", fontsize=9, color="#1F242D")
        if title:
            ax.set_title(title, fontsize=10, fontweight="bold", color="#1F242D", pad=6)
        ax.tick_params(colors="#1F242D", labelsize=8)
        ax.legend(loc="upper right", frameon=True, facecolor="#14181F", labelcolor="white", framealpha=0.82, fontsize=8)
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
        cbar.ax.tick_params(labelsize=7.5, colors="#1F242D")
        fig.tight_layout()
        fig.savefig(part_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

    os.replace(part_path, out_path)
    return out_path
