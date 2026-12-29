"""Name -> broad IPA segments for en/ja/fr/de/ko, and language-neutral phonological features.

Transcriptions are broad (phonemic), so that one feature schema can be applied to every language:
  en  curated canonical ARPAbet (step 02b), mapped to IPA
  ja  katakana -> IPA rules
  ko  Hangul decomposition + standard coda / sandhi rules (lenis stops are phonemically voiceless)
  fr, de  espeak-ng, with manual overrides where it applies English reading rules
Stress and tone are ignored because they are not comparable across these languages.
"""

from __future__ import annotations

import ctypes
import re

# ---------------------------------------------------------------- segment inventory
VOICED_STOPS = frozenset("b d ɡ".split())
VOICELESS_STOPS = frozenset("p t k pʰ tʰ kʰ p͈ t͈ k͈".split())
VOICED_OBSTRUENTS = VOICED_STOPS | frozenset("v ð z ʒ dʒ dʑ".split())
VOICELESS_OBSTRUENTS = VOICELESS_STOPS | frozenset(
    "f ɸ θ s s͈ ʃ ɕ ç x ts tʃ tɕ tɕʰ t͈ɕ".split()
)
SIBILANTS = frozenset("s s͈ z ʃ ʒ ɕ ts tʃ dʒ tɕ dʑ tɕʰ t͈ɕ".split())
# Every rhotic is treated as a sonorant, including French/German ʁ, which patterns as a liquid.
ASPIRATED = frozenset("pʰ tʰ kʰ tɕʰ".split())
TENSE = frozenset("p͈ t͈ k͈ s͈ t͈ɕ".split())
SONORANTS = frozenset("m n ŋ ɴ l ɹ ʁ ɾ w ɥ j".split())
GLOTTAL = frozenset({"h"})
CONSONANTS = VOICED_OBSTRUENTS | VOICELESS_OBSTRUENTS | SONORANTS | GLOTTAL

FRONT_VOWELS = frozenset("i ɪ y ʏ e ɛ ø œ ɛ̃ œ̃ eɪ".split())
BACK_VOWELS = frozenset("u ʊ o ɔ ɔ̃ ɯ oʊ ɔɪ ɔø".split())
LOW_VOWELS = frozenset("a ɑ æ ɑ̃ aɪ aʊ".split())
CENTRAL_VOWELS = frozenset("ə ʌ ɐ ɝ ɚ".split())
HIGH_VOWELS = frozenset("i ɪ y ʏ u ʊ ɯ".split())
VOWELS = FRONT_VOWELS | BACK_VOWELS | LOW_VOWELS | CENTRAL_VOWELS

_LONG = "ː"
_SEGMENT_RE = re.compile(
    "(?:" + "|".join(sorted(map(re.escape, CONSONANTS | VOWELS), key=len, reverse=True)) + ")" + _LONG + "?"
)


def segment_ipa(ipa: str) -> list[str]:
    """Split an IPA string into segments (longest match); raise on any unknown symbol."""
    segments: list[str] = []
    pos = 0
    while pos < len(ipa):
        match = _SEGMENT_RE.match(ipa, pos)
        if match is None:
            raise ValueError(f"Unknown IPA symbol {ipa[pos]!r} (U+{ord(ipa[pos]):04X}) in {ipa!r}")
        segments.append(match.group())
        pos = match.end()
    if not segments:
        raise ValueError("Empty IPA string")
    return segments


# ---------------------------------------------------------------- English (ARPAbet)
_ARPABET = dict(
    zip(
        "P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y "
        "AA AE AO AW AY EH EY IH IY OW OY UH UW".split(),
        "p b t d k ɡ tʃ dʒ f v θ ð s z ʃ ʒ h m n ŋ l ɹ w j "
        "ɑ æ ɔ aʊ aɪ ɛ eɪ ɪ i oʊ ɔɪ ʊ u".split(),
    )
)


def arpabet_to_segments(arpabet: str) -> list[str]:
    out = []
    for token in arpabet.split():
        base, stressed = token.rstrip("012"), token[-1] in "12"
        if base == "AH":
            out.append("ʌ" if stressed else "ə")
        elif base == "ER":
            out.append("ɝ" if stressed else "ɚ")
        else:
            out.append(_ARPABET[base])
    return out


# ---------------------------------------------------------------- Japanese (katakana)
def _build_kana() -> dict[str, tuple[str, ...]]:
    table: dict[str, tuple[str, ...]] = {}
    rows = {
        "": "アイウエオ", "k": "カキクケコ", "ɡ": "ガギグゲゴ", "s": "サシスセソ", "z": "ザジズゼゾ",
        "t": "タチツテト", "d": "ダヂヅデド", "n": "ナニヌネノ", "h": "ハヒフヘホ", "b": "バビブベボ",
        "p": "パピプペポ", "m": "マミムメモ", "ɾ": "ラリルレロ",
    }
    special = {"シ": "ɕ", "ジ": "dʑ", "チ": "tɕ", "ツ": "ts", "ヂ": "dʑ", "ヅ": "z", "フ": "ɸ"}
    for onset, kana in rows.items():
        for char, vowel in zip(kana, "aiɯeo"):
            cons = special.get(char, onset)
            table[char] = (cons, vowel) if cons else (vowel,)
    table.update({"ヤ": ("j", "a"), "ユ": ("j", "ɯ"), "ヨ": ("j", "o"), "ワ": ("w", "a"), "ヲ": ("o",), "ヴ": ("b", "ɯ")})
    # Palatalised syllables: the alveolo-palatals absorb the glide, others keep it as /j/.
    for char, (cons, *_rest) in [(c, v) for c, v in table.items() if len(v) == 2 and v[1] == "i"]:
        for small, vowel in zip("ャュョ", "aɯo"):
            table[char + small] = (cons, vowel) if cons in ("ɕ", "dʑ", "tɕ") else (cons, "j", vowel)
    # Loanword syllables with small vowels.
    for base, cons, vowels in (("フ", "ɸ", "ァィェォ"), ("ヴ", "b", "ァィェォ"), ("ツ", "ts", "ァィェォ"), ("ウ", "w", "ィェォ")):
        for small in vowels:
            table[base + small] = (cons, dict(zip("ァィェォ", "aieo"))[small])
    table.update({"ティ": ("t", "i"), "ディ": ("d", "i"), "トゥ": ("t", "ɯ"), "ドゥ": ("d", "ɯ"), "フュ": ("ɸ", "j", "ɯ"),
                  "シェ": ("ɕ", "e"), "ジェ": ("dʑ", "e"), "チェ": ("tɕ", "e")})
    return table


_KANA = _build_kana()
_SMALL_VOWELS = dict(zip("ァィゥェォ", "aiɯeo"))


def katakana_to_segments(name: str) -> list[str]:
    out: list[str] = []
    geminate = False
    pos = 0
    while pos < len(name):
        char = name[pos]
        if char == "ッ":
            geminate = True
            pos += 1
            continue
        if char == "ン":
            out.append("ɴ")
            pos += 1
            continue
        previous = out[-1] if out else ""
        # Length: ー, small vowel echoing the previous one (ビィ), or ウ after o/ɯ (ソウ, チュウ).
        next_is_small = pos + 1 < len(name) and name[pos + 1] in "ァィェォ"
        if not geminate and (
            char == "ー"
            or _SMALL_VOWELS.get(char, "-") == previous
            or (char == "ウ" and previous in ("o", "ɯ") and not next_is_small)
        ):
            if char == "ー" and previous.endswith(_LONG):  # メェー: already long
                pos += 1
                continue
            if previous not in VOWELS:
                raise ValueError(f"Length mark without a short vowel in {name!r}")
            out[-1] += _LONG
            pos += 1
            continue
        chunk = name[pos : pos + 2] if name[pos : pos + 2] in _KANA else char
        segments = list(_KANA[chunk])
        if geminate:
            if segments[0] in CONSONANTS:  # ウッウ: a glottal break between vowels, nothing to lengthen
                segments[0] += _LONG
            geminate = False
        out.extend(segments)
        pos += len(chunk)
    if geminate:
        raise ValueError(f"Word-final geminate in {name!r}")
    return out


# ---------------------------------------------------------------- Korean (Hangul)
_KO_ONSETS = "k k͈ n t t͈ ɾ m p p͈ s s͈ - tɕ t͈ɕ tɕʰ kʰ tʰ pʰ h".split()
_KO_VOWELS = [segment_ipa(v) for v in "a ɛ ja jɛ ʌ e jʌ je o wa wɛ we jo u wʌ we wi ju ɯ ɯi i".split()]
_KO_CODAS = ["", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"]
# coda jamo -> (neutralised coda, onset it becomes before a vowel). Clusters do not occur in the data.
_KO_CODA_VALUES = {
    "ㄱ": ("k", "k"), "ㄲ": ("k", "k͈"), "ㅋ": ("k", "kʰ"), "ㄴ": ("n", "n"), "ㄷ": ("t", "t"), "ㅌ": ("t", "tʰ"),
    "ㅅ": ("t", "s"), "ㅆ": ("t", "s͈"), "ㅈ": ("t", "tɕ"), "ㅊ": ("t", "tɕʰ"), "ㄹ": ("l", "ɾ"), "ㅁ": ("m", "m"),
    "ㅂ": ("p", "p"), "ㅍ": ("p", "pʰ"), "ㅇ": ("ŋ", None),
}
_KO_NASALISED = {"k": "ŋ", "t": "n", "p": "m"}
_KO_TENSED = {"k": "k͈", "t": "t͈", "p": "p͈", "s": "s͈", "tɕ": "t͈ɕ"}


def hangul_to_segments(name: str) -> list[str]:
    syllables = []
    for char in name:
        code = ord(char) - 0xAC00
        if not 0 <= code < 11172:
            raise ValueError(f"Non-Hangul character {char!r} in {name!r}")
        coda_jamo = _KO_CODAS[code % 28]
        syllables.append([_KO_ONSETS[code // 588], _KO_VOWELS[code % 588 // 28], coda_jamo])

    codas: list[str] = []
    for idx, (_, _, jamo) in enumerate(syllables):
        if not jamo:
            codas.append("")
            continue
        coda, liaison = _KO_CODA_VALUES[jamo]
        if idx + 1 < len(syllables):
            nxt = syllables[idx + 1]
            if nxt[0] == "-" and liaison:  # resyllabification
                nxt[0], coda = liaison, ""
            elif coda in _KO_NASALISED:
                if nxt[0] in ("n", "m"):
                    coda = _KO_NASALISED[coda]
                elif nxt[0] == "ɾ":
                    coda, nxt[0] = _KO_NASALISED[coda], "n"
                elif nxt[0] == "h":
                    coda, nxt[0] = "", coda + "ʰ"
                else:
                    nxt[0] = _KO_TENSED.get(nxt[0], nxt[0])
            elif (coda, nxt[0]) in (("l", "ɾ"), ("n", "ɾ"), ("l", "n")):
                coda, nxt[0] = "l", "l"
            elif coda in ("m", "ŋ") and nxt[0] == "ɾ":
                nxt[0] = "n"
        codas.append(coda)

    out: list[str] = []
    for (onset, vowel, _), coda in zip(syllables, codas):
        glide_absorbed = onset in ("tɕ", "t͈ɕ", "tɕʰ") and vowel[0] == "j"  # 츄 = tɕʰu
        out += [] if onset == "-" else [onset]
        out += vowel[1:] if glide_absorbed else vowel
        out += [coda] if coda else []
    return out


# ---------------------------------------------------------------- French / German (espeak-ng)
_ESPEAK_NORMALISE = {
    "de": [("ʊɐ", "ʊʁ"), ("ɾ", "ʁ"), ("r", "ʁ"), ("ɜ", "ɐ")],
    "fr": [("ɲ", "nj"), ("ː", "")],
}


class Espeak:
    """Minimal ctypes wrapper around the espeak-ng library bundled in `espeakng-loader`."""

    def __init__(self) -> None:
        import espeakng_loader

        self._lib = ctypes.CDLL(str(espeakng_loader.get_library_path()))
        self._lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        self._lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        self._lib.espeak_Info.restype = ctypes.c_char_p
        data_dir = str(espeakng_loader.get_data_path()).encode()
        if self._lib.espeak_Initialize(2, 0, data_dir, 0) <= 0:  # 2 = AUDIO_OUTPUT_SYNCHRONOUS
            raise RuntimeError("espeak-ng failed to initialise")
        self.version = self._lib.espeak_Info(None).decode()

    def transcribe(self, name: str, language: str) -> str:
        """Return normalised IPA; raise if espeak switched to another language's rules."""
        if self._lib.espeak_SetVoiceByName(language.encode()) != 0:
            raise RuntimeError(f"espeak-ng voice not found: {language}")
        text = name.replace("-", " ").lower() if "-" in name else name
        if language == "de":  # Pokémon names spell /ʃ/ as "sh", which espeak-de reads as s+h
            text = re.sub(r"sh", "sch", re.sub(r"Sh", "Sch", text))
        buffer = ctypes.c_char_p(text.encode("utf-8"))
        ipa = self._lib.espeak_TextToPhonemes(ctypes.byref(buffer), 1, 0x02).decode("utf-8")
        if "(" in ipa:
            raise ValueError(f"espeak-ng used foreign reading rules for {name!r}: {ipa}")
        ipa = re.sub(r"[ˈˌ\s_\-‿]", "", ipa)
        for old, new in _ESPEAK_NORMALISE[language]:
            ipa = ipa.replace(old, new)
        return ipa


# ---------------------------------------------------------------- features
def extract_features(segments: list[str]) -> dict[str, float | int]:
    """Compute the language-neutral feature schema (config.ML_FEATURE_COLS)."""
    bases = [s.removesuffix(_LONG) for s in segments]
    consonants = [b for b in bases if b in CONSONANTS]
    vowels = [b for b in bases if b in VOWELS]
    if len(consonants) + len(vowels) != len(bases):
        raise ValueError(f"Unclassified segment in {segments}")

    def share(items: list[str], group: frozenset[str]) -> float:
        return sum(b in group for b in items) / len(items) if items else 0.0

    return {
        "ml_n_segments": len(bases),
        "ml_n_syllables": len(vowels),
        "ml_n_consonants": len(consonants),
        "ml_n_long": sum(s.endswith(_LONG) for s in segments),
        "ml_prop_voiced_obstruents": share(consonants, VOICED_OBSTRUENTS),
        "ml_prop_voiceless_obstruents": share(consonants, VOICELESS_OBSTRUENTS),
        "ml_prop_voiced_stops": share(consonants, VOICED_STOPS),
        "ml_prop_voiceless_stops": share(consonants, VOICELESS_STOPS),
        "ml_prop_sibilants": share(consonants, SIBILANTS),
        "ml_prop_sonorants": share(consonants, SONORANTS),
        "ml_prop_high_vowels": share(vowels, HIGH_VOWELS),
        "ml_prop_front_vowels": share(vowels, FRONT_VOWELS),
        "ml_prop_back_vowels": share(vowels, BACK_VOWELS),
        "ml_prop_low_vowels": share(vowels, LOW_VOWELS),
        "ml_init_voiced_obstruent": int(bases[0] in VOICED_OBSTRUENTS),
        "ml_init_voiceless_obstruent": int(bases[0] in VOICELESS_OBSTRUENTS),
        "ml_init_sonorant": int(bases[0] in SONORANTS),
        # Contrastive in Korean only; zero elsewhere, so kept outside the shared schema.
        "ml_prop_aspirated": share(consonants, ASPIRATED),
        "ml_prop_tense": share(consonants, TENSE),
        "ml_init_aspirated": int(bases[0] in ASPIRATED),
        "ml_init_tense": int(bases[0] in TENSE),
    }
