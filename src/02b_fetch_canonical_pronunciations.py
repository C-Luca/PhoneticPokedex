"""Step 02b: Fetch, verify, normalize, and audit canonical General American IPA pronunciations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from feature_utils import (
    ensure_nltk_resources,
    extract_ipa_features,
    extract_symbolic_features_from_arpabet,
    ipa_to_arpabet,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

POKEMONLP_API = "https://pokemonlp.fandom.com/api.php"
BULBAPEDIA_API = "https://bulbapedia.bulbagarden.net/w/api.php"
REQUEST_HEADERS = {
    "User-Agent": "PhoneticPokedexResearchBot/1.0 (academic computational linguistics project)"
}

GEN_ROMAN_ORDER: dict[str, int] = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
}

ICONIC_AUDIT_NAMES: list[str] = [
    "Charizard",
    "Scyther",
    "Pikachu",
    "Pichu",
    "Snorlax",
    "Golem",
    "Wailord",
]


def fetch_mediawiki_parse(
    api_url: str,
    page: str,
    prop: str,
    cache_path: Path,
    refresh: bool = False,
) -> dict:
    """Query MediaWiki action=parse API with transparent raw JSON disk caching."""
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    resp = requests.get(
        api_url,
        params={"action": "parse", "page": page, "prop": prop, "format": "json"},
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if "parse" not in data:
        raise RuntimeError(f"Unexpected MediaWiki API response for {page!r}: {str(data)[:400]}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def normalize_ipa_cell(raw_cell: str) -> str | None:
    """Extract and normalize the first canonical slash-delimited General American IPA string."""
    txt = re.sub(r"\[[^\]]*\]", "", str(raw_cell)).strip()
    if not txt:
        return None

    # Extract first complete /.../ transcription if present
    m_full = re.search(r"/([^/]+)/", txt)
    if m_full:
        core = m_full.group(1).strip()
    else:
        # Handle missing leading or trailing slash (e.g. 'ˈmæstʃɪf' or 'ˈpɛtʃəɹʌnt/')
        first_token = re.split(r"[,;\n]", txt)[0].strip()
        core = first_token.strip("/").strip()
        # Strip trailing editorial annotations if any whitespace separates words
        if " " in core:
            core = core.split()[0]

    if not core:
        return None

    # Normalize combining vertical line below used in place of secondary stress mark
    if core.startswith("\u0329"):
        core = "\u02cc" + core[1:]
    core = core.replace("\u0329", "")

    return f"/{core}/"


def discover_pokemonlp_subpages(refresh: bool = False) -> list[tuple[str, str]]:
    """Query Pokémon Pronunciation Guide index page to discover Generation I–IX subpages."""
    index_cache = config.DATA_RAW_PRONUNCIATIONS_DIR / "pokemonlp_index.json"
    data = fetch_mediawiki_parse(
        POKEMONLP_API,
        "Pokémon_Pronunciation_Guide",
        "links",
        index_cache,
        refresh=refresh,
    )
    links = [link.get("*", "") for link in data["parse"].get("links", [])]
    gen_pages: list[tuple[int, str, str]] = []
    for title in links:
        m = re.match(r"^Pokémon Pronunciation Guide/Generation ([IVX]+)$", title)
        if m and m.group(1) in GEN_ROMAN_ORDER:
            roman = m.group(1)
            gen_pages.append((GEN_ROMAN_ORDER[roman], roman, title))
    gen_pages.sort(key=lambda item: item[0])
    assert len(gen_pages) == 9, f"Expected 9 generation subpages, found: {gen_pages}"
    return [(roman, title) for _, roman, title in gen_pages]


def parse_pokemonlp_subpage(html: str) -> dict[int, tuple[str, str]]:
    """Parse rendered HTML pronunciation table from a Pokémon LP Wiki generation subpage."""
    soup = BeautifulSoup(html, "html.parser")
    entries: dict[int, tuple[str, str]] = {}

    for tr in soup.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 5:
            continue
        # Remove reference footnotes before reading text
        for cell in cells:
            for sup in cell.find_all("sup"):
                sup.decompose()
        texts = [c.get_text(" ", strip=True) for c in cells]
        dex_match = re.match(r"^#?0*(\d{1,4})$", texts[1])
        if not dex_match:
            continue
        sid = int(dex_match.group(1))
        wiki_name = texts[2].strip()
        ipa_norm = normalize_ipa_cell(texts[-1])
        if sid not in entries and ipa_norm:
            entries[sid] = (wiki_name, ipa_norm)

    return entries


def parse_bulbapedia_page(html: str) -> dict[int, tuple[str, str]]:
    """Parse rendered HTML pronunciation table from Bulbapedia User:SnorlaxMonster/Pronunciation."""
    soup = BeautifulSoup(html, "html.parser")
    entries: dict[int, tuple[str, str]] = {}

    for tr in soup.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 5:
            continue
        for cell in cells:
            for sup in cell.find_all("sup"):
                sup.decompose()
        texts = [c.get_text(" ", strip=True) for c in cells]
        dex_match = re.match(r"^#?0*(\d{1,4})$", texts[0])
        if not dex_match:
            continue
        sid = int(dex_match.group(1))
        wiki_name = texts[2].strip()
        ipa_cell = texts[-1].strip()
        if "/" not in ipa_cell:
            continue
        ipa_norm = normalize_ipa_cell(ipa_cell)
        if sid not in entries and ipa_norm:
            entries[sid] = (wiki_name, ipa_norm)

    return entries


def load_baseline_g2p_arpabet() -> dict[int, str]:
    """Load baseline g2p_en ARPAbet transcriptions for exact before/after diff auditing."""
    candidate_paths = [
        config.BACKUP_G2P_METRICS_DIR / "features_all_g2p_baseline.csv",
        config.DATA_PROCESSED_DIR / "features_all.csv",
    ]
    for path in candidate_paths:
        if path.exists():
            df = pd.read_csv(path, encoding="utf-8")
            col = "ipa_phonemes_raw" if "ipa_phonemes_raw" in df.columns else None
            if col is not None:
                return {int(r.species_id): str(getattr(r, col)) for r in df.itertuples(index=False)}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and audit canonical Pokémon IPA pronunciations.")
    parser.add_argument("--refresh", action="store_true", help="Re-download API payloads instead of using cache.")
    args = parser.parse_args()

    config.set_global_seed()
    config.ensure_directories()

    clean_df = (
        pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv", encoding="utf-8")
        .sort_values("species_id")
        .reset_index(drop=True)
    )

    # 1. Fetch & parse primary source (Pokémon Let's Play Wiki Gen I–IX)
    print("Discovering Pokémon Let's Play Wiki Generation I–IX pronunciation pages...")
    subpages = discover_pokemonlp_subpages(refresh=args.refresh)
    plp_map: dict[int, tuple[str, str]] = {}
    for roman, page_title in subpages:
        cache_path = config.DATA_RAW_PRONUNCIATIONS_DIR / f"pokemonlp_gen_{roman}.json"
        payload = fetch_mediawiki_parse(
            POKEMONLP_API,
            page_title,
            "text",
            cache_path,
            refresh=args.refresh,
        )
        parsed = parse_pokemonlp_subpage(payload["parse"]["text"]["*"])
        plp_map.update(parsed)
        print(f"  Gen {roman:4s}: parsed {len(parsed):3d} entries")

    # 2. Fetch & parse secondary source (Bulbapedia SnorlaxMonster/Pronunciation)
    print("Fetching Bulbapedia fallback/cross-check page...")
    bulba_cache = config.DATA_RAW_PRONUNCIATIONS_DIR / "bulbapedia_snorlaxmonster.json"
    bulba_payload = fetch_mediawiki_parse(
        BULBAPEDIA_API,
        "User:SnorlaxMonster/Pronunciation",
        "text",
        bulba_cache,
        refresh=args.refresh,
    )
    bulba_map = parse_bulbapedia_page(bulba_payload["parse"]["text"]["*"])
    print(f"  Bulbapedia parsed entries: {len(bulba_map)}")

    # 3. Load verified manual stress overrides (if present)
    manual_overrides: dict[int, tuple[str, str]] = {}
    if config.MANUAL_IPA_OVERRIDES_PATH.exists():
        raw_ov = json.loads(config.MANUAL_IPA_OVERRIDES_PATH.read_text(encoding="utf-8"))
        for sid_str, info in raw_ov.items():
            manual_overrides[int(sid_str)] = (str(info["name"]), str(info["canonical_ipa"]))

    # 4. Resolve canonical IPA + ARPAbet for all 982 clean species
    g2p_model = None
    rows: list[dict] = []
    source_counts: Counter[str] = Counter()
    name_mismatches: list[dict] = []
    bulba_crosscheck_count = 0

    for row in clean_df.itertuples(index=False):
        sid = int(row.species_id)
        name = str(row.name)

        if sid in plp_map and plp_map[sid][0].lower() != name.lower():
            name_mismatches.append({"source": "pokemonlp_wiki", "species_id": sid, "expected": name, "wiki": plp_map[sid][0]})
        if sid in bulba_map:
            bulba_crosscheck_count += 1
            if bulba_map[sid][0].lower() != name.lower():
                name_mismatches.append({"source": "bulbapedia_crosscheck", "species_id": sid, "expected": name, "wiki": bulba_map[sid][0]})

        if sid in manual_overrides:
            ov_name, ipa_str = manual_overrides[sid]
            assert ov_name.lower() == name.lower(), f"Override name mismatch for #{sid}: {ov_name} vs {name}"
            source = "manual_verified"
            tokens = ipa_to_arpabet(ipa_str)
        elif sid in plp_map and (
            "\u02c8" in plp_map[sid][1]
            or sid not in bulba_map
            or bulba_map[sid][0].lower() != name.lower()
            or "\u02c8" not in bulba_map[sid][1]
        ):
            assert plp_map[sid][0].lower() == name.lower(), (
                f"Primary pokemonlp name mismatch for #{sid}: {plp_map[sid][0]} vs {name}"
            )
            _, ipa_str = plp_map[sid]
            source = "pokemonlp_wiki"
            tokens = ipa_to_arpabet(ipa_str)
        elif sid in bulba_map and bulba_map[sid][0].lower() == name.lower():
            _, ipa_str = bulba_map[sid]
            source = "bulbapedia"
            tokens = ipa_to_arpabet(ipa_str)
        else:
            if g2p_model is None:
                ensure_nltk_resources()
                from g2p_en import G2p

                g2p_model = G2p()
            fb = extract_ipa_features(name, g2p_model)
            ipa_str = str(fb["ipa_transcription"])
            tokens = str(fb["arpabet_transcription"]).split()
            source = "g2p_fallback"

        # Validate symbolic features & lexical stress on every single species
        sym_feats = extract_symbolic_features_from_arpabet(tokens)
        assert sym_feats["ipa_n_vowels"] >= 1, f"Zero vowels for #{sid} {name}: {ipa_str}"
        assert sym_feats["ipa_n_stressed_syllables"] >= 1, f"Zero stressed syllables for #{sid} {name}: {ipa_str}"

        arpabet_str = " ".join(tokens)
        source_counts[source] += 1
        rows.append(
            {
                "species_id": sid,
                "name": name,
                "canonical_ipa": ipa_str,
                "canonical_arpabet": arpabet_str,
                "pronunciation_source": source,
            }
        )

    primary_mismatches = [m for m in name_mismatches if m["source"] == "pokemonlp_wiki"]
    assert not primary_mismatches, f"Primary source name mismatch(es): {primary_mismatches}"

    out_df = pd.DataFrame(rows).sort_values("species_id").reset_index(drop=True)
    out_df.to_csv(config.CANONICAL_PRONUNCIATIONS_CSV, index=False, encoding="utf-8")
    print(f"\nSaved {config.CANONICAL_PRONUNCIATIONS_CSV} ({len(out_df)} rows)")

    # 5. Diff Audit against old g2p_en baseline
    baseline_g2p = load_baseline_g2p_arpabet()
    if len(baseline_g2p) < len(out_df):
        ensure_nltk_resources()
        from g2p_en import G2p

        fb_g2p = G2p()
        for r in out_df.itertuples(index=False):
            if int(r.species_id) not in baseline_g2p:
                baseline_g2p[int(r.species_id)] = str(extract_ipa_features(r.name, fb_g2p)["arpabet_transcription"])

    exact_matches = 0
    stress_insensitive_matches = 0
    corrected_records: list[dict] = []
    iconic_checks: list[dict] = []

    for r in out_df.itertuples(index=False):
        sid = int(r.species_id)
        old_arpa = baseline_g2p[sid]
        new_arpa = str(r.canonical_arpabet)
        old_base = " ".join(tok.rstrip("012") for tok in old_arpa.split())
        new_base = " ".join(tok.rstrip("012") for tok in new_arpa.split())

        is_exact = old_arpa == new_arpa
        is_base_match = old_base == new_base
        if is_exact:
            exact_matches += 1
        if is_base_match:
            stress_insensitive_matches += 1
        else:
            corrected_records.append(
                {
                    "species_id": sid,
                    "name": str(r.name),
                    "old_g2p_arpabet": old_arpa,
                    "canonical_ipa": str(r.canonical_ipa),
                    "canonical_arpabet": new_arpa,
                    "pronunciation_source": str(r.pronunciation_source),
                    "phoneme_delta": abs(len(old_arpa.split()) - len(new_arpa.split())),
                }
            )

        if str(r.name) in ICONIC_AUDIT_NAMES:
            iconic_checks.append(
                {
                    "species_id": sid,
                    "name": str(r.name),
                    "old_g2p_arpabet": old_arpa,
                    "canonical_ipa": str(r.canonical_ipa),
                    "canonical_arpabet": new_arpa,
                    "pronunciation_source": str(r.pronunciation_source),
                    "exact_match": is_exact,
                    "phonemes_changed": not is_base_match,
                }
            )

    total_n = len(out_df)
    curated_n = total_n - source_counts.get("g2p_fallback", 0)
    corrected_exact_n = total_n - exact_matches

    # Order illustrative corrections prioritizing iconic / large-delta corrections
    illustrative = sorted(
        corrected_records,
        key=lambda x: (x["name"] in ICONIC_AUDIT_NAMES, x["phoneme_delta"], -x["species_id"]),
        reverse=True,
    )[:25]

    audit_payload = {
        "total_species": total_n,
        "curated_coverage_count": curated_n,
        "curated_coverage_pct": round(100.0 * curated_n / total_n, 2),
        "source_counts": dict(source_counts),
        "source_percentages": {k: round(100.0 * v / total_n, 2) for k, v in source_counts.items()},
        "bulbapedia_crosscheck_count": bulba_crosscheck_count,
        "name_mismatches": name_mismatches,
        "exact_match_count": exact_matches,
        "exact_match_rate_pct": round(100.0 * exact_matches / total_n, 2),
        "stress_insensitive_match_count": stress_insensitive_matches,
        "stress_insensitive_match_rate_pct": round(100.0 * stress_insensitive_matches / total_n, 2),
        "corrected_exact_count": corrected_exact_n,
        "corrected_exact_pct": round(100.0 * corrected_exact_n / total_n, 2),
        "corrected_phonemic_count": len(corrected_records),
        "corrected_phonemic_pct": round(100.0 * len(corrected_records) / total_n, 2),
        "iconic_checks": iconic_checks,
        "illustrative_corrections": illustrative,
    }
    config.PRONUNCIATION_AUDIT_JSON.write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved audit report: {config.PRONUNCIATION_AUDIT_JSON}")
    print(f"Curated coverage: {curated_n}/{total_n} ({audit_payload['curated_coverage_pct']:.2f}%) | Sources: {dict(source_counts)}")
    print(
        f"g2p_en comparison: exact match={exact_matches}/{total_n} ({audit_payload['exact_match_rate_pct']:.2f}%), "
        f"stress-insensitive match={stress_insensitive_matches}/{total_n} ({audit_payload['stress_insensitive_match_rate_pct']:.2f}%), "
        f"corrected={corrected_exact_n} ({audit_payload['corrected_exact_pct']:.2f}%)"
    )
    print("\nIconic Pokémon checks:")
    for item in iconic_checks:
        print(
            f"  #{item['species_id']:04d} {item['name']:10s} | {item['canonical_ipa']:18s} | "
            f"NEW: {item['canonical_arpabet']:24s} | OLD: {item['old_g2p_arpabet']}"
        )


if __name__ == "__main__":
    main()
