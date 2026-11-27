"""Step 01: Fetch PokéAPI CSVs, clean canonical names, compute traits, and define tasks."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

ALPHABETIC_NAME_RE = re.compile(r"^[A-Za-z]+$")


def download_raw_csvs(force: bool = False) -> list[str]:
    """Download the 6 PokéAPI CSV files to data/raw/ if absent or forced."""
    downloaded: list[str] = []
    for filename in config.POKEAPI_CSV_FILES:
        dest = config.DATA_RAW_DIR / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            continue
        url = f"{config.POKEAPI_CSV_BASE_URL}{filename}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        dest.write_bytes(response.content)
        downloaded.append(filename)
    return downloaded


def compute_evolution_stages(species_df: pd.DataFrame) -> dict[int, int]:
    """Traverse evolves_from_species_id on the full species graph to compute stage (0, 1, 2)."""
    parent_map: dict[int, int | None] = {}
    for row in species_df[["id", "evolves_from_species_id"]].itertuples(index=False):
        sid = int(row.id)
        parent = None if pd.isna(row.evolves_from_species_id) else int(row.evolves_from_species_id)
        parent_map[sid] = parent

    stage_map: dict[int, int] = {}
    for sid in parent_map:
        stage = 0
        current = sid
        visited = {sid}
        while parent_map.get(current) is not None:
            parent_id = parent_map[current]
            assert parent_id is not None
            if parent_id in visited:
                raise ValueError(f"Cycle detected in evolution graph at species_id={sid}")
            visited.add(parent_id)
            current = parent_id
            stage += 1
        stage_map[sid] = stage
    return stage_map


def classify_drop_reasons(name: str) -> list[str]:
    """Classify why a Pokémon name failed the strict alphabetic regex ^[A-Za-z]+$."""
    reasons: list[str] = []
    if re.search(r"\s", name):
        reasons.append("whitespace")
    if "-" in name:
        reasons.append("hyphen")
    if re.search(r"['’.:]", name):
        reasons.append("apostrophe_or_punctuation")
    if re.search(r"[0-9]", name):
        reasons.append("digit")
    if re.search(r"[^A-Za-z0-9\s\-'’.:]", name):
        reasons.append("non_ascii_or_symbol")
    if not reasons and not ALPHABETIC_NAME_RE.match(name):
        reasons.append("other_non_alphabetic")
    return reasons


def prepare_dataset(force_download: bool = False) -> tuple[pd.DataFrame, dict]:
    """Run data ingestion, merging, filtering, and task target creation."""
    downloaded = download_raw_csvs(force=force_download)
    print(
        f"Raw CSVs ready ({len(downloaded)} freshly downloaded, "
        f"{len(config.POKEAPI_CSV_FILES) - len(downloaded)} cached)."
    )

    pokemon_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon.csv")
    species_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon_species.csv")
    stats_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon_stats.csv")
    poke_types_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon_types.csv")
    types_df = pd.read_csv(config.DATA_RAW_DIR / "types.csv")
    names_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon_species_names.csv")

    # 1. Compute full-graph evolution stages BEFORE dropping non-alphabetic species
    stage_map = compute_evolution_stages(species_df)
    species_df = species_df.copy()
    species_df["evolution_stage"] = species_df["id"].map(stage_map)
    if not species_df["evolution_stage"].isin([0, 1, 2]).all():
        unexpected = species_df[~species_df["evolution_stage"].isin([0, 1, 2])]["evolution_stage"].unique()
        raise ValueError(f"Unexpected evolution_stage values: {unexpected}")

    # 2. Default Pokémon forms only
    default_poke = pokemon_df.loc[pokemon_df["is_default"] == 1, ["id", "species_id", "height", "weight"]].copy()
    default_poke = default_poke.rename(columns={"id": "pokemon_id"})
    initial_count = int(len(default_poke))
    assert default_poke["species_id"].nunique() == initial_count, "Duplicate species_id in default pokemon"

    # 3. Canonical English species names
    en_names = names_df.loc[
        names_df["local_language_id"] == config.ENGLISH_LANGUAGE_ID,
        ["pokemon_species_id", "name"],
    ].rename(columns={"pokemon_species_id": "species_id"})
    assert en_names["species_id"].nunique() == len(en_names), "Duplicate English names per species"

    # 4. Aggregate base stats (total across 6 stats + speed)
    base_stats = stats_df[stats_df["stat_id"].isin(config.BASE_STAT_IDS)]
    bst_series = base_stats.groupby("pokemon_id")["base_stat"].sum().rename("base_stat_total")
    speed_series = (
        base_stats[base_stats["stat_id"] == config.SPEED_STAT_ID]
        .set_index("pokemon_id")["base_stat"]
        .rename("speed")
    )

    # 5. Primary type (slot == 1)
    primary_types = (
        poke_types_df[poke_types_df["slot"] == 1]
        .merge(types_df[["id", "identifier"]], left_on="type_id", right_on="id", how="left")
        [["pokemon_id", "identifier"]]
        .rename(columns={"identifier": "primary_type"})
    )

    # 6. Merge all tables
    merged = (
        default_poke
        .merge(
            species_df[["id", "evolution_chain_id", "evolves_from_species_id", "generation_id", "evolution_stage"]],
            left_on="species_id",
            right_on="id",
            how="inner",
        )
        .drop(columns=["id"])
        .merge(en_names, on="species_id", how="inner")
        .merge(bst_series, on="pokemon_id", how="left")
        .merge(speed_series, on="pokemon_id", how="left")
        .merge(primary_types, on="pokemon_id", how="left")
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    assert len(merged) == initial_count, f"Merge altered row count: {len(merged)} vs {initial_count}"

    # 7. Filter strictly to alphabetic English names ^[A-Za-z]+$
    is_clean = merged["name"].astype(str).str.match(ALPHABETIC_NAME_RE)
    dropped_df = merged[~is_clean].copy()
    clean_df = merged[is_clean].copy().reset_index(drop=True)

    reason_counts: Counter[str] = Counter()
    dropped_records: list[dict] = []
    for row in dropped_df[["species_id", "name"]].itertuples(index=False):
        reasons = classify_drop_reasons(str(row.name))
        for reason in reasons:
            reason_counts[reason] += 1
        dropped_records.append(
            {
                "species_id": int(row.species_id),
                "name": str(row.name),
                "reasons": reasons,
            }
        )

    retained_ids = set(clean_df["species_id"].astype(int))
    dropped_parent_records: list[dict] = []
    for row in clean_df[["species_id", "name", "evolution_stage", "evolves_from_species_id"]].itertuples(index=False):
        if pd.notna(row.evolves_from_species_id):
            parent_id = int(row.evolves_from_species_id)
            if parent_id not in retained_ids:
                dropped_parent_records.append(
                    {
                        "species_id": int(row.species_id),
                        "name": str(row.name),
                        "evolution_stage": int(row.evolution_stage),
                        "evolves_from_species_id": parent_id,
                    }
                )

    # 8. Derived traits & target definitions
    assert (clean_df["weight"] > 0).all(), "Found non-positive weights in clean dataset"
    clean_df["log10_weight"] = np.log10(clean_df["weight"].astype(float))
    assert np.all(np.isfinite(clean_df["log10_weight"])), "Non-finite log10_weight"

    clean_df["chain_size"] = clean_df.groupby("evolution_chain_id")["species_id"].transform("count")

    # Task 1: evolution (chain_size >= 2)
    clean_df["task_evolution"] = pd.Series(pd.NA, index=clean_df.index, dtype="Int64")
    multi_mask = clean_df["chain_size"] >= 2
    clean_df.loc[multi_mask & (clean_df["evolution_stage"] == 0), "task_evolution"] = 0
    clean_df.loc[multi_mask & (clean_df["evolution_stage"] >= 1), "task_evolution"] = 1

    # Task 2: weight_extreme (bottom 30% vs top 30%)
    q30 = float(clean_df["weight"].quantile(config.WEIGHT_LOW_Q))
    q70 = float(clean_df["weight"].quantile(config.WEIGHT_HIGH_Q))
    clean_df["task_weight_extreme"] = pd.Series(pd.NA, index=clean_df.index, dtype="Int64")
    clean_df.loc[clean_df["weight"] <= q30, "task_weight_extreme"] = 0
    clean_df.loc[clean_df["weight"] >= q70, "task_weight_extreme"] = 1

    # Clean integer formatting for nullable evolves_from_species_id
    clean_df["evolves_from_species_id"] = clean_df["evolves_from_species_id"].astype("Int64")

    output_cols = [
        "species_id",
        "name",
        "evolution_chain_id",
        "evolves_from_species_id",
        "generation_id",
        "height",
        "weight",
        "log10_weight",
        "base_stat_total",
        "speed",
        "primary_type",
        "evolution_stage",
        "chain_size",
        "task_evolution",
        "task_weight_extreme",
    ]
    clean_df = clean_df[output_cols].sort_values("species_id").reset_index(drop=True)

    # Validation assertions
    assert clean_df["species_id"].is_unique, "Duplicate species_id"
    assert clean_df["name"].is_unique, "Duplicate name"
    required_non_null = [
        "species_id",
        "name",
        "evolution_chain_id",
        "generation_id",
        "height",
        "weight",
        "log10_weight",
        "base_stat_total",
        "speed",
        "primary_type",
        "evolution_stage",
        "chain_size",
    ]
    null_counts = clean_df[required_non_null].isna().sum()
    assert (null_counts == 0).all(), f"Null values in core columns: {null_counts[null_counts > 0].to_dict()}"
    assert len(clean_df) > 900, f"Unexpectedly small clean dataset: {len(clean_df)}"

    # Audit log dictionary
    evo_subset = clean_df[clean_df["task_evolution"].notna()]
    wt_subset = clean_df[clean_df["task_weight_extreme"].notna()]

    audit_log = {
        "initial_default_species_count": initial_count,
        "dropped_count": int(len(dropped_df)),
        "dropped_reason_counts": dict(sorted(reason_counts.items())),
        "dropped_pokemon": dropped_records,
        "retained_with_dropped_parent": dropped_parent_records,
        "final_clean_count": int(len(clean_df)),
        "unique_evolution_chains_clean": int(clean_df["evolution_chain_id"].nunique()),
        "weight_unit_note": (
            "PokéAPI weight is in hectograms (10 = 1.0 kg); "
            "height is in decimeters (10 = 1.0 m)"
        ),
        "task_evolution": {
            "n_samples": int(len(evo_subset)),
            "n_unique_chains": int(evo_subset["evolution_chain_id"].nunique()),
            "class_0_unevolved": int((evo_subset["task_evolution"] == 0).sum()),
            "class_1_evolved": int((evo_subset["task_evolution"] == 1).sum()),
            "excluded_single_stage": int(clean_df["task_evolution"].isna().sum()),
        },
        "task_weight_extreme": {
            "q30_weight_hg": q30,
            "q70_weight_hg": q70,
            "n_samples": int(len(wt_subset)),
            "n_unique_chains": int(wt_subset["evolution_chain_id"].nunique()),
            "class_0_light": int((wt_subset["task_weight_extreme"] == 0).sum()),
            "class_1_heavy": int((wt_subset["task_weight_extreme"] == 1).sum()),
            "excluded_middle": int(clean_df["task_weight_extreme"].isna().sum()),
        },
    }
    return clean_df, audit_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and prepare PokéAPI dataset.")
    parser.add_argument("--force", action="store_true", help="Force re-download raw CSVs.")
    args = parser.parse_args()

    config.set_global_seed()
    config.ensure_directories()

    clean_df, audit_log = prepare_dataset(force_download=args.force)

    out_csv = config.DATA_PROCESSED_DIR / "pokemon_clean.csv"
    out_log = config.RESULTS_METRICS_DIR / "data_filtering_log.json"
    clean_df.to_csv(out_csv, index=False)
    out_log.write_text(json.dumps(audit_log, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved clean dataset: {out_csv} ({len(clean_df)} rows)")
    print(f"Saved filtering log: {out_log}")
    print(
        f"Dropped {audit_log['dropped_count']} / {audit_log['initial_default_species_count']} "
        f"species -> {audit_log['final_clean_count']} clean Pokémon across "
        f"{audit_log['unique_evolution_chains_clean']} chains."
    )
    print(
        f"Task 1 (evolution): {audit_log['task_evolution']['n_samples']} samples "
        f"(0={audit_log['task_evolution']['class_0_unevolved']}, "
        f"1={audit_log['task_evolution']['class_1_evolved']})"
    )
    print(
        f"Task 2 (weight_extreme): {audit_log['task_weight_extreme']['n_samples']} samples "
        f"(q30={audit_log['task_weight_extreme']['q30_weight_hg']} hg, "
        f"q70={audit_log['task_weight_extreme']['q70_weight_hg']} hg, "
        f"0={audit_log['task_weight_extreme']['class_0_light']}, "
        f"1={audit_log['task_weight_extreme']['class_1_heavy']})"
    )


if __name__ == "__main__":
    main()
