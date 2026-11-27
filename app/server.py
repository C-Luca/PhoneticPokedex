"""FastAPI backend serving The Phonetic Pokédex REST API and static frontend."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import config
import feature_utils

TELEMETRY_COLS: list[str] = [
    "ac_duration_sec",
    "ac_f0_median",
    "ac_centroid_mean",
    "ac_harmonic_energy_ratio",
    "ac_bandwidth_mean",
    "ac_rolloff_mean",
]

CUSTOM_NAME_RE = re.compile(r"^[A-Za-z]{2,24}$")
SLUG_RE = re.compile(r"^[a-z]{2,24}$")


def clean_json(obj: Any) -> Any:
    """Recursively sanitize NaN/Inf/pd.NA/NumPy scalars into strict RFC JSON types."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, int):
        return obj
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except TypeError:
        pass
    return obj


def artwork_url_for(species_id: int) -> str:
    """Return official PokéAPI high-res artwork URL."""
    return (
        "https://raw.githubusercontent.com/PokeAPI/sprites/master/"
        f"sprites/pokemon/other/official-artwork/{int(species_id)}.png"
    )


def dex_str_for(species_id: int) -> str:
    """Format species ID as canonical 4-digit Dex string."""
    return f"#{int(species_id):04d}"


def format_pronunciation_source(raw_source: str) -> str:
    """Map internal pronunciation provenance codes into clean UI labels."""
    if raw_source in ("pokemonlp_wiki", "bulbapedia", "manual_verified"):
        return "Canonical IPA Database"
    if raw_source == "g2p_fallback":
        return "g2p_en (Fallback)"
    return str(raw_source)


def df_to_clean_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows to strict JSON-safe dictionaries."""
    return clean_json(df.to_dict(orient="records"))


class CustomNameRequest(BaseModel):
    name: str


class AppStore:
    """In-memory data, precomputed indices, and fitted production models."""

    def __init__(self) -> None:
        self.g2p_lock = threading.Lock()
        self.features_df: pd.DataFrame
        self.row_by_sid: dict[int, pd.Series] = {}
        self.idx_by_sid: dict[int, int] = {}
        self.secondary_types: dict[int, str | None] = {}
        self.percentiles: dict[int, dict[str, float]] = {}
        self.sorted_telemetry: dict[str, np.ndarray] = {}

        self.dtw_matrix: np.ndarray
        self.dtw_ids: np.ndarray
        self.dtw_sid_to_idx: dict[int, int] = {}
        self.dtw_median_dist: float = 1.0
        self.knn_index: dict[str, Any] = {}

        self.models: dict[str, Any] = {}
        self.manifest: dict[str, Any] = {}
        self.best_models: dict[str, dict[str, str]] = {}

        self.filtering_log: dict[str, Any] = {}
        self.tts_log: dict[str, Any] = {}
        self.dtw_log: dict[str, Any] = {}
        self.feature_log: dict[str, Any] = {}
        self.pronunciation_audit: dict[str, Any] = {}

        self.clf_summary: list[dict] = []
        self.clf_folds: list[dict] = []
        self.reg_summary: list[dict] = []
        self.stat_tests: list[dict] = []
        self.coefficients: dict[str, dict[str, list[dict]]] = {}
        self.rf_importances: dict[str, dict[str, list[dict]]] = {}
        self.oof_lookup: dict[tuple[str, str, str, int], dict] = {}
        self.audit_neighbors: dict[tuple[str, int], list[dict]] = {}
        self.error_analysis_cache: dict[str, dict] = {}
        self.pokemon_index: list[dict] = []
        self.allowed_plots: set[str] = set()
        self.g2p_model: Any = None


STORE = AppStore()


def _load_secondary_types() -> dict[int, str | None]:
    """Load optional secondary type (slot == 2) per species from cached PokéAPI CSVs."""
    poke_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon.csv")
    poke_df = poke_df[poke_df["is_default"] == 1][["id", "species_id"]]
    pt_df = pd.read_csv(config.DATA_RAW_DIR / "pokemon_types.csv")
    ty_df = pd.read_csv(config.DATA_RAW_DIR / "types.csv")[["id", "identifier"]].rename(
        columns={"id": "type_id", "identifier": "type_name"}
    )
    sec = (
        poke_df.merge(pt_df[pt_df["slot"] == 2], left_on="id", right_on="pokemon_id", how="inner")
        .merge(ty_df, on="type_id", how="left")
    )
    return {int(r.species_id): str(r.type_name) for r in sec.itertuples(index=False)}


def _build_telemetry_block(row: pd.Series, pct_map: dict[str, float]) -> dict[str, Any]:
    """Assemble acoustic telemetry readout + percentiles for a single Pokémon."""
    return clean_json(
        {
            "ac_duration_sec": row["ac_duration_sec"],
            "ac_f0_median": row["ac_f0_median"],
            "ac_f0_iqr": row["ac_f0_iqr"],
            "ac_centroid_mean": row["ac_centroid_mean"],
            "ac_bandwidth_mean": row["ac_bandwidth_mean"],
            "ac_rolloff_mean": row["ac_rolloff_mean"],
            "ac_harmonic_energy_ratio": row["ac_harmonic_energy_ratio"],
            "ac_rms_mean": row["ac_rms_mean"],
            "ac_zcr_mean": row["ac_zcr_mean"],
            "percentiles": pct_map,
        }
    )


def _format_oof_for_species(species_id: int, row: pd.Series) -> dict[str, Any]:
    """Assemble OOF prediction details across both classification tasks."""
    out: dict[str, Any] = {}
    task_specs = [
        ("evolution", "task_evolution", "Single-stage species (chain_size = 1); excluded from evolution classification."),
        ("weight_extreme", "task_weight_extreme", "Middle 40% weight band (10.8–55.3 kg); excluded from weight-extreme classification."),
    ]
    for task_name, col, excl_msg in task_specs:
        raw_val = row[col]
        if pd.isna(raw_val):
            out[task_name] = {
                "included": False,
                "exclusion_reason": excl_msg,
                "y_true": None,
                "fold": None,
                "models": {},
            }
            continue

        y_true = int(raw_val)
        models_block: dict[str, Any] = {}
        fold_num = None
        for fset in ("IPA", "Acoustic", "Hybrid", "Acoustic_Seq"):
            mname = STORE.best_models[task_name][fset]
            rec = STORE.oof_lookup.get((task_name, fset, mname, species_id))
            if rec is not None:
                fold_num = int(rec["fold"])
                models_block[fset] = {
                    "model_name": mname,
                    "y_pred": int(rec["y_pred"]),
                    "y_prob": float(rec["y_prob"]),
                    "correct": bool(int(rec["y_pred"]) == y_true),
                }
        out[task_name] = {
            "included": True,
            "exclusion_reason": None,
            "y_true": y_true,
            "fold": fold_num,
            "models": models_block,
        }
    return clean_json(out)


def _build_prototype_entry(species_id: int) -> dict[str, Any]:
    """Build detailed prototype payload (e.g. Pichu & Snorlax) for Field Briefing mode."""
    row = STORE.row_by_sid[species_id]
    return clean_json(
        {
            "species_id": species_id,
            "dex_str": dex_str_for(species_id),
            "name": str(row["name"]),
            "primary_type": str(row["primary_type"]),
            "secondary_type": STORE.secondary_types.get(species_id),
            "weight_kg": round(float(row["weight"]) / 10.0, 2),
            "height_m": round(float(row["height"]) / 10.0, 2),
            "evolution_stage": int(row["evolution_stage"]),
            "base_stat_total": int(row["base_stat_total"]),
            "artwork_url": artwork_url_for(species_id),
            "audio_url": f"/api/audio/{species_id}",
            "spectrogram_url": f"/api/spectrogram/{species_id}",
            "ipa": str(row["ipa_transcription"]),
            "arpabet": str(row["arpabet_transcription"]),
            "pronunciation_source": format_pronunciation_source(str(row["pronunciation_source"])),
            "phoneme_tokens": feature_utils.annotate_phoneme_tokens(str(row["arpabet_transcription"])),
            "acoustic_telemetry": _build_telemetry_block(row, STORE.percentiles[species_id]),
            "oof_predictions": _format_oof_for_species(species_id, row),
        }
    )


def _compute_cross_family_neighbors(species_id: int, top_k: int = 5) -> dict[str, list[dict]]:
    """Compute top-k cross-family nearest neighbors under DTW and NCA spaces."""
    idx = STORE.idx_by_sid[species_id]
    target_chain = int(STORE.features_df.iloc[idx]["evolution_chain_id"])
    all_chains = STORE.features_df["evolution_chain_id"].to_numpy(dtype=np.int64)
    all_sids = STORE.features_df["species_id"].to_numpy(dtype=np.int64)
    cross_mask = all_chains != target_chain

    # 1. DTW neighbors (align via dtw_sid_to_idx)
    dtw_i = STORE.dtw_sid_to_idx[species_id]
    dtw_dists = STORE.dtw_matrix[dtw_i].copy()
    dtw_dists[~cross_mask] = np.inf
    dtw_top = np.argsort(dtw_dists)[:top_k]

    dtw_neighbors: list[dict] = []
    for rank, nb_idx in enumerate(dtw_top, start=1):
        nb_sid = int(all_sids[nb_idx])
        nb_row = STORE.row_by_sid[nb_sid]
        dist = float(dtw_dists[nb_idx])
        sim = 100.0 * math.exp(-dist / max(STORE.dtw_median_dist, 1e-8))
        dtw_neighbors.append(
            {
                "rank": rank,
                "species_id": nb_sid,
                "dex_str": dex_str_for(nb_sid),
                "name": str(nb_row["name"]),
                "primary_type": str(nb_row["primary_type"]),
                "secondary_type": STORE.secondary_types.get(nb_sid),
                "weight_kg": round(float(nb_row["weight"]) / 10.0, 2),
                "evolution_stage": int(nb_row["evolution_stage"]),
                "ipa": str(nb_row["ipa_transcription"]),
                "arpabet": str(nb_row["arpabet_transcription"]),
                "pronunciation_source": format_pronunciation_source(str(nb_row["pronunciation_source"])),
                "distance": round(dist, 4),
                "similarity_pct": round(sim, 1),
                "artwork_url": artwork_url_for(nb_sid),
            }
        )

    # 2. NCA Acoustic neighbors
    emb = STORE.knn_index["embeddings"]
    metric = str(STORE.knn_index["metric"])
    median_d = float(STORE.knn_index["median_dist"])
    nca_dists = cdist(emb[idx : idx + 1], emb, metric=metric)[0]
    nca_dists[~cross_mask] = np.inf
    nca_top = np.argsort(nca_dists)[:top_k]

    nca_neighbors: list[dict] = []
    for rank, nb_idx in enumerate(nca_top, start=1):
        nb_sid = int(all_sids[nb_idx])
        nb_row = STORE.row_by_sid[nb_sid]
        dist = float(nca_dists[nb_idx])
        sim = 100.0 * math.exp(-dist / max(median_d, 1e-8))
        nca_neighbors.append(
            {
                "rank": rank,
                "species_id": nb_sid,
                "dex_str": dex_str_for(nb_sid),
                "name": str(nb_row["name"]),
                "primary_type": str(nb_row["primary_type"]),
                "secondary_type": STORE.secondary_types.get(nb_sid),
                "weight_kg": round(float(nb_row["weight"]) / 10.0, 2),
                "evolution_stage": int(nb_row["evolution_stage"]),
                "ipa": str(nb_row["ipa_transcription"]),
                "arpabet": str(nb_row["arpabet_transcription"]),
                "pronunciation_source": format_pronunciation_source(str(nb_row["pronunciation_source"])),
                "distance": round(dist, 4),
                "similarity_pct": round(sim, 1),
                "artwork_url": artwork_url_for(nb_sid),
            }
        )

    return clean_json({"dtw": dtw_neighbors, "nca": nca_neighbors})


def _enrich_error_rows(df: pd.DataFrame) -> list[dict]:
    """Attach sprite, type, dex string, audio URL, and phoneme tags to error/disagreement rows."""
    records: list[dict] = []
    for rec in df_to_clean_records(df):
        sid = int(rec["species_id"])
        row = STORE.row_by_sid[sid]
        rec["dex_str"] = dex_str_for(sid)
        rec["weight_kg"] = round(float(row["weight"]) / 10.0, 2)
        rec["primary_type"] = str(row["primary_type"])
        rec["secondary_type"] = STORE.secondary_types.get(sid)
        rec["artwork_url"] = artwork_url_for(sid)
        rec["audio_url"] = f"/api/audio/{sid}"
        rec["ipa"] = str(row["ipa_transcription"])
        rec["arpabet"] = str(row["arpabet_transcription"])
        rec["pronunciation_source"] = format_pronunciation_source(str(row["pronunciation_source"]))
        rec["phoneme_tokens"] = feature_utils.annotate_phoneme_tokens(str(row["arpabet_transcription"]))
        records.append(rec)
    return clean_json(records)


def initialize_store() -> None:
    """Load all datasets, logs, fitted models, and precomputed lookups at startup."""
    config.ensure_directories()

    features_df = (
        pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv", encoding="utf-8")
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    STORE.features_df = features_df
    STORE.row_by_sid = {int(row["species_id"]): row for _, row in features_df.iterrows()}
    STORE.idx_by_sid = {int(row["species_id"]): idx for idx, row in features_df.iterrows()}
    STORE.secondary_types = _load_secondary_types()

    # Precompute percentiles across the 982 Pokémon
    pct_by_col: dict[str, np.ndarray] = {}
    for col in TELEMETRY_COLS:
        vals = features_df[col].to_numpy(dtype=float)
        STORE.sorted_telemetry[col] = np.sort(vals[np.isfinite(vals)])
        ranks = rankdata(vals, method="average", nan_policy="omit")
        valid_n = int(np.isfinite(vals).sum())
        pct_by_col[col] = np.where(np.isfinite(ranks), 100.0 * (ranks - 1.0) / max(valid_n - 1, 1), np.nan)

    sids_arr = features_df["species_id"].to_numpy(dtype=int)
    for i, sid in enumerate(sids_arr):
        STORE.percentiles[int(sid)] = {
            col: round(float(pct_by_col[col][i]), 1) if np.isfinite(pct_by_col[col][i]) else None
            for col in TELEMETRY_COLS
        }

    # DTW & NCA index
    STORE.dtw_matrix = np.load(config.DATA_PROCESSED_DIR / "dtw_distance_matrix.npy")
    STORE.dtw_ids = np.load(config.DATA_PROCESSED_DIR / "dtw_species_ids.npy")
    STORE.dtw_sid_to_idx = {int(s): idx for idx, s in enumerate(STORE.dtw_ids)}
    assert np.array_equal(STORE.dtw_ids, sids_arr), "DTW species_id alignment mismatch"
    tri = np.triu_indices(len(STORE.dtw_ids), k=1)
    STORE.dtw_median_dist = float(np.median(STORE.dtw_matrix[tri]))
    STORE.knn_index = joblib.load(config.DATA_PROCESSED_DIR / "app_knn_index.joblib")

    # Exported production models & manifest
    STORE.manifest = json.loads((config.MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    for key in (
        "evolution_IPA",
        "evolution_Acoustic",
        "evolution_Hybrid",
        "weight_extreme_IPA",
        "weight_extreme_Acoustic",
        "weight_extreme_Hybrid",
        "reg_log10_weight_Hybrid",
        "reg_base_stat_total_Hybrid",
    ):
        STORE.models[key] = joblib.load(config.MODELS_DIR / f"{key}.joblib")

    # JSON logs
    STORE.filtering_log = json.loads((config.RESULTS_METRICS_DIR / "data_filtering_log.json").read_text(encoding="utf-8"))
    STORE.tts_log = json.loads((config.RESULTS_METRICS_DIR / "tts_validation_log.json").read_text(encoding="utf-8"))
    STORE.dtw_log = json.loads((config.RESULTS_METRICS_DIR / "dtw_matrix_log.json").read_text(encoding="utf-8"))
    STORE.feature_log = json.loads((config.RESULTS_METRICS_DIR / "feature_extraction_log.json").read_text(encoding="utf-8"))
    if config.PRONUNCIATION_AUDIT_JSON.exists():
        STORE.pronunciation_audit = json.loads(config.PRONUNCIATION_AUDIT_JSON.read_text(encoding="utf-8"))

    # Metrics & statistical tests
    clf_sum_df = pd.read_csv(config.RESULTS_METRICS_DIR / "classification_summary.csv")
    clf_folds_df = pd.read_csv(config.RESULTS_METRICS_DIR / "classification_folds.csv")
    reg_sum_df = pd.read_csv(config.RESULTS_METRICS_DIR / "regression_summary.csv")
    stat_df = pd.read_csv(config.RESULTS_METRICS_DIR / "statistical_tests.csv")

    STORE.clf_summary = df_to_clean_records(clf_sum_df)
    STORE.clf_folds = df_to_clean_records(clf_folds_df)
    STORE.reg_summary = df_to_clean_records(reg_sum_df)
    STORE.stat_tests = df_to_clean_records(stat_df)

    for task_name in ("evolution", "weight_extreme"):
        tsum = clf_sum_df[clf_sum_df["task"] == task_name]
        STORE.best_models[task_name] = {
            fset: str(tsum[tsum["feature_set"] == fset].sort_values("roc_auc_mean", ascending=False).iloc[0]["model"])
            for fset in ("IPA", "Acoustic", "Hybrid")
        }
        STORE.best_models[task_name]["Acoustic_Seq"] = "DTW_KNN"

        oof_df = pd.read_csv(config.RESULTS_METRICS_DIR / f"oof_predictions_{task_name}.csv")
        for r in oof_df.itertuples(index=False):
            STORE.oof_lookup[(task_name, str(r.feature_set), str(r.model), int(r.species_id))] = {
                "y_true": int(r.y_true),
                "y_pred": int(r.y_pred),
                "y_prob": float(r.y_prob),
                "fold": int(r.fold),
            }

        STORE.coefficients[task_name] = {}
        STORE.rf_importances[task_name] = {}
        for fset in ("IPA", "Acoustic", "Hybrid"):
            cdf = pd.read_csv(config.RESULTS_ERROR_DIR / f"logreg_coefficients_{task_name}_{fset}.csv")
            rf_df = pd.read_csv(config.RESULTS_ERROR_DIR / f"rf_importances_{task_name}_{fset}.csv")
            STORE.coefficients[task_name][fset] = df_to_clean_records(cdf)
            STORE.rf_importances[task_name][fset] = df_to_clean_records(rf_df)

        kdf = pd.read_csv(config.RESULTS_ERROR_DIR / f"knn_neighbors_{task_name}.csv")
        for sid, grp in kdf.groupby("target_species_id"):
            STORE.audit_neighbors[(task_name, int(sid))] = df_to_clean_records(grp)

        err_ipa = pd.read_csv(config.RESULTS_ERROR_DIR / f"errors_{task_name}_IPA.csv")
        err_ac = pd.read_csv(config.RESULTS_ERROR_DIR / f"errors_{task_name}_Acoustic.csv")
        dis = pd.read_csv(config.RESULTS_ERROR_DIR / f"disagreements_{task_name}.csv")

        STORE.error_analysis_cache[task_name] = {
            "task": task_name,
            "best_models": {
                "IPA": STORE.best_models[task_name]["IPA"],
                "Acoustic": STORE.best_models[task_name]["Acoustic"],
            },
            "errors_ipa": {
                "false_positives": _enrich_error_rows(err_ipa[err_ipa["error_type"] == "False_Positive"]),
                "false_negatives": _enrich_error_rows(err_ipa[err_ipa["error_type"] == "False_Negative"]),
            },
            "errors_acoustic": {
                "false_positives": _enrich_error_rows(err_ac[err_ac["error_type"] == "False_Positive"]),
                "false_negatives": _enrich_error_rows(err_ac[err_ac["error_type"] == "False_Negative"]),
            },
            "disagreements": {
                "acoustic_right_ipa_wrong": _enrich_error_rows(
                    dis[dis["disagreement_type"] == "acoustic_right_ipa_wrong"]
                ),
                "ipa_right_acoustic_wrong": _enrich_error_rows(
                    dis[dis["disagreement_type"] == "ipa_right_acoustic_wrong"]
                ),
            },
        }

    # Build lightweight 982-item Pokédex index
    index_rows: list[dict] = []
    for _, row in features_df.iterrows():
        sid = int(row["species_id"])
        in_evo = pd.notna(row["task_evolution"])
        in_wt = pd.notna(row["task_weight_extreme"])

        def _hit(task_name: str, fset: str) -> bool | None:
            mname = STORE.best_models[task_name][fset]
            rec = STORE.oof_lookup.get((task_name, fset, mname, sid))
            return None if rec is None else bool(rec["y_pred"] == rec["y_true"])

        ipa_e, ac_e, hyb_e = (_hit("evolution", "IPA"), _hit("evolution", "Acoustic"), _hit("evolution", "Hybrid")) if in_evo else (None, None, None)
        ipa_w, ac_w, hyb_w = (_hit("weight_extreme", "IPA"), _hit("weight_extreme", "Acoustic"), _hit("weight_extreme", "Hybrid")) if in_wt else (None, None, None)

        index_rows.append(
            {
                "species_id": sid,
                "dex_str": dex_str_for(sid),
                "name": str(row["name"]),
                "primary_type": str(row["primary_type"]),
                "secondary_type": STORE.secondary_types.get(sid),
                "generation_id": int(row["generation_id"]),
                "weight_kg": round(float(row["weight"]) / 10.0, 2),
                "height_m": round(float(row["height"]) / 10.0, 2),
                "evolution_stage": int(row["evolution_stage"]),
                "chain_size": int(row["chain_size"]),
                "base_stat_total": int(row["base_stat_total"]),
                "ipa": str(row["ipa_transcription"]),
                "arpabet": str(row["arpabet_transcription"]),
                "pronunciation_source": format_pronunciation_source(str(row["pronunciation_source"])),
                "artwork_url": artwork_url_for(sid),
                "in_task_evolution": bool(in_evo),
                "task_evolution": int(row["task_evolution"]) if in_evo else None,
                "in_task_weight_extreme": bool(in_wt),
                "task_weight_extreme": int(row["task_weight_extreme"]) if in_wt else None,
                "ipa_hit_evo": ipa_e,
                "ac_hit_evo": ac_e,
                "hybrid_hit_evo": hyb_e,
                "disagree_evo": bool(in_evo and ipa_e is not None and ac_e is not None and ipa_e != ac_e),
                "ipa_hit_wt": ipa_w,
                "ac_hit_wt": ac_w,
                "hybrid_hit_wt": hyb_w,
                "disagree_wt": bool(in_wt and ipa_w is not None and ac_w is not None and ipa_w != ac_w),
            }
        )
    STORE.pokemon_index = clean_json(index_rows)
    STORE.allowed_plots = {p.name for p in config.RESULTS_PLOTS_DIR.glob("*.png")}

    # G2P engine for live Fossil Lab requests
    feature_utils.ensure_nltk_resources()
    from g2p_en import G2p

    STORE.g2p_model = G2p()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_store()
    yield


app = FastAPI(title="The Phonetic Pokédex — Acoustic Lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(config.APP_STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(config.APP_STATIC_DIR / "index.html")


@app.get("/api/overview")
async def get_overview() -> JSONResponse:
    """Return experiment metadata, dataset counts, winning highlights, and Pichu/Snorlax prototypes."""
    payload = {
        "filtering": {
            "initial_default_species_count": STORE.filtering_log["initial_default_species_count"],
            "dropped_count": STORE.filtering_log["dropped_count"],
            "dropped_reason_counts": STORE.filtering_log["dropped_reason_counts"],
            "final_clean_count": STORE.filtering_log["final_clean_count"],
            "unique_evolution_chains_clean": STORE.filtering_log["unique_evolution_chains_clean"],
            "task_evolution": STORE.filtering_log["task_evolution"],
            "task_weight_extreme": STORE.filtering_log["task_weight_extreme"],
        },
        "tts": {
            "voice": STORE.tts_log["voice"],
            "rate": STORE.tts_log["rate"],
            "pitch": STORE.tts_log["pitch"],
            "total_valid": STORE.tts_log["total_valid"],
            "total_expected": STORE.tts_log["total_expected"],
        },
        "features": {
            "n_ipa_features": STORE.feature_log["n_ipa_features"],
            "n_acoustic_features": STORE.feature_log["n_acoustic_features"],
            "n_hybrid_features": STORE.feature_log["n_hybrid_features"],
            "trimmed_duration_stats": STORE.feature_log["trimmed_duration_stats"],
            "mfcc_seq_frame_length_stats": STORE.feature_log["mfcc_seq_frame_length_stats"],
            "exploratory_point_biserial_top5": STORE.feature_log["exploratory_point_biserial_top5"],
        },
        "dtw": {
            "metric": STORE.dtw_log["metric"],
            "length_normalized": STORE.dtw_log["length_normalized"],
            "elapsed_sec": STORE.dtw_log["elapsed_sec"],
            "off_diagonal_stats": STORE.dtw_log["off_diagonal_stats"],
        },
        "manifest": STORE.manifest,
        "pronunciation_audit": (
            {
                "curated_coverage_pct": STORE.pronunciation_audit.get("curated_coverage_pct"),
                "corrected_exact_count": STORE.pronunciation_audit.get("corrected_exact_count"),
                "source_counts": STORE.pronunciation_audit.get("source_counts"),
            }
            if STORE.pronunciation_audit
            else None
        ),
        "prototypes": {
            "pichu": _build_prototype_entry(172),
            "snorlax": _build_prototype_entry(143),
        },
    }
    return JSONResponse(content=clean_json(payload))


@app.get("/api/metrics")
async def get_metrics() -> JSONResponse:
    """Return classification, regression, statistical significance, and feature weight tables."""
    payload = {
        "classification_summary": STORE.clf_summary,
        "classification_folds": STORE.clf_folds,
        "regression_summary": STORE.reg_summary,
        "statistical_tests": STORE.stat_tests,
        "best_models": STORE.best_models,
        "coefficients": STORE.coefficients,
        "rf_importances": STORE.rf_importances,
    }
    return JSONResponse(content=clean_json(payload))


@app.get("/api/pokemon")
async def get_pokemon_list() -> JSONResponse:
    """Return lightweight index of all 982 clean Pokémon."""
    return JSONResponse(content={"count": len(STORE.pokemon_index), "pokemon": STORE.pokemon_index})


@app.get("/api/pokemon/{species_id}")
async def get_pokemon_detail(species_id: int) -> JSONResponse:
    """Return full phonetic dossier, OOF predictions, and cross-family neighbors."""
    if species_id not in STORE.row_by_sid:
        raise HTTPException(status_code=404, detail=f"Species ID {species_id} not found in clean dataset.")

    row = STORE.row_by_sid[species_id]
    symbolic_stats = {col: row[col] for col in config.IPA_FEATURE_COLS}
    payload = {
        "species_id": species_id,
        "dex_str": dex_str_for(species_id),
        "name": str(row["name"]),
        "generation_id": int(row["generation_id"]),
        "primary_type": str(row["primary_type"]),
        "secondary_type": STORE.secondary_types.get(species_id),
        "weight_kg": round(float(row["weight"]) / 10.0, 2),
        "height_m": round(float(row["height"]) / 10.0, 2),
        "evolution_stage": int(row["evolution_stage"]),
        "chain_size": int(row["chain_size"]),
        "evolution_chain_id": int(row["evolution_chain_id"]),
        "base_stat_total": int(row["base_stat_total"]),
        "speed": int(row["speed"]),
        "artwork_url": artwork_url_for(species_id),
        "audio_url": f"/api/audio/{species_id}",
        "spectrogram_url": f"/api/spectrogram/{species_id}",
        "ipa": str(row["ipa_transcription"]),
        "arpabet": str(row["arpabet_transcription"]),
        "pronunciation_source": format_pronunciation_source(str(row["pronunciation_source"])),
        "phoneme_tokens": feature_utils.annotate_phoneme_tokens(str(row["arpabet_transcription"])),
        "symbolic_stats": symbolic_stats,
        "acoustic_telemetry": _build_telemetry_block(row, STORE.percentiles[species_id]),
        "oof_predictions": _format_oof_for_species(species_id, row),
        "neighbors": _compute_cross_family_neighbors(species_id, top_k=5),
        "audit_fold_neighbors": {
            "evolution": STORE.audit_neighbors.get(("evolution", species_id), []),
            "weight_extreme": STORE.audit_neighbors.get(("weight_extreme", species_id), []),
        },
    }
    return JSONResponse(content=clean_json(payload))


@app.get("/api/audio/{species_id}")
async def get_audio(species_id: int) -> FileResponse:
    """Stream cached TTS audio MP3 for a clean Pokémon."""
    if species_id not in STORE.row_by_sid:
        raise HTTPException(status_code=404, detail=f"Species ID {species_id} not found.")
    name = str(STORE.row_by_sid[species_id]["name"])
    path = config.audio_path_for(species_id, name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Audio file missing for {name}.")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/api/audio_custom/{slug}")
async def get_custom_audio(slug: str) -> FileResponse:
    """Stream cached Fossil Lab custom TTS MP3."""
    if not SLUG_RE.match(slug):
        raise HTTPException(status_code=400, detail="Invalid custom audio slug.")
    path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}{config.AUDIO_EXT}"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Custom audio '{slug}' not found.")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/api/spectrogram/{species_id}")
async def get_spectrogram(species_id: int) -> FileResponse:
    """Return cached Mel-spectrogram + spectral centroid PNG, rendering on-demand if absent."""
    if species_id not in STORE.row_by_sid:
        raise HTTPException(status_code=404, detail=f"Species ID {species_id} not found.")
    name = str(STORE.row_by_sid[species_id]["name"])
    spec_path = config.DATA_SPECTROGRAM_CACHE_DIR / f"{species_id}.png"
    if not spec_path.exists() or spec_path.stat().st_size == 0:
        audio_path = config.audio_path_for(species_id, name)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail=f"Audio missing for {name}.")
        await asyncio.to_thread(
            feature_utils.render_spectrogram_png,
            audio_path,
            spec_path,
            f"{dex_str_for(species_id)} {name} — Mel-Spectrogram & Centroid",
        )
    return FileResponse(spec_path, media_type="image/png")


@app.get("/api/spectrogram_custom/{slug}")
async def get_custom_spectrogram(slug: str) -> FileResponse:
    """Return cached Fossil Lab spectrogram PNG."""
    if not SLUG_RE.match(slug):
        raise HTTPException(status_code=400, detail="Invalid custom spectrogram slug.")
    spec_path = config.DATA_SPECTROGRAM_CACHE_DIR / f"custom_{slug}.png"
    alt_path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}_spec.png"
    target = alt_path if alt_path.exists() else spec_path
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Custom spectrogram '{slug}' not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/api/error_analysis/{task}")
async def get_error_analysis(task: str) -> JSONResponse:
    """Return Hall of Shame misclassifications and IPA vs. Acoustic disagreements."""
    if task not in STORE.error_analysis_cache:
        raise HTTPException(status_code=404, detail=f"Unknown task '{task}'. Expected 'evolution' or 'weight_extreme'.")
    return JSONResponse(content=STORE.error_analysis_cache[task])


@app.get("/api/plots/{filename}")
async def get_static_plot(filename: str) -> FileResponse:
    """Serve allowlisted pre-generated publication plots from results/plots/."""
    if filename not in STORE.allowed_plots:
        raise HTTPException(status_code=404, detail=f"Plot '{filename}' not found.")
    return FileResponse(config.RESULTS_PLOTS_DIR / filename, media_type="image/png")


def _percentile_against_dataset(col: str, val: float) -> float | None:
    """Compute percentile of a newly measured acoustic scalar vs. the 982 real Pokémon."""
    if not math.isfinite(val):
        return None
    sorted_arr = STORE.sorted_telemetry[col]
    rank = float(np.searchsorted(sorted_arr, val, side="right"))
    return round(100.0 * min(1.0, rank / max(len(sorted_arr), 1)), 1)


@app.post("/api/predict_custom")
async def predict_custom(req: CustomNameRequest) -> JSONResponse:
    """Synthesize TTS for an invented name, extract features, and run live predictions."""
    raw = req.name.strip()
    if not CUSTOM_NAME_RE.match(raw):
        raise HTTPException(
            status_code=422,
            detail="Enter 2–24 alphabetic letters only (A–Z), without spaces, digits, or punctuation.",
        )

    display_name = raw.capitalize() if (raw.islower() or raw.isupper()) else raw
    slug = display_name.lower()
    audio_path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}{config.AUDIO_EXT}"
    spec_path = config.DATA_AUDIO_CUSTOM_DIR / f"{slug}_spec.png"

    cached_audio = audio_path.exists() and audio_path.stat().st_size > 0
    if not cached_audio:
        try:
            await feature_utils.synthesize_tts_to_path(display_name, audio_path)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Unable to reach neural TTS service for '{display_name}' ({exc}). "
                    f"If offline, click one of the pre-cached presets: {', '.join(config.FOSSIL_PRESETS)}."
                ),
            ) from exc

    def _run_ipa() -> dict[str, Any]:
        with STORE.g2p_lock:
            return feature_utils.extract_ipa_features(display_name, STORE.g2p_model)

    ipa_dict = await asyncio.to_thread(_run_ipa)
    ac_dict, _, _ = await asyncio.to_thread(feature_utils.extract_acoustic_from_audio_path, audio_path)

    if not spec_path.exists() or spec_path.stat().st_size == 0:
        await asyncio.to_thread(
            feature_utils.render_spectrogram_png,
            audio_path,
            spec_path,
            f"Fossil Specimen: {display_name}",
        )

    all_feats = {**ipa_dict, **ac_dict}
    x_ipa = np.array([[float(all_feats[c]) for c in config.IPA_FEATURE_COLS]], dtype=float)
    x_ac = np.array([[float(all_feats[c]) for c in config.ACOUSTIC_FEATURE_COLS]], dtype=float)
    x_hyb = np.array([[float(all_feats[c]) for c in config.HYBRID_FEATURE_COLS]], dtype=float)

    x_by_set = {"IPA": x_ipa, "Acoustic": x_ac, "Hybrid": x_hyb}

    predictions: dict[str, dict[str, Any]] = {"evolution": {}, "weight_extreme": {}}
    for task_name in ("evolution", "weight_extreme"):
        for fset in ("IPA", "Acoustic", "Hybrid"):
            bundle = STORE.models[f"{task_name}_{fset}"]
            prob = float(bundle["pipeline"].predict_proba(x_by_set[fset])[0, 1])
            pred = int(prob >= 0.5)
            predictions[task_name][fset] = {
                "model_name": bundle["model_name"],
                "y_prob": round(prob, 4),
                "y_pred": pred,
            }

    pred_log10_hg = float(STORE.models["reg_log10_weight_Hybrid"]["pipeline"].predict(x_hyb)[0])
    pred_weight_kg = round((10.0**pred_log10_hg) / 10.0, 2)
    pred_bst = int(round(float(STORE.models["reg_base_stat_total_Hybrid"]["pipeline"].predict(x_hyb)[0])))

    hyb_wt_prob = predictions["weight_extreme"]["Hybrid"]["y_prob"]
    hyb_evo_prob = predictions["evolution"]["Hybrid"]["y_prob"]

    wt_label = "Heavy / Bouba" if hyb_wt_prob >= 0.5 else "Light / Kiki"
    wt_conf = hyb_wt_prob if hyb_wt_prob >= 0.5 else (1.0 - hyb_wt_prob)
    evo_label = "Evolved Stage" if hyb_evo_prob >= 0.5 else "Unevolved Base"
    evo_conf = hyb_evo_prob if hyb_evo_prob >= 0.5 else (1.0 - hyb_evo_prob)

    # Top 3 closest real Pokémon in NCA acoustic space
    emb_custom = STORE.knn_index["pipeline"].transform(x_ac)
    dists = cdist(emb_custom, STORE.knn_index["embeddings"], metric=STORE.knn_index["metric"])[0]
    top3_idx = np.argsort(dists)[:3]
    median_d = float(STORE.knn_index["median_dist"])
    all_sids = STORE.knn_index["species_ids"]

    closest_relatives: list[dict] = []
    for rank, nb_idx in enumerate(top3_idx, start=1):
        nb_sid = int(all_sids[nb_idx])
        nb_row = STORE.row_by_sid[nb_sid]
        dist = float(dists[nb_idx])
        sim = 100.0 * math.exp(-dist / max(median_d, 1e-8))
        closest_relatives.append(
            {
                "rank": rank,
                "species_id": nb_sid,
                "dex_str": dex_str_for(nb_sid),
                "name": str(nb_row["name"]),
                "primary_type": str(nb_row["primary_type"]),
                "secondary_type": STORE.secondary_types.get(nb_sid),
                "weight_kg": round(float(nb_row["weight"]) / 10.0, 2),
                "evolution_stage": int(nb_row["evolution_stage"]),
                "ipa": str(nb_row["ipa_transcription"]),
                "arpabet": str(nb_row["arpabet_transcription"]),
                "pronunciation_source": format_pronunciation_source(str(nb_row["pronunciation_source"])),
                "distance": round(dist, 4),
                "similarity_pct": round(sim, 1),
                "artwork_url": artwork_url_for(nb_sid),
            }
        )

    pct_map = {col: _percentile_against_dataset(col, float(ac_dict[col])) for col in TELEMETRY_COLS}
    telemetry = {
        "ac_duration_sec": ac_dict["ac_duration_sec"],
        "ac_f0_median": ac_dict["ac_f0_median"],
        "ac_f0_iqr": ac_dict["ac_f0_iqr"],
        "ac_centroid_mean": ac_dict["ac_centroid_mean"],
        "ac_bandwidth_mean": ac_dict["ac_bandwidth_mean"],
        "ac_rolloff_mean": ac_dict["ac_rolloff_mean"],
        "ac_harmonic_energy_ratio": ac_dict["ac_harmonic_energy_ratio"],
        "ac_rms_mean": ac_dict["ac_rms_mean"],
        "ac_zcr_mean": ac_dict["ac_zcr_mean"],
        "percentiles": pct_map,
    }

    payload = {
        "name": display_name,
        "slug": slug,
        "cached_audio": cached_audio,
        "audio_url": f"/api/audio_custom/{slug}",
        "spectrogram_url": f"/api/spectrogram_custom/{slug}",
        "ipa": str(ipa_dict["ipa_transcription"]),
        "arpabet": str(ipa_dict["arpabet_transcription"]),
        "pronunciation_source": "g2p_en (OOV Neural Estimator)",
        "phoneme_tokens": feature_utils.annotate_phoneme_tokens(str(ipa_dict["arpabet_transcription"])),
        "symbolic_stats": {col: ipa_dict[col] for col in config.IPA_FEATURE_COLS},
        "acoustic_telemetry": telemetry,
        "predictions": predictions,
        "verdict": {
            "weight_label": wt_label,
            "weight_confidence_pct": round(wt_conf * 100.0, 1),
            "evolution_label": evo_label,
            "evolution_confidence_pct": round(evo_conf * 100.0, 1),
            "headline": f"{round(wt_conf * 100):.0f}% {wt_label} · {round(evo_conf * 100):.0f}% {evo_label}",
            "pred_weight_kg": pred_weight_kg,
            "pred_bst": pred_bst,
        },
        "closest_relatives": closest_relatives,
    }
    return JSONResponse(content=clean_json(payload))
