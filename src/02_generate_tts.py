"""Step 02: Synthesize cached neural TTS pronunciations and validate audio integrity."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


async def synthesize_single(
    species_id: int,
    name: str,
    semaphore: asyncio.Semaphore,
    force: bool = False,
    max_retries: int = config.TTS_MAX_RETRIES,
    base_backoff: float = config.TTS_BASE_BACKOFF_SEC,
) -> tuple[int, str, str]:
    """Synthesize a single Pokémon name MP3 atomically with retry/backoff."""
    target_path = config.audio_path_for(species_id, name)
    if target_path.exists() and target_path.stat().st_size > 0 and not force:
        return species_id, name, "cached"

    part_path = target_path.with_suffix(".mp3.part")
    last_error: Exception | None = None

    for attempt in range(max_retries):
        async with semaphore:
            try:
                communicate = edge_tts.Communicate(
                    text=name,
                    voice=config.TTS_VOICE,
                    rate=config.TTS_RATE,
                    pitch=config.TTS_PITCH,
                )
                await communicate.save(str(part_path))
                if not part_path.exists() or part_path.stat().st_size == 0:
                    raise RuntimeError(f"Empty TTS output for {species_id}_{name}")
                os.replace(part_path, target_path)
                return species_id, name, "generated"
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if part_path.exists():
                    part_path.unlink(missing_ok=True)
        sleep_sec = base_backoff * (2**attempt) + random.uniform(0.0, 0.5)
        await asyncio.sleep(sleep_sec)

    raise RuntimeError(f"Failed TTS for {species_id}_{name} after {max_retries} retries: {last_error}")


async def generate_all_tts(rows: list[tuple[int, str]], force: bool = False) -> dict[str, int]:
    """Synthesize all missing audio files with bounded concurrency and sequential recovery."""
    semaphore = asyncio.Semaphore(config.TTS_CONCURRENCY)
    tasks = [
        synthesize_single(species_id=sid, name=name, semaphore=semaphore, force=force)
        for sid, name in rows
    ]

    counts = {"cached": 0, "generated": 0, "recovered": 0, "failed_initial": 0}
    failed_rows: list[tuple[int, str]] = []

    pbar = tqdm(total=len(tasks), desc="Neural TTS synthesis", unit="audio")
    for coro in asyncio.as_completed(tasks):
        try:
            _, _, status = await coro
            counts[status] += 1
        except Exception as exc:  # noqa: BLE001
            counts["failed_initial"] += 1
            msg = str(exc)
            print(f"[WARN] Initial pass error: {msg}", file=sys.stderr)
            # Recover species_id/name from rows matching the message prefix
            for sid, name in rows:
                if f"{sid}_{name}" in msg:
                    failed_rows.append((sid, name))
                    break
        finally:
            pbar.update(1)
    pbar.close()

    if failed_rows:
        print(f"Running sequential recovery pass for {len(failed_rows)} failed files...")
        seq_sem = asyncio.Semaphore(1)
        for sid, name in failed_rows:
            await asyncio.sleep(2.0)
            await synthesize_single(
                species_id=sid,
                name=name,
                semaphore=seq_sem,
                force=True,
                max_retries=config.TTS_MAX_RETRIES,
                base_backoff=2.0,
            )
            counts["recovered"] += 1

    return counts


def validate_audio_file(species_id: int, name: str) -> dict:
    """Load an audio file with librosa and verify integrity and finite samples."""
    path = config.audio_path_for(species_id, name)
    if not path.exists() or path.stat().st_size == 0:
        return {
            "species_id": int(species_id),
            "name": name,
            "path": str(path),
            "valid": False,
            "error": "missing_or_empty_file",
            "duration_sec": 0.0,
        }
    try:
        y, sr = librosa.load(str(path), sr=config.SAMPLE_RATE, mono=True)
        if len(y) == 0:
            return {
                "species_id": int(species_id),
                "name": name,
                "path": str(path),
                "valid": False,
                "error": "empty_waveform",
                "duration_sec": 0.0,
            }
        if not np.all(np.isfinite(y)):
            return {
                "species_id": int(species_id),
                "name": name,
                "path": str(path),
                "valid": False,
                "error": "non_finite_samples",
                "duration_sec": float(len(y) / sr),
            }
        return {
            "species_id": int(species_id),
            "name": name,
            "path": str(path),
            "valid": True,
            "error": None,
            "duration_sec": float(len(y) / sr),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "species_id": int(species_id),
            "name": name,
            "path": str(path),
            "valid": False,
            "error": str(exc),
            "duration_sec": 0.0,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and validate edge-tts audio files.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing audio files.")
    args = parser.parse_args()

    config.set_global_seed()
    config.ensure_directories()

    clean_csv = config.DATA_PROCESSED_DIR / "pokemon_clean.csv"
    df = pd.read_csv(clean_csv)
    rows = [(int(r.species_id), str(r.name)) for r in df[["species_id", "name"]].itertuples(index=False)]

    synth_counts = asyncio.run(generate_all_tts(rows=rows, force=args.force))
    print(
        f"TTS synthesis complete: cached={synth_counts['cached']}, "
        f"generated={synth_counts['generated']}, recovered={synth_counts['recovered']}."
    )

    print("Validating all audio files with librosa.load...")
    results = Parallel(n_jobs=-1)(
        delayed(validate_audio_file)(sid, name) for sid, name in rows
    )

    valid_durations = [r["duration_sec"] for r in results if r["valid"]]
    failed_files = [r for r in results if not r["valid"]]

    dur_arr = np.asarray(valid_durations, dtype=float)
    validation_log = {
        "voice": config.TTS_VOICE,
        "rate": config.TTS_RATE,
        "pitch": config.TTS_PITCH,
        "sample_rate": config.SAMPLE_RATE,
        "synthesis_counts": synth_counts,
        "total_expected": len(rows),
        "total_valid": len(valid_durations),
        "failed_count": len(failed_files),
        "failed_files": failed_files,
        "raw_duration_sec_stats": {
            "min": float(np.min(dur_arr)) if len(dur_arr) else 0.0,
            "p05": float(np.percentile(dur_arr, 5)) if len(dur_arr) else 0.0,
            "median": float(np.median(dur_arr)) if len(dur_arr) else 0.0,
            "p95": float(np.percentile(dur_arr, 95)) if len(dur_arr) else 0.0,
            "max": float(np.max(dur_arr)) if len(dur_arr) else 0.0,
        },
    }

    out_log = config.RESULTS_METRICS_DIR / "tts_validation_log.json"
    out_log.write_text(json.dumps(validation_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved validation log: {out_log} ({len(valid_durations)}/{len(rows)} valid)")

    if failed_files:
        raise RuntimeError(f"Audio validation failed for {len(failed_files)} files: {failed_files[:5]}")


if __name__ == "__main__":
    main()
