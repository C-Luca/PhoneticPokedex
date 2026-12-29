"""Step 17: Same English names in a second synthetic voice (needs requirements-speech.txt).

Synthesises audio as in step 02, then extracts the step 03 acoustic features and the step 15 HuBERT embeddings.
Only the voice changes. Finished audio files are kept, so an interrupted run can be restarted.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from feature_utils import extract_acoustic_from_audio_path

step02 = importlib.import_module("02_generate_tts")
step15 = importlib.import_module("15_extract_speech_embeddings")


def acoustic_row(path: Path) -> dict[str, float]:
    return extract_acoustic_from_audio_path(path)[0]


def embed_part(inputs: list[torch.Tensor]) -> np.ndarray:
    torch.set_num_threads(3)
    return step15.embed(step15.HubertModel.from_pretrained(step15.MODEL_NAME), inputs)


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id")
    rows = [(int(s), str(n)) for s, n in zip(species["species_id"], species["name"])]

    # Sanity check on this environment: it must reproduce the stored features of the first voice.
    known = pd.read_csv(config.DATA_PROCESSED_DIR / "features_all.csv").set_index("species_id")
    sample = rows[::50]
    again = pd.DataFrame(Parallel(n_jobs=6)(delayed(acoustic_row)(config.audio_path_for(*r)) for r in sample))
    before = known.loc[[s for s, _ in sample], config.ACOUSTIC_FEATURE_COLS].to_numpy()
    worst = np.nanmax(np.abs(again[config.ACOUSTIC_FEATURE_COLS].to_numpy() - before) / (np.abs(before) + 1e-6))
    print(f"First-voice features reproduced, largest relative difference {worst:.1e}", flush=True)
    assert worst < 1e-2

    # Steps 02 and 15 read the voice and audio folder from config, so redirect both here.
    config.TTS_VOICE, config.DATA_AUDIO_DIR = config.TTS_VOICE_2, config.DATA_AUDIO_VOICE2_DIR
    config.DATA_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print(asyncio.run(step02.generate_all_tts(rows)), f"after {time.perf_counter() - start:.0f}s", flush=True)

    paths = [config.audio_path_for(*row) for row in rows]
    acoustic = pd.DataFrame(Parallel(n_jobs=10)(delayed(acoustic_row)(p) for p in paths))
    acoustic.insert(0, "species_id", species["species_id"].to_numpy())
    acoustic.to_csv(config.DATA_PROCESSED_DIR / "acoustic_features_voice2.csv", index=False)
    print(f"Acoustic features after {time.perf_counter() - start:.0f}s, missing values: {int(acoustic.isna().sum().sum())}", flush=True)

    extractor = step15.AutoFeatureExtractor.from_pretrained(step15.MODEL_NAME)
    clips = Parallel(n_jobs=8, prefer="threads")(delayed(step15.load_clip)(*row) for row in rows)
    inputs = [extractor(c, sampling_rate=step15.SAMPLE_RATE, return_tensors="pt").input_values for c in clips]
    parts = Parallel(n_jobs=5)(delayed(embed_part)(inputs[i : i + 197]) for i in range(0, len(inputs), 197))
    embeddings = np.concatenate(parts)
    assert embeddings.shape == (len(rows), 13, 768) and np.isfinite(embeddings).all()
    np.savez_compressed(config.DATA_PROCESSED_DIR / "hubert_embeddings_voice2.npz",
                        species_id=species["species_id"].to_numpy(), hubert=embeddings)
    print(f"Done in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
