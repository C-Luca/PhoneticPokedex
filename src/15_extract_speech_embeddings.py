"""Step 15: Frozen HuBERT embeddings of the English name audio (needs requirements-speech.txt).

HuBERT learned from unlabelled English audiobooks, without text, so it has no route to knowing what a Pokémon is.
Each clip is trimmed as in step 03 and every hidden layer is averaged over time: 13 layers x 768 values.
`random` holds the same network with untrained weights, as a control for what the architecture alone gives.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from transformers import AutoFeatureExtractor, HubertModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

MODEL_NAME = "facebook/hubert-base-ls960"
SAMPLE_RATE = 16000


def load_clip(species_id: int, name: str) -> np.ndarray:
    audio, _ = librosa.load(str(config.audio_path_for(species_id, name)), sr=SAMPLE_RATE, mono=True)
    return librosa.effects.trim(audio, top_db=config.TRIM_TOP_DB)[0]


def embed(model: HubertModel, inputs: list[torch.Tensor]) -> np.ndarray:
    """One clip at a time: this checkpoint does not support padded batches cleanly."""
    model.eval()
    with torch.inference_mode():
        return np.stack([
            torch.stack(model(x, output_hidden_states=True).hidden_states)[:, 0].mean(dim=1).numpy() for x in inputs
        ])


def main() -> None:
    start = time.perf_counter()
    config.set_global_seed()
    torch.manual_seed(config.RANDOM_STATE)
    species = pd.read_csv(config.DATA_PROCESSED_DIR / "pokemon_clean.csv").sort_values("species_id")
    clips = Parallel(n_jobs=8, prefer="threads")(
        delayed(load_clip)(s, n) for s, n in zip(species["species_id"], species["name"])
    )
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    inputs = [extractor(c, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values for c in clips]
    print(f"Audio ready after {time.perf_counter() - start:.0f}s", flush=True)

    model, info = HubertModel.from_pretrained(MODEL_NAME, output_loading_info=True)
    print("Weights not found in the checkpoint:", info["missing_keys"], flush=True)
    trained = embed(model, inputs)
    print(f"Trained model done after {time.perf_counter() - start:.0f}s", flush=True)
    random = embed(HubertModel(model.config), inputs)
    assert trained.shape == (len(species), 13, 768) and np.isfinite(trained).all() and np.isfinite(random).all()
    out = config.DATA_PROCESSED_DIR / "hubert_embeddings.npz"
    np.savez_compressed(out, species_id=species["species_id"].to_numpy(), hubert=trained, random=random)
    print(f"Saved {out} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
