#!/usr/bin/env python3
"""Encode any new 30s audio track (local file or iTunes 30s preview URL) on CPU and find top matches."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "colab"))
from model import MusicAudioRecNet  # noqa: E402

MAGIC = b"MAUD01\x00\x00"
HEADER_FMT = "<8sIIII"


def load_index(index_path: Path) -> np.ndarray:
    with open(index_path, "rb") as f:
        magic, version, n, d, dtype = struct.unpack(HEADER_FMT, f.read(24))
        if magic != MAGIC or version != 1:
            raise ValueError(f"Invalid index header: {magic!r}, v{version}")
        if dtype == 1:
            vecs = np.frombuffer(f.read(n * d * 2), dtype="<f2").reshape(n, d).astype(np.float32)
        elif dtype == 2:
            scales = np.frombuffer(f.read(n * 4), dtype="<f4").reshape(n, 1)
            q = np.frombuffer(f.read(n * d), dtype=np.int8).reshape(n, d).astype(np.float32)
            vecs = q * scales
        else:
            raise ValueError(f"Unknown dtype {dtype}")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-8)


def fetch_itunes_preview(query: str, country: str = "tw") -> tuple[str, str, str]:
    url = "https://itunes.apple.com/search?" + urllib.parse.urlencode(
        {"term": query, "country": country, "media": "music", "limit": 3}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for r in data.get("results", []):
        if r.get("previewUrl"):
            return r["previewUrl"], str(r.get("trackName", query)), str(r.get("artistName", ""))
    raise RuntimeError(f"No iTunes preview found for {query!r} in country={country}")


def audio_to_logmel_64x469(audio_path: Path) -> np.ndarray:
    import librosa  # lazy import so model helpers work without librosa

    y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
    target_samples = 16000 * 30
    if len(y) > target_samples:
        start = (len(y) - target_samples) // 2
        y = y[start : start + target_samples]
    elif len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)))

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=16000,
        n_fft=2048,
        hop_length=1024,
        n_mels=64,
        fmin=0.0,
        fmax=8000.0,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=72.0)
    if mel_db.shape[1] > 469:
        mel_db = mel_db[:, :469]
    elif mel_db.shape[1] < 469:
        mel_db = np.pad(mel_db, ((0, 0), (0, 469 - mel_db.shape[1])), mode="constant", constant_values=-70.0)
    return mel_db.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=str, default="", help="Local audio file (.mp3/.wav/.m4a)")
    parser.add_argument("--itunes-query", type=str, default="", help="Search query to fetch 30s iTunes preview")
    parser.add_argument("--country", type=str, default="tw")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "artifacts" / "best_model_fp16.pt"))
    parser.add_argument("--index", type=str, default=str(ROOT_DIR / "artifacts" / "music_audio_v1_fp16.bin"))
    parser.add_argument("--catalog", type=str, default=str(ROOT_DIR / "artifacts" / "music_catalog.json.gz"))
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    if not args.audio and not args.itunes_query:
        parser.error("Provide either --audio or --itunes-query")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    stats = ckpt["audio_stats"]
    model = MusicAudioRecNet(
        mel_mean=stats["mel_mean"],
        mel_std=stats["mel_std"],
        **ckpt["model_config"],
    )
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.eval()

    title_label = args.audio
    if args.itunes_query:
        preview_url, tname, tartist = fetch_itunes_preview(args.itunes_query, args.country)
        title_label = f"{tname} - {tartist} (iTunes 30s preview)"
        with tempfile.NamedTemporaryFile(suffix=".m4a", delete=True) as tmp:
            req = urllib.request.Request(preview_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                tmp.write(resp.read())
            tmp.flush()
            mel_np = audio_to_logmel_64x469(Path(tmp.name))
    else:
        mel_np = audio_to_logmel_64x469(Path(args.audio))

    with torch.inference_mode():
        mel_t = torch.from_numpy(mel_np).unsqueeze(0)
        z = model.encode_audio(mel_t, vggish=None, has_vggish=None)[0].numpy().astype(np.float32)

    print(f"Encoded zero-shot audio embedding for: {title_label}")
    print(f"Norm={np.linalg.norm(z):.4f}, dim={z.shape[0]}")

    if Path(args.index).exists() and Path(args.catalog).exists():
        vecs = load_index(Path(args.index))
        with gzip.open(args.catalog, "rt", encoding="utf-8") as f:
            catalog = json.load(f)
        sims = vecs @ z
        top_idxs = np.argsort(-sims)[: args.topk]
        print(f"\nTop {args.topk} acoustically similar tracks:")
        for rank, idx in enumerate(top_idxs.tolist(), 1):
            row = catalog[idx]
            print(f"  {rank:2d}. {row['n']} - {row['a']} [{row['l']}] sim={sims[idx]:.4f} tags={row['t']}")


if __name__ == "__main__":
    main()
