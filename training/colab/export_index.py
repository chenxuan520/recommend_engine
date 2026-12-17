#!/usr/bin/env python3
"""Export FP16 + Int8 serving vector indexes, gzipped catalog metadata, and FP16 weights."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_audio_rec import build_route1_playlist_cf_embeddings, build_test_cases, eval_ranking_full

MAGIC = b"MAUD01\x00\x00"
HEADER_FMT = "<8sIIII"  # magic(8), version, num_songs, dim, dtype (24 bytes)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_fp16_index(path: Path, vecs: np.ndarray) -> None:
    n, d = vecs.shape
    header = struct.pack(HEADER_FMT, MAGIC, 1, n, d, 1)
    fp16 = vecs.astype("<f2", copy=False)
    with open(path, "wb") as f:
        f.write(header)
        f.write(fp16.tobytes(order="C"))
    expected_bytes = 24 + n * d * 2
    assert path.stat().st_size == expected_bytes, f"Unexpected fp16 size {path.stat().st_size} != {expected_bytes}"
    log(f"Wrote FP16 index: {path.name} ({path.stat().st_size / (1024**2):.2f} MiB, N={n}, D={d})")


def write_int8_index(path: Path, vecs: np.ndarray) -> None:
    n, d = vecs.shape
    max_abs = np.max(np.abs(vecs), axis=1).astype(np.float32)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype("<f4")
    q = np.clip(np.round(vecs / scales[:, None]), -127, 127).astype(np.int8)

    header = struct.pack(HEADER_FMT, MAGIC, 1, n, d, 2)
    with open(path, "wb") as f:
        f.write(header)
        f.write(scales.tobytes(order="C"))
        f.write(q.tobytes(order="C"))
    expected_bytes = 24 + n * 4 + n * d
    assert path.stat().st_size == expected_bytes, f"Unexpected int8 size {path.stat().st_size} != {expected_bytes}"
    log(f"Wrote Int8 index: {path.name} ({path.stat().st_size / (1024**2):.2f} MiB, N={n}, D={d})")


def read_and_dequantize(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        magic, version, n, d, dtype = struct.unpack(HEADER_FMT, f.read(24))
        assert magic == MAGIC and version == 1
        if dtype == 1:
            arr = np.frombuffer(f.read(n * d * 2), dtype="<f2").reshape(n, d).astype(np.float32)
        elif dtype == 2:
            scales = np.frombuffer(f.read(n * 4), dtype="<f4").reshape(n, 1)
            q = np.frombuffer(f.read(n * d), dtype=np.int8).reshape(n, d).astype(np.float32)
            arr = q * scales
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"
    export_dir = out_dir / "artifacts"
    export_dir.mkdir(parents=True, exist_ok=True)

    songs_meta = pd.read_parquet(data_dir / "songs_clean.parquet")
    splits = np.load(data_dir / "splits.npz")
    cand_idxs = np.load(out_dir / "cand_idxs.npy")
    z_fused = np.load(out_dir / "cand_z_fused.npy").astype(np.float32)

    # Sort exported serving index by descending popularity (n_playlists), tie-break song_id
    cand_df = songs_meta.iloc[cand_idxs].copy().reset_index(drop=True)
    sort_order = np.lexsort((cand_df["song_id"].to_numpy(dtype=np.int64), -cand_df["n_playlists"].to_numpy(dtype=np.int64)))

    cand_idxs_sorted = cand_idxs[sort_order]
    vecs_sorted = z_fused[sort_order]
    vecs_sorted /= np.maximum(np.linalg.norm(vecs_sorted, axis=1, keepdims=True), 1e-8)
    assert np.isfinite(vecs_sorted).all(), "Non-finite embedding values detected!"
    cand_df_sorted = cand_df.iloc[sort_order].reset_index(drop=True)

    fp16_path = export_dir / "music_audio_v1_fp16.bin"
    int8_path = export_dir / "music_audio_v1_int8.bin"
    write_fp16_index(fp16_path, vecs_sorted)
    write_int8_index(int8_path, vecs_sorted)

    # Verify quantization parity on test_playlists
    deq_fp16 = read_and_dequantize(fp16_path)
    deq_int8 = read_and_dequantize(int8_path)
    cos_err = 1.0 - np.sum(deq_fp16 * deq_int8, axis=1)
    log(f"FP16 vs Int8 mean cosine error={cos_err.mean():.6f}, max={cos_err.max():.6f}")

    warm_test_cases, cold_test_cases = build_test_cases(
        splits["test_pls"],
        splits["all_edge_pl"],
        splits["all_edge_song"],
        splits["is_warm_song"],
        splits["is_cold_test"],
    )
    cand_g2l = {int(g): i for i, g in enumerate(cand_idxs_sorted.tolist())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_fp16 = eval_ranking_full(torch.from_numpy(deq_fp16).to(device), cand_g2l, warm_test_cases)
    m_int8 = eval_ranking_full(torch.from_numpy(deq_int8).to(device), cand_g2l, warm_test_cases)
    delta_r20 = abs(m_fp16["recall@20"] - m_int8["recall@20"])
    log(
        f"Quantization parity: FP16 R@20={m_fp16['recall@20']:.5f} vs "
        f"Int8 R@20={m_int8['recall@20']:.5f} (delta={delta_r20:.5f})"
    )
    assert delta_r20 < 0.01, f"Int8 Recall@20 drop too large: {delta_r20:.5f}"

    # Evaluate leakage-free Hybrid Route1+2 (train CF SVD-256 + z_fused)
    cf_train_all = build_route1_playlist_cf_embeddings(
        splits["train_edge_pl"], splits["train_edge_song"], len(songs_meta), dim=256
    )
    cf_train_cand = cf_train_all[cand_idxs_sorted]
    hybrid_vecs = 0.55 * vecs_sorted + 0.85 * cf_train_cand
    hybrid_vecs /= np.maximum(np.linalg.norm(hybrid_vecs, axis=1, keepdims=True), 1e-8)
    hybrid_t = torch.from_numpy(hybrid_vecs).to(device)
    hybrid_warm = eval_ranking_full(hybrid_t, cand_g2l, warm_test_cases)
    hybrid_cold = eval_ranking_full(hybrid_t, cand_g2l, cold_test_cases, cold_only_pool=False)
    del hybrid_t
    log(
        f"Hybrid Audio+CF (leakage-free): warm R@20={hybrid_warm['recall@20']:.4f} "
        f"NDCG@20={hybrid_warm['ndcg@20']:.4f} | cold R@20={hybrid_cold['recall@20']:.4f} "
        f"R@50={hybrid_cold['recall@50']:.4f}"
    )

    # Export production Route 1 Playlist CF Int8 index (all playlist edges aligned to cand_idxs_sorted)
    cf_prod_all = build_route1_playlist_cf_embeddings(
        splits["all_edge_pl"], splits["all_edge_song"], len(songs_meta), dim=256
    )
    cf_prod_cand = cf_prod_all[cand_idxs_sorted]
    write_int8_index(export_dir / "music_cf_v1_int8.bin", cf_prod_cand)

    # Export compact gzipped catalog JSON aligned row-for-row with the binary index
    records = []
    for _, row in cand_df_sorted.iterrows():
        tags = row["top_tags"]
        tag_list = list(tags) if tags is not None else []
        records.append({
            "id": int(row["song_id"]),
            "n": str(row["name"]),
            "a": str(row["clean_artist"]),
            "l": str(row["language"]),
            "p": int(row["n_playlists"]),
            "t": tag_list[:3],
        })
    cat_path = export_dir / "music_catalog.json.gz"
    with gzip.open(cat_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(records, f, ensure_ascii=False, separators=(",", ":"))
    log(f"Wrote catalog: {cat_path.name} ({cat_path.stat().st_size / (1024**2):.2f} MiB, {len(records)} songs)")

    # Export lightweight FP16 checkpoint + audio_stats.json
    ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=False)
    fp16_state = {
        k: (v.half() if v.is_floating_point() else v)
        for k, v in ckpt["model_state_dict"].items()
    }
    ckpt_fp16 = {
        "epoch": ckpt["epoch"],
        "best_val_score": ckpt["best_val_score"],
        "audio_stats": ckpt["audio_stats"],
        "model_config": ckpt["model_config"],
        "model_state_dict": fp16_state,
    }
    ckpt_path = export_dir / "best_model_fp16.pt"
    torch.save(ckpt_fp16, ckpt_path)
    log(f"Wrote FP16 model: {ckpt_path.name} ({ckpt_path.stat().st_size / (1024**2):.2f} MiB)")

    # Copy eval outputs + audio_stats.json into artifacts folder for clean single-folder download
    with open(data_dir / "audio_stats.json", "r", encoding="utf-8") as f:
        audio_stats = json.load(f)
    with open(export_dir / "audio_stats.json", "w", encoding="utf-8") as f:
        json.dump(audio_stats, f, ensure_ascii=False, indent=2)

    with open(out_dir / "eval_report.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    rep["quantization_parity"] = {
        "fp16": m_fp16,
        "int8": m_int8,
        "abs_diff_recall20": float(delta_r20),
        "mean_cosine_error": float(cos_err.mean()),
    }
    rep["hybrid_audio_plus_cf"] = {
        "warm": hybrid_warm,
        "cold_full_pool": hybrid_cold,
    }
    with open(export_dir / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    (export_dir / "qualitative_samples.md").write_text(
        (out_dir / "qualitative_samples.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    if (out_dir / "train_history.json").exists():
        (export_dir / "train_history.json").write_text(
            (out_dir / "train_history.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    log(f"All serving artifacts ready in {export_dir}")


if __name__ == "__main__":
    main()
