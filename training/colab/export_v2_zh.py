#!/usr/bin/env python3
"""Export v2 Int8 serving vector indexes, unified catalog JSON.gz, and FP16 weights."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_audio_rec import build_test_cases, eval_ranking_full
from eval_v2_zh import build_route1_cf
from export_index import read_and_dequantize, write_fp16_index, write_int8_index


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work_v2")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"
    export_dir = out_dir / "artifacts_v2"
    export_dir.mkdir(parents=True, exist_ok=True)

    splits = np.load(data_dir / "splits_v2.npz")
    cand_idxs = np.load(out_dir / "cand_idxs_v2.npy")
    z_fused = np.load(out_dir / "cand_z_fused_v2.npy").astype(np.float32)
    cand_df = pd.read_parquet(out_dir / "cand_df_v2.parquet")

    # Sort serving rows by descending calibrated n_playlists (tie-break: S16k audio first, then song_id)
    is_audio_num = (cand_df["audio_row_idx"].to_numpy() < 0).astype(np.int64)
    sort_order = np.lexsort((
        cand_df["song_id"].to_numpy(dtype=np.int64),
        is_audio_num,
        -cand_df["n_playlists"].to_numpy(dtype=np.int64),
    ))
    cand_idxs_sorted = cand_idxs[sort_order]
    vecs_sorted = z_fused[sort_order]
    vecs_sorted /= np.maximum(np.linalg.norm(vecs_sorted, axis=1, keepdims=True), 1e-8)
    assert np.isfinite(vecs_sorted).all(), "Non-finite embedding values!"
    cand_df_sorted = cand_df.iloc[sort_order].reset_index(drop=True)

    # Check quantization parity via temporary FP16 file (keep disk light, only ship Int8 + optional FP16? ship Int8!)
    tmp_fp16 = out_dir / "_tmp_audio_v2_fp16.bin"
    int8_path = export_dir / "music_audio_v2_int8.bin"
    write_fp16_index(tmp_fp16, vecs_sorted)
    write_int8_index(int8_path, vecs_sorted)

    deq_fp16 = read_and_dequantize(tmp_fp16)
    deq_int8 = read_and_dequantize(int8_path)
    tmp_fp16.unlink()
    cos_err = 1.0 - np.sum(deq_fp16 * deq_int8, axis=1)
    log(f"FP16 vs Int8 cosine error: mean={cos_err.mean():.6f}, max={cos_err.max():.6f}")

    warm_test_cases, _ = build_test_cases(
        splits["test_pls"], splits["all_edge_pl"], splits["all_edge_song"], splits["is_warm_s16k"], splits["is_cold_test"]
    )
    cand_g2l = {int(g): i for i, g in enumerate(cand_idxs_sorted.tolist())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_fp16 = eval_ranking_full(torch.from_numpy(deq_fp16).to(device), cand_g2l, warm_test_cases)
    m_int8 = eval_ranking_full(torch.from_numpy(deq_int8).to(device), cand_g2l, warm_test_cases)
    delta_r20 = abs(m_fp16["recall@20"] - m_int8["recall@20"])
    log(f"Quantization parity (full v2 pool): FP16 R@20={m_fp16['recall@20']:.5f} vs Int8 R@20={m_int8['recall@20']:.5f} (diff={delta_r20:.5f})")
    assert delta_r20 < 0.01, f"Int8 Recall@20 drop too large: {delta_r20:.5f}"

    # Leakage-free Hybrid check
    n_total_songs = len(splits["is_warm_s16k"])
    all_tr_pl = np.concatenate([splits["train_s16k_pl"], splits["train_sp_pl"]])
    all_tr_song = np.concatenate([splits["train_s16k_song"], splits["train_sp_song"]])
    cf_train_all = build_route1_cf(all_tr_pl, all_tr_song, n_total_songs, dim=256)
    cf_train_cand = cf_train_all[cand_idxs_sorted]
    hyb = 0.55 * vecs_sorted + 0.85 * cf_train_cand
    hyb /= np.maximum(np.linalg.norm(hyb, axis=1, keepdims=True), 1e-8)
    hyb_t = torch.from_numpy(hyb).to(device)
    hyb_warm = eval_ranking_full(hyb_t, cand_g2l, warm_test_cases)
    del hyb_t
    log(f"Hybrid Route1+2 (leakage-free, full v2 pool): warm R@20={hyb_warm['recall@20']:.4f} NDCG@20={hyb_warm['ndcg@20']:.4f}")

    # Production Route 1 SVD Int8 over ALL deduplicated S16k + emo163 + Spotify 2025 playlists
    cf_prod_all = build_route1_cf(splits["all_edge_pl"], splits["all_edge_song"], n_total_songs, dim=256)
    cf_prod_cand = cf_prod_all[cand_idxs_sorted]
    write_int8_index(export_dir / "music_cf_v2_int8.bin", cf_prod_cand)

    # Export aligned compact catalog JSON.gz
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
    cat_path = export_dir / "music_catalog_v2.json.gz"
    with gzip.open(cat_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(records, f, ensure_ascii=False, separators=(",", ":"))
    log(f"Wrote catalog: {cat_path.name} ({cat_path.stat().st_size / (1024**2):.2f} MiB, {len(records):,} songs)")

    # Lightweight FP16 checkpoint
    ckpt = torch.load(out_dir / "best_model_v2.pt", map_location="cpu", weights_only=False)
    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["model_state_dict"].items()}
    ckpt_fp16 = {
        "epoch": ckpt["epoch"],
        "best_val_score": ckpt["best_val_score"],
        "audio_stats": ckpt["audio_stats"],
        "model_config": ckpt["model_config"],
        "model_state_dict": fp16_state,
    }
    ckpt_path = export_dir / "best_model_v2_fp16.pt"
    torch.save(ckpt_fp16, ckpt_path)
    log(f"Wrote FP16 model: {ckpt_path.name} ({ckpt_path.stat().st_size / (1024**2):.2f} MiB)")

    # Bundle reports into artifacts_v2
    with open(data_dir / "audio_stats_v2.json", "r", encoding="utf-8") as f:
        st_v2 = json.load(f)
    with open(export_dir / "audio_stats_v2.json", "w", encoding="utf-8") as f:
        json.dump(st_v2, f, ensure_ascii=False, indent=2)

    with open(out_dir / "eval_report_v2.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    rep["quantization_parity"] = {
        "fp16": m_fp16,
        "int8": m_int8,
        "abs_diff_recall20": float(delta_r20),
        "mean_cosine_error": float(cos_err.mean()),
    }
    rep["hybrid_audio_plus_cf_full_pool"] = hyb_warm
    with open(export_dir / "eval_report_v2.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    (export_dir / "qualitative_samples_v2.md").write_text(
        (out_dir / "qualitative_samples_v2.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    if (out_dir / "train_history_v2.json").exists():
        (export_dir / "train_history_v2.json").write_text(
            (out_dir / "train_history_v2.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    log(f"All v2 serving artifacts ready in {export_dir}")


if __name__ == "__main__":
    main()
