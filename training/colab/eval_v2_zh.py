#!/usr/bin/env python3
"""Comprehensive quantitative + qualitative evaluation for MusicUnifiedRecNetV2."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_audio_rec import build_test_cases, eval_ranking_full, multi_interest_recommend, resolve_seed_queries
from model_v2 import MusicUnifiedRecNetV2
from train_v2_zh import build_generic_val_cases, encode_catalog_v2, load_array_adaptive


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_route1_cf(train_pl: np.ndarray, train_song: np.ndarray, n_songs: int, dim: int = 256) -> np.ndarray:
    log(f"Building Unified Route 1 Playlist CF TruncatedSVD-{dim} over {len(train_song):,} edges...")
    n_pl = int(train_pl.max()) + 1 if len(train_pl) else 1
    pl_deg = np.bincount(train_pl, minlength=n_pl).astype(np.float32)
    song_deg = np.bincount(train_song, minlength=n_songs).astype(np.float32)
    idf = np.log1p(n_pl / np.maximum(1.0, song_deg))
    weights = (1.0 / np.sqrt(np.maximum(1.0, pl_deg[train_pl]))) * idf[train_song]

    mat = sp.csr_matrix((weights, (train_song, train_pl)), shape=(n_songs, n_pl), dtype=np.float32)
    svd = TruncatedSVD(n_components=dim, n_iter=7, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    nz = norms[:, 0] > 1e-8
    emb[nz] /= norms[nz]
    emb[~nz] = 0.0
    log(f"SVD explained variance={float(svd.explained_variance_ratio_.sum()):.4f}, covered_songs={int(nz.sum()):,}/{n_songs:,}")
    return emb


def eval_tags_74_cold(
    tag_logits_audio: np.ndarray,
    raw_vgg_all: np.ndarray,
    tags_bin_74: np.ndarray,
    is_warm_s16k: np.ndarray,
    is_cold_test: np.ndarray,
    taxonomy: pd.DataFrame,
) -> dict:
    y_test = tags_bin_74[is_cold_test]
    p_trained = 1.0 / (1.0 + np.exp(-tag_logits_audio[is_cold_test]))

    rng = np.random.default_rng(42)
    warm_idxs = np.flatnonzero(is_warm_s16k)
    fit_idxs = rng.choice(warm_idxs, size=min(20000, len(warm_idxs)), replace=False)
    x_fit = raw_vgg_all[fit_idxs]
    x_test = raw_vgg_all[is_cold_test]

    aucs_tr, maps_tr, aucs_vg, maps_vg = [], [], [], []
    by_group = defaultdict(lambda: {"auc": [], "ap": [], "vgg_auc": [], "vgg_ap": []})
    groups = taxonomy["group"].tolist()

    for j in range(74):
        yt = y_test[:, j]
        if yt.sum() < 15 or (len(yt) - yt.sum()) < 15:
            continue
        auc_t = float(roc_auc_score(yt, p_trained[:, j]))
        ap_t = float(average_precision_score(yt, p_trained[:, j]))
        aucs_tr.append(auc_t)
        maps_tr.append(ap_t)
        grp = groups[j]
        by_group[grp]["auc"].append(auc_t)
        by_group[grp]["ap"].append(ap_t)

        yf = tags_bin_74[fit_idxs, j]
        if yf.sum() >= 10:
            clf = LogisticRegression(C=5.0, max_iter=100, solver="lbfgs")
            clf.fit(x_fit, yf)
            pv = clf.predict_proba(x_test)[:, 1]
            auc_v = float(roc_auc_score(yt, pv))
            ap_v = float(average_precision_score(yt, pv))
            aucs_vg.append(auc_v)
            maps_vg.append(ap_v)
            by_group[grp]["vgg_auc"].append(auc_v)
            by_group[grp]["vgg_ap"].append(ap_v)

    return {
        "trained_audio_macro_auc": float(np.mean(aucs_tr)),
        "trained_audio_macro_ap": float(np.mean(maps_tr)),
        "raw_vggish_probe_macro_auc": float(np.mean(aucs_vg)),
        "raw_vggish_probe_macro_ap": float(np.mean(maps_vg)),
        "n_evaluated_tags": len(aucs_tr),
        "by_group": {
            g: {
                "trained_macro_auc": float(np.mean(v["auc"])),
                "trained_macro_ap": float(np.mean(v["ap"])),
                "raw_vggish_macro_auc": float(np.mean(v["vgg_auc"])) if v["vgg_auc"] else 0.0,
                "n_tags": len(v["auc"]),
            }
            for g, v in by_group.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work_v2")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(out_dir / "best_model_v2.pt", map_location="cpu", weights_only=False)
    stats = ckpt["audio_stats"]
    model = MusicUnifiedRecNetV2(
        mel_mean=stats["mel_mean"],
        mel_std=stats["mel_std"],
        **ckpt["model_config"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    log(f"Loaded best_model_v2.pt (epoch={ckpt['epoch']}, val_composite={ckpt['best_val_score']:.5f})")

    songs_meta = pd.read_parquet(data_dir / "songs_v2.parquet")
    taxonomy = pd.read_parquet(data_dir / "tag_taxonomy.parquet")
    splits = np.load(data_dir / "splits_v2.npz")
    mel = load_array_adaptive(data_dir / "mel_fp16.npy")
    vgg = load_array_adaptive(data_dir / "vggish_fp16.npy")
    text_emb = load_array_adaptive(data_dir / "text_emb_fp16.npy")
    meta_feat = np.load(data_dir / "meta_feat_fp16.npy")
    artist_id = np.load(data_dir / "artist_id.npy")
    audio_row_idx = np.load(data_dir / "audio_row_idx.npy")
    has_vgg = np.load(data_dir / "has_vggish.npy")
    has_text = np.load(data_dir / "has_text.npy")
    tags_86 = np.load(data_dir / "tags_86.npy")

    is_warm_s16k = splits["is_warm_s16k"]
    is_cold_test = splits["is_cold_test"]
    is_clean_cand = songs_meta["is_clean_candidate"].to_numpy()
    is_zh = splits["is_zh"]
    is_s16k_row = songs_meta["source"].to_numpy() == "s16k"

    # Encode ALL clean candidate songs across v2 (~300k+)
    cand_mask = is_clean_cand
    cand_idxs = np.flatnonzero(cand_mask)
    cand_g2l = {int(g): i for i, g in enumerate(cand_idxs.tolist())}

    z_audio_cand, z_content_cand, z_fused_cand, tag_logits_a_cand, tag_logits_c_cand = encode_catalog_v2(
        model, mel, vgg, has_vgg, text_emb, meta_feat, artist_id, audio_row_idx, has_text, cand_idxs, device, batch_size=1024
    )

    # Also compute S16k-only slice for 100% apples-to-apples comparison against v1 (162,728 pool)
    s16k_cand_mask = is_clean_cand & is_s16k_row & (audio_row_idx >= 0)
    s16k_cand_idxs = np.flatnonzero(s16k_cand_mask)
    s16k_g2l = {int(g): i for i, g in enumerate(s16k_cand_idxs.tolist())}
    s16k_in_cand = np.array([cand_g2l[int(g)] for g in s16k_cand_idxs.tolist()], dtype=np.int64)
    s16k_in_cand_t = torch.from_numpy(s16k_in_cand).to(device)
    z_audio_s16k = z_audio_cand[s16k_in_cand_t]
    z_content_s16k = z_content_cand[s16k_in_cand_t]
    z_fused_s16k = z_fused_cand[s16k_in_cand_t]
    cand_is_cold_s16k = is_cold_test[s16k_cand_idxs]

    # Route 1 SVD baselines
    all_tr_pl = np.concatenate([splits["train_s16k_pl"], splits["train_sp_pl"]])
    all_tr_song = np.concatenate([splits["train_s16k_song"], splits["train_sp_song"]])
    cf_train_all = build_route1_cf(all_tr_pl, all_tr_song, len(songs_meta), dim=256)
    cf_cand = torch.from_numpy(cf_train_all[cand_idxs]).to(device)
    cf_s16k = cf_cand[s16k_in_cand_t]

    raw_txt_s16k = torch.from_numpy(np.array(text_emb[s16k_cand_idxs], dtype=np.float32)).to(device)
    raw_vgg_full_s16k = np.array(vgg, dtype=np.float32).mean(axis=1)
    vg_n = np.linalg.norm(raw_vgg_full_s16k, axis=1, keepdims=True)
    raw_vgg_full_s16k[vg_n[:, 0] > 1e-8] /= vg_n[vg_n[:, 0] > 1e-8]

    warm_test_cases, cold_test_cases = build_test_cases(
        splits["test_pls"], splits["all_edge_pl"], splits["all_edge_song"], is_warm_s16k, is_cold_test
    )

    # Benchmark 1 & 2: S16k 162k pool (direct vs v1)
    bench1_s16k = {}
    bench2_cold_full = {}
    bench2_cold_only = {}
    for name, zc in [
        ("route1_cf_svd256", cf_s16k),
        ("raw_bge_text", raw_txt_s16k),
        ("trained_audio_only_z_audio", z_audio_s16k),
        ("trained_content_only_z_content", z_content_s16k),
        ("trained_multimodal_z_fused", z_fused_s16k),
    ]:
        bench1_s16k[name] = eval_ranking_full(zc, s16k_g2l, warm_test_cases)
        bench2_cold_full[name] = eval_ranking_full(zc, s16k_g2l, cold_test_cases, cold_only_pool=False)
        bench2_cold_only[name] = eval_ranking_full(zc, s16k_g2l, cold_test_cases, cand_is_cold=cand_is_cold_s16k, cold_only_pool=True)

    # Benchmark 2b: 74-tag Audio-Only ROC-AUC on cold_test_songs
    # Map tag_logits back to full S16k index space cleanly
    n_s16k = int(is_s16k_row.sum())
    tag_logits_full = np.zeros((n_s16k, 86), dtype=np.float32)
    tag_logits_full[s16k_cand_idxs] = tag_logits_a_cand.numpy()[s16k_in_cand]
    tag_metrics = eval_tags_74_cold(
        tag_logits_full[:, :74], raw_vgg_full_s16k, tags_86[:n_s16k, :74], is_warm_s16k[:n_s16k], is_cold_test[:n_s16k], taxonomy
    )

    # Benchmark 3: Full v2 Catalog Benchmarks (~300k pool): S16k Chinese + Spotify 2025 Chinese + Cross-Modal
    zh_warm_test_cases = []
    for seeds, tgts in warm_test_cases:
        if sum(1 for g in seeds + tgts if is_zh[g]) >= 0.5 * len(seeds + tgts):
            zh_warm_test_cases.append((seeds, tgts))

    sp_elig_test = is_clean_cand & (~is_cold_test) & (~splits["is_cold_val"])
    sp_test_cases = build_generic_val_cases(
        splits["sp_test_pls"], splits["all_edge_pl"], splits["all_edge_song"], sp_elig_test
    )

    bench3_zh = {
        "s16k_warm_full_pool_z_fused": eval_ranking_full(z_fused_cand, cand_g2l, warm_test_cases),
        "s16k_zh_playlists_full_pool_z_fused": eval_ranking_full(z_fused_cand, cand_g2l, zh_warm_test_cases),
        "sp2025_zh_test_z_fused": eval_ranking_full(z_fused_cand, cand_g2l, sp_test_cases),
        "sp2025_zh_test_z_content_only": eval_ranking_full(z_content_cand, cand_g2l, sp_test_cases),
        "sp2025_zh_test_route1_cf": eval_ranking_full(cf_cand, cand_g2l, sp_test_cases),
    }

    # Cross-Modal Test: query S16k warm audio (z_audio) -> retrieve held-out Spotify 2025 non-audio Chinese targets (z_content)
    # Using s16k_g2l -> cand_g2l: measure how accurately audio vector matches content vector of same song on cold_test WITH lyrics!
    cold_with_txt = np.flatnonzero(is_cold_test & has_text)[:2000]
    cm_top1, cm_r10, cm_r20 = 0.0, 0.0, 0.0
    if len(cold_with_txt) > 50:
        cm_locs = torch.tensor([cand_g2l[int(g)] for g in cold_with_txt.tolist()], device=device)
        za_q = z_audio_cand[cm_locs]
        zc_p = z_content_cand[s16k_in_cand_t]
        # map target loc inside s16k_in_cand
        s16k_loc_map = {int(g): i for i, g in enumerate(s16k_cand_idxs.tolist())}
        tgt_pos = torch.tensor([s16k_loc_map[int(g)] for g in cold_with_txt.tolist()], device=device)
        sims_cm = za_q @ zc_p.t()
        top20_cm = torch.topk(sims_cm, k=20, dim=-1).indices
        cm_top1 = float((top20_cm[:, 0] == tgt_pos).float().mean().item())
        cm_r10 = float((top20_cm[:, :10] == tgt_pos.unsqueeze(1)).any(dim=1).float().mean().item())
        cm_r20 = float((top20_cm == tgt_pos.unsqueeze(1)).any(dim=1).float().mean().item())
    bench3_zh["cross_modal_audio_to_content_unseen_s16k"] = {
        "n_songs": int(len(cold_with_txt)), "top1": cm_top1, "recall@10": cm_r10, "recall@20": cm_r20
    }

    log("=== Benchmark 1: S16k Test Playlists (162k Pool vs v1) ===")
    for m, r in bench1_s16k.items():
        log(f"  {m:30s} | R@20={r['recall@20']:.4f} R@50={r['recall@50']:.4f} NDCG@20={r['ndcg@20']:.4f}")
    log("=== Benchmark 3: Expanded Chinese Catalog (~300k Pool) ===")
    for m, r in bench3_zh.items():
        log(f"  {m:40s} | {r}")

    # Populate missing top_tags on non-S16k clean candidates using tag_head_content probs (cols 6..73)
    cand_df = songs_meta.iloc[cand_idxs].copy().reset_index(drop=True)
    tag_zh_74 = taxonomy["zh"].tolist()
    probs_c = 1.0 / (1.0 + np.exp(-tag_logits_c_cand.numpy()[:, :74]))
    top_tags_out = []
    sources_l = cand_df["source"].tolist()
    orig_tags_l = cand_df["top_tags"].tolist()
    for i in range(len(cand_df)):
        ot = orig_tags_l[i]
        if sources_l[i] == "s16k" and ot is not None and len(ot) > 0:
            top_tags_out.append(list(ot)[:3])
        else:
            row_p = probs_c[i, 6:74]
            top2_rel = np.argsort(-row_p)[:2]
            top_tags_out.append(["华语"] + [tag_zh_74[6 + int(j)] for j in top2_rel])
    cand_df["top_tags"] = top_tags_out

    # Benchmark 4: Qualitative Demos (Classical Mandopop, Jay Chou, 2020-2025 Hits, Folk, Multi-Interest, Cold-Start)
    z_fused_np = z_fused_cand.cpu().numpy()
    z_audio_np = z_audio_cand.cpu().numpy()
    norm_col = cand_df["norm_title"].tolist()
    art_col = cand_df["clean_artist"].tolist()
    npl_col = cand_df["n_playlists"].to_numpy()

    def resolve_title_artist(queries: list[tuple[str, str]]) -> tuple[list[int], list[str]]:
        sidxs, slabels = [], []
        for qt, qa in queries:
            qtl = qt.lower()
            qal = qa.lower()
            hits = [i for i, nt in enumerate(norm_col) if (nt == qtl or qtl in nt) and qal in art_col[i].lower()]
            if not hits:
                hits = [i for i, nt in enumerate(norm_col) if nt == qtl]
            if not hits:
                continue
            bi = max(hits, key=lambda i: int(npl_col[i]))
            if bi not in sidxs:
                sidxs.append(bi)
                slabels.append(f"{cand_df.iloc[bi]['name']} - {cand_df.iloc[bi]['primary_artist']} [{cand_df.iloc[bi]['source']}, pl={int(npl_col[bi])}]")
        return sidxs, slabels

    jay_seeds, jay_labels = resolve_title_artist([("七里香", "周杰伦"), ("晴天", "周杰伦"), ("说好的幸福呢", "周杰伦"), ("夜曲", "周杰伦")])
    modern_seeds, modern_labels = resolve_title_artist([("披星戴月的想你", "告五人"), ("说谎", "林宥嘉"), ("永不失联的爱", "单依纯"), ("杀死那个石家庄人", "万能青年旅店")])
    folk_seeds, folk_labels = resolve_seed_queries(["写给黄淮", "可能否", "童话镇", "成都"], cand_df)

    cand_is_cold_all = is_cold_test[cand_idxs]
    cold_zh_idxs = np.flatnonzero(cand_is_cold_all & (cand_df["language"].to_numpy() == "zh"))
    cold_seed = [int(cold_zh_idxs[np.argmax(npl_col[cold_zh_idxs])])] if len(cold_zh_idxs) else [0]
    cold_label = [f"{cand_df.iloc[cold_seed[0]]['name']} - {cand_df.iloc[cold_seed[0]]['primary_artist']} (UNSEEN cold_test)"]

    scenarios = [
        ("1. 周杰伦经典全集检验（此前 v1 严重缺失）", jay_seeds, jay_labels, z_fused_np),
        ("2. 华语新生代与独立摇滚检验（林宥嘉/告五人/单依纯/万青）", modern_seeds, modern_labels, z_fused_np),
        ("3. 华语民谣热门检验（均衡 vs 挖宝）", folk_seeds[:3], folk_labels[:3], z_fused_np),
        ("4. 严格零样本冷启动（纯 30s 音频跨大曲库检索）", cold_seed, cold_label, z_audio_np),
    ]
    qual_records = []
    md_lines = ["# v2 华语扩充多模态音频推荐评测样例\n"]
    for title, s_idxs, s_labels, mat_np in scenarios:
        if not s_idxs:
            continue
        bal = multi_interest_recommend(s_idxs, mat_np, cand_df, top_n=10, discovery_alpha=-0.025)
        disc = multi_interest_recommend(s_idxs, mat_np, cand_df, top_n=10, discovery_alpha=0.05)
        qual_records.append({"scenario": title, "seeds": s_labels, "balanced": bal, "discovery": disc})
        md_lines.append(f"## {title}\n**输入**: " + " | ".join(s_labels) + "\n\n| 排名 | 均衡推荐 | pl | 掘新推荐 | pl |\n|---:|---|---:|---|---:|\n")
        for r_i in range(max(len(bal), len(disc))):
            bs = f"{bal[r_i]['name']} - {bal[r_i]['artist']} ({bal[r_i]['similarity']:.3f})" if r_i < len(bal) else "-"
            bp = bal[r_i]["n_playlists"] if r_i < len(bal) else 0
            ds = f"{disc[r_i]['name']} - {disc[r_i]['artist']} ({disc[r_i]['similarity']:.3f})" if r_i < len(disc) else "-"
            dp = disc[r_i]["n_playlists"] if r_i < len(disc) else 0
            md_lines.append(f"| {r_i+1} | {bs} | {bp} | {ds} | {dp} |\n")
        md_lines.append("\n")

    (out_dir / "qualitative_samples_v2.md").write_text("".join(md_lines), encoding="utf-8")

    with open(data_dir / "audio_stats_v2.json", "r", encoding="utf-8") as f:
        stats_v2 = json.load(f)

    report = {
        "checkpoint": {"epoch": int(ckpt["epoch"]), "val_composite": float(ckpt["best_val_score"])},
        "catalog_summary": {
            "total_songs": stats_v2["n_total"],
            "clean_candidates": stats_v2["n_clean_candidates"],
            "clean_zh": stats_v2["n_clean_zh"],
            "source_counts": stats_v2["source_counts"],
            "star_coverage": stats_v2["star_coverage"],
        },
        "benchmark1_s16k_warm_162k_pool": bench1_s16k,
        "benchmark2_s16k_cold_162k_pool": bench2_cold_full,
        "benchmark2_s16k_cold_only_pool": bench2_cold_only,
        "benchmark2b_cold_74_tags": tag_metrics,
        "benchmark3_expanded_zh_300k_pool": bench3_zh,
        "qualitative": qual_records,
    }
    with open(out_dir / "eval_report_v2.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Save candidate tensors & updated top_tags for export_v2_zh.py
    np.save(out_dir / "cand_idxs_v2.npy", cand_idxs)
    np.save(out_dir / "cand_z_fused_v2.npy", z_fused_np.astype(np.float32))
    cand_df.to_parquet(out_dir / "cand_df_v2.parquet", index=False)
    log("Saved eval_report_v2.json, qualitative_samples_v2.md, and candidate embeddings.")


if __name__ == "__main__":
    main()
