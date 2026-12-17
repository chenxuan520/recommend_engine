#!/usr/bin/env python3
"""Comprehensive quantitative + qualitative evaluation for MusicAudioRecNet."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from model import MusicAudioRecNet
from train_audio_rec import encode_catalog, load_array_adaptive


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_test_cases(
    test_pls: np.ndarray,
    all_edge_pl: np.ndarray,
    all_edge_song: np.ndarray,
    is_warm_song: np.ndarray,
    is_cold_test: np.ndarray,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    pl_set = set(test_pls.tolist())
    warm_by_pl: dict[int, list[int]] = defaultdict(list)
    cold_by_pl: dict[int, list[int]] = defaultdict(list)

    for p, s in zip(all_edge_pl.tolist(), all_edge_song.tolist()):
        if p in pl_set:
            if is_warm_song[s]:
                warm_by_pl[p].append(s)
            elif is_cold_test[s]:
                cold_by_pl[p].append(s)

    warm_eval: list[tuple[list[int], list[int]]] = []
    cold_eval: list[tuple[list[int], list[int]]] = []
    for p in sorted(pl_set):
        ws = sorted(warm_by_pl[p])
        if len(ws) >= 6:
            rng = np.random.default_rng(p + 30011)
            perm = rng.permutation(ws).tolist()
            n_seed = max(2, min(5, len(perm) // 2))
            warm_eval.append((perm[:n_seed], perm[n_seed:]))
        cs = sorted(cold_by_pl[p])
        if len(ws) >= 2 and cs:
            cold_eval.append((ws[:5], cs))
    return warm_eval, cold_eval


def eval_ranking_full(
    z_cand: torch.Tensor,
    cand_g2l: dict[int, int],
    cases: list[tuple[list[int], list[int]]],
    exclude_cold_from_warm: bool = False,
    cand_is_cold: np.ndarray | None = None,
    cold_only_pool: bool = False,
    ks: tuple[int, ...] = (20, 50),
) -> dict[str, float]:
    """Evaluate Recall@K, NDCG@20, HitRate@20, MRR@50.

    Note: for cold-start ranking across full catalog, seeds are warm songs (vectors from z_cand)
    and targets are cold_test songs; if cold_only_pool=False we evaluate across the FULL clean catalog!
    """
    if not cases:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0, "hitrate@20": 0.0, "mrr@50": 0.0, "n_cases": 0}

    device = z_cand.device
    z_f = z_cand.float()
    max_k = max(ks)

    queries = []
    excluded_list: list[list[int]] = []
    targets_list: list[set[int]] = []

    for seeds, tgts in cases:
        seed_locs = [cand_g2l[s] for s in seeds if s in cand_g2l]
        tgt_locs = {cand_g2l[t] for t in tgts if t in cand_g2l}
        if not seed_locs or not tgt_locs:
            continue
        q = F.normalize(z_f[seed_locs].mean(dim=0, keepdim=True), dim=-1)
        queries.append(q)
        excluded_list.append(seed_locs)
        targets_list.append(tgt_locs)

    if not queries:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0, "hitrate@20": 0.0, "mrr@50": 0.0, "n_cases": 0}

    q_mat = torch.cat(queries, dim=0).float()
    recalls = {k: [] for k in ks}
    ndcg20 = []
    hit20 = []
    mrr50 = []

    warm_mask_t = None
    if cold_only_pool and cand_is_cold is not None:
        warm_mask_t = torch.from_numpy(~cand_is_cold).to(device)

    bs = 256
    for s in range(0, len(q_mat), bs):
        e = min(s + bs, len(q_mat))
        sims = q_mat[s:e] @ z_f.t()
        if warm_mask_t is not None:
            sims[:, warm_mask_t] = -1e9
        for r_i in range(e - s):
            ex = excluded_list[s + r_i]
            sims[r_i, ex] = -1e9
        topk_idx = torch.topk(sims, k=max_k, dim=-1).indices.cpu().tolist()
        for r_i, ranked in enumerate(topk_idx):
            tgts = targets_list[s + r_i]
            for k in ks:
                hits = sum(1 for r in ranked[:k] if r in tgts)
                recalls[k].append(hits / len(tgts))
            hit20.append(1.0 if any(r in tgts for r in ranked[:20]) else 0.0)
            dcg = 0.0
            rr = 0.0
            for pos, r in enumerate(ranked[:50], start=1):
                if r in tgts:
                    if rr == 0.0:
                        rr = 1.0 / pos
                    if pos <= 20:
                        dcg += 1.0 / math.log2(pos + 1)
            ideal_len = min(20, len(tgts))
            idcg = sum(1.0 / math.log2(p + 1) for p in range(1, ideal_len + 1))
            ndcg20.append(dcg / idcg if idcg > 0 else 0.0)
            mrr50.append(rr)

    return {
        "recall@20": float(np.mean(recalls[20])),
        "recall@50": float(np.mean(recalls[50])),
        "ndcg@20": float(np.mean(ndcg20)),
        "hitrate@20": float(np.mean(hit20)),
        "mrr@50": float(np.mean(mrr50)),
        "n_cases": len(queries),
    }


def build_route1_playlist_cf_embeddings(
    train_pl: np.ndarray,
    train_song: np.ndarray,
    n_songs: int,
    dim: int = 256,
) -> np.ndarray:
    """Route 1 Baseline: Pure playlist co-occurrence TruncatedSVD(256) with BM25/TF-IDF weighting."""
    log("Building Route 1 Pure Playlist Collaborative Filtering baseline (TruncatedSVD-256)...")
    n_pl = int(train_pl.max()) + 1 if len(train_pl) else 1
    pl_deg = np.bincount(train_pl, minlength=n_pl).astype(np.float32)
    song_deg = np.bincount(train_song, minlength=n_songs).astype(np.float32)

    # TF-IDF + length normalization weights
    idf = np.log1p(n_pl / np.maximum(1.0, song_deg))
    weights = (1.0 / np.sqrt(np.maximum(1.0, pl_deg[train_pl]))) * idf[train_song]

    mat = sp.csr_matrix((weights, (train_song, train_pl)), shape=(n_songs, n_pl), dtype=np.float32)
    svd = TruncatedSVD(n_components=dim, n_iter=7, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    nz = norms[:, 0] > 1e-8
    emb[nz] /= norms[nz]
    emb[~nz] = 0.0
    log(f"Route 1 SVD explained variance sum: {float(svd.explained_variance_ratio_.sum()):.4f}, non-zero rows={int(nz.sum())}")
    return emb


def eval_tags_cold(
    tag_logits_audio: np.ndarray,
    raw_vgg_vecs: np.ndarray,
    tags_bin: np.ndarray,
    is_warm_song: np.ndarray,
    is_cold_test: np.ndarray,
    taxonomy: pd.DataFrame,
) -> dict:
    """Evaluate 74-tag Audio-Only ROC-AUC / mAP on unseen cold_test_songs vs Raw VGGish linear probe."""
    y_test = tags_bin[is_cold_test]
    p_trained = 1.0 / (1.0 + np.exp(-tag_logits_audio[is_cold_test]))

    # Fit fast regularized linear probe on subset of warm songs using raw VGGish as baseline
    rng = np.random.default_rng(42)
    warm_idxs = np.flatnonzero(is_warm_song)
    fit_idxs = rng.choice(warm_idxs, size=min(20000, len(warm_idxs)), replace=False)
    x_fit = raw_vgg_vecs[fit_idxs]
    x_test = raw_vgg_vecs[is_cold_test]

    aucs_tr, maps_tr = [], []
    aucs_vg, maps_vg = [], []
    by_group: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"auc": [], "ap": [], "vgg_auc": [], "vgg_ap": []})

    groups = taxonomy["group"].tolist()
    for j in range(tags_bin.shape[1]):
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

        yf = tags_bin[fit_idxs, j]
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

    group_summary = {
        g: {
            "trained_macro_auc": float(np.mean(v["auc"])),
            "trained_macro_ap": float(np.mean(v["ap"])),
            "raw_vggish_macro_auc": float(np.mean(v["vgg_auc"])) if v["vgg_auc"] else 0.0,
            "raw_vggish_macro_ap": float(np.mean(v["vgg_ap"])) if v["vgg_ap"] else 0.0,
            "n_tags": len(v["auc"]),
        }
        for g, v in by_group.items()
    }
    return {
        "trained_audio_macro_auc": float(np.mean(aucs_tr)),
        "trained_audio_macro_ap": float(np.mean(maps_tr)),
        "raw_vggish_probe_macro_auc": float(np.mean(aucs_vg)),
        "raw_vggish_probe_macro_ap": float(np.mean(maps_vg)),
        "n_evaluated_tags": len(aucs_tr),
        "by_group": group_summary,
    }


def spherical_kmeans_centers(seed_vecs: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    """Deterministic spherical K-Means++ matching Go recall_audio.go."""
    n = len(seed_vecs)
    if n <= k:
        return seed_vecs.copy()
    centers = [seed_vecs[0].copy()]
    # Furthest-point deterministic K-Means++ initialization
    for _ in range(1, k):
        c_mat = np.stack(centers, axis=0)
        max_sims = (seed_vecs @ c_mat.T).max(axis=1)
        next_idx = int(np.argmin(max_sims))
        centers.append(seed_vecs[next_idx].copy())
    c_mat = np.stack(centers, axis=0)

    for _ in range(iters):
        assign = np.argmax(seed_vecs @ c_mat.T, axis=1)
        new_centers = []
        for j in range(k):
            members = seed_vecs[assign == j]
            if len(members) > 0:
                mean_v = members.mean(axis=0)
                norm = np.linalg.norm(mean_v)
                new_centers.append(mean_v / norm if norm > 1e-8 else c_mat[j])
            else:
                new_centers.append(c_mat[j])
        c_mat = np.stack(new_centers, axis=0)
    return c_mat


def multi_interest_recommend(
    seed_local_idxs: list[int],
    cand_vecs: np.ndarray,
    cand_df: pd.DataFrame,
    top_n: int = 12,
    discovery_alpha: float = 0.0,
    max_per_artist: int = 2,
    lang_boost: float = 0.05,
    allowed_mask: np.ndarray | None = None,
) -> list[dict]:
    seed_vecs = cand_vecs[seed_local_idxs]
    if len(seed_local_idxs) <= 5:
        centers = seed_vecs
    else:
        k = min(5, max(2, len(seed_local_idxs) // 4))
        centers = spherical_kmeans_centers(seed_vecs, k)

    # Max similarity across interest clusters
    center_sims = cand_vecs @ centers.T  # (N, K)
    max_cluster_sim = center_sims.max(axis=1)

    # Top-2 seed affinity
    all_seed_sims = cand_vecs @ seed_vecs.T  # (N, S)
    if all_seed_sims.shape[1] >= 2:
        part = np.partition(all_seed_sims, -2, axis=1)[:, -2:]
        top2_mean_sim = part.mean(axis=1)
    else:
        top2_mean_sim = all_seed_sims[:, 0]

    # Language affinity bonus proportional to user seed language distribution
    seed_langs = cand_df.iloc[seed_local_idxs]["language"].tolist()
    lang_cnt = Counter(seed_langs)
    total_s = len(seed_langs)
    lang_weights = {l: c / total_s for l, c in lang_cnt.items()}
    cand_langs = cand_df["language"].tolist()
    lang_bonus = np.array([lang_boost * lang_weights.get(l, 0.0) for l in cand_langs], dtype=np.float32)

    n_pls = cand_df["n_playlists"].to_numpy(dtype=np.float32)
    pop_penalty = discovery_alpha * np.log1p(np.maximum(0.0, n_pls))

    scores = max_cluster_sim + 0.25 * top2_mean_sim + lang_bonus - pop_penalty

    if allowed_mask is not None:
        scores[~allowed_mask] = -1e9
    scores[seed_local_idxs] = -1e9

    seed_titles = set(cand_df.iloc[seed_local_idxs]["base_title"].tolist())
    order = np.argsort(-scores, kind="stable")

    results = []
    artist_counts: dict[str, int] = defaultdict(int)
    seen_titles = set(seed_titles)

    names = cand_df["name"].tolist()
    artists = cand_df["primary_artist"].tolist()
    base_titles = cand_df["base_title"].tolist()
    top_tags = cand_df["top_tags"].tolist()

    for idx in order.tolist():
        if scores[idx] < -1e8:
            break
        bt = base_titles[idx]
        if bt in seen_titles:
            continue
        art = str(artists[idx]).strip()
        if artist_counts[art.lower()] >= max_per_artist:
            continue
        seen_titles.add(bt)
        artist_counts[art.lower()] += 1
        results.append({
            "name": names[idx],
            "artist": art,
            "language": cand_langs[idx],
            "n_playlists": int(n_pls[idx]),
            "similarity": float(max_cluster_sim[idx]),
            "score": float(scores[idx]),
            "top_tags": list(top_tags[idx]) if top_tags[idx] is not None else [],
        })
        if len(results) >= top_n:
            break
    return results


def resolve_seed_queries(queries: list[str], cand_df: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Resolve user song queries against cleaned candidate table deterministically."""
    norm_col = cand_df["norm_title"].tolist()
    base_col = cand_df["base_title"].tolist()
    n_pl_col = cand_df["n_playlists"].to_numpy(dtype=np.int64)

    resolved_idxs: list[int] = []
    resolved_labels: list[str] = []

    for q in queries:
        ql = q.replace("《", "").replace("》", "").strip().lower()
        exact = [i for i, nt in enumerate(norm_col) if nt == ql]
        if not exact:
            exact = [i for i, bt in enumerate(base_col) if bt == ql]
        if not exact:
            exact = [i for i, nt in enumerate(norm_col) if ql in nt]
        if not exact:
            continue
        best_i = max(exact, key=lambda i: int(n_pl_col[i]))
        if best_i not in resolved_idxs:
            resolved_idxs.append(best_i)
            row = cand_df.iloc[best_i]
            resolved_labels.append(f"{row['name']} - {row['primary_artist']} (pl={int(row['n_playlists'])})")
    return resolved_idxs, resolved_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=False)
    stats = ckpt["audio_stats"]

    model = MusicAudioRecNet(
        mel_mean=stats["mel_mean"],
        mel_std=stats["mel_std"],
        **ckpt["model_config"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    log(f"Loaded best_model.pt from epoch {ckpt['epoch']} (val_composite={ckpt['best_val_score']:.5f})")

    songs_meta = pd.read_parquet(data_dir / "songs_clean.parquet")
    taxonomy = pd.read_parquet(data_dir / "tag_taxonomy.parquet")
    splits = np.load(data_dir / "splits.npz")
    mel = load_array_adaptive(data_dir / "mel_fp16.npy")
    vgg = load_array_adaptive(data_dir / "vggish_fp16.npy")
    text_emb = load_array_adaptive(data_dir / "text_emb_fp16.npy")
    has_vgg = np.load(data_dir / "has_vggish.npy")
    has_lyric = np.load(data_dir / "has_lyric.npy")
    tags_bin = np.load(data_dir / "tags_bin.npy")

    is_warm_song = splits["is_warm_song"]
    is_cold_test = splits["is_cold_test"]
    is_clean_candidate = songs_meta["is_clean_candidate"].to_numpy()
    mel_present = songs_meta["mel_present"].to_numpy()

    # Serving candidate pool: all clean candidates with spectrograms
    cand_mask = is_clean_candidate & mel_present
    assert int(is_cold_test.sum()) == int((is_cold_test & cand_mask).sum()), "cold_test must be in clean pool"

    # Encode full 169,148 catalog once
    all_idxs = np.arange(len(songs_meta), dtype=np.int32)
    z_audio_all, z_fused_all, tag_logits_audio = encode_catalog(
        model, mel, vgg, has_vgg, text_emb, has_lyric, all_idxs, device, batch_size=1024
    )

    cand_idxs = np.flatnonzero(cand_mask)
    cand_g2l = {int(g): i for i, g in enumerate(cand_idxs.tolist())}
    cand_is_cold = is_cold_test[cand_idxs]

    warm_test_cases, cold_test_cases = build_test_cases(
        splits["test_pls"],
        splits["all_edge_pl"],
        splits["all_edge_song"],
        is_warm_song,
        is_cold_test,
    )
    log(f"Test cases: warm_test_playlists={len(warm_test_cases)}, cold_test_playlists={len(cold_test_cases)}")

    # Prepare baselines on cand_idxs
    raw_vgg_all = np.array(vgg, dtype=np.float32).mean(axis=1)
    vgg_norms = np.linalg.norm(raw_vgg_all, axis=1, keepdims=True)
    nz_vgg = vgg_norms[:, 0] > 1e-8
    raw_vgg_all[nz_vgg] /= vgg_norms[nz_vgg]
    raw_vgg_cand = torch.from_numpy(raw_vgg_all[cand_idxs]).to(device)

    raw_txt_cand = torch.from_numpy(np.array(text_emb[cand_idxs], dtype=np.float32)).to(device)

    cf_all = build_route1_playlist_cf_embeddings(
        splits["train_edge_pl"], splits["train_edge_song"], len(songs_meta), dim=256
    )
    cf_cand = torch.from_numpy(cf_all[cand_idxs]).to(device)

    z_audio_cand = z_audio_all[cand_idxs]
    z_fused_cand = z_fused_all[cand_idxs]

    methods = {
        "raw_vggish_untrained": raw_vgg_cand,
        "raw_bge_text_untrained": raw_txt_cand,
        "route1_playlist_cf_svd256": cf_cand,
        "trained_audio_only_z_audio": z_audio_cand,
        "trained_multimodal_z_fused": z_fused_cand,
    }

    bench1_warm = {}
    bench2_cold_full_pool = {}
    bench2_cold_only_pool = {}
    for m_name, z_c in methods.items():
        bench1_warm[m_name] = eval_ranking_full(z_c, cand_g2l, warm_test_cases)
        bench2_cold_full_pool[m_name] = eval_ranking_full(z_c, cand_g2l, cold_test_cases, cold_only_pool=False)
        bench2_cold_only_pool[m_name] = eval_ranking_full(
            z_c, cand_g2l, cold_test_cases, cand_is_cold=cand_is_cold, cold_only_pool=True
        )

    tag_metrics = eval_tags_cold(
        tag_logits_audio.numpy(), raw_vgg_all, tags_bin, is_warm_song, is_cold_test, taxonomy
    )

    log("=== Benchmark 1: Test Playlists Warm Completion (Full Clean Catalog) ===")
    for m, r in bench1_warm.items():
        log(f"  {m:30s} | R@20={r['recall@20']:.4f} R@50={r['recall@50']:.4f} NDCG@20={r['ndcg@20']:.4f} MRR@50={r['mrr@50']:.4f}")

    log("=== Benchmark 2: Strict Zero-Shot Cold-Start (Unseen Songs, Full Clean Catalog) ===")
    for m, r in bench2_cold_full_pool.items():
        log(f"  {m:30s} | R@20={r['recall@20']:.4f} R@50={r['recall@50']:.4f} NDCG@20={r['ndcg@20']:.4f} MRR@50={r['mrr@50']:.4f}")

    log(
        f"=== Benchmark 2b: 74-Tag Audio-Only Probe on Cold Test Songs ===\n"
        f"  Trained z_audio macro ROC-AUC={tag_metrics['trained_audio_macro_auc']:.4f} mAP={tag_metrics['trained_audio_macro_ap']:.4f}\n"
        f"  Raw VGGish linear probe AUC={tag_metrics['raw_vggish_probe_macro_auc']:.4f} mAP={tag_metrics['raw_vggish_probe_macro_ap']:.4f}"
    )

    # Benchmark 3: Qualitative Multi-Interest Demos
    cand_df = songs_meta.iloc[cand_idxs].reset_index(drop=True)
    z_fused_np = z_fused_cand.cpu().numpy()
    z_audio_np = z_audio_cand.cpu().numpy()

    # Build 6 realistic test seed lists (auto-fallback to popular clean songs if a title is absent)
    def pick_popular(mask: np.ndarray, n: int = 3) -> list[int]:
        sub = cand_df.loc[mask].sort_values("n_playlists", ascending=False).head(n)
        return sub.index.tolist()

    folk_seeds, folk_labels = resolve_seed_queries(["写给黄淮", "可能否", "童话镇", "成都", "消愁", "理想三旬"], cand_df)
    if len(folk_seeds) < 3:
        extra = pick_popular((cand_df["language"] == "zh").to_numpy() & (cand_df["top_tags"].apply(lambda x: x is not None and "民谣" in x).to_numpy()), 3)
        for idx in extra:
            if idx not in folk_seeds:
                folk_seeds.append(idx)
                folk_labels.append(f"{cand_df.iloc[idx]['name']} - {cand_df.iloc[idx]['primary_artist']}")

    mando_seeds, mando_labels = resolve_seed_queries(["晴天", "十年", "黄昏", "浪人情歌", "平凡之路", "红玫瑰"], cand_df)
    if len(mando_seeds) < 3:
        mando_seeds = pick_popular((cand_df["language"] == "zh").to_numpy(), 4)
        mando_labels = [f"{cand_df.iloc[i]['name']} - {cand_df.iloc[i]['primary_artist']}" for i in mando_seeds]

    ost_seeds = pick_popular(
        cand_df["primary_artist"].str.contains("HOYO-MiX|陈致逸|久石让|Hans Zimmer", case=False, na=False).to_numpy()
        & (cand_df["language"] == "instrumental").to_numpy(),
        4,
    )
    if len(ost_seeds) < 3:
        ost_seeds = pick_popular((cand_df["language"] == "instrumental").to_numpy(), 4)
    ost_labels = [f"{cand_df.iloc[i]['name']} - {cand_df.iloc[i]['primary_artist']}" for i in ost_seeds]

    en_seeds = pick_popular((cand_df["language"] == "en").to_numpy(), 2)
    mixed_seeds = list(dict.fromkeys(folk_seeds[:2] + ost_seeds[:2] + en_seeds[:2]))
    mixed_labels = [f"{cand_df.iloc[i]['name']} - {cand_df.iloc[i]['primary_artist']} [{cand_df.iloc[i]['language']}]" for i in mixed_seeds]

    ja_seeds = pick_popular((cand_df["language"] == "ja").to_numpy(), 4)
    ja_labels = [f"{cand_df.iloc[i]['name']} - {cand_df.iloc[i]['primary_artist']}" for i in ja_seeds]

    cold_zh_pool = np.flatnonzero(cand_is_cold & (cand_df["language"].to_numpy() == "zh"))
    if len(cold_zh_pool) > 0:
        order_cold = np.argsort(-cand_df.iloc[cold_zh_pool]["n_playlists"].to_numpy())
        cold_seed_list = [int(cold_zh_pool[order_cold[0]])]
    else:
        cold_seed_list = [int(np.flatnonzero(cand_is_cold)[0])]
    cold_seed_labels = [
        f"{cand_df.iloc[i]['name']} - {cand_df.iloc[i]['primary_artist']} (UNSEEN cold_test, pl={int(cand_df.iloc[i]['n_playlists'])})"
        for i in cold_seed_list
    ]

    scenarios = [
        ("1. 华语民谣/热门歌单", folk_seeds[:3], folk_labels[:3], z_fused_np, None),
        ("2. 经典华语流行", mando_seeds[:4], mando_labels[:4], z_fused_np, None),
        ("3. 多口味混搭（华语民谣 + 游戏纯音乐 + 欧美，验证多兴趣聚类防串味）", mixed_seeds, mixed_labels, z_fused_np, None),
        ("4. 纯音乐 / 游戏原声（HOYO-MiX 等）", ost_seeds, ost_labels, z_fused_np, None),
        ("5. 日语 / ACG", ja_seeds, ja_labels, z_fused_np, None),
        ("6. 严格零样本冷启动（从未进过训练的歌，仅用 30s 纯音频 z_audio 检索）", cold_seed_list, cold_seed_labels, z_audio_np, None),
    ]

    qual_records = []
    md_lines = ["# 多模态音频推荐定性评测样例\n"]
    for title, s_idxs, s_labels, mat_np, mask in scenarios:
        if not s_idxs:
            continue
        bal = multi_interest_recommend(s_idxs, mat_np, cand_df, top_n=10, discovery_alpha=0.0, allowed_mask=mask)
        disc = multi_interest_recommend(s_idxs, mat_np, cand_df, top_n=10, discovery_alpha=0.08, allowed_mask=mask)
        qual_records.append({
            "scenario": title,
            "seeds": s_labels,
            "balanced": bal,
            "discovery": disc,
        })
        md_lines.append(f"## {title}\n")
        md_lines.append("**输入收藏种子**: " + " | ".join(s_labels) + "\n\n")
        md_lines.append("| 排名 | 均衡模式 (`discovery=0.0`) | 流行度(pl) | 挖宝模式 (`discovery=0.08`) | 流行度(pl) |\n")
        md_lines.append("|---:|---|---:|---|---:|\n")
        for r_i in range(max(len(bal), len(disc))):
            b_str = f"{bal[r_i]['name']} - {bal[r_i]['artist']} ({bal[r_i]['similarity']:.3f}, {','.join(bal[r_i]['top_tags'][:2])})" if r_i < len(bal) else "-"
            b_pl = bal[r_i]["n_playlists"] if r_i < len(bal) else 0
            d_str = f"{disc[r_i]['name']} - {disc[r_i]['artist']} ({disc[r_i]['similarity']:.3f}, {','.join(disc[r_i]['top_tags'][:2])})" if r_i < len(disc) else "-"
            d_pl = disc[r_i]["n_playlists"] if r_i < len(disc) else 0
            md_lines.append(f"| {r_i+1} | {b_str} | {b_pl} | {d_str} | {d_pl} |\n")
        md_lines.append("\n")

    with open(out_dir / "qualitative_samples.md", "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    report = {
        "checkpoint": {"epoch": int(ckpt["epoch"]), "val_composite": float(ckpt["best_val_score"])},
        "catalog": {"total_songs": int(len(songs_meta)), "clean_candidates": int(len(cand_idxs)), "cold_test_songs": int(is_cold_test.sum())},
        "benchmark1_warm_playlists": bench1_warm,
        "benchmark2_cold_start_full_pool": bench2_cold_full_pool,
        "benchmark2_cold_start_cold_only_pool": bench2_cold_only_pool,
        "benchmark2b_cold_74_tags": tag_metrics,
        "qualitative": qual_records,
    }
    with open(out_dir / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Save full-catalog clean fused + audio embeddings in temporary dir for export_index.py
    np.save(out_dir / "cand_idxs.npy", cand_idxs)
    np.save(out_dir / "cand_z_fused.npy", z_fused_cand.cpu().numpy().astype(np.float32))
    np.save(out_dir / "cand_z_audio.npy", z_audio_cand.cpu().numpy().astype(np.float32))
    log("Saved eval_report.json, qualitative_samples.md, and candidate embeddings.")


if __name__ == "__main__":
    main()
