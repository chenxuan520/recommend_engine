#!/usr/bin/env python3
"""Train MusicUnifiedRecNetV2 on S16k + emo163 + LIN3046 + Spotify 2025 + Spotify-Huge acoustics."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from model_v2 import MusicUnifiedRecNetV2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_pos_weights(tags_bin: np.ndarray, warm_mask: np.ndarray, max_pos_weight: float = 12.0) -> torch.Tensor:
    sub = tags_bin[warm_mask].astype(np.float64)
    pos = np.maximum(1.0, sub.sum(axis=0))
    neg = np.maximum(1.0, len(sub) - pos)
    pw = np.clip(np.sqrt(neg / pos), 1.0, max_pos_weight)
    return torch.tensor(pw, dtype=torch.float32)


def clip_loss_with_fn_mask(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    logit_scale: torch.Tensor,
    same_pl_mask: torch.Tensor,
) -> torch.Tensor:
    logits = logit_scale.float() * (z_a.float() @ z_b.float().t())
    b = logits.shape[0]
    diag_idx = torch.arange(b, device=logits.device)
    off_diag_fn = same_pl_mask.clone()
    off_diag_fn[diag_idx, diag_idx] = False

    logits_ab = logits.masked_fill(off_diag_fn, -1e4)
    logits_ba = logits.t().masked_fill(off_diag_fn.t(), -1e4)
    return 0.5 * (F.cross_entropy(logits_ab, diag_idx) + F.cross_entropy(logits_ba, diag_idx))


def align_loss_bidirectional(z_audio: torch.Tensor, z_content: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    za = z_audio.float()
    zc = z_content.float()
    logits = logit_scale.float() * (za @ zc.t())
    b = logits.shape[0]
    targets = torch.arange(b, device=logits.device)
    nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))
    cos_lock = (1.0 - (za.detach() * zc).sum(dim=-1)).mean()
    return nce + 0.5 * cos_lock


def load_array_adaptive(path: Path, force_mmap: bool = False) -> np.ndarray:
    if force_mmap:
        return np.load(path, mmap_mode="r")
    avail_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gb = int(line.split()[1]) / (1024 * 1024)
                    break
    except OSError:
        avail_gb = 0.0
    size_gb = path.stat().st_size / (1024 ** 3)
    if avail_gb > size_gb + 12.0:
        log(f"Loading {path.name} ({size_gb:.2f} GB) into RAM (MemAvailable={avail_gb:.1f} GB)...")
        return np.load(path)
    log(f"Memory-mapping {path.name} ({size_gb:.2f} GB, MemAvailable={avail_gb:.1f} GB)...")
    return np.load(path, mmap_mode="r")


class PlaylistSourceSampler:
    def __init__(
        self,
        edge_pl: np.ndarray,
        edge_song: np.ndarray,
        pl_weights: np.ndarray,
        song_inv_pop: np.ndarray,
        is_zh: np.ndarray,
        zh_pl_boost: float = 1.4,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        by_pl: dict[int, list[int]] = defaultdict(list)
        for p, s in zip(edge_pl.tolist(), edge_song.tolist()):
            by_pl[p].append(s)

        self.pl_ids = np.array([p for p, lst in sorted(by_pl.items()) if len(lst) >= 2], dtype=np.int32)
        self.pl_songs = [np.array(by_pl[p], dtype=np.int32) for p in self.pl_ids.tolist()]
        self.pl_song_probs = []
        raw_pw = np.empty(len(self.pl_ids), dtype=np.float64)
        for idx, arr in enumerate(self.pl_songs):
            w = song_inv_pop[arr].astype(np.float64)
            w /= w.sum()
            self.pl_song_probs.append(w)
            zh_frac = float(is_zh[arr].mean())
            raw_pw[idx] = float(pl_weights[self.pl_ids[idx]]) * (1.0 + (zh_pl_boost - 1.0) * zh_frac)

        self.n_playlists = len(self.pl_ids)
        self.pl_probs = raw_pw / raw_pw.sum() if self.n_playlists > 0 else np.empty(0, dtype=np.float64)

    def sample_pairs(self, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
        if n_pairs <= 0 or self.n_playlists == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        replace = n_pairs > self.n_playlists
        chosen = self.rng.choice(self.n_playlists, size=n_pairs, replace=replace, p=self.pl_probs)
        u = np.empty(n_pairs, dtype=np.int32)
        v = np.empty(n_pairs, dtype=np.int32)
        for k, pos in enumerate(chosen.tolist()):
            pair = self.rng.choice(self.pl_songs[pos], size=2, replace=False, p=self.pl_song_probs[pos])
            u[k] = pair[0]
            v[k] = pair[1]
        return u, v


class DualSourceBatchSamplerV2:
    """80% S16k+emo163 audio playlists, 20% Spotify 2025 Chinese playlists, with joint FN mask."""

    def __init__(
        self,
        tr_s16k_pl: np.ndarray,
        tr_s16k_song: np.ndarray,
        tr_sp_pl: np.ndarray,
        tr_sp_song: np.ndarray,
        pl_weights: np.ndarray,
        song_inv_pop: np.ndarray,
        is_zh: np.ndarray,
        warm_s16k_idxs: np.ndarray,
        n_total: int,
        sp_frac: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.warm_s16k_idxs = warm_s16k_idxs
        self.s16k_sampler = PlaylistSourceSampler(
            tr_s16k_pl, tr_s16k_song, pl_weights, song_inv_pop, is_zh, zh_pl_boost=1.4, seed=seed
        )
        self.sp_sampler = PlaylistSourceSampler(
            tr_sp_pl, tr_sp_song, pl_weights, song_inv_pop, is_zh, zh_pl_boost=1.6, seed=seed + 1
        )
        self.sp_frac = sp_frac if self.sp_sampler.n_playlists > 50 else 0.0

        all_pl = np.concatenate([tr_s16k_pl, tr_sp_pl])
        all_song = np.concatenate([tr_s16k_song, tr_sp_song])
        n_pl_total = int(all_pl.max()) + 1 if len(all_pl) else 1
        ones = np.ones(len(all_song), dtype=np.float32)
        self.song_pl_csr = sp.csr_matrix((ones, (all_song, all_pl)), shape=(n_total, n_pl_total))
        log(
            f"DualSourceBatchSamplerV2: s16k_pls={self.s16k_sampler.n_playlists:,}, "
            f"sp2025_pls={self.sp_sampler.n_playlists:,}, sp_frac={self.sp_frac:.2f}"
        )

    def sample_batch(self, pair_bs: int, aux_bs: int) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
        bs_sp = int(round(pair_bs * self.sp_frac))
        bs_s16k = pair_bs - bs_sp

        u1, v1 = self.s16k_sampler.sample_pairs(bs_s16k)
        if bs_sp > 0:
            u2, v2 = self.sp_sampler.sample_pairs(bs_sp)
            u = np.concatenate([u1, u2])
            v = np.concatenate([v1, v2])
        else:
            u, v = u1, v1

        co_uv = (self.song_pl_csr[u] @ self.song_pl_csr[v].T).toarray() > 0
        same_uv = u[:, None] == v[None, :]
        fn_mask = np.logical_or(co_uv, same_uv)
        aux = self.rng.choice(self.warm_s16k_idxs, size=aux_bs, replace=False) if aux_bs > 0 else np.empty(0, dtype=np.int32)
        return u, v, bs_s16k, fn_mask, aux


@torch.inference_mode()
def encode_catalog_v2(
    model: MusicUnifiedRecNetV2,
    mel: np.ndarray,
    vgg: np.ndarray,
    has_vgg: np.ndarray,
    text_emb: np.ndarray,
    meta_feat: np.ndarray,
    artist_id: np.ndarray,
    audio_row_idx: np.ndarray,
    has_text: np.ndarray,
    idxs: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode selected global song indices into z_audio, z_content, z_fused (GPU) and tag logits (CPU)."""
    model.eval()
    n = len(idxs)
    z_audio = torch.empty((n, model.emb_dim), dtype=torch.float32, device=device)
    z_content = torch.empty((n, model.emb_dim), dtype=torch.float32, device=device)
    z_fused = torch.empty((n, model.emb_dim), dtype=torch.float32, device=device)
    tag_logits_audio = torch.empty((n, model.num_tags), dtype=torch.float32, device="cpu")
    tag_logits_content = torch.empty((n, model.num_tags), dtype=torch.float32, device="cpu")

    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_idx = idxs[s:e]
        b_txt = torch.from_numpy(np.array(text_emb[b_idx])).to(device, non_blocking=True)
        b_mf = torch.from_numpy(np.array(meta_feat[b_idx])).to(device, non_blocking=True)
        b_aid = torch.from_numpy(artist_id[b_idx]).to(device, non_blocking=True)
        b_ht = torch.from_numpy(has_text[b_idx]).to(device, non_blocking=True)

        b_ar = audio_row_idx[b_idx]
        au_mask_np = b_ar >= 0
        if au_mask_np.any():
            au_local = np.flatnonzero(au_mask_np)
            ar_valid = b_ar[au_mask_np]
            au_sub_idx = torch.from_numpy(au_local).long().to(device, non_blocking=True)
            mel_sub = torch.from_numpy(np.array(mel[ar_valid])).to(device, non_blocking=True)
            vgg_sub = torch.from_numpy(np.array(vgg[ar_valid])).to(device, non_blocking=True)
            hv_sub = torch.from_numpy(has_vgg[ar_valid]).to(device, non_blocking=True)
        else:
            au_sub_idx = mel_sub = vgg_sub = hv_sub = None

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model.forward_batch(b_txt, b_mf, b_aid, b_ht, au_sub_idx, mel_sub, vgg_sub, hv_sub)
        z_audio[s:e] = out["z_audio"].float()
        z_content[s:e] = out["z_content"].float()
        z_fused[s:e] = out["z_fused"].float()
        tag_logits_audio[s:e] = out["tag_logits_audio"].float().cpu()
        tag_logits_content[s:e] = out["tag_logits_content"].float().cpu()

    return z_audio, z_content, z_fused, tag_logits_audio, tag_logits_content


def eval_playlist_ranking(
    z_cand: torch.Tensor,
    cand_g2l: dict[int, int],
    playlists_eval: list[tuple[list[int], list[int]]],
    ks: tuple[int, ...] = (20, 50),
) -> dict[str, float]:
    if not playlists_eval:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0, "n_eval_playlists": 0}

    z_cand_f = z_cand.float()
    max_k = max(ks)
    queries = []
    excluded_locals: list[list[int]] = []
    targets_list: list[set[int]] = []

    for seeds, targets in playlists_eval:
        seed_locs = [cand_g2l[s] for s in seeds if s in cand_g2l]
        tgt_locs = {cand_g2l[t] for t in targets if t in cand_g2l}
        if not seed_locs or not tgt_locs:
            continue
        q = F.normalize(z_cand_f[seed_locs].mean(dim=0, keepdim=True), dim=-1)
        queries.append(q)
        excluded_locals.append(seed_locs)
        targets_list.append(tgt_locs)

    if not queries:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0, "n_eval_playlists": 0}

    q_mat = torch.cat(queries, dim=0).float()
    recalls = {k: [] for k in ks}
    ndcg20 = []

    bs = 256
    for s in range(0, len(q_mat), bs):
        e = min(s + bs, len(q_mat))
        sims = q_mat[s:e] @ z_cand_f.t()
        for row_i in range(e - s):
            ex = excluded_locals[s + row_i]
            sims[row_i, ex] = -1e9
        topk_idx = torch.topk(sims, k=max_k, dim=-1).indices.cpu().tolist()
        for row_i, ranked in enumerate(topk_idx):
            tgts = targets_list[s + row_i]
            for k in ks:
                hits = sum(1 for r in ranked[:k] if r in tgts)
                recalls[k].append(hits / len(tgts))
            dcg = 0.0
            for rank_pos, r in enumerate(ranked[:20], start=1):
                if r in tgts:
                    dcg += 1.0 / math.log2(rank_pos + 1)
            ideal_len = min(20, len(tgts))
            idcg = sum(1.0 / math.log2(p + 1) for p in range(1, ideal_len + 1))
            ndcg20.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"recall@{k}": float(np.mean(recalls[k])) for k in ks
    } | {"ndcg@20": float(np.mean(ndcg20)), "n_eval_playlists": len(queries)}


def build_s16k_val_cases(
    val_pls: np.ndarray,
    all_edge_pl: np.ndarray,
    all_edge_song: np.ndarray,
    is_warm_s16k: np.ndarray,
    is_cold_val: np.ndarray,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    pl_set = set(val_pls.tolist())
    warm_by_pl: dict[int, list[int]] = defaultdict(list)
    cold_by_pl: dict[int, list[int]] = defaultdict(list)
    for p, s in zip(all_edge_pl.tolist(), all_edge_song.tolist()):
        if p in pl_set:
            if is_warm_s16k[s]:
                warm_by_pl[p].append(s)
            elif is_cold_val[s]:
                cold_by_pl[p].append(s)

    warm_eval, cold_eval = [], []
    for p in sorted(pl_set):
        ws = sorted(warm_by_pl[p])
        if len(ws) >= 6:
            rng = np.random.default_rng(p + 10007)
            perm = rng.permutation(ws).tolist()
            n_seed = max(2, min(5, len(perm) // 2))
            warm_eval.append((perm[:n_seed], perm[n_seed:]))
        cs = sorted(cold_by_pl[p])
        if len(ws) >= 2 and cs:
            cold_eval.append((ws[:5], cs))
    return warm_eval, cold_eval


def build_generic_val_cases(
    pls: np.ndarray,
    all_edge_pl: np.ndarray,
    all_edge_song: np.ndarray,
    eligible_song_mask: np.ndarray,
) -> list[tuple[list[int], list[int]]]:
    pl_set = set(pls.tolist())
    by_pl: dict[int, list[int]] = defaultdict(list)
    for p, s in zip(all_edge_pl.tolist(), all_edge_song.tolist()):
        if p in pl_set and eligible_song_mask[s]:
            by_pl[p].append(s)
    cases = []
    for p in sorted(pl_set):
        ss = sorted(by_pl[p])
        if len(ss) >= 5:
            rng = np.random.default_rng(p + 20017)
            perm = rng.permutation(ss).tolist()
            n_seed = max(2, min(5, len(perm) // 2))
            cases.append((perm[:n_seed], perm[n_seed:]))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work_v2")
    parser.add_argument("--epochs", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--pair-bs", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--aux-bs", type=int, default=0, help="0 = auto by GPU VRAM")
    parser.add_argument("--lr", type=float, default=0.0, help="0 = auto by GPU VRAM")
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--bench-steps", type=int, default=0, help="Run N benchmark steps and exit cleanly")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0

    # Auto-scale compute hyperparameters by detected GPU tier
    if vram_gb >= 36.0:  # A100
        auto_bs, auto_aux, auto_ep, auto_st, auto_lr = 512, 128, 36, 550, 1.5e-3
    elif vram_gb >= 20.0:  # L4 / G4
        auto_bs, auto_aux, auto_ep, auto_st, auto_lr = 224, 48, 22, 420, 1.3e-3
    else:  # T4 or CPU
        auto_bs, auto_aux, auto_ep, auto_st, auto_lr = 224, 96, 20, 400, 1.2e-3

    pair_bs = args.pair_bs if args.pair_bs > 0 else auto_bs
    aux_bs = args.aux_bs if args.aux_bs > 0 else auto_aux
    epochs = args.epochs if args.epochs > 0 else auto_ep
    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch > 0 else auto_st
    lr = args.lr if args.lr > 0 else auto_lr

    log(f"Device={device}, VRAM={vram_gb:.1f} GB | pair_bs={pair_bs}, aux_bs={aux_bs}, epochs={epochs}, steps={steps_per_epoch}, lr={lr}")

    with open(data_dir / "audio_stats_v2.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    songs_meta = pd.read_parquet(data_dir / "songs_v2.parquet")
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
    is_cold_val = splits["is_cold_val"]
    is_clean_candidate = songs_meta["is_clean_candidate"].to_numpy()
    is_zh = splits["is_zh"]
    n_total = len(songs_meta)

    warm_s16k_idxs = np.flatnonzero(is_warm_s16k).astype(np.int32)
    sampler = DualSourceBatchSamplerV2(
        tr_s16k_pl=splits["train_s16k_pl"],
        tr_s16k_song=splits["train_s16k_song"],
        tr_sp_pl=splits["train_sp_pl"],
        tr_sp_song=splits["train_sp_song"],
        pl_weights=splits["pl_weights"],
        song_inv_pop=splits["song_inv_pop"],
        is_zh=is_zh,
        warm_s16k_idxs=warm_s16k_idxs,
        n_total=n_total,
        sp_frac=0.20,
        seed=args.seed,
    )

    val_s16k_warm, val_s16k_cold = build_s16k_val_cases(
        splits["val_pls"], splits["all_edge_pl"], splits["all_edge_song"], is_warm_s16k, is_cold_val
    )
    sp_elig_song = is_clean_candidate & (~splits["is_cold_test"]) & (~is_cold_val)
    val_sp_zh = build_generic_val_cases(
        splits["sp_val_pls"], splits["all_edge_pl"], splits["all_edge_song"], sp_elig_song
    )
    log(f"Val cases: s16k_warm={len(val_s16k_warm)}, s16k_cold={len(val_s16k_cold)}, sp2025_zh={len(val_sp_zh)}")

    model = MusicUnifiedRecNetV2(
        num_artists=int(stats["num_artists"]),
        mel_mean=stats["mel_mean"],
        mel_std=stats["mel_std"],
        emb_dim=256,
        text_dim=512,
        meta_dim=22,
        num_tags=86,
    ).to(device)
    if device.type == "cuda":
        model.mel_backbone.to(memory_format=torch.channels_last)
    n_params = model.parameter_count()
    log(f"MusicUnifiedRecNetV2 trainable params: {n_params:,}")
    assert 20_000_000 <= n_params <= 45_000_000, f"Parameter count out of range: {n_params}"

    pos_weights = compute_pos_weights(tags_86, is_warm_s16k).to(device)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(120, int(0.05 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Validation candidate indices: clean_v2 | cold_val (split S16k slice for apples-to-apples check)
    is_s16k_row = songs_meta["source"].to_numpy() == "s16k"
    s16k_eval_mask = (is_s16k_row & is_clean_candidate & (audio_row_idx >= 0)) | is_cold_val
    s16k_eval_idxs = np.flatnonzero(s16k_eval_mask)
    s16k_g2l = {int(g): i for i, g in enumerate(s16k_eval_idxs.tolist())}

    full_eval_mask = is_clean_candidate | is_cold_val
    full_eval_idxs = np.flatnonzero(full_eval_mask)
    full_g2l = {int(g): i for i, g in enumerate(full_eval_idxs.tolist())}

    def iter_prefetched_batches(num_steps: int):
        pin = device.type == "cuda"
        q: queue.Queue = queue.Queue(maxsize=3)
        stop_evt = threading.Event()

        def producer() -> None:
            try:
                for _ in range(num_steps):
                    if stop_evt.is_set():
                        break
                    u_np, v_np, bs_s16k, fn_np, aux_np = sampler.sample_batch(pair_bs, aux_bs)
                    all_ids = np.concatenate([u_np, v_np, aux_np])
                    uniq_ids, inv_idx = np.unique(all_ids, return_inverse=True)

                    b_txt = torch.from_numpy(np.array(text_emb[uniq_ids]))
                    b_mf = torch.from_numpy(np.array(meta_feat[uniq_ids]))
                    b_aid = torch.from_numpy(artist_id[uniq_ids])
                    b_ht = torch.from_numpy(has_text[uniq_ids])
                    b_tags = torch.from_numpy(tags_86[uniq_ids]).float()
                    b_warm = torch.from_numpy(is_warm_s16k[uniq_ids])

                    b_ar = audio_row_idx[uniq_ids]
                    au_mask_np = b_ar >= 0
                    au_local = np.flatnonzero(au_mask_np)
                    ar_valid = b_ar[au_mask_np]
                    au_sub_idx = torch.from_numpy(au_local).long()
                    mel_sub = torch.from_numpy(np.array(mel[ar_valid])) if len(ar_valid) else torch.empty((0, 64, 469), dtype=torch.float16)
                    vgg_sub = torch.from_numpy(np.array(vgg[ar_valid])) if len(ar_valid) else torch.empty((0, 31, 128), dtype=torch.uint8)
                    hv_sub = torch.from_numpy(has_vgg[ar_valid]) if len(ar_valid) else torch.empty((0,), dtype=torch.bool)

                    inv_t = torch.from_numpy(inv_idx).long()
                    fn_t = torch.from_numpy(fn_np)

                    if pin:
                        b_txt = b_txt.pin_memory()
                        b_mf = b_mf.pin_memory()
                        b_aid = b_aid.pin_memory()
                        b_ht = b_ht.pin_memory()
                        b_tags = b_tags.pin_memory()
                        b_warm = b_warm.pin_memory()
                        au_sub_idx = au_sub_idx.pin_memory()
                        mel_sub = mel_sub.pin_memory()
                        vgg_sub = vgg_sub.pin_memory()
                        hv_sub = hv_sub.pin_memory()
                        inv_t = inv_t.pin_memory()
                        fn_t = fn_t.pin_memory()

                    batch = (bs_s16k, b_txt, b_mf, b_aid, b_ht, b_tags, b_warm, au_sub_idx, mel_sub, vgg_sub, hv_sub, inv_t, fn_t)
                    while not stop_evt.is_set():
                        try:
                            q.put(("ok", batch), timeout=0.2)
                            break
                        except queue.Full:
                            continue
                if not stop_evt.is_set():
                    q.put(("done", None))
            except Exception as exc:
                try:
                    q.put(("err", exc), timeout=1.0)
                except queue.Full:
                    pass

        worker = threading.Thread(target=producer, daemon=True)
        worker.start()
        try:
            while True:
                kind, payload = q.get()
                if kind == "done":
                    break
                if kind == "err":
                    raise payload
                yield payload
        finally:
            stop_evt.set()
            worker.join(timeout=5.0)

    def run_train_step(batch) -> tuple[float, float, float, float, float, float]:
        bs_s16k, b_txt, b_mf, b_aid, b_ht, b_tags, b_warm, au_sub_idx, mel_sub, vgg_sub, hv_sub, inv_t, fn_t = batch
        b_txt = b_txt.to(device, non_blocking=True)
        b_mf = b_mf.to(device, non_blocking=True)
        b_aid = b_aid.to(device, non_blocking=True)
        b_ht = b_ht.to(device, non_blocking=True)
        b_tags = b_tags.to(device, non_blocking=True)
        b_warm = b_warm.to(device, non_blocking=True)
        au_sub_idx = au_sub_idx.to(device, non_blocking=True)
        mel_sub = mel_sub.to(device, non_blocking=True)
        vgg_sub = vgg_sub.to(device, non_blocking=True)
        hv_sub = hv_sub.to(device, non_blocking=True)
        inv_t = inv_t.to(device, non_blocking=True)
        fn_t = fn_t.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model.forward_batch(b_txt, b_mf, b_aid, b_ht, au_sub_idx, mel_sub, vgg_sub, hv_sub)
            scale = out["logit_scale"]

            idx_u = inv_t[:pair_bs]
            idx_v = inv_t[pair_bs : 2 * pair_bs]

            l_pl_fused = clip_loss_with_fn_mask(out["z_fused"][idx_u], out["z_fused"][idx_v], scale, fn_t)
            l_pl_content = clip_loss_with_fn_mask(out["z_content"][idx_u], out["z_content"][idx_v], scale, fn_t)
            if bs_s16k >= 8:
                l_pl_audio = clip_loss_with_fn_mask(
                    out["z_audio"][idx_u[:bs_s16k]],
                    out["z_audio"][idx_v[:bs_s16k]],
                    scale,
                    fn_t[:bs_s16k, :bs_s16k],
                )
            else:
                l_pl_audio = l_pl_fused * 0.0

            align_mask = out["has_audio"] & b_ht
            if align_mask.sum() >= 8:
                l_align = align_loss_bidirectional(out["z_audio"][align_mask], out["z_content"][align_mask], scale)
            else:
                l_align = l_pl_fused * 0.0

            tag_m = b_warm & out["has_audio"]
            if tag_m.any():
                l_tag_a = F.binary_cross_entropy_with_logits(
                    out["tag_logits_audio"][tag_m].float(), b_tags[tag_m], pos_weight=pos_weights
                )
                l_tag_c = F.binary_cross_entropy_with_logits(
                    out["tag_logits_content"][tag_m].float(), b_tags[tag_m], pos_weight=pos_weights
                )
                l_tag_f = F.binary_cross_entropy_with_logits(
                    out["tag_logits_fused"][tag_m].float(), b_tags[tag_m], pos_weight=pos_weights
                )
                l_tag = (l_tag_a + l_tag_c + l_tag_f) / 3.0
            else:
                l_tag = l_pl_fused * 0.0

            loss = l_pl_fused + 0.7 * l_pl_audio + 0.6 * l_pl_content + 0.45 * l_align + 0.4 * l_tag

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()
        return (
            float(loss.item()),
            float(l_pl_fused.item()),
            float(l_pl_audio.item()),
            float(l_pl_content.item()),
            float(l_align.item()),
            float(l_tag.item()),
        )

    if args.bench_steps > 0:
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        warmup = min(5, max(0, args.bench_steps - 1))
        t_start = None
        last_loss = 0.0
        for step_idx, batch in enumerate(iter_prefetched_batches(args.bench_steps)):
            if step_idx == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_start = time.time()
            tot_l, *_ = run_train_step(batch)
            last_loss = tot_l
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - (t_start if t_start is not None else time.time())
        timed_steps = max(1, args.bench_steps - warmup)
        sec_per_step = elapsed / timed_steps
        proj_epoch = sec_per_step * steps_per_epoch
        peak_alloc_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
        peak_res_gb = (torch.cuda.max_memory_reserved() / (1024 ** 3)) if device.type == "cuda" else 0.0
        log(
            f"[BENCH] steps={args.bench_steps} (timed={timed_steps}) | sec/step={sec_per_step:.4f}s | "
            f"projected sec/epoch={proj_epoch:.1f}s ({epochs} ep ~{proj_epoch * epochs / 60.0:.1f} min) | "
            f"peak_alloc_gb={peak_alloc_gb:.2f} | peak_reserved_gb={peak_res_gb:.2f} | last_loss={last_loss:.4f}"
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        eval_sample = full_eval_idxs[: min(2048, len(full_eval_idxs))]
        _z_a, _z_c, _z_f, _, _ = encode_catalog_v2(
            model, mel, vgg, has_vgg, text_emb, meta_feat, artist_id, audio_row_idx, has_text, eval_sample, device
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
            eval_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
            log(f"[BENCH] eval sanity (n={len(eval_sample)}) OK | peak_reserved_gb={eval_res_gb:.2f}")
        print("[BENCH] DONE", flush=True)
        return

    best_score = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        acc = defaultdict(float)

        for batch in iter_prefetched_batches(steps_per_epoch):
            tot_l, f_l, a_l, c_l, al_l, tg_l = run_train_step(batch)
            acc["total"] += tot_l
            acc["pl_fused"] += f_l
            acc["pl_audio"] += a_l
            acc["pl_content"] += c_l
            acc["align"] += al_l
            acc["tag"] += tg_l

        n_st = float(steps_per_epoch)
        ep_sec = time.time() - t_ep
        ep_rec = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "scale": float(model.logit_scale.exp().clamp(5.0, 40.0).item()),
            "loss_total": acc["total"] / n_st,
            "loss_pl_fused": acc["pl_fused"] / n_st,
            "loss_pl_audio": acc["pl_audio"] / n_st,
            "loss_pl_content": acc["pl_content"] / n_st,
            "loss_align": acc["align"] / n_st,
            "loss_tag": acc["tag"] / n_st,
            "sec": ep_sec,
        }

        if epoch % args.eval_every == 0 or epoch == epochs:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Encode S16k eval subset + full v2 catalog cleanly
            z_a_full, _, z_f_full, _, _ = encode_catalog_v2(
                model, mel, vgg, has_vgg, text_emb, meta_feat, artist_id, audio_row_idx, has_text, full_eval_idxs, device
            )
            # Extract S16k slice aligned to s16k_eval_idxs
            s16k_pos_in_full = np.array([full_g2l[int(g)] for g in s16k_eval_idxs.tolist()], dtype=np.int64)
            s16k_pos_t = torch.from_numpy(s16k_pos_in_full).to(device)
            z_a_s16k = z_a_full[s16k_pos_t]
            z_f_s16k = z_f_full[s16k_pos_t]

            val_wf = eval_playlist_ranking(z_f_s16k, s16k_g2l, val_s16k_warm)
            val_wa = eval_playlist_ranking(z_a_s16k, s16k_g2l, val_s16k_warm)
            val_ca = eval_playlist_ranking(z_a_s16k, s16k_g2l, val_s16k_cold) if val_s16k_cold else {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0}
            val_sp = eval_playlist_ranking(z_f_full, full_g2l, val_sp_zh) if val_sp_zh else {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0}

            del z_a_full, z_f_full, z_a_s16k, z_f_s16k
            if device.type == "cuda":
                torch.cuda.empty_cache()
            comp = (
                0.35 * val_wf["ndcg@20"]
                + 0.25 * val_wa["ndcg@20"]
                + 0.15 * val_ca["recall@50"]
                + 0.25 * val_sp["ndcg@20"]
            )
            ep_rec.update({
                "val_s16k_warm_fused": val_wf,
                "val_s16k_warm_audio": val_wa,
                "val_s16k_cold_audio": val_ca,
                "val_sp2025_zh": val_sp,
                "val_composite": comp,
            })
            log(
                f"Ep {epoch:02d}/{epochs} ({ep_sec:.1f}s) loss={ep_rec['loss_total']:.4f} "
                f"(f={ep_rec['loss_pl_fused']:.3f},a={ep_rec['loss_pl_audio']:.3f},c={ep_rec['loss_pl_content']:.3f},al={ep_rec['loss_align']:.3f}) | "
                f"S16k F R@20={val_wf['recall@20']:.4f} A R@20={val_wa['recall@20']:.4f} Cold50={val_ca['recall@50']:.4f} | "
                f"SP25_ZH R@20={val_sp['recall@20']:.4f} NDCG={val_sp['ndcg@20']:.4f}"
            )
            if comp > best_score:
                best_score = comp
                torch.save(
                    {
                        "epoch": epoch,
                        "best_val_score": best_score,
                        "model_state_dict": model.state_dict(),
                        "audio_stats": {"mel_mean": stats["mel_mean"], "mel_std": stats["mel_std"]},
                        "model_config": {
                            "num_artists": int(stats["num_artists"]),
                            "emb_dim": 256,
                            "text_dim": 512,
                            "meta_dim": 22,
                            "num_tags": 86,
                        },
                    },
                    out_dir / "best_model_v2.pt",
                )
                log(f"  -> Saved new best_model_v2.pt (val_composite={best_score:.5f})")
        else:
            log(
                f"Ep {epoch:02d}/{epochs} ({ep_sec:.1f}s) loss={ep_rec['loss_total']:.4f} "
                f"(f={ep_rec['loss_pl_fused']:.3f},a={ep_rec['loss_pl_audio']:.3f},c={ep_rec['loss_pl_content']:.3f},al={ep_rec['loss_align']:.3f})"
            )

        history.append(ep_rec)

    with open(out_dir / "train_history_v2.json", "w", encoding="utf-8") as f:
        json.dump({"history": history}, f, indent=2)
    log(f"Training complete! Best val_composite={best_score:.5f}")


if __name__ == "__main__":
    main()
