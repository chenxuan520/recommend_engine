#!/usr/bin/env python3
"""Train MusicAudioRecNet on S16k playlists + 30s audio + lyrics + 74 tags."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from model import MusicAudioRecNet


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
    """Symmetric InfoNCE masking out off-diagonal false negatives sharing a training playlist."""
    # Compute logits in float32 for numerical stability
    logits = logit_scale.float() * (z_a.float() @ z_b.float().t())  # (B, B)
    b = logits.shape[0]
    diag_idx = torch.arange(b, device=logits.device)
    # Mask off-diagonal pairs that share any training playlist or are identical songs
    off_diag_fn = same_pl_mask.clone()
    off_diag_fn[diag_idx, diag_idx] = False

    logits_ab = logits.masked_fill(off_diag_fn, -1e4)
    logits_ba = logits.t().masked_fill(off_diag_fn.t(), -1e4)
    loss_a = F.cross_entropy(logits_ab, diag_idx)
    loss_b = F.cross_entropy(logits_ba, diag_idx)
    return 0.5 * (loss_a + loss_b)


def align_loss(z_audio: torch.Tensor, z_text: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    logits = logit_scale.float() * (z_audio.float() @ z_text.float().t())
    b = logits.shape[0]
    targets = torch.arange(b, device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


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


class BatchSampler:
    """Samples distinct training playlists and pairs (u, v) inverse-weighted by song degree."""

    def __init__(
        self,
        train_pl: np.ndarray,
        train_song: np.ndarray,
        pl_weights: np.ndarray,
        song_inv_pop: np.ndarray,
        warm_idxs: np.ndarray,
        n_songs: int,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.warm_idxs = warm_idxs

        by_pl: dict[int, list[int]] = defaultdict(list)
        for p, s in zip(train_pl.tolist(), train_song.tolist()):
            by_pl[p].append(s)

        self.pl_ids = np.array(sorted(by_pl.keys()), dtype=np.int32)
        self.pl_songs = [np.array(by_pl[p], dtype=np.int32) for p in self.pl_ids.tolist()]
        self.pl_song_probs = []
        for arr in self.pl_songs:
            w = song_inv_pop[arr].astype(np.float64)
            w /= w.sum()
            self.pl_song_probs.append(w)

        raw_pw = pl_weights[self.pl_ids].astype(np.float64)
        self.pl_probs = raw_pw / raw_pw.sum()

        # Sparse binary song x train_playlist matrix for instant O(nnz) batch false-negative detection
        n_pl_total = int(train_pl.max()) + 1 if len(train_pl) else 1
        ones = np.ones(len(train_song), dtype=np.float32)
        self.song_pl_csr = sp.csr_matrix((ones, (train_song, train_pl)), shape=(n_songs, n_pl_total))
        self.n_playlists = len(self.pl_ids)

    def sample_batch(self, pair_bs: int, aux_bs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        replace = pair_bs > self.n_playlists
        chosen_pl_pos = self.rng.choice(self.n_playlists, size=pair_bs, replace=replace, p=self.pl_probs)
        u = np.empty(pair_bs, dtype=np.int32)
        v = np.empty(pair_bs, dtype=np.int32)
        for k, pos in enumerate(chosen_pl_pos.tolist()):
            songs = self.pl_songs[pos]
            probs = self.pl_song_probs[pos]
            pair = self.rng.choice(songs, size=2, replace=False, p=probs)
            u[k] = pair[0]
            v[k] = pair[1]

        # Exact false-negative mask: u[i] and v[j] share any training playlist OR are identical songs
        co_uv = (self.song_pl_csr[u] @ self.song_pl_csr[v].T).toarray() > 0
        same_uv = u[:, None] == v[None, :]
        fn_mask = np.logical_or(co_uv, same_uv)

        aux = self.rng.choice(self.warm_idxs, size=aux_bs, replace=False) if aux_bs > 0 else np.empty(0, dtype=np.int32)
        return u, v, fn_mask, aux


@torch.inference_mode()
def encode_catalog(
    model: MusicAudioRecNet,
    mel: np.ndarray,
    vgg: np.ndarray,
    has_vgg: np.ndarray,
    text_emb: np.ndarray,
    has_lyric: np.ndarray,
    idxs: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode selected song indices into L2-normalized z_audio, z_fused (on GPU) and tag logits."""
    model.eval()
    n = len(idxs)
    z_audio = torch.empty((n, model.emb_dim), dtype=torch.float32, device=device)
    z_fused = torch.empty((n, model.emb_dim), dtype=torch.float32, device=device)
    tag_logits_audio = torch.empty((n, 74), dtype=torch.float32, device="cpu")

    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_idx = idxs[s:e]
        b_mel = torch.from_numpy(np.array(mel[b_idx])).to(device, non_blocking=True)
        b_vgg = torch.from_numpy(np.array(vgg[b_idx])).to(device, non_blocking=True)
        b_hv = torch.from_numpy(has_vgg[b_idx]).to(device, non_blocking=True)
        b_txt = torch.from_numpy(np.array(text_emb[b_idx])).to(device, non_blocking=True)
        b_hl = torch.from_numpy(has_lyric[b_idx]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(b_mel, b_vgg, b_hv, b_txt, b_hl)
        z_audio[s:e] = out["z_audio"].float()
        z_fused[s:e] = out["z_fused"].float()
        tag_logits_audio[s:e] = out["tag_logits_audio"].float().cpu()
    return z_audio, z_fused, tag_logits_audio


def eval_playlist_ranking(
    z_cand: torch.Tensor,
    cand_global_to_local: dict[int, int],
    playlists_eval: list[tuple[list[int], list[int]]],
    device: torch.device,
    ks: tuple[int, ...] = (20, 50),
) -> dict[str, float]:
    """Fast GPU matrix-multiply retrieval evaluation across candidate pool."""
    if not playlists_eval:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0}

    z_cand_f = z_cand.float()
    max_k = max(ks)
    queries = []
    excluded_locals: list[list[int]] = []
    targets_list: list[set[int]] = []

    for seeds, targets in playlists_eval:
        seed_locs = [cand_global_to_local[s] for s in seeds if s in cand_global_to_local]
        tgt_locs = {cand_global_to_local[t] for t in targets if t in cand_global_to_local}
        if not seed_locs or not tgt_locs:
            continue
        q = F.normalize(z_cand_f[seed_locs].mean(dim=0, keepdim=True), dim=-1)
        queries.append(q)
        excluded_locals.append(seed_locs)
        targets_list.append(tgt_locs)

    if not queries:
        return {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0}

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


def eval_cold_song_retrieval(
    z_all_audio: torch.Tensor,
    cold_global_idxs: np.ndarray,
    eval_pairs: list[tuple[list[int], list[int]]],
    cand_pool_mask: np.ndarray,
) -> dict[str, float]:
    """Evaluate zero-shot retrieval of cold songs among all clean candidates + cold songs using z_audio only."""
    pool_idxs = np.flatnonzero(cand_pool_mask)
    g2l = {int(g): i for i, g in enumerate(pool_idxs.tolist())}
    z_pool = z_all_audio[pool_idxs]
    res = eval_playlist_ranking(z_pool, g2l, eval_pairs, z_pool.device, ks=(20, 50))
    return res


def build_val_cases(
    val_pls: np.ndarray,
    all_edge_pl: np.ndarray,
    all_edge_song: np.ndarray,
    is_warm_song: np.ndarray,
    is_cold_val: np.ndarray,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    pl_set = set(val_pls.tolist())
    warm_by_pl: dict[int, list[int]] = defaultdict(list)
    cold_by_pl: dict[int, list[int]] = defaultdict(list)

    for p, s in zip(all_edge_pl.tolist(), all_edge_song.tolist()):
        if p in pl_set:
            if is_warm_song[s]:
                warm_by_pl[p].append(s)
            elif is_cold_val[s]:
                cold_by_pl[p].append(s)

    warm_eval: list[tuple[list[int], list[int]]] = []
    cold_eval: list[tuple[list[int], list[int]]] = []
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--steps-per-epoch", type=int, default=550)
    parser.add_argument("--pair-bs", type=int, default=0, help="0 = auto based on GPU VRAM")
    parser.add_argument("--aux-bs", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    if args.pair_bs <= 0:
        if vram_gb >= 32.0:
            pair_bs = 384
        elif vram_gb >= 20.0:
            pair_bs = 320
        else:
            pair_bs = 224
    else:
        pair_bs = args.pair_bs

    log(f"Device={device}, VRAM={vram_gb:.1f} GB, pair_bs={pair_bs}, aux_bs={args.aux_bs}")

    with open(data_dir / "audio_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    songs_meta = pd.read_parquet(data_dir / "songs_clean.parquet")
    splits = np.load(data_dir / "splits.npz")
    mel = load_array_adaptive(data_dir / "mel_fp16.npy")
    vgg = load_array_adaptive(data_dir / "vggish_fp16.npy")
    text_emb = load_array_adaptive(data_dir / "text_emb_fp16.npy")
    has_vgg = np.load(data_dir / "has_vggish.npy")
    has_lyric = np.load(data_dir / "has_lyric.npy")
    tags_bin = np.load(data_dir / "tags_bin.npy")

    is_warm_song = splits["is_warm_song"]
    is_cold_val = splits["is_cold_val"]
    is_clean_candidate = songs_meta["is_clean_candidate"].to_numpy()
    mel_present = songs_meta["mel_present"].to_numpy()
    n_songs = len(songs_meta)

    warm_idxs = np.flatnonzero(is_warm_song).astype(np.int32)
    sampler = BatchSampler(
        train_pl=splits["train_edge_pl"],
        train_song=splits["train_edge_song"],
        pl_weights=splits["pl_weights"],
        song_inv_pop=splits["song_inv_pop"],
        warm_idxs=warm_idxs,
        n_songs=n_songs,
        seed=args.seed,
    )

    val_warm_cases, val_cold_cases = build_val_cases(
        splits["val_pls"],
        splits["all_edge_pl"],
        splits["all_edge_song"],
        is_warm_song,
        is_cold_val,
    )
    log(f"Validation cases: warm_playlists={len(val_warm_cases)}, cold_val_playlists={len(val_cold_cases)}")

    model = MusicAudioRecNet(
        mel_mean=stats["mel_mean"],
        mel_std=stats["mel_std"],
        emb_dim=256,
        text_dim=512,
        num_tags=74,
    ).to(device)
    n_params = model.parameter_count()
    log(f"MusicAudioRecNet trainable params: {n_params:,}")
    assert 6_000_000 <= n_params <= 16_000_000, f"Parameter count out of range: {n_params}"

    pos_weights = compute_pos_weights(tags_bin, is_warm_song).to(device)
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(100, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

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

    # Candidate evaluation indices: clean candidates + cold_val
    eval_cand_mask = (is_clean_candidate & mel_present) | is_cold_val
    eval_cand_idxs = np.flatnonzero(eval_cand_mask)
    eval_g2l = {int(g): i for i, g in enumerate(eval_cand_idxs.tolist())}

    # Raw VGGish baseline on val for reference
    raw_vgg_vecs = np.array(vgg[eval_cand_idxs], dtype=np.float32).mean(axis=1)
    raw_vgg_t = F.normalize(torch.from_numpy(raw_vgg_vecs).to(device), dim=-1)
    raw_warm = eval_playlist_ranking(raw_vgg_t, eval_g2l, val_warm_cases, device)
    raw_cold = eval_playlist_ranking(raw_vgg_t, eval_g2l, val_cold_cases, device) if val_cold_cases else {"recall@50": 0.0}
    del raw_vgg_t
    log(
        f"[Raw VGGish Val Baseline] warm R@20={raw_warm['recall@20']:.4f} NDCG@20={raw_warm['ndcg@20']:.4f} | "
        f"cold R@20={raw_cold.get('recall@20', 0):.4f} R@50={raw_cold.get('recall@50', 0):.4f}"
    )

    best_score = -1.0
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        acc_losses = defaultdict(float)

        for _ in range(args.steps_per_epoch):
            u_np, v_np, fn_np, aux_np = sampler.sample_batch(pair_bs, args.aux_bs)
            all_ids = np.concatenate([u_np, v_np, aux_np])
            # Deduplicate forward pass when songs repeat across u/v/aux
            uniq_ids, inv_idx = np.unique(all_ids, return_inverse=True)

            b_mel = torch.from_numpy(np.array(mel[uniq_ids])).to(device, non_blocking=True)
            b_vgg = torch.from_numpy(np.array(vgg[uniq_ids])).to(device, non_blocking=True)
            b_hv = torch.from_numpy(has_vgg[uniq_ids]).to(device, non_blocking=True)
            b_txt = torch.from_numpy(np.array(text_emb[uniq_ids])).to(device, non_blocking=True)
            b_hl = torch.from_numpy(has_lyric[uniq_ids]).to(device, non_blocking=True)
            b_tags = torch.from_numpy(tags_bin[uniq_ids]).float().to(device, non_blocking=True)

            inv_t = torch.from_numpy(inv_idx).long().to(device, non_blocking=True)
            fn_t = torch.from_numpy(fn_np).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(b_mel, b_vgg, b_hv, b_txt, b_hl)

                idx_u = inv_t[:pair_bs]
                idx_v = inv_t[pair_bs : 2 * pair_bs]

                z_f_u, z_f_v = out["z_fused"][idx_u], out["z_fused"][idx_v]
                z_a_u, z_a_v = out["z_audio"][idx_u], out["z_audio"][idx_v]
                scale = out["logit_scale"]

                l_pl_fused = clip_loss_with_fn_mask(z_f_u, z_f_v, scale, fn_t)
                l_pl_audio = clip_loss_with_fn_mask(z_a_u, z_a_v, scale, fn_t)

                # Alignment loss on unique batch songs with lyrics
                if b_hl.any():
                    l_align = align_loss(out["z_audio"][b_hl], out["z_text"][b_hl], scale)
                else:
                    l_align = z_f_u.sum() * 0.0

                # Multi-label 74-tag loss on unique warm songs in batch
                l_tag_a = F.binary_cross_entropy_with_logits(
                    out["tag_logits_audio"].float(), b_tags, pos_weight=pos_weights
                )
                l_tag_f = F.binary_cross_entropy_with_logits(
                    out["tag_logits_fused"].float(), b_tags, pos_weight=pos_weights
                )
                l_tag = l_tag_a + l_tag_f

                loss = l_pl_fused + 0.8 * l_pl_audio + 0.3 * l_align + 0.5 * l_tag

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
            global_step += 1

            acc_losses["total"] += float(loss.item())
            acc_losses["pl_fused"] += float(l_pl_fused.item())
            acc_losses["pl_audio"] += float(l_pl_audio.item())
            acc_losses["align"] += float(l_align.item())
            acc_losses["tag"] += float(l_tag.item())

        n_st = float(args.steps_per_epoch)
        ep_sec = time.time() - t_ep
        ep_rec = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "scale": float(model.logit_scale.exp().clamp(5.0, 35.0).item()),
            "loss_total": acc_losses["total"] / n_st,
            "loss_pl_fused": acc_losses["pl_fused"] / n_st,
            "loss_pl_audio": acc_losses["pl_audio"] / n_st,
            "loss_align": acc_losses["align"] / n_st,
            "loss_tag": acc_losses["tag"] / n_st,
            "sec": ep_sec,
        }

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            z_a_eval, z_f_eval, _ = encode_catalog(
                model, mel, vgg, has_vgg, text_emb, has_lyric, eval_cand_idxs, device
            )
            val_warm_f = eval_playlist_ranking(z_f_eval, eval_g2l, val_warm_cases, device)
            val_warm_a = eval_playlist_ranking(z_a_eval, eval_g2l, val_warm_cases, device)
            val_cold_a = (
                eval_playlist_ranking(z_a_eval, eval_g2l, val_cold_cases, device)
                if val_cold_cases
                else {"recall@20": 0.0, "recall@50": 0.0, "ndcg@20": 0.0}
            )
            del z_a_eval, z_f_eval
            comp = (
                0.45 * val_warm_f["ndcg@20"]
                + 0.35 * val_warm_a["ndcg@20"]
                + 0.20 * val_cold_a["recall@50"]
            )
            ep_rec.update({
                "val_warm_fused": val_warm_f,
                "val_warm_audio": val_warm_a,
                "val_cold_audio": val_cold_a,
                "val_composite": comp,
            })
            log(
                f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | loss={ep_rec['loss_total']:.4f} "
                f"(f={ep_rec['loss_pl_fused']:.3f}, a={ep_rec['loss_pl_audio']:.3f}, "
                f"al={ep_rec['loss_align']:.3f}, tg={ep_rec['loss_tag']:.3f}) | "
                f"Val Fused R@20={val_warm_f['recall@20']:.4f} NDCG@20={val_warm_f['ndcg@20']:.4f} | "
                f"Audio R@20={val_warm_a['recall@20']:.4f} NDCG@20={val_warm_a['ndcg@20']:.4f} | "
                f"ColdAudio R@20={val_cold_a['recall@20']:.4f} R@50={val_cold_a['recall@50']:.4f}"
            )
            if comp > best_score:
                best_score = comp
                torch.save(
                    {
                        "epoch": epoch,
                        "best_val_score": best_score,
                        "model_state_dict": model.state_dict(),
                        "audio_stats": {
                            "mel_mean": stats["mel_mean"],
                            "mel_std": stats["mel_std"],
                        },
                        "model_config": {
                            "emb_dim": 256,
                            "text_dim": 512,
                            "num_tags": 74,
                        },
                    },
                    out_dir / "best_model.pt",
                )
                log(f"  -> Saved new best_model.pt (val_composite={best_score:.5f})")
        else:
            log(
                f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | loss={ep_rec['loss_total']:.4f} "
                f"(f={ep_rec['loss_pl_fused']:.3f}, a={ep_rec['loss_pl_audio']:.3f}, "
                f"al={ep_rec['loss_align']:.3f}, tg={ep_rec['loss_tag']:.3f})"
            )

        history.append(ep_rec)

    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump({"raw_vggish_val_baseline": {"warm": raw_warm, "cold": raw_cold}, "history": history}, f, indent=2)
    log(f"Training complete! Best val_composite={best_score:.5f}")


if __name__ == "__main__":
    main()
