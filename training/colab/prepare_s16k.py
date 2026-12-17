#!/usr/bin/env python3
"""Prepare joyfuljune/S16k on Colab for multimodal audio music recommendation."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

REPO_ID = "joyfuljune/S16k"

REQUIRED_FILES = [
    "songs.parquet",
    "playlists.parquet",
    "song_playlist.parquet",
    "tag_taxonomy.parquet",
    "songs_169148_vggish.npz",
    "spectrograms_169148.npz",
]

JUNK_NAME_RE = re.compile(
    r"(?:"
    r"type\s*beat|"
    r"(?:^|\s|[\[【(\"“])free(?:[\]】)\"”]|\s+beat)|"
    r"(?:0\.[789]x|1\.[123]x|加快版|降调版|升调版|变速版|翻自\s*)|"
    r"纯?伴奏|消音版?|3d\s*环绕|8d\s*环绕|"
    r"\bdj版\b|dj加快|喊麦|手机铃声|bgm素材|白噪音|助眠音效|有声书|朗诵"
    r")",
    re.IGNORECASE,
)

PAREN_SUFFIX_RE = re.compile(r"(?:\s*[\(（\[【][^\)）\]】]{1,40}[\)）\]】])+\s*$")
LRC_TIMESTAMP_RE = re.compile(r"\[[^\]]{1,24}\]")
LYRIC_META_LINE_RE = re.compile(
    r"^(?:作词|作曲|编曲|制作人|混音|母带|录音|配唱|和声|吉他|贝斯|鼓|弦乐|监制|出品|统筹|"
    r"词|曲|唱|演唱|原唱|翻唱|op|sp|lyricist|composer|arranger|producer)\s*[:：]",
    re.IGNORECASE,
)
PURE_INSTRUMENTAL_LYRIC_RE = re.compile(r"纯音乐.*请.*欣赏|没有填词")

LANG_ZH_MAP = {
    "zh": "中文",
    "en": "英文",
    "ja": "日文",
    "ko": "韩文",
    "instrumental": "纯音乐",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_artist_str(raw: object) -> tuple[str, str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "未知艺人", "未知艺人"
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    seen: list[str] = []
    seen_lower: set[str] = set()
    for p in parts:
        pl = p.lower()
        if pl not in seen_lower:
            seen_lower.add(pl)
            seen.append(p)
        if len(seen) >= 3:
            break
    if not seen:
        return "未知艺人", "未知艺人"
    return ", ".join(seen), seen[0]


def normalize_title(name: object) -> str:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).replace("《", "").replace("》", "").strip().lower()
    return re.sub(r"\s+", " ", s)


def strip_base_title(norm_title: str) -> str:
    base = PAREN_SUFFIX_RE.sub("", norm_title).strip()
    return base if base else norm_title


def clean_lyric_text(raw: object) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    lines = []
    for line in str(raw).splitlines():
        line = LRC_TIMESTAMP_RE.sub("", line).strip()
        if not line:
            continue
        if LYRIC_META_LINE_RE.match(line):
            continue
        if PURE_INSTRUMENTAL_LYRIC_RE.search(line):
            continue
        lines.append(line)
        if sum(len(x) for x in lines) >= 360:
            break
    joined = " / ".join(lines)
    return joined[:360].strip()


def compute_clean_candidates(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    is_valid = np.ones(n, dtype=bool)

    names = df["name"].tolist()
    artists = df["primary_artist"].tolist()
    norm_titles = df["norm_title"].tolist()
    n_pl = df["n_playlists"].to_numpy(dtype=np.int64)
    has_raw_lyric = df["lyric"].fillna("").str.len().to_numpy() > 12
    song_ids = df["song_id"].to_numpy(dtype=np.int64)

    for i, nm in enumerate(names):
        if not isinstance(nm, str) or not nm.strip():
            is_valid[i] = False
            continue
        s = nm.strip()
        if len(s) > 80:
            is_valid[i] = False
            continue
        if JUNK_NAME_RE.search(s):
            is_valid[i] = False
            continue

    # Deduplicate by (norm_title, primary_artist.lower()) keeping highest n_playlists
    best_by_key: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    for i in range(n):
        if not is_valid[i]:
            continue
        key = (norm_titles[i], str(artists[i]).strip().lower())
        score = (int(n_pl[i]), 1 if has_raw_lyric[i] else 0, -int(song_ids[i]))
        prev = best_by_key.get(key)
        if prev is None or score > prev[:3]:
            best_by_key[key] = (score[0], score[1], score[2], i)

    clean_mask = np.zeros(n, dtype=bool)
    for rec in best_by_key.values():
        clean_mask[rec[3]] = True
    return clean_mask


def pack_npz_to_npy(
    npz_path: Path,
    out_npy_path: Path,
    song_id_to_idx: dict[str, int],
    n_songs: int,
    expected_shape: tuple[int, ...],
    desc: str,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Stream sequentially through ZIP entries of an NPZ and write contiguous float16 .npy."""
    log(f"Packing {desc} from {npz_path} -> {out_npy_path} ...")
    full_shape = (n_songs,) + expected_shape
    mmap = np.lib.format.open_memmap(
        str(out_npy_path), mode="w+", dtype=np.float16, shape=full_shape
    )
    # Zero initialize in chunks only where needed? Open_memmap creates sparse zero-filled file on Linux.
    present = np.zeros(n_songs, dtype=bool)
    unmatched = 0
    shape_adjusted = 0
    nan_fixed = 0

    t0 = time.time()
    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = zf.infolist()
        total = len(infos)
        for step, info in enumerate(infos, 1):
            key = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            idx = song_id_to_idx.get(key)
            if idx is None:
                unmatched += 1
                continue
            with zf.open(info, "r") as member:
                arr = np.lib.format.read_array(io.BytesIO(member.read()), allow_pickle=False)
            if arr.shape != expected_shape:
                shape_adjusted += 1
                if arr.ndim == 1 and len(expected_shape) == 2 and arr.shape[0] == expected_shape[1]:
                    arr = arr[None, :]
                if arr.ndim != len(expected_shape):
                    continue
                fixed = np.zeros(expected_shape, dtype=np.float32)
                slices = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, expected_shape))
                fixed[slices] = arr[slices]
                arr = fixed
            if not np.isfinite(arr).all():
                nan_fixed += 1
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=-70.8)
            mmap[idx] = arr.astype(np.float16, copy=False)
            present[idx] = True
            if step % 25000 == 0 or step == total:
                elapsed = time.time() - t0
                log(
                    f"  [{desc}] {step}/{total} entries packed in {elapsed:.1f}s "
                    f"(matched={int(present.sum())}, unmatched={unmatched})"
                )

    mmap.flush()
    del mmap
    log(
        f"Finished {desc}: present={int(present.sum())}/{n_songs}, "
        f"unmatched={unmatched}, shape_adjusted={shape_adjusted}, nan_fixed={nan_fixed}"
    )
    return present, unmatched, np.array([shape_adjusted, nan_fixed])


def compute_mel_stats(mel_path: Path, present: np.ndarray, sample_n: int = 10000) -> dict:
    mel = np.load(mel_path, mmap_mode="r")
    valid_idxs = np.flatnonzero(present)
    rng = np.random.default_rng(42)
    pick = rng.choice(valid_idxs, size=min(sample_n, len(valid_idxs)), replace=False)
    pick.sort()
    sub = np.asarray(mel[pick], dtype=np.float64)
    mean = float(sub.mean())
    std = float(sub.std())
    vmin = float(sub.min())
    vmax = float(sub.max())
    # Per-mel-band mean/std (shape 64) for optional channel normalization verification
    band_mean = sub.mean(axis=(0, 2)).astype(float).tolist()
    band_std = sub.std(axis=(0, 2)).astype(float).tolist()
    return {
        "mel_mean": mean,
        "mel_std": std,
        "mel_min_sample": vmin,
        "mel_max_sample": vmax,
        "mel_band_mean": band_mean,
        "mel_band_std": band_std,
    }


def encode_lyrics(
    df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "BAAI/bge-small-zh-v1.5",
    batch_size: int = 512,
) -> np.ndarray:
    n = len(df)
    text_emb_path = out_dir / "text_emb_fp16.npy"
    has_lyric = np.zeros(n, dtype=bool)
    texts: list[str] = []
    text_idxs: list[int] = []

    names = df["name"].fillna("").tolist()
    artists = df["primary_artist"].fillna("").tolist()
    langs = df["language"].astype(str).tolist()
    lyrics = df["lyric"].tolist()

    for i in range(n):
        cl = clean_lyric_text(lyrics[i])
        if len(cl) >= 8:
            has_lyric[i] = True
            lang_zh = LANG_ZH_MAP.get(langs[i], "多语种")
            prompt_txt = f"{lang_zh}歌曲 {names[i]} - {artists[i]}：{cl}"
            texts.append(prompt_txt)
            text_idxs.append(i)

    log(f"Encoding {len(texts)}/{n} lyric+metadata texts using {model_name} ...")
    emb_mmap = np.lib.format.open_memmap(
        str(text_emb_path), mode="w+", dtype=np.float16, shape=(n, 512)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        encoder = encoder.half()

    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch_txt = texts[start:end]
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            out = encoder(**enc)
            # BGE uses [CLS] token pooling + L2 normalization
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls.float(), p=2, dim=-1)
            emb_mmap[text_idxs[start:end]] = cls.cpu().numpy().astype(np.float16)
            if (start // batch_size) % 25 == 0 or end == len(texts):
                log(f"  [Lyrics] {end}/{len(texts)} encoded ({time.time() - t0:.1f}s)")

    emb_mmap.flush()
    del emb_mmap
    np.save(out_dir / "has_lyric.npy", has_lyric)
    return has_lyric


def build_splits_and_edges(
    songs: pd.DataFrame,
    playlists: pd.DataFrame,
    song_playlist: pd.DataFrame,
    mel_present: np.ndarray,
    out_dir: Path,
) -> dict:
    rng = np.random.default_rng(20261216)
    n_songs = len(songs)

    # Stratified 10% holdout of clean songs with n_playlists >= 2: 2% cold_val, 8% cold_test
    eligible = (
        songs["is_clean_candidate"].to_numpy()
        & (songs["n_playlists"].to_numpy() >= 2)
        & mel_present
    )
    langs = songs["language"].astype(str).to_numpy()
    is_cold_val = np.zeros(n_songs, dtype=bool)
    is_cold_test = np.zeros(n_songs, dtype=bool)

    for lang in np.unique(langs):
        idxs = np.flatnonzero(eligible & (langs == lang))
        if len(idxs) < 20:
            continue
        perm = rng.permutation(idxs)
        n_val = max(1, int(round(0.02 * len(perm))))
        n_test = max(1, int(round(0.08 * len(perm))))
        is_cold_val[perm[:n_val]] = True
        is_cold_test[perm[n_val : n_val + n_test]] = True

    is_cold_any = is_cold_val | is_cold_test
    is_warm_song = (~is_cold_any) & mel_present

    # Map song_id -> song_idx (including alt_ids fallback if needed)
    song_id_to_idx: dict[int, int] = {}
    for idx, sid in enumerate(songs["song_id"].to_numpy(dtype=np.int64)):
        song_id_to_idx[int(sid)] = idx

    pl_id_to_idx: dict[int, int] = {}
    for idx, pid in enumerate(playlists["playlist_id"].to_numpy(dtype=np.int64)):
        pl_id_to_idx[int(pid)] = idx

    edge_sids = song_playlist["song_id"].to_numpy(dtype=np.int64)
    edge_pids = song_playlist["playlist_id"].to_numpy(dtype=np.int64)

    mapped_s: list[int] = []
    mapped_p: list[int] = []
    for sid, pid in zip(edge_sids, edge_pids):
        si = song_id_to_idx.get(int(sid))
        pi = pl_id_to_idx.get(int(pid))
        if si is not None and pi is not None:
            mapped_s.append(si)
            mapped_p.append(pi)

    edge_song_idx = np.asarray(mapped_s, dtype=np.int32)
    edge_pl_idx = np.asarray(mapped_p, dtype=np.int32)

    # Deduplicate (playlist_idx, song_idx) edges if any
    edge_pairs = np.unique(
        edge_pl_idx.astype(np.int64) * n_songs + edge_song_idx.astype(np.int64)
    )
    edge_pl_idx = (edge_pairs // n_songs).astype(np.int32)
    edge_song_idx = (edge_pairs % n_songs).astype(np.int32)

    # Group songs by playlist for split selection
    pl_warm_songs: dict[int, list[int]] = defaultdict(list)
    pl_all_songs: dict[int, list[int]] = defaultdict(list)
    for pi, si in zip(edge_pl_idx.tolist(), edge_song_idx.tolist()):
        pl_all_songs[pi].append(si)
        if is_warm_song[si]:
            pl_warm_songs[pi].append(si)

    # Eligible val/test playlists: >= 6 warm songs
    eligible_pls = np.array([pi for pi, lst in pl_warm_songs.items() if len(lst) >= 6], dtype=np.int32)
    perm_pls = rng.permutation(eligible_pls)
    n_pl_val = int(round(0.05 * len(perm_pls)))
    n_pl_test = int(round(0.10 * len(perm_pls)))
    val_pls = np.sort(perm_pls[:n_pl_val])
    test_pls = np.sort(perm_pls[n_pl_val : n_pl_val + n_pl_test])

    val_pl_set = set(val_pls.tolist())
    test_pl_set = set(test_pls.tolist())
    eval_pl_set = val_pl_set | test_pl_set

    # Training edges: strictly NOT cold songs and NOT val/test playlists
    train_edge_mask = np.array(
        [
            bool(is_warm_song[si] and (pi not in eval_pl_set))
            for pi, si in zip(edge_pl_idx.tolist(), edge_song_idx.tolist())
        ],
        dtype=bool,
    )
    train_pl_idx = edge_pl_idx[train_edge_mask]
    train_song_idx = edge_song_idx[train_edge_mask]

    # Filter out training playlists that have < 2 remaining warm songs
    pl_counts = np.bincount(train_pl_idx, minlength=len(playlists))
    valid_train_edge = pl_counts[train_pl_idx] >= 2
    train_pl_idx = train_pl_idx[valid_train_edge]
    train_song_idx = train_song_idx[valid_train_edge]

    # Playlist quality weights
    conf_map = {"official": 3.0, "vip": 1.8, "normal": 1.0}
    confs = playlists["confidence"].astype(str).tolist()
    play_counts = playlists["play_count"].fillna(0).to_numpy(dtype=np.float64)
    pl_weights = np.array(
        [
            conf_map.get(c, 1.0) * min(2.5, 1.0 + 0.15 * np.log1p(max(0.0, pc)))
            for c, pc in zip(confs, play_counts)
        ],
        dtype=np.float32,
    )

    # Inverse-popularity sampling weights on warm training songs
    train_song_deg = np.bincount(train_song_idx, minlength=n_songs).astype(np.float32)
    song_inv_pop = 1.0 / np.sqrt(np.maximum(1.0, train_song_deg))

    # Count test playlists that contain >= 2 warm songs AND >= 1 cold_test song (zero leakage benchmark!)
    test_cold_ready = sum(
        1
        for pi in test_pls.tolist()
        if any(is_cold_test[si] for si in pl_all_songs[pi]) and len(pl_warm_songs[pi]) >= 2
    )

    np.savez_compressed(
        out_dir / "splits.npz",
        is_warm_song=is_warm_song,
        is_cold_val=is_cold_val,
        is_cold_test=is_cold_test,
        val_pls=val_pls,
        test_pls=test_pls,
        all_edge_pl=edge_pl_idx,
        all_edge_song=edge_song_idx,
        train_edge_pl=train_pl_idx,
        train_edge_song=train_song_idx,
        pl_weights=pl_weights,
        song_inv_pop=song_inv_pop,
    )

    return {
        "n_songs": n_songs,
        "n_warm_songs": int(is_warm_song.sum()),
        "n_cold_val_songs": int(is_cold_val.sum()),
        "n_cold_test_songs": int(is_cold_test.sum()),
        "n_playlists_total": len(playlists),
        "n_playlists_eligible_eval": len(eligible_pls),
        "n_val_playlists": len(val_pls),
        "n_test_playlists": len(test_pls),
        "n_test_playlists_with_cold_target": int(test_cold_ready),
        "n_all_edges": int(len(edge_pl_idx)),
        "n_train_edges": int(len(train_pl_idx)),
        "n_train_playlists_ge2": int((np.bincount(train_pl_idx, minlength=len(playlists)) >= 2).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work")
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=512)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    raw_dir = work_dir / "raw"
    data_dir = work_dir / "data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    log(f"Downloading {REPO_ID} files to {raw_dir} ...")
    paths: dict[str, Path] = {}
    for fname in REQUIRED_FILES:
        local_candidate = raw_dir / fname
        if args.resume and local_candidate.exists() and local_candidate.stat().st_size > 1000:
            paths[fname] = local_candidate
            size_mb = paths[fname].stat().st_size / (1024 * 1024)
            log(f"  cached local: {fname} ({size_mb:.1f} MB)")
            continue
        p = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=fname,
            local_dir=str(raw_dir),
        )
        paths[fname] = Path(p)
        size_mb = paths[fname].stat().st_size / (1024 * 1024)
        log(f"  ready: {fname} ({size_mb:.1f} MB)")

    songs = pd.read_parquet(paths["songs.parquet"])
    playlists = pd.read_parquet(paths["playlists.parquet"])
    song_playlist = pd.read_parquet(paths["song_playlist.parquet"])
    taxonomy = pd.read_parquet(paths["tag_taxonomy.parquet"])

    n_songs = len(songs)
    log(f"Loaded songs={n_songs}, playlists={len(playlists)}, edges={len(song_playlist)}, tags={len(taxonomy)}")

    # Clean artist & title columns
    cleaned_artists = [clean_artist_str(x) for x in songs["artist"].tolist()]
    songs["clean_artist"] = [x[0] for x in cleaned_artists]
    songs["primary_artist"] = [x[1] for x in cleaned_artists]
    songs["norm_title"] = [normalize_title(x) for x in songs["name"].tolist()]
    songs["base_title"] = [strip_base_title(x) for x in songs["norm_title"].tolist()]
    songs["is_clean_candidate"] = compute_clean_candidates(songs)
    songs["idx"] = np.arange(n_songs, dtype=np.int32)

    lang_counts = songs["language"].astype(str).value_counts().to_dict()
    clean_lang_counts = songs.loc[songs["is_clean_candidate"], "language"].astype(str).value_counts().to_dict()
    log(f"Clean candidates: {int(songs['is_clean_candidate'].sum())}/{n_songs}")
    log(f"All langs: {lang_counts}")
    log(f"Clean langs: {clean_lang_counts}")

    # Probe mainstream Chinese songs in S16k
    probe_queries = ["写给黄淮", "可能否", "童话镇", "晴天", "起风了", "成都", "黄昏", "浪人情歌", "消愁", "平凡之路", "十年", "浮夸"]
    probe_hits = {}
    for q in probe_queries:
        ql = q.lower()
        sub = songs[songs["is_clean_candidate"] & (songs["base_title"] == ql)]
        if len(sub) == 0:
            sub = songs[songs["is_clean_candidate"] & songs["norm_title"].str.contains(re.escape(ql), na=False)]
        sub = sub.sort_values("n_playlists", ascending=False).head(2)
        probe_hits[q] = [(int(r.song_id), r["name"], r.primary_artist, int(r.n_playlists)) for _, r in sub.iterrows()]
    log(f"Chinese classic probe hits: {json.dumps(probe_hits, ensure_ascii=False)}")

    # Extract 74 tag columns in taxonomy order
    tag_cols = taxonomy["column"].tolist()
    assert len(tag_cols) == 74 and all(c in songs.columns for c in tag_cols), "Tag columns mismatch"
    tag_counts_mat = songs[tag_cols].fillna(0).to_numpy(dtype=np.float32)
    tags_bin = (tag_counts_mat > 0).astype(np.uint8)
    tags_weight = np.log1p(tag_counts_mat).astype(np.float16)
    np.save(data_dir / "tags_bin.npy", tags_bin)
    np.save(data_dir / "tags_weight.npy", tags_weight)
    taxonomy.to_parquet(data_dir / "tag_taxonomy.parquet", index=False)

    # Top 3 Chinese tags per song for compact serving metadata
    tag_zh_arr = taxonomy["zh"].tolist()
    top_tags: list[list[str]] = []
    for row in tag_counts_mat:
        nz = np.flatnonzero(row > 0)
        if len(nz) == 0:
            top_tags.append([])
        else:
            order = nz[np.argsort(-row[nz], kind="stable")][:3]
            top_tags.append([tag_zh_arr[j] for j in order])
    songs["top_tags"] = top_tags

    # Build song_id string mapping -> row idx
    song_id_to_str_idx = {str(int(sid)): idx for idx, sid in enumerate(songs["song_id"].to_numpy(dtype=np.int64))}

    # Encode lyrics first (GPU), or reuse when --resume
    text_emb_path = data_dir / "text_emb_fp16.npy"
    has_lyric_path = data_dir / "has_lyric.npy"
    reused_lyrics = False
    if args.resume and text_emb_path.exists() and has_lyric_path.exists():
        t_mm = np.load(text_emb_path, mmap_mode="r")
        hl = np.load(has_lyric_path)
        if t_mm.shape == (n_songs, 512) and hl.shape == (n_songs,) and hl.sum() > 0:
            log(f"Reusing existing lyric embeddings ({int(hl.sum())}/{n_songs} lyrics)")
            reused_lyrics = True
    if not reused_lyrics:
        encode_lyrics(songs, data_dir, batch_size=args.text_batch_size)

    # Pack audio NPZs sequentially into contiguous float16 memmaps (reuse mel_fp16 when --resume)
    mel_path = data_dir / "mel_fp16.npy"
    mel_present = None
    mel_diag = np.array([0, 0])
    if args.resume and mel_path.exists():
        m_mm = np.load(mel_path, mmap_mode="r")
        if m_mm.shape == (n_songs, 64, 469):
            log("Verifying existing mel_fp16.npy in chunks...")
            pres = np.zeros(n_songs, dtype=bool)
            for s in range(0, n_songs, 4096):
                e = min(s + 4096, n_songs)
                chunk = np.asarray(m_mm[s:e])
                pres[s:e] = (chunk != 0).any(axis=(1, 2))
            if pres.sum() >= 0.99 * n_songs:
                mel_present = pres
                log(f"Reusing existing mel_fp16.npy: present={int(mel_present.sum())}/{n_songs}")
    if mel_present is None:
        mel_present, mel_unmatched, mel_diag = pack_npz_to_npy(
            paths["spectrograms_169148.npz"],
            mel_path,
            song_id_to_str_idx,
            n_songs,
            (64, 469),
            "spectrograms",
        )
    assert mel_present.sum() >= 0.99 * n_songs, f"Too few spectrograms matched: {mel_present.sum()}/{n_songs}"

    vgg_present, vgg_unmatched, vgg_diag = pack_npz_to_npy(
        paths["songs_169148_vggish.npz"],
        data_dir / "vggish_fp16.npy",
        song_id_to_str_idx,
        n_songs,
        (31, 128),
        "vggish",
    )
    np.save(data_dir / "mel_present.npy", mel_present)
    np.save(data_dir / "has_vggish.npy", vgg_present)

    # Delete raw .npz archives once packed to free ~20 GB on Colab VM
    if not args.keep_raw:
        for fn in ("spectrograms_169148.npz", "songs_169148_vggish.npz"):
            if paths[fn].exists():
                paths[fn].unlink()
                log(f"Removed raw archive {fn} to free VM disk")

    stats = compute_mel_stats(data_dir / "mel_fp16.npy", mel_present)
    log(f"Audio mel stats: mean={stats['mel_mean']:.3f}, std={stats['mel_std']:.3f}, range=[{stats['mel_min_sample']:.2f}, {stats['mel_max_sample']:.2f}]")

    split_summary = build_splits_and_edges(songs, playlists, song_playlist, mel_present, data_dir)
    log(f"Split summary: {json.dumps(split_summary, indent=2)}")

    # Save lightweight songs metadata parquet (without bulky lyric strings)
    keep_cols = [
        "idx", "song_id", "name", "clean_artist", "primary_artist",
        "norm_title", "base_title", "language", "n_playlists",
        "is_clean_candidate", "top_tags",
    ]
    songs_meta = songs[keep_cols].copy()
    songs_meta["language"] = songs_meta["language"].astype(str)
    songs_meta["mel_present"] = mel_present
    songs_meta["has_vggish"] = vgg_present
    songs_meta.to_parquet(data_dir / "songs_clean.parquet", index=False)

    stats.update({
        "n_songs": n_songs,
        "n_clean_candidates": int(songs["is_clean_candidate"].sum()),
        "mel_present": int(mel_present.sum()),
        "vgg_present": int(vgg_present.sum()),
        "mel_diag": mel_diag.tolist(),
        "vgg_diag": vgg_diag.tolist(),
        "lang_counts": lang_counts,
        "clean_lang_counts": clean_lang_counts,
        "probe_hits": probe_hits,
        "splits": split_summary,
    })
    with open(data_dir / "audio_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    log("Data preparation complete!")


if __name__ == "__main__":
    main()
