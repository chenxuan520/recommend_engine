#!/usr/bin/env python3
"""Quick local Python tester for the exported binary vector index & gzipped catalog."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools"))
from encode_new_song import load_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--favorites", nargs="+", required=True)
    parser.add_argument("--index", type=str, default=str(ROOT_DIR / "artifacts" / "music_audio_v1_fp16.bin"))
    parser.add_argument("--catalog", type=str, default=str(ROOT_DIR / "artifacts" / "music_catalog.json.gz"))
    parser.add_argument("--topn", type=int, default=15)
    parser.add_argument("--discovery", type=float, default=0.0)
    args = parser.parse_args()

    t0 = time.time()
    vecs = load_index(Path(args.index))
    with gzip.open(args.catalog, "rt", encoding="utf-8") as f:
        cat = json.load(f)
    print(f"Loaded N={len(cat)} songs in {(time.time() - t0)*1000:.1f}ms")

    # Resolve favorites
    seeds = []
    for q in args.favorites:
        ql = q.replace("《", "").replace("》", "").strip().lower()
        hits = [i for i, r in enumerate(cat) if r["n"].strip().lower() == ql]
        if not hits:
            hits = [i for i, r in enumerate(cat) if ql in r["n"].strip().lower()]
        if hits:
            best = max(hits, key=lambda i: cat[i]["p"])
            if best not in seeds:
                seeds.append(best)
                print(f"Matched seed: {q} -> {cat[best]['n']} - {cat[best]['a']} (pl={cat[best]['p']})")
        else:
            print(f"Unmatched seed: {q}")

    if not seeds:
        return

    t1 = time.time()
    seed_vecs = vecs[seeds]
    sims = vecs @ seed_vecs.T
    max_sim = sims.max(axis=1)
    top2_sim = np.partition(sims, -min(2, len(seeds)), axis=1)[:, -min(2, len(seeds)) :].mean(axis=1)
    n_pls = np.array([r["p"] for r in cat], dtype=np.float32)

    lang_cnt = Counter(cat[i]["l"] for i in seeds)
    lang_w = {k: v / len(seeds) for k, v in lang_cnt.items()}
    lang_bonus = np.array([0.05 * lang_w.get(r["l"], 0.0) for r in cat], dtype=np.float32)

    scores = max_sim + 0.25 * top2_sim + lang_bonus - args.discovery * np.log1p(n_pls)
    scores[seeds] = -1e9
    order = np.argsort(-scores)

    seen_names = {cat[i]["n"].strip().lower() for i in seeds}
    artist_cnt: dict[str, int] = defaultdict(int)
    print(f"\nTop {args.topn} recommendations (query latency={(time.time() - t1)*1000:.1f}ms):")
    rank = 0
    for idx in order.tolist():
        r = cat[idx]
        nl = r["n"].strip().lower()
        al = r["a"].split(",")[0].strip().lower()
        if nl in seen_names or artist_cnt[al] >= 2:
            continue
        seen_names.add(nl)
        artist_cnt[al] += 1
        rank += 1
        print(f"  {rank:2d}. {r['n']} - {r['a']} [{r['l']}] sim={max_sim[idx]:.4f} pl={r['p']} tags={r['t']}")
        if rank >= args.topn:
            break


if __name__ == "__main__":
    main()
