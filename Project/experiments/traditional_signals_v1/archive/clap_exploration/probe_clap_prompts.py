"""Prompt sweep: load cached CLAP audio embeddings, evaluate many prompt sets.

Tests each named prompt set by:
    score(window) = mean(cos(audio, ad_prompts)) - mean(cos(audio, neg_prompts))
then aggregates per GT-ad vs non-ad and reports gap.

Run `probe_clap_cache.py` first to populate output/clap_emb_*.npz.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor
from .config import VIDEOS_DIR, GT_DIR

MODEL_ID = "laion/larger_clap_general"
TRACK_HOP_S = 1.0

# -------- Prompt sets to sweep --------
PROMPT_SETS = {
    "v0_baseline": {
        "ad": [
            "a television commercial advertising a product",
            "a radio or TV advertisement",
            "a voice-over announcer selling a product",
            "a commercial break with upbeat music and narration",
            "a jingle promoting a brand",
        ],
        "neg": [
            "a scene from a movie or TV drama",
            "people having a casual conversation",
            "a news anchor reporting",
            "a dialogue between characters in a show",
            "background score of a film",
        ],
    },

    "v1_acoustic": {
        "ad": [
            "energetic voice-over announcer with upbeat background music",
            "fast-paced promotional narration with music and sound effects",
            "a catchy jingle with a brand name being repeated",
            "a loud enthusiastic narrator promoting a product with music",
            "an urgent sales pitch with upbeat music and a phone number",
            "a thirty-second ad spot with music bed and announcer voice",
        ],
        "neg": [
            "natural dialogue between people without overt music",
            "documentary narration with ambient sound",
            "quiet conversation with occasional ambient noise",
            "news broadcast with anchor speaking clearly",
            "movie scene with atmospheric background sound",
            "television drama dialogue with subtle soundtrack",
        ],
    },

    "v2_hard_neg_with_bgm": {
        # Explicitly cover "program with BGM" in negatives — the failure mode
        # on test_003/005.
        "ad": [
            "energetic advertisement voice-over with upbeat promotional music",
            "a television commercial jingle with brand name",
            "fast-paced sales announcement with music and sound effects",
            "a loud enthusiastic product pitch with background music",
            "an urgent commercial with a phone number and call-to-action",
        ],
        "neg": [
            "dramatic film score under dialogue",
            "a variety show with background music and audience laughter",
            "a talk show with a host and guests conversing",
            "a television drama scene with mood music",
            "a documentary voice-over with soft background music",
            "sports commentary with crowd noise and music",
            "a movie scene with atmospheric soundtrack",
        ],
    },

    "v3_short_and_direct": {
        "ad": [
            "a commercial",
            "an advertisement",
            "a promotional jingle",
            "a voice-over ad",
        ],
        "neg": [
            "a television show",
            "a movie scene",
            "a dialogue",
            "background music",
        ],
    },

    "v4_single_prompt": {
        "ad": ["a television commercial advertisement"],
        "neg": ["a scene from a television program"],
    },

    "v6_acoustic_plus": {
        # v1 ads, but negatives specifically describe acoustically rich programs.
        "ad": [
            "energetic voice-over announcer with upbeat background music",
            "fast-paced promotional narration with music and sound effects",
            "a catchy jingle with a brand name being repeated",
            "a loud enthusiastic narrator promoting a product with music",
            "an urgent sales pitch with upbeat music and a phone number",
            "a thirty-second ad spot with music bed and announcer voice",
        ],
        "neg": [
            "a film scene with dramatic orchestral score",
            "a variety show with audience laughter and upbeat music",
            "a sports broadcast with energetic commentary and crowd",
            "a music performance with singing and instruments",
            "a television drama with emotional background music",
            "a game show with music and applause",
            "a documentary with narration and underscore music",
            "a sitcom scene with laugh track and light music",
        ],
    },

    "v5_many_varied": {
        "ad": [
            "a thirty-second television commercial",
            "an advertisement selling a product or service",
            "a voice-over announcer with upbeat promotional music",
            "a catchy advertising jingle",
            "an urgent sales pitch with music and a call-to-action",
            "a commercial break with announcer and brand name",
            "a product ad with phone number and website",
            "a radio ad with music bed and voice-over",
            "a promotional audio spot for a brand",
            "an infomercial narrator listing product benefits",
        ],
        "neg": [
            "a scene from a movie",
            "a television drama with dialogue",
            "a variety show with audience and music",
            "a talk show conversation",
            "a news report with anchor speaking",
            "a documentary with narration and ambient sound",
            "a sports broadcast with commentary",
            "a sitcom scene with laugh track",
            "dialogue between characters in a film",
            "a live performance with music",
        ],
    },
}


def load_gt(vid):
    data = json.loads((GT_DIR / f"{vid}.json").read_text())
    return [(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in data["timeline_segments"] if s["type"] == "ad"]


def build_track(emb, starts_s, window_s, duration_s):
    """Scatter window scores onto a 1s-hop track."""
    N = int(np.ceil(duration_s / TRACK_HOP_S))
    t = np.zeros(N, dtype=np.float32)
    c = np.zeros(N, dtype=np.int32)
    for s, score in zip(starts_s, emb):
        a = max(0, int(s / TRACK_HOP_S))
        b = min(N, int(np.ceil((s + window_s) / TRACK_HOP_S)))
        t[a:b] += score
        c[a:b] += 1
    return t / np.maximum(c, 1)


def separation(track, gts, hop_s=TRACK_HOP_S):
    N = len(track)
    mask = np.ones(N, dtype=bool)
    per_ad = []
    for s, e in gts:
        a = max(0, int(s / hop_s)); b = min(N, int(np.ceil(e / hop_s)))
        per_ad.append(float(track[a:b].mean()))
        mask[a:b] = False
    return per_ad, float(track[mask].mean())


def main():
    device = "mps" if torch.backends.mps.is_available() else \
             ("cuda" if torch.cuda.is_available() else "cpu")
    proc = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()

    # Pre-compute text embeddings for every prompt set.
    prompt_embs = {}
    for name, ps in PROMPT_SETS.items():
        def embed(texts):
            t = proc(text=texts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                e = model.get_text_features(**t)
                if hasattr(e, "pooler_output"):
                    e = e.pooler_output
                e = torch.nn.functional.normalize(e, dim=-1)
            return e.cpu().numpy()
        prompt_embs[name] = (embed(ps["ad"]), embed(ps["neg"]))

    out_dir = Path(__file__).parent / "output"
    video_ids = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))

    # Aggregation strategies: ad_agg - pg_agg over per-prompt similarities.
    AGG = {
        "mean":    lambda a, p: a.mean(1) - p.mean(1),
        "max":     lambda a, p: a.max(1)  - p.max(1),
        "top2":    lambda a, p: np.sort(a, 1)[:, -2:].mean(1)
                                - np.sort(p, 1)[:, -2:].mean(1),
    }

    # Per-video baseline subtraction (remove domain offset): for each track,
    # subtract its median before computing separation. Tests both raw and
    # baseline-calibrated versions.
    def calibrate(track, mode):
        if mode == "raw": return track
        if mode == "demedian": return track - np.median(track)
        raise ValueError(mode)
    CALIB = ["raw", "demedian"]

    results = {(k, a, c): {} for k in PROMPT_SETS for a in AGG for c in CALIB}
    for vid in video_ids:
        cache = np.load(out_dir / f"clap_emb_{vid}.npz")
        emb, starts_s = cache["emb"], cache["starts_s"]
        window_s = float(cache["window_s"])
        duration = float(starts_s[-1] + window_s)
        gts = load_gt(vid)
        for name, (pa_emb, pn_emb) in prompt_embs.items():
            sim_ad = emb @ pa_emb.T
            sim_pg = emb @ pn_emb.T
            for agg_name, agg_fn in AGG.items():
                scores = agg_fn(sim_ad, sim_pg)
                track = build_track(scores, starts_s, window_s, duration)
                for c in CALIB:
                    t2 = calibrate(track, c)
                    per_ad, nonad = separation(t2, gts)
                    gap = float(np.mean(per_ad)) - nonad
                    results[(name, agg_name, c)][vid] = (per_ad, nonad, gap)

    # Summary ranking across all combos.
    rows = []
    for (set_name, agg, cal), per_vid in results.items():
        gaps = [per_vid[v][2] for v in video_ids]
        min_gap = min(gaps); mean_gap = float(np.mean(gaps))
        # worst per-ad margin vs its own non-ad baseline
        worst = min(min(per_vid[v][0]) - per_vid[v][1] for v in video_ids)
        rows.append((set_name, agg, cal, mean_gap, min_gap, worst, gaps))

    print(f"\n{'set':25s} {'agg':8s} {'cal':9s} "
          f"{'mean_gap':>9s} {'min_gap':>9s} {'worst_ad':>9s}")
    for r in sorted(rows, key=lambda r: -r[3]):
        set_name, agg, cal, mean_g, min_g, worst, _ = r
        print(f"{set_name:25s} {agg:8s} {cal:9s} "
              f"{mean_g:+.3f}    {min_g:+.3f}    {worst:+.3f}")

    # For top 3, show per-video detail.
    print("\n=== Top-3 per-video detail ===")
    for r in sorted(rows, key=lambda r: -r[3])[:3]:
        set_name, agg, cal, mean_g, min_g, worst, gaps = r
        print(f"\n[{set_name} | agg={agg} | cal={cal}]  "
              f"mean_gap={mean_g:+.3f}")
        for vid in video_ids:
            per_ad, nonad, gap = results[(set_name, agg, cal)][vid]
            pa = "  ".join(f"{x:+.3f}" for x in per_ad)
            print(f"  {vid:10s} ads={pa}  nonad={nonad:+.3f}  gap={gap:+.3f}")

    # Summary ranking.
    print("\n=== Ranking by mean gap (higher = better) ===")
    ranked = sorted(PROMPT_SETS,
                    key=lambda n: np.mean([results[n][v][2] for v in video_ids]),
                    reverse=True)
    for n in ranked:
        gaps = [results[n][v][2] for v in video_ids]
        print(f"  {n:25s} mean={np.mean(gaps):+.3f} min={min(gaps):+.3f}")


if __name__ == "__main__":
    main()
