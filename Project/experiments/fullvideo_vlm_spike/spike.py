"""Baseline: sample frames from the entire video, label each with its
absolute timestamp, feed all frames to Qwen3-VL in ONE call, ask for ads.

No chunking. No overlap. No pre-scan. No merging. This is the floor we
iterate up from.

Usage:
    python spike.py --video path.mp4 --gt gt.json --out out.json
"""
from __future__ import annotations

import argparse, json, re, subprocess, time, tempfile
from pathlib import Path

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.video_generate import process_vision_info


PROMPT = """You see frames sampled at 1-second intervals from a video segment.
Each frame is tagged with its absolute timestamp in the video, like [t=42s].

Find every ADVERTISEMENT segment. An ad is a contiguous run of frames that
shows a commercial message — a product shot with a brand on screen, a logo,
a slogan, a price, a call-to-action (URL / promo code), or a sponsor card —
and visually breaks from the surrounding program.

Ad segments in this dataset range from ~10 seconds to ~120 seconds. A
typical video contains a few ad breaks (often 2–5). Because frames are
sampled sparsely, a short ad may appear in as few as 1–2 frames — still
report it. Do not invent ads when you see no brand / product / promo, but
do not skip a frame just because the ad is short.

Rules:
- start_sec = timestamp of the FIRST ad frame you see
- end_sec   = timestamp of the LAST  ad frame you see
- Both timestamps MUST appear in the [t=..s] tags above. Never output a
  number that is not printed in the input.
- Merge consecutive ad frames of the same commercial into ONE segment.
- Program content (interviews, talks, news, music performance, crowd shots,
  presenter close-ups, slides with text from the program) is NOT an ad.

Output STRICT JSON ONLY — no prose, no reasoning, no code fences:
{"ads":[{"start_sec":<num>,"end_sec":<num>,"brand":"<text or ''>","confidence":<0..1>}]}

If no ads, output {"ads":[]}.
"""


def extract_frames(video: str, start: float, end: float, sample_every: float,
                   max_pixels: int, out_dir: Path) -> list[dict]:
    """Sample frames from [start, end] of video. Timestamps are absolute."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side = int(max_pixels ** 0.5)
    fps = 1.0 / sample_every
    pattern = str(out_dir / "f_%06d.jpg")
    subprocess.run([
        "ffmpeg", "-y", "-ss", f"{start}", "-i", video, "-t", f"{end - start}",
        "-vf", f"fps={fps},scale=w={side}:h={side}:force_original_aspect_ratio=decrease",
        "-q:v", "3", pattern,
    ], check=True, capture_output=True)
    files = sorted(out_dir.glob("f_*.jpg"))
    return [{"path": str(f),
             "timestamp": round(start + i * sample_every + sample_every / 2, 2)}
            for i, f in enumerate(files)]


def plan_chunks(duration: float, chunk_len: float,
                overlap: float) -> list[tuple[float, float]]:
    """Sliding windows over [0, duration] with the given overlap."""
    stride = max(1.0, chunk_len - overlap)
    chunks, t = [], 0.0
    while True:
        end = min(t + chunk_len, duration)
        chunks.append((round(t, 2), round(end, 2)))
        if end >= duration:
            break
        t += stride
    return chunks


def detect_shot_boundaries(video: str, duration: float,
                            cache_path: str | None = None) -> list[float]:
    """Return sorted list of shot-boundary timestamps, including 0 and duration."""
    if cache_path and Path(cache_path).exists():
        return json.loads(Path(cache_path).read_text())
    from scenedetect import detect, ContentDetector
    scenes = detect(video, ContentDetector())
    bounds = {0.0, round(duration, 2)}
    for s, e in scenes:
        bounds.add(round(s.get_seconds(), 2))
        bounds.add(round(e.get_seconds(), 2))
    bounds = sorted(bounds)
    if cache_path:
        Path(cache_path).write_text(json.dumps(bounds))
    return bounds


def plan_shot_chunks(boundaries: list[float], chunk_len: float,
                      overlap: float) -> list[tuple[float, float]]:
    """Sliding windows whose ends snap to the nearest shot boundary.

    Ads usually start/end at hard cuts — snapping keeps chunks from slicing
    through an ad. Overlap (also snapped) keeps redundancy for edge cases.
    """
    def snap(t):
        return min(boundaries, key=lambda b: abs(b - t))

    stride = max(1.0, chunk_len - overlap)
    duration = boundaries[-1]
    chunks: list[tuple[float, float]] = []
    t = 0.0
    while True:
        t_start = 0.0 if t == 0.0 else snap(t)
        t_end = snap(min(t + chunk_len, duration))
        if t_end <= t_start:
            t_end = duration
        chunks.append((round(t_start, 2), round(t_end, 2)))
        if t_end >= duration - 0.01:
            break
        t += stride
    return chunks


def merge_ads(ads: list[dict], gap_tol: float = 15.0) -> list[dict]:
    """Merge predictions that overlap or sit within gap_tol seconds.

    Same ad seen in overlapping chunks produces two predictions — union them.
    """
    valid = [a for a in ads if isinstance(a, dict)
             and isinstance(a.get("start_sec"), (int, float))
             and isinstance(a.get("end_sec"), (int, float))
             and a["end_sec"] > a["start_sec"]]
    valid.sort(key=lambda a: a["start_sec"])
    merged: list[dict] = []
    for a in valid:
        if merged and a["start_sec"] <= merged[-1]["end_sec"] + gap_tol:
            m = merged[-1]
            m["end_sec"] = max(m["end_sec"], a["end_sec"])
            m["confidence"] = max(m.get("confidence", 0) or 0,
                                   a.get("confidence", 0) or 0)
            if not m.get("brand") and a.get("brand"):
                m["brand"] = a["brand"]
            elif m.get("brand") and a.get("brand") and m["brand"] != a["brand"]:
                m["brand"] = f"{m['brand']} / {a['brand']}"
        else:
            merged.append(dict(a))
    return merged


def run_vlm(model, processor, frames: list[dict], max_tokens: int,
            context: str = ""):
    header = f"{len(frames)} frames sampled uniformly from the video."
    if context:
        header += f"\nProgram context: {context}"
    content = [{"type": "text", "text": header}]
    for fr in frames:
        content.append({"type": "text", "text": f"[t={fr['timestamp']}s]"})
        content.append({"type": "image", "image": fr["path"]})
    content.append({"type": "text",
                    "text": "Output the JSON now, listing every ad you see."})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": PROMPT}]},
        {"role": "user", "content": content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True)
    image_inputs, video_inputs, _ = process_vision_info(
        messages, return_video_kwargs=True)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt")
    kwargs = {
        "input_ids": mx.array(inputs["input_ids"]),
        "pixel_values": mx.array(inputs.get("pixel_values",
                                             inputs.get("pixel_values_videos"))),
        "mask": mx.array(inputs["attention_mask"]),
    }
    if inputs.get("image_grid_thw") is not None:
        kwargs["image_grid_thw"] = mx.array(inputs["image_grid_thw"])

    t0 = time.time()
    result = generate(model, processor, prompt=text,
                      max_tokens=max_tokens, verbose=False, **kwargs)
    dt = time.time() - t0
    raw = result.text if hasattr(result, "text") else str(result)
    return _parse_json(raw), int(inputs["input_ids"].shape[1]), dt, raw


def _parse_json(s: str):
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            return {"_parse_error": True, "_raw": s}
    return {"_parse_error": True, "_raw": s}


def evaluate(pred_ads, gt_path):
    with open(gt_path) as f:
        gt = json.load(f)
    gt_ads = [{"start": a["final_video_ad_start_seconds"],
               "end":   a["final_video_ad_end_seconds"]}
              for a in gt.get("inserted_ads", [])]

    def iou(a, b):
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        inter = max(0.0, hi - lo)
        union = max(a[1], b[1]) - min(a[0], b[0])
        return inter / union if union > 0 else 0

    matches, used = [], set()
    for g in gt_ads:
        best = (-1, 0)
        for pi, p in enumerate(pred_ads):
            if pi in used:
                continue
            s = iou((g["start"], g["end"]), (p["start_sec"], p["end_sec"]))
            if s > best[1]:
                best = (pi, s)
        if best[0] >= 0:
            used.add(best[0])
            p = pred_ads[best[0]]
            matches.append({"gt": g,
                            "pred": {"start": p["start_sec"], "end": p["end_sec"],
                                     "brand": p.get("brand", "")},
                            "iou": round(best[1], 3),
                            "start_err": round(p["start_sec"] - g["start"], 2),
                            "end_err": round(p["end_sec"] - g["end"], 2)})
        else:
            matches.append({"gt": g, "pred": None, "iou": 0})

    fp = [pred_ads[i] for i in range(len(pred_ads)) if i not in used]
    tp = sum(1 for m in matches if m["iou"] >= 0.5)
    fn = sum(1 for m in matches if m["iou"] < 0.5)
    P = tp / max(1, tp + len(fp))
    R = tp / max(1, tp + fn)
    F1 = 2 * P * R / (P + R) if P + R > 0 else 0
    return {"gt": len(gt_ads), "pred": len(pred_ads),
            "tp": tp, "fp": len(fp), "fn": fn,
            "P": round(P, 3), "R": round(R, 3), "F1": round(F1, 3),
            "matches": matches, "false_positives": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt")
    ap.add_argument("--model", default="lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit")
    ap.add_argument("--sample-every", type=float, default=10.0,
                    help="sample one frame every N seconds")
    ap.add_argument("--chunk-len", type=float, default=600.0,
                    help="length of each chunk window in seconds")
    ap.add_argument("--overlap", type=float, default=150.0,
                    help="overlap between consecutive chunks in seconds")
    ap.add_argument("--merge-gap", type=float, default=15.0,
                    help="merge adjacent predicted ads within this many seconds")
    ap.add_argument("--use-shots", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="snap chunk boundaries to shot cuts (PySceneDetect)")
    ap.add_argument("--max-pixels", type=int, default=360 * 360)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default="out.json")
    ap.add_argument("--context", default="",
                    help="one-sentence program description passed to the VLM")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="spike_"))
    print(f"[workdir] {workdir}")

    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", args.video
    ]).decode().strip())
    print(f"[video] duration={duration:.1f}s")

    if args.use_shots:
        cache_dir = Path(__file__).parent / "shots_cache"
        cache_dir.mkdir(exist_ok=True)
        cache = str(cache_dir / (Path(args.video).stem + ".shots.json"))
        t0 = time.time()
        boundaries = detect_shot_boundaries(args.video, duration, cache)
        print(f"[shots] {len(boundaries)} boundaries "
              f"(detect+cache {time.time()-t0:.1f}s)")
        chunks = plan_shot_chunks(boundaries, args.chunk_len, args.overlap)
    else:
        chunks = plan_chunks(duration, args.chunk_len, args.overlap)
    print(f"[plan] {len(chunks)} chunks: "
          + ", ".join(f"[{a:.0f}-{b:.0f}]" for a, b in chunks))

    print(f"[load] {args.model}")
    t0 = time.time()
    model, processor = load(args.model)
    print(f"[load] done in {time.time()-t0:.1f}s")

    all_ads = []
    chunk_results = []
    total_gen = 0.0
    total_tin = 0
    for i, (cs, ce) in enumerate(chunks):
        fdir = workdir / f"chunk_{i:02d}"
        frames = extract_frames(args.video, cs, ce, args.sample_every,
                                 args.max_pixels, fdir)
        print(f"\n[chunk {i+1}/{len(chunks)}] {cs:.0f}-{ce:.0f}s  frames={len(frames)}")
        parsed, tin, dt, raw = run_vlm(model, processor, frames, args.max_tokens,
                                        context=args.context)
        total_gen += dt
        total_tin += tin
        print(f"  tokens_in={tin}  gen={dt:.1f}s")
        ads = parsed.get("ads", []) if isinstance(parsed, dict) else []
        if not isinstance(ads, list):
            ads = []
        for a in ads:
            if isinstance(a, dict):
                print(f"    [{a.get('start_sec','?')}-{a.get('end_sec','?')}] "
                      f"{a.get('brand','')}  conf={a.get('confidence','')}")
        all_ads.extend(a for a in ads if isinstance(a, dict))
        chunk_results.append({"chunk": [cs, ce], "raw": raw, "parsed": parsed,
                               "tokens_in": tin, "gen_sec": round(dt, 1)})

    raw_ads = sorted(all_ads, key=lambda a: a.get("start_sec", 0))
    merged_ads = merge_ads(raw_ads, gap_tol=args.merge_gap)

    print(f"\n[total] raw={len(raw_ads)} merged={len(merged_ads)}  "
          f"tokens_in={total_tin}, gen={total_gen:.1f}s")
    for a in merged_ads:
        print(f"  [{a['start_sec']}-{a['end_sec']}] {a.get('brand','')}  "
              f"conf={a.get('confidence','')}")

    result = {
        "meta": {"video": args.video, "duration": duration,
                 "sample_every": args.sample_every,
                 "max_pixels": args.max_pixels,
                 "chunk_len": args.chunk_len,
                 "overlap": args.overlap,
                 "merge_gap": args.merge_gap,
                 "use_shots": args.use_shots,
                 "chunks": chunks,
                 "total_tokens_in": total_tin,
                 "total_gen_sec": round(total_gen, 1)},
        "chunk_results": chunk_results,
        "raw_ads": raw_ads,
        "ads": merged_ads,
    }
    if args.gt:
        e = evaluate(merged_ads, args.gt)
        result["evaluation"] = e
        print(f"\nGT: {e['gt']}  Pred: {e['pred']}  TP: {e['tp']}  FP: {e['fp']}  FN: {e['fn']}")
        print(f"F1@0.5: {e['F1']}  P={e['P']}  R={e['R']}")
        for i, m in enumerate(e["matches"]):
            g, p = m["gt"], m["pred"]
            if p:
                print(f"  GT[{i+1}] [{g['start']:.1f}-{g['end']:.1f}] vs "
                      f"PRED [{p['start']:.1f}-{p['end']:.1f}] "
                      f"IoU={m['iou']} Δs={m['start_err']} Δe={m['end_err']} '{p['brand']}'")
            else:
                print(f"  GT[{i+1}] [{g['start']:.1f}-{g['end']:.1f}] MISSED")
        if e["false_positives"]:
            print(f"FP: {len(e['false_positives'])}")
            for fp in e["false_positives"]:
                print(f"  FP [{fp['start_sec']}-{fp['end_sec']}] {fp.get('brand','')}")

    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
