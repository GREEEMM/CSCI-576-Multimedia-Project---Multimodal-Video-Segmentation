"""Discover YouTube videos with 1-3 SponsorBlock-tagged sponsor segments
in the 15-25 minute range, suitable for our generalization probe.

Workflow:
  1. List videos from a fixed set of YouTube channels via yt-dlp.
  2. Filter by duration in [MIN_DUR_S, MAX_DUR_S].
  3. For each survivor, query SponsorBlock API for `sponsor` segments.
  4. Keep videos with [MIN_ADS, MAX_ADS] sponsor segments, min votes ≥ MIN_VOTES.
  5. Print sorted candidates to stdout.

Usage:  .venv/bin/python -m experiments.sponsorblock_dataset.find_candidates
Output: candidates.jsonl  (one JSON per line per qualifying video)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

# Filter knobs
MIN_DUR_S = 900     # 15 min
MAX_DUR_S = 1500    # 25 min
MIN_ADS = 1
MAX_ADS = 3
MIN_VOTES = 1       # SponsorBlock crowdsource confidence
MAX_PER_CHANNEL = 5 # avoid all 10 candidates from one creator

# Channels known to use sponsor reads in long-form videos.
# Diverse genres for generalization breadth.
CHANNELS = [
    ("https://www.youtube.com/@veritasium/videos",       "edu_science"),
    ("https://www.youtube.com/@Wendoverproductions/videos", "edu_explainer"),
    ("https://www.youtube.com/@RealLifeLore/videos",     "edu_geo"),
    ("https://www.youtube.com/@mkbhd/videos",            "tech_review"),
    ("https://www.youtube.com/@ColdFusion/videos",       "tech_doc"),
    ("https://www.youtube.com/@TomScottGo/videos",       "edu_short"),
    ("https://www.youtube.com/@LinusTechTips/videos",    "tech_review"),
    ("https://www.youtube.com/@JohnnyHarris/videos",     "journalism"),
    ("https://www.youtube.com/@MarkRober/videos",        "diy_eng"),
    ("https://www.youtube.com/@Kurzgesagt/videos",       "edu_anim"),
]

# yt-dlp listing depth per channel (head)
LIST_HEAD = 30


def list_channel_videos(url: str, n: int = LIST_HEAD) -> list[dict]:
    """Return [{id, duration, title}] for the channel's first n videos."""
    cmd = [
        ".venv/bin/yt-dlp", "--flat-playlist", "--skip-download",
        "--playlist-end", str(n),
        "--print", "%(id)s|%(duration)s|%(title)s",
        url,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL,
                                       timeout=90, text=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"  [yt-dlp] failed for {url}: {e}", file=sys.stderr)
        return []
    videos = []
    for line in out.strip().splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        vid, dur_s, title = parts
        try:
            dur = float(dur_s) if dur_s and dur_s != "NA" else None
        except ValueError:
            dur = None
        if dur is None:
            continue
        videos.append({"id": vid.strip(), "duration": dur, "title": title.strip()})
    return videos


def fetch_sb_segments(video_id: str, categories: Iterable[str] = ("sponsor",)
                       ) -> list[dict] | None:
    """Query SponsorBlock for video. Returns list of segment dicts, or None
    if API returns 404 (no segments) / errors."""
    base = "https://sponsor.ajay.app/api/skipSegments"
    qs = "&".join([f"videoID={urllib.parse.quote(video_id)}"]
                   + [f"category={c}" for c in categories])
    url = f"{base}?{qs}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "csci576-probe/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []   # no segments
        return None
    except Exception:
        return None


def main():
    candidates: list[dict] = []
    out_path = Path(__file__).parent / "candidates.jsonl"
    out_path.unlink(missing_ok=True)

    for channel_url, genre in CHANNELS:
        print(f"\n=== {channel_url}  ({genre})", flush=True)
        videos = list_channel_videos(channel_url)
        in_range = [v for v in videos if MIN_DUR_S <= v["duration"] <= MAX_DUR_S]
        print(f"  {len(videos)} listed → {len(in_range)} in [{MIN_DUR_S},{MAX_DUR_S}]s")

        kept_for_channel = 0
        for v in in_range:
            if kept_for_channel >= MAX_PER_CHANNEL:
                break
            time.sleep(0.3)   # be nice to SB API
            sb = fetch_sb_segments(v["id"])
            if sb is None:
                continue
            sponsors = [s for s in sb
                        if s.get("category") == "sponsor"
                        and s.get("votes", 0) >= MIN_VOTES]
            n = len(sponsors)
            if not (MIN_ADS <= n <= MAX_ADS):
                continue
            cand = {
                "video_id": v["id"],
                "url": f"https://www.youtube.com/watch?v={v['id']}",
                "channel_genre": genre,
                "duration": v["duration"],
                "title": v["title"],
                "n_sponsors": n,
                "sponsors": [{"start": s["segment"][0],
                              "end": s["segment"][1],
                              "votes": s["votes"]} for s in sponsors],
            }
            candidates.append(cand)
            kept_for_channel += 1
            with out_path.open("a") as f:
                f.write(json.dumps(cand) + "\n")
            print(f"  ✓ {v['id']}  {v['duration']/60:.1f}m  "
                  f"{n} sponsor segs  '{v['title'][:60]}'", flush=True)

    print(f"\n\n{'='*70}\nFound {len(candidates)} candidates")
    print(f"Saved: {out_path}")
    # Per-genre breakdown
    by_genre = {}
    for c in candidates:
        by_genre.setdefault(c["channel_genre"], 0)
        by_genre[c["channel_genre"]] += 1
    print("Per genre:")
    for g, n in sorted(by_genre.items(), key=lambda x: -x[1]):
        print(f"  {g}: {n}")


if __name__ == "__main__":
    main()
