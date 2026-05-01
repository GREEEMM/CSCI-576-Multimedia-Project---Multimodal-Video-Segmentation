"""Download short commercial ad clips via yt-dlp ytsearch.

For each search query, take the top result and trim to MIN..MAX seconds
to keep ads at typical commercial length.

Output: Project Material/_sources/ad_clips/ad_NN.mp4 + ad_NN.meta.json
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO.parent / "Project Material" / "_sources" / "ad_clips"

# Mix of brands + ad styles for splicing variety
QUERIES = [
    "Coca Cola Christmas commercial 30 seconds",
    "Apple iPhone official ad",
    "Nike Just Do It commercial",
    "McDonald's commercial 2024",
    "Toyota commercial 30 second",
    "Geico hump day commercial",
    "Snickers you're not you when you're hungry commercial",
    "Pepsi commercial Super Bowl",
]

MIN_DUR_S = 15
MAX_DUR_S = 90


def search_and_download(query: str, out_path: Path) -> tuple[bool, dict]:
    """ytsearch1 → top result → download as mp4. Returns (ok, info dict)."""
    cmd = [
        ".venv/bin/yt-dlp",
        "-f", "bv*[height<=720][ext=mp4]+ba/b[height<=720]/best",
        "--merge-output-format", "mp4",
        "--match-filter", f"duration > {MIN_DUR_S} & duration < {MAX_DUR_S}",
        "--max-downloads", "1",
        "--print-json", "--no-simulate",
        "-o", str(out_path),
        f"ytsearch5:{query}",   # top 5, first that satisfies match-filter
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 and not out_path.exists():
            return False, {"err": r.stderr[-300:]}
        # parse first JSON line (json-per-video)
        info = {}
        for line in r.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                info = json.loads(line)
                break
        return out_path.exists(), {
            "id": info.get("id"),
            "title": info.get("title"),
            "duration": info.get("duration"),
            "url": info.get("webpage_url"),
        }
    except Exception as e:
        return False, {"err": str(e)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    successes = 0
    for i, q in enumerate(QUERIES, 1):
        target = OUT_DIR / f"ad_{i:02d}.mp4"
        meta_path = OUT_DIR / f"ad_{i:02d}.meta.json"
        if target.exists():
            print(f"[{i}/{len(QUERIES)}] ad_{i:02d}.mp4 exists, skip")
            successes += 1
            continue
        print(f"[{i}/{len(QUERIES)}] '{q}' …", flush=True)
        ok, info = search_and_download(q, target)
        if ok:
            print(f"  ✓ {info.get('title','?')[:55]}  "
                  f"({info.get('duration','?')}s, "
                  f"{target.stat().st_size/1e6:.1f} MB)")
            meta_path.write_text(json.dumps({
                "query": q,
                **info,
                "license_note": "downloaded for academic spliced-ad probe; not redistributed"
            }, indent=2))
            successes += 1
        else:
            print(f"  ✗ FAILED: {info.get('err','?')[:200]}", file=sys.stderr)
    print(f"\nDone: {successes}/{len(QUERIES)} ads in {OUT_DIR}")


if __name__ == "__main__":
    main()
