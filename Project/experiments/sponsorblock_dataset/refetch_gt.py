"""Re-fetch SponsorBlock GT for all already-downloaded ext_NNN videos using
the right category set so that our 6-class taxonomy aligns:

  our `sponsorship`  ←  SB { sponsor, selfpromo, interaction }
  our `intro`        ←  SB { intro }
  our `outro`        ←  SB { outro }

Initial pull only used `sponsor`, which made selfpromo (e.g. Mark Rober's
CrunchLabs) and interaction segments look like FPs.

Reads existing video_info_external/ext_NNN.json (for source.video_id), refetches
SponsorBlock with the wider category list, rewrites the JSON in place. Filters
votes >= 1 to drop trolled segments.

Usage: .venv/bin/python -m experiments.sponsorblock_dataset.refetch_gt
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INFO_DIR = REPO.parent / "Project Material" / "video_info_external"
MIN_VOTES = 1

SPONSOR_LIKE = ("sponsor", "selfpromo", "interaction")


def fetch_sb(video_id: str, categories: tuple[str, ...]) -> list[dict] | None:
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
            return []
        return None
    except Exception:
        return None


def main():
    json_paths = sorted(INFO_DIR.glob("ext_*.json"))
    print(f"Refetching GT for {len(json_paths)} videos\n")

    for p in json_paths:
        info = json.loads(p.read_text())
        video_id = info["source"]["video_id"]
        target = p.stem
        time.sleep(0.3)

        # Fetch ALL relevant categories at once
        all_segs = fetch_sb(video_id, SPONSOR_LIKE + ("intro", "outro"))
        if all_segs is None:
            print(f"  {target} ({video_id})  ← API error; keeping old JSON")
            continue

        # Bucket by our taxonomy
        sponsorships = []
        intros = []
        outros = []
        for s in all_segs:
            if s.get("votes", 0) < MIN_VOTES:
                continue
            cat = s.get("category")
            if cat in SPONSOR_LIKE:
                sponsorships.append((s, cat))
            elif cat == "intro":
                intros.append(s)
            elif cat == "outro":
                outros.append(s)

        # Rebuild inserted_ads (sponsorship)
        inserted_ads = []
        for i, (s, sb_cat) in enumerate(sorted(sponsorships,
                                                 key=lambda x: x[0]["segment"][0]), 1):
            inserted_ads.append({
                "ad_index": i,
                "ad_filename": f"sb_{sb_cat}_segment_{i:02d}",
                "ad_duration_seconds": round(s["segment"][1] - s["segment"][0], 3),
                "final_video_ad_start_seconds": round(s["segment"][0], 3),
                "final_video_ad_end_seconds": round(s["segment"][1], 3),
                "annotation_source": "sponsorblock",
                "annotation_category": sb_cat,
                "annotation_votes": s["votes"],
            })

        # Build non_content_segments (intro/outro)
        non_content = []
        for s in sorted(intros, key=lambda x: x["segment"][0]):
            non_content.append({
                "type": "intro",
                "start": round(s["segment"][0], 3),
                "end": round(s["segment"][1], 3),
                "annotation_source": "sponsorblock",
                "annotation_votes": s["votes"],
            })
        for s in sorted(outros, key=lambda x: x["segment"][0]):
            non_content.append({
                "type": "outro",
                "start": round(s["segment"][0], 3),
                "end": round(s["segment"][1], 3),
                "annotation_source": "sponsorblock",
                "annotation_votes": s["votes"],
            })

        # Update JSON
        info["inserted_ads"] = inserted_ads
        info["num_ads_inserted"] = len(inserted_ads)
        info["total_ads_duration_seconds"] = round(
            sum(a["ad_duration_seconds"] for a in inserted_ads), 3)
        if non_content:
            info["non_content_segments"] = non_content
        info["source"]["sponsorblock_categories_used"] = list(SPONSOR_LIKE) + ["intro", "outro"]

        p.write_text(json.dumps(info, indent=2))
        breakdown = {}
        for s in sponsorships:
            breakdown[s[1]] = breakdown.get(s[1], 0) + 1
        bd_str = ", ".join(f"{c}={n}" for c, n in sorted(breakdown.items()))
        print(f"  {target}  sponsor-like: {len(inserted_ads)} [{bd_str}]  "
              f"intro={len(intros)} outro={len(outros)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
