"""Layer 1c: Shot boundary detection using PySceneDetect."""

import json
import logging
import time
from pathlib import Path

from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector, ThresholdDetector

logger = logging.getLogger(__name__)


def detect_scenes(
    video_path: str,
    output_path: str,
    content_threshold: float = 27.0,
    black_threshold: float = 12.0,
) -> list[dict]:
    logger.info(f"Detecting scenes: {video_path}")
    t0 = time.time()

    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=content_threshold))
    scene_manager.add_detector(ThresholdDetector(threshold=black_threshold))
    scene_manager.detect_scenes(video)

    scene_list = scene_manager.get_scene_list()
    scenes = []
    for start_tc, end_tc in scene_list:
        scenes.append({
            "start": round(start_tc.get_seconds(), 3),
            "end": round(end_tc.get_seconds(), 3),
        })

    elapsed = time.time() - t0

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scenes, f, indent=2)

    logger.info(
        f"Scene detection complete: {len(scenes)} scenes, "
        f"{elapsed:.1f}s elapsed, saved to {output_path}"
    )
    return scenes


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Detect shot boundaries with PySceneDetect")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--output", default="output/scenes.json")
    parser.add_argument("--content-threshold", type=float, default=27.0)
    parser.add_argument("--black-threshold", type=float, default=12.0)
    args = parser.parse_args()

    scenes = detect_scenes(args.input, args.output, args.content_threshold, args.black_threshold)
    print(f"Detected {len(scenes)} scenes")
    for s in scenes[:10]:
        print(f"  [{s['start']:.1f}s - {s['end']:.1f}s] ({s['end'] - s['start']:.1f}s)")
