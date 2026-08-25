"""Extract RipVIS test frames from videos.

The test split has no public images: only videos plus
test/coco_annotations/test_without_annotations.json, which lists the official
frame names (RipVIS-<video>_<frame>.jpg, frame number = 0-based frame index).
This script decodes each test video sequentially and writes exactly the frames
listed in that JSON to test/images/.

Usage: python scripts/extract_test_frames.py [--workers N]
Re-running skips videos whose frames are already complete.
"""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parents[1] / "data" / "ripvis" / "test"
JSON_PATH = DATA / "coco_annotations" / "test_without_annotations.json"
VIDEO_DIR = DATA / "videos"
OUT_DIR = DATA / "images"
JPEG_QUALITY = 95


def extract_video(video_name: str, frame_ids: list[int]) -> tuple[str, int, int]:
    """Decode one video sequentially, saving the wanted 0-based frame indices."""
    wanted = set(frame_ids)
    todo = {i for i in wanted if not (OUT_DIR / f"{video_name}_{i:05d}.jpg").exists()}
    if not todo:
        return video_name, len(wanted), len(wanted)

    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{video_name}.mp4"))
    if not cap.isOpened():
        return video_name, len(wanted), -1

    written = len(wanted) - len(todo)
    last = max(todo)
    idx = 0
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in todo:
            cv2.imwrite(
                str(OUT_DIR / f"{video_name}_{idx:05d}.jpg"),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            written += 1
        idx += 1
    cap.release()
    return video_name, len(wanted), written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = defaultdict(list)
    for im in json.load(open(JSON_PATH))["images"]:
        video, frame = im["file_name"].rsplit("_", 1)
        frames[video].append(int(frame.removesuffix(".jpg")))

    total_expected = sum(len(v) for v in frames.values())
    print(f"{len(frames)} videos, {total_expected} frames expected -> {OUT_DIR}")

    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(extract_video, v, ids): v for v, ids in frames.items()}
        for fut in as_completed(jobs):
            video, expected, written = fut.result()
            status = "OK" if written == expected else "INCOMPLETE"
            if written != expected:
                failures.append((video, expected, written))
            print(f"[{status}] {video}: {written}/{expected}", flush=True)

    print(f"\nDone. {total_expected - sum(e - w for _, e, w in failures)}/{total_expected} frames on disk.")
    if failures:
        print("Videos with missing frames:")
        for video, expected, written in failures:
            print(f"  {video}: {written}/{expected}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
