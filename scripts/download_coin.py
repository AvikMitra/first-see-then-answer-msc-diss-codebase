# downloads COIN videos via yt-dlp and trims them to the annotated ROI

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.paths import COIN_DIR
from src.utils.logger import get_logger

log = get_logger("download_coin")

ANNOTATION_URL = "https://raw.githubusercontent.com/coin-dataset/annotations/master/COIN.json"
ANN_PATH = COIN_DIR / "annotations" / "COIN.json"
VIDEO_DIR = COIN_DIR / "videos"


def fetch_annotations() -> dict:
    ANN_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ANN_PATH.exists():
        log.info(f"downloading annotations -> {ANN_PATH}")
        urllib.request.urlretrieve(ANNOTATION_URL, ANN_PATH)
    return json.loads(ANN_PATH.read_text()).get("database", {})


def pick_videos(db: dict, n: int, subset: str, task: str | None, seed: int) -> list[tuple[str, dict]]:
    items = [(vid, e) for vid, e in db.items() if e.get("subset") == subset]
    if task:
        items = [(vid, e) for vid, e in items if e.get("class", "").lower() == task.lower()]
    random.Random(seed).shuffle(items)
    return items[:n]


def pick_stratified(db: dict, per_task: int, subset: str, seed: int) -> list[tuple[str, dict]]:
    # group videos by task (the 'class' field), pick `per_task` from each - full task coverage
    by_task: dict[str, list[tuple[str, dict]]] = {}
    for vid, e in db.items():
        if e.get("subset") != subset:
            continue
        by_task.setdefault(e.get("class", "unknown"), []).append((vid, e))

    rng = random.Random(seed)
    out: list[tuple[str, dict]] = []
    for task, items in by_task.items():
        rng.shuffle(items)
        out.extend(items[:per_task])

    log.info(f"stratified: {len(by_task)} tasks, {per_task}/task -> {len(out)} videos targeted")
    return out


def download_and_trim(vid: str, entry: dict, margin: float = 2.0) -> bool:
    # download via yt-dlp, then cut from 0 to COIN's end-of-ROI timestamp
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VIDEO_DIR / f"{vid}.mp4"
    if out_path.exists():
        log.info(f"{vid}: already downloaded, skipping")
        return True

    if "end" not in entry:
        log.warning(f"{vid}: no end ROI, skipping")
        return False

    end = entry["end"] + margin

    url = f"https://www.youtube.com/watch?v={vid}"
    raw_path = VIDEO_DIR / f"{vid}_raw.mp4"

    dl = subprocess.run(
        ["yt-dlp", "-f", "mp4", "-o", str(raw_path), url],
        capture_output=True, text=True, timeout=120,
    )
    if dl.returncode != 0 or not raw_path.exists():
        log.warning(f"{vid}: yt-dlp failed - {dl.stderr.strip()[-200:]}")
        return False

    trim = subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_path), "-t", f"{end:.2f}",
         "-c", "copy", str(out_path)],
        capture_output=True, timeout=60,
    )
    raw_path.unlink(missing_ok=True)

    if trim.returncode != 0 or not out_path.exists():
        log.warning(f"{vid}: ffmpeg trim failed")
        return False

    log.info(f"{vid}: ok (0s-{end:.0f}s)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of videos to download (random mode)")
    ap.add_argument("--per-task", type=int, default=None, help="stratified mode: N videos per task, all 180 tasks")
    ap.add_argument("--subset", default="testing", choices=["training", "testing"])
    ap.add_argument("--task", default=None, help="filter by COIN task name, e.g. MakeCoffee")
    ap.add_argument("--vid", default=None, help="download one specific video id")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin", type=float, default=2.0, help="seconds of padding after the annotated ROI end")
    args = ap.parse_args()

    db = fetch_annotations()
    log.info(f"{len(db)} videos in COIN.json")

    if args.vid:
        targets = [(args.vid, db[args.vid])] if args.vid in db else []
        if not targets:
            log.error(f"vid {args.vid} not found in COIN.json")
            return
    elif args.per_task:
        targets = pick_stratified(db, args.per_task, args.subset, args.seed)
    else:
        targets = pick_videos(db, args.n, args.subset, args.task, args.seed)

    log.info(f"attempting {len(targets)} downloads")
    ok = 0
    for i, (vid, entry) in enumerate(targets, 1):
        if download_and_trim(vid, entry, args.margin):
            ok += 1
        if i % 25 == 0:
            log.info(f"progress: {i}/{len(targets)} attempted, {ok} succeeded so far")
    log.info(f"done: {ok}/{len(targets)} succeeded")


if __name__ == "__main__":
    main()
