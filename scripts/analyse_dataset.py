# analyses a loaded dataset (COIN now, Tasty later) and renders one random video example

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from datetime import datetime
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.logger import get_logger
from src.utils.paths import OUT_DIR

log = get_logger("analyse_dataset")

ANALYSIS_DIR = OUT_DIR.parent / "analysis"


def get_loader(dataset: str, data_dir: Path, subset: str, max_videos: int | None, min_steps: int, seed: int):
    # parametric loader lookup. Add 'tasty' here once its loader exists
    if dataset == "coin":
        from src.loaders.coin_loader import CoinLoader
        return CoinLoader(data_dir, subset, max_videos, min_steps, seed)
    if dataset == "tasty":
        try:
            from src.loaders.tasty_loader import TastyLoader
        except ImportError:
            raise SystemExit(
                "TastyLoader not implemented yet. "
                "Add src/loaders/tasty_loader.py matching CoinLoader's "
                "load_videos() -> List[dict] interface, then re-run with --dataset tasty."
            )
        return TastyLoader(data_dir, subset, max_videos, min_steps, seed)
    raise SystemExit(f"unknown dataset {dataset!r}; choose 'coin' or 'tasty'")


def compute_stats(videos: List[dict], dataset: str, subset: str) -> dict:
    durations = [v["duration"] for v in videos]
    step_counts = [len(v["steps"]) for v in videos]
    step_durations = [s.end - s.start for v in videos for s in v["steps"]]

    by_task: dict[str, int] = {}
    for v in videos:
        by_task[v["task"]] = by_task.get(v["task"], 0) + 1

    tasks_with_one = sum(1 for c in by_task.values() if c == 1)
    tasks_with_zero_gap = 180 - len(by_task) if dataset == "coin" else None

    # position distribution: where do middle-third targets actually land
    positions = []
    for v in videos:
        dur = v["duration"]
        lo, hi = dur / 3, 2 * dur / 3
        cands = [s for s in v["steps"] if lo <= s.mid() <= hi]
        if cands:
            centre = dur / 2
            target = min(cands, key=lambda s: abs(s.mid() - centre))
            frac = target.mid() / dur if dur > 0 else 0.5
            positions.append(frac)

    def summarise(vals: list) -> dict:
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals), "mean": round(st.mean(vals), 2),
            "median": round(st.median(vals), 2),
            "min": round(min(vals), 2), "max": round(max(vals), 2),
            "stdev": round(st.stdev(vals), 2) if len(vals) > 1 else 0.0,
        }

    return {
        "dataset": dataset, "subset": subset,
        "n_videos": len(videos),
        "n_unique_tasks": len(by_task),
        "tasks_missing_entirely": tasks_with_zero_gap,
        "tasks_with_only_one_video": tasks_with_one,
        "videos_per_task": summarise(list(by_task.values())),
        "video_duration_s": summarise(durations),
        "steps_per_video": summarise(step_counts),
        "step_duration_s": summarise(step_durations),
        "middle_target_position_fraction": summarise(positions),
        "videos_below_min_steps_excluded": "see loader log for count filtered before this point",
    }


def render_example(videos: List[dict], n_frames: int, min_in_step: int, seed: int, out_dir: Path) -> list[Path]:
    # pick one random video, generate its step_query target, and render TWO contact sheets
    if not videos:
        return []

    from src.models.video_processor import extract_guaranteed
    from src.loaders.coin_loader import CoinLoader
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    # need a video with enough steps to have a real middle-third target
    candidates = [v for v in videos if len(v["steps"]) >= 4]
    if not candidates:
        return []
    v = rng.choice(candidates)
    log.info(f"rendering example from {v['vid']} ({v['task']}, {v['duration']:.0f}s, {len(v['steps'])} steps)")

    # reuse the loader's own middle-step picking logic so this matches the real experiment
    dummy_loader = CoinLoader.__new__(CoinLoader)
    target = dummy_loader._middle_step(v["steps"], v["duration"])
    if target is None:
        log.warning(f"{v['vid']}: no valid middle-third step found, skipping render")
        return []
    log.info(f"target step: [{target.start:.1f}-{target.end:.1f}] '{target.label}' "
             f"(dur={target.end-target.start:.1f}s)")

    full = extract_guaranteed(v["path"], target.start, target.end, n_frames=n_frames, min_in_step=min_in_step)
    masked_step = full.mask_in_target_step()

    window_s = max(target.end - target.start, 1.0)
    centre = v["duration"] / 2
    window_full = extract_guaranteed(
        v["path"], max(0.0, centre - window_s / 2), min(v["duration"], centre + window_s / 2),
        n_frames=n_frames, min_in_step=min_in_step,
    )
    masked_window = window_full.mask_in_target_step()

    paths = []
    for label, fs in (("masked_step", masked_step), ("masked_window", masked_window)):
        s = fs.summary()
        log.info(f"{label}: masked_range={s['masked_range_s']} dur={s['masked_duration_s']}s n_masked={s['n_masked']}")
        sheet = _build_contact_sheet(fs)
        out_path = out_dir / f"example_{v['vid']}_{label}.jpg"
        sheet.save(out_path, quality=85)
        paths.append(out_path)
        log.info(f"saved -> {out_path}")

    return paths


def _build_contact_sheet(fs) -> "Image.Image":
    from PIL import Image, ImageDraw
    masked_idx = {f.idx for f in fs.masked_frames()}
    thumbs = []
    for f in fs.frames:
        img = Image.open(f.path).convert("RGB")
        img.thumbnail((200, 150))
        canvas = Image.new("RGB", (200, 170), "white")
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        tag = "MASKED" if f.idx in masked_idx else f"t={f.ts:.1f}s"
        colour = "red" if f.idx in masked_idx else "black"
        draw.rectangle([0, 0, 199, 169], outline=colour, width=3)
        draw.text((4, 152), tag, fill=colour)
        thumbs.append(canvas)

    cols = min(6, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 200, rows * 170), "white")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 200, (i // cols) * 170))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coin", choices=["coin", "tasty"])
    ap.add_argument("--data-dir", default=None, help="overrides default data dir for the chosen dataset")
    ap.add_argument("--subset", default="testing")
    ap.add_argument("--max-videos", type=int, default=None, help="0 or omit = no cap")
    ap.add_argument("--min-steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render-seed", type=int, default=None, help="separate seed for picking the example video")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--min-in-step", type=int, default=3, help="guaranteed frames inside the target step")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    elif args.dataset == "coin":
        from src.utils.paths import COIN_DIR
        data_dir = COIN_DIR
    else:
        data_dir = ROOT / "data" / "eval" / "raw" / "tasty"

    max_videos = None if not args.max_videos else args.max_videos
    loader = get_loader(args.dataset, data_dir, args.subset, max_videos, args.min_steps, args.seed)
    videos = loader.load_videos()

    if not videos:
        log.error("no videos loaded; check data_dir and annotation file")
        return

    stats = compute_stats(videos, args.dataset, args.subset)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ANALYSIS_DIR / f"{args.dataset}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    lines = [f"=== {args.dataset.upper()} dataset analysis ({args.subset}) ==="]
    lines.append(f"videos loaded:        {stats['n_videos']}")
    lines.append(f"unique tasks covered: {stats['n_unique_tasks']}")
    if stats["tasks_missing_entirely"] is not None:
        lines.append(f"tasks with 0 videos:  {stats['tasks_missing_entirely']}")
    lines.append(f"tasks with only 1 video: {stats['tasks_with_only_one_video']}")
    lines.append("")
    for key in ("videos_per_task", "video_duration_s", "steps_per_video", "step_duration_s", "middle_target_position_fraction"):
        s = stats[key]
        lines.append(f"{key}: n={s.get('n',0)} mean={s.get('mean','-')} median={s.get('median','-')} "
                      f"min={s.get('min','-')} max={s.get('max','-')} stdev={s.get('stdev','-')}")
    txt = "\n".join(lines)
    (out_dir / "stats.txt").write_text(txt)
    print("\n" + txt + "\n")

    if not args.no_render:
        render_example(videos, args.n_frames, args.min_in_step, args.render_seed or args.seed, out_dir)

    log.info(f"all output written to {out_dir}")


if __name__ == "__main__":
    main()
