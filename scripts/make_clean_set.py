#!/usr/bin/env python3
# build a CLEAN eval set for analysis, without deleting anything
from __future__ import annotations
import argparse, json, re, shutil
from collections import defaultdict
from pathlib import Path

KEEP_VARIANTS = ("Qwen3-VL-4B", "gemini", "SmolVLM")   # substrings that identify a kept model
DROP_VARIANTS = ("Qwen2.5-VL-3B", "gemini-2.0-flash")   # explicitly excluded


def classify(name: str):
    if "gemini-2.0-flash" in name:
        variant = "gemini-2.0-flash"
    elif "gemini" in name:
        variant = "gemini"
    elif "Qwen3-VL-4B" in name:
        variant = "Qwen3-VL-4B"
    elif "Qwen2.5-VL-3B" in name:
        variant = "Qwen2.5-VL-3B"
    elif "SmolVLM" in name:
        variant = "SmolVLM"
    else:
        variant = "?"
    m = re.search(r"_fps([0-9.]+)", name)
    fps = float(m.group(1)) if m else None
    suite = "action" if "_action" in name else "timed"
    return variant, fps, suite


def keep(name: str) -> tuple[bool, str]:
    v, fps, suite = classify(name)
    if v in DROP_VARIANTS:
        return False, f"drop ({v})"
    if v not in KEEP_VARIANTS:
        return False, f"drop (not a target model: {v})"
    if suite == "action" and fps == 0.15:
        return False, "drop (action fps0.15 -- low-fps duplicate)"
    return True, "keep"


def dedupe_replies(src: Path, dst: Path) -> tuple[int, int, dict]:
    # copy replies.jsonl, keeping the LAST row per qid. Returns (before, after, correct-by-qid)
    lines = [l for l in src.read_text().splitlines() if l.strip()]
    seen: dict[str, str] = {}
    correct: dict[str, bool] = {}
    for l in lines:
        try:
            r = json.loads(l)
        except Exception:
            continue
        q = r.get("qid")
        if q is None:
            continue
        seen[q] = l if l.endswith("\n") else l + "\n"
        if isinstance(r.get("correct"), bool):
            correct[q] = r["correct"]
    dst.write_text("".join(seen.values()))
    return len(lines), len(seen), correct


def rebuild_metrics(metrics: dict, correct: dict, replies_path: Path) -> dict:
    # recompute n / accuracy / by_position from deduped replies; keep other fields
    scored = [c for c in correct.values()]
    if scored:
        metrics["n"] = len(scored)
        metrics["accuracy"] = round(sum(scored) / len(scored), 4)
    # by_position from the deduped rows
    buckets = defaultdict(lambda: [0, 0])
    for l in replies_path.read_text().splitlines():
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except Exception:
            continue
        pos = (r.get("meta") or {}).get("position")
        if pos in ("early", "middle", "late") and isinstance(r.get("correct"), bool):
            buckets[pos][0] += int(r["correct"]); buckets[pos][1] += 1
    if buckets:
        metrics["by_position"] = {
            p: {"n": t, "accuracy": round(c / t, 4)} for p, (c, t) in buckets.items() if t
        }
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eval_clean"))
    ap.add_argument("--keep-existing", action="store_true",
                    help="do NOT clear --out-dir first (old behaviour). By default the "
                         "output directory is wiped, because leaving it in place let "
                         "combos from a previous build survive and inflate the counts.")
    args = ap.parse_args()

    if not args.eval_dir.exists():
        raise SystemExit(f"no eval dir at {args.eval_dir}")
    if args.out_dir.exists() and not args.keep_existing:
        shutil.rmtree(args.out_dir)
        print(f"  [reset] cleared {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    kept = dropped = 0
    for d in sorted(p for p in args.eval_dir.iterdir() if p.is_dir()):
        ok, reason = keep(d.name)
        if not ok:
            dropped += 1
            print(f"  [skip] {d.name[:60]:60} {reason}")
            continue
        if not (d / "replies.jsonl").exists():
            dropped += 1
            print(f"  [skip] {d.name[:60]:60} drop (no replies.jsonl -- empty combo)")
            continue
        kept += 1
        out = args.out_dir / d.name
        out.mkdir(exist_ok=True)
        note = ""
        rp = d / "replies.jsonl"
        correct = {}
        if rp.exists():
            before, after, correct = dedupe_replies(rp, out / "replies.jsonl")
            if before != after:
                note = f"  (deduped {before} -> {after})"
        mp = d / "metrics.json"
        if mp.exists():
            try:
                metrics = json.loads(mp.read_text())
            except Exception:
                metrics = {}
            if correct:
                metrics = rebuild_metrics(metrics, correct, out / "replies.jsonl")
            (out / "metrics.json").write_text(json.dumps(metrics))
        # copy any other artefacts (table.csv etc.) untouched
        for f in d.iterdir():
            if f.name not in ("replies.jsonl", "metrics.json") and f.is_file():
                shutil.copy2(f, out / f.name)
        print(f"  [keep] {d.name[:60]:60}{note}")

    print(f"\nclean set: {kept} combos kept, {dropped} dropped -> {args.out_dir}")
    print(f"next:  python scripts/analyze_runs.py --eval-dir {args.out_dir}")
    print(f"       python scripts/novideo_compare.py --eval-dir {args.out_dir}")


if __name__ == "__main__":
    main()
