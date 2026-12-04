from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import List

from src.models.base_model import Reply
from src.utils.logger import get_logger
from src.utils.paths import OUT_DIR

log = get_logger("results_saver")


def combo_dir(model: str, exp_type: str) -> Path:
    d = OUT_DIR / f"{model}_{exp_type}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def completed_qids(model: str, exp_type: str) -> set[str]:
    # set of qids already present in replies.jsonl for this combo (resume support)
    p = combo_dir(model, exp_type) / "replies.jsonl"
    if not p.exists():
        return set()
    qids = set()
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            qids.add(json.loads(line)["qid"])
        except Exception:
            continue
    return qids


def append_reply(model: str, exp_type: str, reply: Reply) -> None:
    # write one Reply immediately -- call right after each model.ask(), not at the end
    p = combo_dir(model, exp_type) / "replies.jsonl"
    with open(p, "a") as f:
        f.write(json.dumps(reply.to_dict()) + "\n")
        f.flush()


def load_all_replies(model: str, exp_type: str) -> List[dict]:
    # load every reply dict ever saved for this combo (across all runs). Skips malformed lines
    p = combo_dir(model, exp_type) / "replies.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            log.warning("skipping malformed reply line")
    return out


def finalise(model: str, exp_type: str, metrics: dict, n_new: int) -> dict[str, Path]:
    # write metrics.json (verbatim) and table.csv from the FULL accumulated replies.jsonl
    out = combo_dir(model, exp_type)
    all_replies = load_all_replies(model, exp_type)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fields = ["qid", "position", "cond", "idx", "correct", "n_frames", "n_masked", "latency", "error"]
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_replies:
            meta = r.get("meta", {}) or {}
            w.writerow({
                "qid": r.get("qid"),
                "position": meta.get("position", ""),
                "cond": meta.get("cond", ""),
                "idx": r.get("idx"),
                "correct": r.get("correct"),
                "n_frames": meta.get("n_frames", ""),
                "n_masked": meta.get("n_masked", ""),
                "latency": round(r.get("latency", 0.0) or 0.0, 3),
                "error": r.get("error") or "",
            })

    n_error = sum(1 for r in all_replies if r.get("error"))
    with open(out / "runs.log", "a") as f:
        f.write(f"{datetime.now().isoformat()}  n_new={n_new}  n_total={len(all_replies)}  n_error={n_error}\n")

    log.info(f"finalised {out} (n_new={n_new}, n_total={len(all_replies)}, n_error={n_error})")
    return {"replies": out / "replies.jsonl", "metrics": out / "metrics.json",
            "table": out / "table.csv", "run_dir": out}
