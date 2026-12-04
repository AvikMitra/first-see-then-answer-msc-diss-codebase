# offline re-scoring of saved replies - NO model calls

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.base_model import BaseModel
from src.utils.paths import OUT_DIR
from src.evaluation import summarise_replies
from run_temporal_experiments import (
    _dicts_to_replies, flip_rate, position_effect, by_position,
    ABLATION_EXPS, SWAP_EXPS, SEQUENCE_EXPS, ACTION_EXPS,
)

_ALL_EXP_TYPES = sorted(
    ABLATION_EXPS | SWAP_EXPS | SEQUENCE_EXPS | ACTION_EXPS
    | {"step_query", "frame_ablation", "position_swap_query", "sequence_query"},
    key=len, reverse=True,  # longest first: a more specific suffix wins over a shorter one
)


def _exp_type_of(combo_name: str) -> str:
    # recover the exp_type from a combo dir name like 'qwen_fps0.15_ablation_action'
    for exp in _ALL_EXP_TYPES:
        if combo_name.endswith(exp):
            return exp
    return "step_query"


def _n_classes_for(exp: str) -> int:
    # mirror the runner: Yes/No tasks are 2-way; every MC task here is 4-way (3 distractors +
    return 2 if exp in SEQUENCE_EXPS else 4


def rescore_dicts(dicts: List[dict]) -> tuple[List[dict], int]:
    # return (rescored_dicts, n_unrescorable). Re-parses each reply's text
    out = []
    n_skip = 0
    for d in dicts:
        meta = d.get("meta", {}) or {}
        choices = meta.get("choices")
        correct_idx = meta.get("correct_idx")
        if not choices or correct_idx is None:
            n_skip += 1
            out.append(d)  # leave as-is; can't re-derive without the key
            continue
        label, idx = BaseModel._parse(d.get("text", ""), choices)
        nd = dict(d)
        nd["label"] = label
        nd["idx"] = idx
        nd["correct"] = (idx == correct_idx) if idx >= 0 else None
        out.append(nd)
    return out, n_skip


def rescore_combo(combo: Path, write: bool) -> None:
    replies_path = combo / "replies.jsonl"
    if not replies_path.exists():
        return
    exp = _exp_type_of(combo.name)
    model = combo.name[: -(len(exp) + 1)] if combo.name.endswith(exp) else combo.name

    old = [json.loads(l) for l in replies_path.read_text().splitlines() if l.strip()]
    nc = _n_classes_for(exp)
    old_summary = summarise_replies(old, model=model, exp_type=exp, n_classes=nc)

    new, n_skip = rescore_dicts(old)
    new_summary = summarise_replies(new, model=model, exp_type=exp, n_classes=nc)
    new_replies = _dicts_to_replies(new)
    if exp in ABLATION_EXPS:
        new_summary["ablation"] = flip_rate(new_replies)
    elif exp in SWAP_EXPS:
        new_summary["position_effect"] = position_effect(new_replies)
    else:
        new_summary["by_position"] = by_position(new_replies)

    oa = old_summary["accuracy"]
    na = new_summary["accuracy"]
    flag = " <-- changed" if oa != na else ""
    skip_note = f"  ({n_skip} unrescorable - no stored key)" if n_skip else ""
    print(f"{combo.name:55} old_acc={oa}  ->  rescored_acc={na}"
          f"  scored={new_summary['n_scored']}/{new_summary['n_total']}{flag}{skip_note}")

    if write:
        (combo / "metrics.rescored.json").write_text(json.dumps(new_summary, indent=2))
        with open(combo / "replies.rescored.jsonl", "w") as f:
            for d in new:
                f.write(json.dumps(d) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", default=None, help="single combo dir name; default = all under outputs/eval")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--write", action="store_true", help="write metrics.rescored.json + replies.rescored.jsonl")
    args = ap.parse_args()

    combos = ([args.out_dir / args.combo] if args.combo
              else sorted(p for p in args.out_dir.iterdir() if p.is_dir()))
    if not combos:
        print(f"no combos found under {args.out_dir}")
        return
    print("Re-scoring with the current parser (non-destructive unless --write):\n")
    for c in combos:
        try:
            rescore_combo(c, args.write)
        except Exception as e:
            print(f"{c.name:55} ERROR: {e}")


if __name__ == "__main__":
    main()
