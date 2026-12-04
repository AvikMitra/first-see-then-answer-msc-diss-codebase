#!/usr/bin/env python3
# paired comparison: does the video help, vs answering with no frames?
from __future__ import annotations
import argparse, csv, json, math, re
from collections import defaultdict
from pathlib import Path

# which condition of the video run is the fair match for a no-video (frames-present) call
_MATCH_SUFFIX = {  # exp family -> qid suffix to compare on
    "ablation": "__full", "frame_ablation": "__full", "ablation_action": "__full",
    "swap": "__baseline", "position_swap_query": "__baseline", "position_swap_action": "__baseline",
}
all_exps = ["step_query", "sequence_query", "frame_ablation", "position_swap_query",
            "step_action", "sequence_action", "ablation_action", "position_swap_action"]
SEQUENCE = {"sequence_query", "sequence_action"}
LABEL = {"step_query": "step", "sequence_query": "sequence", "frame_ablation": "ablation",
         "position_swap_query": "pos-swap", "step_action": "step", "sequence_action": "sequence",
         "ablation_action": "ablation", "position_swap_action": "pos-swap"}


def chi2_pvalue(x):
    z = math.sqrt(x / 2); t = 1 / (1 + 0.3275911 * z)
    poly = t*(0.254829592 + t*(-0.284496736 + t*(1.421413741 + t*(-1.453152027 + t*1.061405429))))
    return poly * math.exp(-(z**2))


def mcnemar(a_correct: dict, b_correct: dict):
    # paired test over shared keys. a=video, b=novideo. Returns (n, p, b_only, c_only)
    keys = set(a_correct) & set(b_correct)
    b = sum(1 for k in keys if a_correct[k] and not b_correct[k])   # video right, novideo wrong
    c = sum(1 for k in keys if b_correct[k] and not a_correct[k])   # novideo right, video wrong
    if b + c == 0:
        return len(keys), 1.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return len(keys), round(chi2_pvalue(chi2), 4), b, c


def parse_combo(name):
    exp = next((e for e in sorted(all_exps, key=len, reverse=True) if name.endswith(e)), None)
    nv = "_novideo_" in name or name.endswith("_novideo")
    base = name[: -(len(exp) + 1)] if exp else name
    # fps of this run (None if untagged); needed to disambiguate multiple video dirs
    mfps = re.search(r"_fps([0-9.]+)", base)
    fps = float(mfps.group(1)) if mfps else None
    # identity WITHOUT fps or novideo, so a novideo run can find its video twin(s)
    ident = re.sub(r"_novideo(?=_|$)", "", base)
    ident = re.sub(r"_fps[0-9.]+", "", ident)
    return ident, nv, exp, fps


def load_correct(d: Path, suffix: str | None):
    # qid(base)->bool correctness, deduped, filtered to the matching condition
    fp = d / "replies.jsonl"
    if not fp.exists():
        return {}
    out = {}
    for line in fp.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        qid = r.get("qid", "")
        if suffix:
            if not qid.endswith(suffix):
                continue
            base = qid[: -len(suffix)]
        else:
            base = qid.split("__")[0]
        if not isinstance(r.get("correct"), bool):
            continue
        out[base] = r["correct"]     # last write wins -> dedupe
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures/novideo"))
    args = ap.parse_args()

    combos = defaultdict(lambda: {"video": [], "novideo": []})  # (ident, exp) -> lists of (fps, dir)
    for d in sorted(p for p in args.eval_dir.iterdir() if p.is_dir()):
        ident, nv, exp, fps = parse_combo(d.name)
        if exp is None:
            continue
        combos[(ident, exp)]["novideo" if nv else "video"].append((fps, d))

    rows = []
    for (ident, exp), pair in sorted(combos.items()):
        if not pair["video"] or not pair["novideo"]:
            continue
        def _pick(cands):
            return sorted(cands, key=lambda t: (t[0] is not None, t[0] or 0))[-1][1]
        video_dir = _pick(pair["video"])
        novideo_dir = _pick(pair["novideo"])
        suffix = _MATCH_SUFFIX.get(exp)
        vid = load_correct(video_dir, suffix)
        nov = load_correct(novideo_dir, suffix)
        shared = set(vid) & set(nov)
        if not shared:
            continue
        v_acc = sum(vid[k] for k in shared) / len(shared)
        n_acc = sum(nov[k] for k in shared) / len(shared)
        n, p, b, c = mcnemar(vid, nov)
        model = ("Qwen3-VL-4B" if "Qwen3-VL-4B" in ident else
                 "Qwen2.5-VL-3B" if "Qwen2.5-VL-3B" in ident else
                 "SmolVLM-2B" if "SmolVLM" in ident else
                 "Gemini-3.1-flash-lite" if "gemini-3.1-flash-lite" in ident else
                 "Gemini-2.0-flash" if "gemini-2.0-flash" in ident else
                 "Claude-Sonnet-4.6" if "claude" in ident else ident)
        suite = "timed" if exp.endswith(("query", "ablation")) and "action" not in exp else "action"
        rows.append({
            "model": model, "suite": suite, "task": LABEL.get(exp, exp),
            "n_shared": len(shared), "novideo_acc": round(n_acc, 4), "video_acc": round(v_acc, 4),
            "gain": round(v_acc - n_acc, 4), "mcnemar_p": p,
            "sig": "*" if p < 0.05 else "", "video_only_right": b, "novideo_only_right": c,
        })

    if not rows:
        raise SystemExit("no video+novideo pairs found under " + str(args.eval_dir))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "video_vs_novideo_paired.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    hdr = f"{'model':22} {'suite':6} {'task':9} {'n':>5} {'novid':>6} {'video':>6} {'gain':>7} {'p':>7}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['model']:22} {r['suite']:6} {r['task']:9} {r['n_shared']:>5} "
              f"{r['novideo_acc']:>6.3f} {r['video_acc']:>6.3f} {r['gain']:>+7.3f} "
              f"{r['mcnemar_p']:>7}{r['sig']}")
    print(f"\nwrote {csv_path}")
    print("gain>0 with small p = the video genuinely helps on these items; "
          "gain~0 = the model is answering from priors, not the footage.")


if __name__ == "__main__":
    main()
