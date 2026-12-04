#!/usr/bin/env python3
# mitigation arms scored as LIFT OVER THE NO-VIDEO FLOOR
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_runs import (discover, results_by_qid, paired, stars, scored,  # noqa: E402
                          rows_for, base_condition, save, video_colour, novideo_colour, up_colour,
                          down_colour, flat_colour, dark, grey, models_in)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

arm_order = ["none", "baselinek", "cot", "retrieve", "selfloc"]
arm_labels = {"none": "baseline (all frames)", "baselinek": "uniform-k (count control)",
             "cot": "chain-of-thought", "retrieve": "SigLIP retrieval",
             "selfloc": "self-localisation"}


def cell_key(r):
    return (r["variant"], r["suite"], r["task"], r["mitigation"], r["select_k"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval_clean"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures/mitigation"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = discover(args.eval_dir)
    cells = defaultdict(dict)
    for r in runs:
        cells[cell_key(r)]["novideo" if r["novideo"] else "video"] = r

    rows = []
    for (variant, suite, task, mit, k), pair in sorted(cells.items()):
        v, nv = pair.get("video"), pair.get("novideo")
        if not v or not nv:
            continue
        cond = base_condition.get(v["exp"])
        st = paired(results_by_qid(v["rows"], cond), results_by_qid(nv["rows"], cond))
        if not st:
            continue
        shown = [len((r.get("meta") or {}).get("selected_idx") or [])
                 or (r.get("meta") or {}).get("n_frames_shown")
                 for r in scored(rows_for(v["rows"], cond))]
        shown = [x for x in shown if x]
        errs = [(r.get("meta") or {}).get("loc_abs_err")
                for r in scored(rows_for(v["rows"], cond))]
        errs = [e for e in errs if e is not None]
        degen = sum(1 for r in v["rows"] if (r.get("meta") or {}).get("degenerate"))
        rows.append({
            "variant": variant, "suite": suite, "task": task, "arm": mit,
            "k": k or "", "n_shared": st["n"],
            "novideo_acc": round(st["b_acc"], 4), "video_acc": round(st["a_acc"], 4),
            "lift": round(st["diff"], 4), "ci_lo": round(st["lo"], 4),
            "ci_hi": round(st["hi"], 4), "p": round(st["p"], 4), "sig": stars(st["p"]),
            "frames_shown": round(sum(shown) / len(shown), 1) if shown else "",
            "loc_abs_err": round(sum(errs) / len(errs), 4) if errs else "",
            "loc_within_10pct": (round(sum(1 for e in errs if e <= 0.10) / len(errs), 3)
                                 if errs else ""),
            "degenerate": degen,
        })

    # delta vs the baseline arm in the same cell
    base = {(r["variant"], r["suite"], r["task"]): r["lift"]
            for r in rows if r["arm"] == "none"}
    for r in rows:
        b = base.get((r["variant"], r["suite"], r["task"]))
        r["delta_vs_baseline"] = round(r["lift"] - b, 4) if b is not None else ""

    if not rows:
        print("[mit] no arm has BOTH a video and a no-video run yet; nothing to compare")
        return
    out_csv = args.out_dir / "mitigation_lift.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[mit] wrote {out_csv}  ({len(rows)} arm-cells)")

    variants = [v for v in models_in({(r["variant"], r["suite"], r["task"]): 1 for r in rows})]
    fig, axes = plt.subplots(1, max(len(variants), 1), squeeze=False, sharex=True,
                             figsize=(4.2 * max(len(variants), 1), 4.0))
    lim = max(0.3, max(abs(r["ci_hi"]) for r in rows) * 1.15,
              max(abs(r["ci_lo"]) for r in rows) * 1.15)
    for j, variant in enumerate(variants):
        ax = axes[0][j]
        sel = [r for r in rows if r["variant"] == variant]
        labels, y = [], 0
        for arm in arm_order:
            for r in [x for x in sel if x["arm"] == arm]:
                col = (up_colour if r["lift"] > 0 else down_colour) if r["sig"] else flat_colour
                ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=1.6)
                ax.scatter([r["lift"]], [y], s=46, color=col, zorder=3)
                tag = f" k={r['k']}" if r["k"] else ""
                labels.append(f"{arm_labels.get(arm, arm)}{tag}")
                y += 1
        ax.axvline(0, color=dark, lw=1)
        b = base.get((variant, sel[0]["suite"], sel[0]["task"])) if sel else None
        if b is not None:
            ax.axvline(b, color=grey, ls=(0, (3, 3)), lw=1.2)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if j == 0 else [""] * len(labels), fontsize=8.5)
        ax.set_ylim(len(labels) - 0.4, -0.6); ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.set_title(variant, fontweight="bold", fontsize=10)
        ax.set_xlabel("lift over the no-video floor")
    fig.legend(handles=[Line2D([], [], color=up_colour, marker="o", label="p<0.05"),
                        Line2D([], [], color=flat_colour, marker="o", label="n.s."),
                        Line2D([], [], color=grey, ls=(0, (3, 3)), label="baseline lift")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Mitigation arms: does the video contribute more?",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, args.out_dir / "mitigation_lift.png")


if __name__ == "__main__":
    main()
