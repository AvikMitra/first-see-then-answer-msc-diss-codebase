#!/usr/bin/env python3
# paired McNemar between mitigation arms, with and without video
from __future__ import annotations
import argparse, csv, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_runs import (discover, results_by_qid, paired, stars, scored,  # noqa: E402
                          rows_for, base_condition, save, up_colour, down_colour, flat_colour,
                          dark, grey, model_order)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# (arm, comparator, why). Comparator is matched on frames shown wherever possible.
arm_pairs = [
    ("baselinek", "none", "cost of dropping 24 -> 8 frames"),
    ("retrieve", "baselinek", "SigLIP selection vs uniform, both 8 frames"),
    ("selfloc", "baselinek", "self-localised selection vs uniform, both 8 frames"),
    ("selfloc", "retrieve", "self-localisation vs frozen retrieval, both 8 frames"),
    ("softloc", "none", "naming the window vs not, both 24 frames"),
    ("softloc", "selfloc", "annotating vs filtering, same prediction"),
    ("cot", "none", "describe-then-answer vs direct, both 24 frames"),
]

arm_labels = {"none": "baseline 24f", "baselinek": "uniform 8f", "cot": "chain-of-thought",
             "retrieve": "SigLIP 8f", "selfloc": "self-loc 8f", "softloc": "self-loc hint 24f"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval_clean"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures/mitigation"))
    ap.add_argument("--task", default="step")
    ap.add_argument("--suite", default="action")
    ap.add_argument("--min-coverage", type=float, default=0.85,
                    help="skip an arm whose scored fraction is below this; a truncated "
                         "run produces a plausible-looking accuracy on a biased subset")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = discover(args.eval_dir)
    # (variant, arm) -> {"video": run, "novideo": run}
    cells: dict[tuple, dict] = defaultdict(dict)
    for r in runs:
        if r["suite"] != args.suite or r["task"] != args.task:
            continue
        cells[(r["variant"], r["mitigation"])]["novideo" if r["novideo"] else "video"] = r

    def correct(run):
        return results_by_qid(run["rows"], base_condition.get(run["exp"]))

    def coverage(run):
        n = len(run["rows"])
        return len(scored(run["rows"])) / n if n else 0.0

    variants = sorted({k[0] for k in cells},
                      key=lambda v: model_order.index(v) if v in model_order else 99)
    rows, skipped = [], []
    for variant in variants:
        for arm, comp, why in arm_pairs:
            A, B = cells.get((variant, arm)), cells.get((variant, comp))
            if not A or not B or "video" not in A or "video" not in B:
                continue
            low = [(n, coverage(r)) for n, r in (("A:" + arm, A["video"]),
                                                 ("B:" + comp, B["video"]))
                   if coverage(r) < args.min_coverage]
            if low:
                skipped.append((variant, arm, comp,
                                ", ".join(f"{n} {c:.0%} scored" for n, c in low)))
                continue

            vid = paired(correct(A["video"]), correct(B["video"]))
            if not vid:
                continue
            nov = None
            if "novideo" in A and "novideo" in B:
                nov = paired(correct(A["novideo"]), correct(B["novideo"]))

            rec = {"variant": variant, "arm": arm, "comparator": comp, "reason": why,
                   "n_video": vid["n"],
                   "acc_arm": round(vid["a_acc"], 4), "acc_comp": round(vid["b_acc"], 4),
                   "diff_video": round(vid["diff"], 4),
                   "ci_lo": round(vid["lo"], 4), "ci_hi": round(vid["hi"], 4),
                   "p_video": round(vid["p"], 4), "sig": stars(vid["p"]),
                   "n_better": vid["a_only"], "n_worse": vid["b_only"]}
            if nov:
                rec.update(n_novideo=nov["n"], diff_novideo=round(nov["diff"], 4),
                           p_novideo=round(nov["p"], 4),
                           visual=round(vid["diff"] - nov["diff"], 4))
            else:
                rec.update(n_novideo="", diff_novideo="", p_novideo="", visual="")
            rows.append(rec)

    if not rows:
        print(f"[arm] no comparable arm pairs for suite={args.suite} task={args.task}")
        if skipped:
            for s in skipped:
                print(f"  skipped {s[0]} {s[1]} vs {s[2]}: {s[3]}")
        return

    out_csv = args.out_dir / f"arm_compare_{args.suite}_{args.task}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[arm] wrote {out_csv}  ({len(rows)} comparisons)")

    w_lab = max(len(f"{r['arm']} vs {r['comparator']}") for r in rows)
    for variant in variants:
        sel = [r for r in rows if r["variant"] == variant]
        if not sel:
            continue
        print(f"\n{variant}  ({args.suite} / {args.task})")
        print(f"  {'comparison':{w_lab}}  {'n':>4} {'video':>9} {'p':>8} "
              f"{'no-video':>9} {'visual':>8}")
        for r in sel:
            lab = f"{r['arm']} vs {r['comparator']}"
            nv = f"{r['diff_novideo']:+.4f}" if r["diff_novideo"] != "" else "     -"
            vis = f"{r['visual']:+.4f}" if r["visual"] != "" else "     -"
            print(f"  {lab:{w_lab}}  {r['n_video']:>4} {r['diff_video']:>+9.4f}{r['sig']:<3} "
                  f"{r['p_video']:>7.4f} {nv:>9} {vis:>8}")
            print(f"  {'':{w_lab}}  {r['reason']}")
    if skipped:
        print("\nskipped for low coverage (re-run these before reporting):")
        for s in skipped:
            print(f"  {s[0]}: {s[1]} vs {s[2]} -- {s[3]}")

    fig, axes = plt.subplots(1, len(variants), squeeze=False, sharex=True,
                             figsize=(4.6 * len(variants), 0.45 * len(arm_pairs) + 2.4))
    lim = max(0.12, max(abs(r["ci_hi"]) for r in rows) * 1.15,
              max(abs(r["ci_lo"]) for r in rows) * 1.15)
    for j, variant in enumerate(variants):
        ax = axes[0][j]
        sel = [r for r in rows if r["variant"] == variant]
        labels = []
        for y, r in enumerate(sel):
            col = (up_colour if r["diff_video"] > 0 else down_colour) if r["sig"] else flat_colour
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=1.7, zorder=2)
            ax.scatter([r["diff_video"]], [y], s=52, color=col, zorder=4)
            if r["diff_novideo"] != "":
                ax.scatter([r["diff_novideo"]], [y], s=42, facecolor="white",
                           edgecolor=grey, lw=1.5, zorder=3)
            labels.append(f"{arm_labels.get(r['arm'], r['arm'])}\nvs "
                          f"{arm_labels.get(r['comparator'], r['comparator'])}")
        ax.axvline(0, color=dark, lw=1)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if j == 0 else [""] * len(labels), fontsize=8)
        ax.set_ylim(len(labels) - 0.4, -0.6); ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.set_title(variant, fontweight="bold", fontsize=10)
        ax.set_xlabel("accuracy difference (arm − comparator)")
    fig.legend(handles=[Line2D([], [], color=up_colour, marker="o", ls="", label="with video, p<0.05"),
                        Line2D([], [], color=flat_colour, marker="o", ls="", label="with video, n.s."),
                        Line2D([], [], marker="o", ls="", markerfacecolor="white",
                               markeredgecolor=grey, markeredgewidth=1.5,
                               label="same comparison, no video")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Arm vs matched comparator, paired on shared items",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, args.out_dir / f"arm_compare_{args.suite}_{args.task}.png")


if __name__ == "__main__":
    main()
