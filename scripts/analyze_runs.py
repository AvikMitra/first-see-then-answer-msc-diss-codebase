#!/usr/bin/env python3
# analysis figures for the temporal-grounding test bed
from __future__ import annotations
import argparse, csv, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TIMED  = ["step_query", "sequence_query", "frame_ablation", "position_swap_query"]
ACTION = ["step_action", "sequence_action", "ablation_action", "position_swap_action"]
all_exps = sorted(set(TIMED + ACTION), key=len, reverse=True)
ABLATION = {"frame_ablation", "ablation_action"}
SWAP     = {"position_swap_query", "position_swap_action"}
SEQUENCE = {"sequence_query", "sequence_action"}
suite_of_exp = {**{e: "timed" for e in TIMED}, **{e: "action" for e in ACTION}}

# short task name, shared across suites so the two columns line up
TASK = {"step_query": "step", "step_action": "step",
        "sequence_query": "sequence", "sequence_action": "sequence",
        "frame_ablation": "ablation", "ablation_action": "ablation",
        "position_swap_query": "pos-swap", "position_swap_action": "pos-swap"}
task_order = ["step", "sequence", "ablation", "pos-swap"]
suite_order = ["action", "action-matched", "timed"]
suite_labels = {"action": "action suite\n(uniform sampling)",
               "action-matched": "action suite\n(matched sampling)",
               "timed": "timed suite\n(timestamps present)"}

# the condition of a video run that is comparable to a single no-video call
base_condition = {**{e: "full" for e in ABLATION}, **{e: "baseline" for e in SWAP}}

model_names = {
    "Qwen3-VL-4B-Instruct": "Qwen3-VL-4B",
    "Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B",
    "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
    "SmolVLM-Instruct": "SmolVLM-2B",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
    "gemini-2.0-flash": "Gemini 2.0 Flash",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
}
model_order = ["SmolVLM-2B", "Qwen2.5-VL-3B", "Qwen3-VL-4B",
                 "Gemini 3.1 Flash Lite", "Claude Sonnet 4.6"]

dark, grey, gridline = "#1b2733", "#6b7785", "#dde3e8"
video_colour, novideo_colour = "#2f6f8f", "#c9a227"
up_colour, down_colour, flat_colour = "#3f7d54", "#b3452e", "#9aa5b1"
model_colours = {"SmolVLM-2B": "#8a6fae", "Qwen2.5-VL-3B": "#7fa8b8",
           "Qwen3-VL-4B": "#2f6f8f", "Gemini 3.1 Flash Lite": "#c0552b",
           "Claude Sonnet 4.6": "#4a8c5a"}
arm_colours = {"action": "#c9a227", "action-matched": "#8a6fae", "timed": "#2f6f8f"}
arm_markers = {"action": "s", "action-matched": "D", "timed": "o"}
arm_short = {"action": "act", "action-matched": "mat", "timed": "tim"}
condition_colours = {"full": "#2f6f8f", "masked_step": "#c0552b", "masked_window": "#9aa5b1",
          "baseline": "#2f6f8f", "swapped": "#c0552b"}
header_bg, header_fg, row_shade = "#13505b", "#ffffff", "#eef3f4"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8d99a6", "axes.labelcolor": dark, "text.color": dark,
    "xtick.color": grey, "ytick.color": grey,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.grid": True, "grid.color": gridline, "grid.linewidth": 0.7,
    "legend.frameon": False,
})


def model_colour(v):
    return model_colours.get(v, "#6b7785")


def parse_combo(name: str) -> Optional[dict]:
    # outputs/eval dir name -> structured identity. None if not recognised
    exp = next((e for e in all_exps if name.endswith(e)), None)
    if exp is None:
        return None
    rest = name[: -(len(exp) + 1)]

    novideo = bool(re.search(r"_novideo(?=_|$)", rest))
    rest = re.sub(r"_novideo(?=_|$)", "", rest)

    matched = bool(re.search(r"_matched(?=_|$)", rest))
    rest = re.sub(r"_matched(?=_|$)", "", rest)

    m = re.search(r"_mit-([a-z]+)(?:-k(\d+))?", rest)
    mitigation, select_k = (m.group(1), int(m.group(2)) if m.group(2) else None) if m else ("none", None)
    rest = re.sub(r"_mit-[a-z]+(?:-k\d+)?", "", rest)

    m = re.search(r"_fps([0-9.]+)", rest)
    fps = float(m.group(1)) if m else None
    rest = re.sub(r"_fps[0-9.]+", "", rest)

    m = re.search(r"_(cuda|cpu|mps|mac)$", rest)
    device = m.group(1) if m else None
    rest = re.sub(r"_(cuda|cpu|mps|mac)$", "", rest)

    family, _, raw_variant = rest.partition("_")
    variant = model_names.get(raw_variant, raw_variant or family)
    suite = suite_of_exp[exp]
    if matched and suite == "action":
        suite = "action-matched"
    return {"family": family, "variant": variant, "device": device, "fps": fps,
            "novideo": novideo, "matched": matched, "mitigation": mitigation,
            "select_k": select_k, "exp": exp, "suite": suite,
            "task": TASK[exp], "combo": name}


def load_replies(d: Path) -> list[dict]:
    # deduped by qid (last write wins), malformed lines skipped
    fp = d / "replies.jsonl"
    if not fp.exists():
        return []
    seen: dict[str, dict] = {}
    for line in fp.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "qid" in r:
            seen[r["qid"]] = r
    return list(seen.values())


def discover(eval_dir: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        info = parse_combo(d.name)
        if info is None:
            continue
        rows = load_replies(d)
        if not rows:
            continue
        info["dir"] = d
        info["rows"] = rows
        runs.append(info)
    return runs


def scored(rows):
    return [r for r in rows if isinstance(r.get("correct"), bool)]


def rows_for(rows, cond: Optional[str]):
    if cond is None:
        return rows
    return [r for r in rows if (r.get("meta") or {}).get("cond") == cond]


def acc(rows) -> Optional[float]:
    s = scored(rows)
    return sum(r["correct"] for r in s) / len(s) if s else None


def strip_suffix(q: str) -> str:
    return q.rsplit("__", 1)[0] if "__" in q else q


def results_by_qid(rows, cond=None) -> dict[str, bool]:
    return {strip_suffix(r["qid"]): r["correct"] for r in scored(rows_for(rows, cond))}


def chance_level(rows) -> float:
    ns = [len((r.get("meta") or {}).get("choices") or []) for r in rows]
    ns = [n for n in ns if n]
    return 1.0 / (Counter(ns).most_common(1)[0][0]) if ns else 0.25


def chi2_pvalue(x: float) -> float:
    z = math.sqrt(x / 2); t = 1 / (1 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
                t * (-1.453152027 + t * 1.061405429))))
    return poly * math.exp(-(z ** 2))


def paired(a: dict[str, bool], b: dict[str, bool]) -> Optional[dict]:
    # A vs B on shared items. diff = acc(A) - acc(B), with McNemar p and CI
    keys = set(a) & set(b)
    n = len(keys)
    if n == 0:
        return None
    b_only = sum(1 for k in keys if a[k] and not b[k])   # A right, B wrong
    c_only = sum(1 for k in keys if b[k] and not a[k])
    a_acc = sum(a[k] for k in keys) / n
    b_acc = sum(b[k] for k in keys) / n
    diff = a_acc - b_acc
    if b_only + c_only == 0:
        p, half = 1.0, 0.0
    else:
        chi2 = (abs(b_only - c_only) - 1) ** 2 / (b_only + c_only)
        p = chi2_pvalue(chi2)
        var = (b_only + c_only - (b_only - c_only) ** 2 / n) / (n ** 2)
        half = 1.96 * math.sqrt(max(var, 0.0))
    return {"n": n, "a_acc": a_acc, "b_acc": b_acc, "diff": diff,
            "p": p, "sig": p < 0.05, "lo": diff - half, "hi": diff + half,
            "a_only": b_only, "b_only": c_only}


def stars(p: Optional[float]) -> str:
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "n/a"
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def group_by_cell(runs) -> dict:
    # (variant, suite, task) -> {'video': run|None, 'novideo': run|None}
    cells: dict[tuple, dict] = defaultdict(lambda: {"video": None, "novideo": None,
                                                    "video_all": []})
    for r in runs:
        key = (r["variant"], r["suite"], r["task"])
        slot = "novideo" if r["novideo"] else "video"
        if slot == "video":
            cells[key]["video_all"].append(r)
            cur = cells[key]["video"]
            if cur is None or (r["fps"] or 0) > (cur["fps"] or 0):
                cells[key]["video"] = r
        else:
            cells[key]["novideo"] = r
    return cells


def suites_with_task(cells, task: Optional[str] = None) -> list[str]:
    present = {k[1] for k in cells if task is None or k[2] == task}
    return [x for x in suite_order if x in present]


def models_in(cells) -> list[str]:
    vs = {k[0] for k in cells}
    known = [v for v in model_order if v in vs]
    return known + sorted(vs - set(known))


def compute_gains(cells) -> list[dict]:
    # the central quantity: video accuracy minus no-video accuracy, paired
    out = []
    for (variant, suite, task), pair in cells.items():
        v, nv = pair["video"], pair["novideo"]
        if not v or not nv:
            continue
        cond = base_condition.get(v["exp"])
        a = results_by_qid(v["rows"], cond)
        b = results_by_qid(nv["rows"], cond if nv["exp"] in base_condition else None)
        if not b:
            b = results_by_qid(nv["rows"], None)
        st = paired(a, b)
        if not st:
            continue
        out.append({"variant": variant, "suite": suite, "task": task,
                    "n_shared": st["n"], "novideo_acc": round(st["b_acc"], 4),
                    "video_acc": round(st["a_acc"], 4), "gain": round(st["diff"], 4),
                    "ci_lo": round(st["lo"], 4), "ci_hi": round(st["hi"], 4),
                    "mcnemar_p": round(st["p"], 4), "sig": stars(st["p"]),
                    "chance": round(chance_level(v["rows"]), 3),
                    "fps": v["fps"], "video_combo": v["combo"], "novideo_combo": nv["combo"]})
    order = {t: i for i, t in enumerate(task_order)}
    out.sort(key=lambda r: (model_order.index(r["variant"])
                            if r["variant"] in model_order else 99,
                            r["suite"], order.get(r["task"], 9)))
    return out


def save(fig, png: Path):
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[analyze] wrote {png}")


def save_csv(rows: list[dict], path: Path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[analyze] wrote {path}")


def save_table(headers, body, png, title, col_w=None):
    nrow = len(body) + 1
    fig_h = max(1.6, 0.32 * nrow + 0.9)
    fig_w = sum(col_w) if col_w else max(8, 1.5 * len(headers))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off"); ax.grid(False)
    tb = ax.table(cellText=body, colLabels=headers, cellLoc="center", loc="upper center",
                  colWidths=[w / fig_w for w in col_w] if col_w else None)
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.32)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#c8d2da"); cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor(header_bg); cell.set_text_props(color=header_fg, weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor(row_shade)
    ax.set_title(title, fontweight="bold", pad=14, loc="left")
    save(fig, png)


def plot_inventory(runs, out: Path):
    rows = []
    for r in sorted(runs, key=lambda r: (r["variant"], r["suite"], r["task"], r["novideo"])):
        s = scored(r["rows"])
        vids = {q.split("_")[1] for q in (x.get("qid", "") for x in r["rows"]) if "_" in q}
        rows.append({
            "variant": r["variant"], "condition": "no-video" if r["novideo"] else "video",
            "suite": r["suite"], "task": r["task"],
            "fps": r["fps"] if r["fps"] is not None else "",
            "n_videos": len(vids), "n_rows": len(r["rows"]), "n_scored": len(s),
            "n_unparsed": sum(1 for x in r["rows"]
                              if not x.get("error") and not isinstance(x.get("correct"), bool)),
            "n_error": sum(1 for x in r["rows"] if x.get("error")),
            "accuracy": round(acc(r["rows"]), 4) if s else "",
            "combo": r["combo"],
        })
    save_csv(rows, out / "00_run_inventory.csv")
    body = [[r["variant"], r["condition"], r["suite"], r["task"], str(r["fps"]),
             str(r["n_videos"]), str(r["n_scored"]), str(r["n_unparsed"]),
             str(r["accuracy"])] for r in rows]
    save_table(["variant", "condition", "suite", "task", "fps",
               "#videos", "#scored", "#unparsed", "acc"],
              body, out / "00_run_inventory.png", "Runs discovered (condition is explicit)",
              col_w=[2.3, 1.1, 0.8, 0.9, 0.6, 0.8, 0.9, 1.0, 0.7])


def plot_floor_and_gain(gains, out: Path):
    # dumbbell: where the score starts (no frames) and where it ends (frames)
    if not gains:
        return
    variants = [v for v in model_order if any(g["variant"] == v for g in gains)]
    suites = [x for x in suite_order if any(g["suite"] == x for g in gains)]
    fig, axes = plt.subplots(len(variants), len(suites), squeeze=False,
                             figsize=(5.2 * len(suites), 2.2 * len(variants)),
                             sharex=True)
    for i, variant in enumerate(variants):
        for j, suite in enumerate(suites):
            ax = axes[i][j]
            sel = {g["task"]: g for g in gains
                   if g["variant"] == variant and g["suite"] == suite}
            tasks = [t for t in task_order if t in sel]
            ys = range(len(tasks))
            for y, t in zip(ys, tasks):
                g = sel[t]
                col = (up_colour if g["gain"] > 0 else down_colour) if g["sig"] else flat_colour
                ax.plot([g["novideo_acc"], g["video_acc"]], [y, y], color=col, lw=3,
                        solid_capstyle="round", zorder=2)
                ax.scatter([g["novideo_acc"]], [y], s=52, facecolor="white",
                           edgecolor=novideo_colour, lw=1.8, zorder=3)
                ax.scatter([g["video_acc"]], [y], s=52, color=video_colour, zorder=3)
                ax.plot([g["chance"], g["chance"]], [y - .3, y + .3],
                        color=grey, lw=1, ls=(0, (2, 2)), zorder=1)
                ax.text(1.02, y, f"{g['gain']:+.3f}{g['sig']}", va="center", fontsize=8.5,
                        color=col, fontweight="bold" if g["sig"] else "normal")
                ax.text(0.015, y, f"n={g['n_shared']}", va="center", ha="left",
                        fontsize=7, color=grey)
            ax.set_yticks(list(ys)); ax.set_yticklabels(tasks)
            ax.set_ylim(len(tasks) - 0.4, -0.6); ax.set_xlim(0, 1)
            ax.grid(axis="y", visible=False)
            if i == 0:
                ax.set_title(suite_labels.get(suite, suite), fontweight="bold", fontsize=10)
            if j == 0:
                ax.set_ylabel(variant, fontweight="bold", fontsize=9.5)
            if i == len(variants) - 1:
                ax.set_xlabel("accuracy")
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor="white",
                      markeredgecolor=novideo_colour, markeredgewidth=1.8, markersize=8,
                      label="no video (prior floor)"),
               Line2D([], [], marker="o", ls="", color=video_colour, markersize=8,
                      label="with video"),
               Line2D([], [], color=grey, ls=(0, (2, 2)), label="chance"),
               Line2D([], [], color=up_colour, lw=3, label="gain, p<0.05"),
               Line2D([], [], color=flat_colour, lw=3, label="gain, n.s.")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Accuracy without frames vs with frames (paired on shared items)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "01_floor_and_gain.png")


def plot_gain_forest(gains, out: Path):
    # the contribution of the video, with a McNemar-based 95% interval
    if not gains:
        return
    variants = [v for v in model_order if any(g["variant"] == v for g in gains)]
    fig, axes = plt.subplots(1, len(variants), squeeze=False, sharex=True,
                             figsize=(3.6 * len(variants), 3.6))
    lim = max(0.36, max(abs(g["ci_hi"]) for g in gains) * 1.12,
              max(abs(g["ci_lo"]) for g in gains) * 1.12)
    for j, variant in enumerate(variants):
        ax = axes[0][j]
        sel = [g for g in gains if g["variant"] == variant]
        labels, y = [], 0
        for suite in suite_order:
            for t in task_order:
                g = next((x for x in sel if x["suite"] == suite and x["task"] == t), None)
                if not g:
                    continue
                col = (up_colour if g["gain"] > 0 else down_colour) if g["sig"] else flat_colour
                ax.plot([g["ci_lo"], g["ci_hi"]], [y, y], color=col, lw=1.6, zorder=2)
                ax.scatter([g["gain"]], [y], s=44, color=col, zorder=3,
                           marker=arm_markers.get(suite, "s"))
                labels.append(f"{arm_short.get(suite, suite[:3])} · {t}")
                y += 1
        ax.axvline(0, color=dark, lw=1)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if j == 0 else [""] * len(labels), fontsize=8.5)
        ax.set_ylim(len(labels) - 0.4, -0.6); ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.set_title(variant, fontweight="bold", fontsize=10)
        ax.set_xlabel("gain from video (accuracy)")
    handles = [Line2D([], [], marker="s", ls="", color=flat_colour, label="action suite"),
               Line2D([], [], marker="D", ls="", color=flat_colour, label="action, matched sampling"),
               Line2D([], [], marker="o", ls="", color=flat_colour, label="timed suite"),
               Line2D([], [], marker="o", ls="", color=up_colour, label="p<0.05"),
               Line2D([], [], marker="o", ls="", color=flat_colour, label="n.s.")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Contribution of the video, with 95% paired interval",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out / "02_video_gain_forest.png")


def ablation_result(run) -> Optional[dict]:
    # full vs masked_step, all pairs and pairs where masking removed >=1 frame
    rows = run["rows"]
    full = results_by_qid(rows, "full")
    step = results_by_qid(rows, "masked_step")
    win = results_by_qid(rows, "masked_window")
    if not full or not step:
        return None
    eff_keys = {strip_suffix(r["qid"]) for r in rows_for(rows, "masked_step")
                if (r.get("meta") or {}).get("masked_range_s") is not None}
    a = paired(full, step)
    e = paired({k: v for k, v in full.items() if k in eff_keys},
               {k: v for k, v in step.items() if k in eff_keys})
    w = paired(full, win) if win else None
    both = set(full) & set(step)
    return {"all": a, "eff": e, "window": w,
            "coverage": (len(eff_keys & both) / len(both)) if both else None,
            "full_acc": acc(rows_for(rows, "full")),
            "step_acc": acc(rows_for(rows, "masked_step")),
            "window_acc": acc(rows_for(rows, "masked_window")) if win else None}


def plot_timestamp_effect(cells, out: Path):
    # the Chapter 4/5 headline: how much the ablation drop depends on timestamps
    variants = [v for v in models_in(cells)
                if any(k[0] == v and k[2] == "ablation" for k in cells)]
    if not variants:
        return
    suites = suites_with_task(cells, "ablation")
    rows, stats = [], {}
    for variant in variants:
        for suite in suites:
            pair = cells.get((variant, suite, "ablation"))
            run = pair["video"] if pair else None
            st = ablation_result(run) if run else None
            if not st or not st["all"]:
                continue
            stats[(variant, suite)] = st
            rows.append({"variant": variant, "suite": suite,
                         "n_pairs": st["all"]["n"], "full_acc": round(st["full_acc"], 4),
                         "masked_step_acc": round(st["step_acc"], 4),
                         "drop": round(st["all"]["diff"], 4),
                         "ci_lo": round(st["all"]["lo"], 4), "ci_hi": round(st["all"]["hi"], 4),
                         "mcnemar_p": round(st["all"]["p"], 4), "sig": stars(st["all"]["p"]),
                         "coverage": round(st["coverage"], 4),
                         "eff_drop": round(st["eff"]["diff"], 4) if st["eff"] else "",
                         "eff_n": st["eff"]["n"] if st["eff"] else ""})
    if not stats:
        return
    top = max(st["all"]["hi"] for st in stats.values())
    fig, ax = plt.subplots(figsize=(2.4 * len(variants) * len(suites) / 2 + 2.6, 4.6))
    w = 0.8 / len(suites)
    for i, variant in enumerate(variants):
        for k, suite in enumerate(suites):
            st = stats.get((variant, suite))
            if not st:
                continue
            d, p = st["all"]["diff"], st["all"]["p"]
            x = i + (k - (len(suites) - 1) / 2) * w
            ax.bar(x, d, width=w * 0.88, color=arm_colours.get(suite, grey),
                   edgecolor="white", zorder=3)
            ax.plot([x, x], [st["all"]["lo"], st["all"]["hi"]], color=dark, lw=1.3, zorder=4)
            ax.text(x, st["all"]["hi"] + top * 0.035, f"{d:+.3f}{stars(p)}", ha="center",
                    fontsize=9, fontweight="bold", zorder=5)
            ax.text(x, -top * 0.045, f"n={st['all']['n']}", ha="center", va="top",
                    fontsize=7.5, color=grey)
        t = stats.get((variant, "timed"))
        parts = []
        for arm, tag in (("action", ""), ("action-matched", "m")):
            a = stats.get((variant, arm))
            if a and t and a["all"]["diff"] > 0:
                parts.append(f"x{t['all']['diff'] / a['all']['diff']:.1f}{tag}")
        if parts:
            ax.text(i, top * 1.16, "  ".join(parts), ha="center", fontsize=11,
                    color=dark, fontweight="bold")
    ax.axhline(0, color=dark, lw=1)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, fontsize=9.5)
    ax.tick_params(axis="x", pad=18)
    ax.set_ylim(-top * 0.14, top * 1.26)
    ax.set_ylabel("accuracy drop when the answer step is masked")
    ax.set_title("Frame ablation depends on timestamps far more than on the frames",
                 fontweight="bold", loc="left", pad=12)
    ax.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(color=arm_colours[x],
                              label=suite_labels.get(x, x).replace("\n", " "))
                        for x in suites],
               loc="lower center", ncol=len(suites), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, out / "03_timestamp_leak.png")
    save_csv(rows, out / "03_timestamp_leak.csv")


def plot_ablation_dose(cells, out: Path):
    # fairness check for figure 03
    variants = [v for v in models_in(cells)
                if any(k[0] == v and k[2] == "ablation" for k in cells)]
    if not variants:
        return
    suites = suites_with_task(cells, "ablation")
    dose, matched, rows = {}, {}, []
    for variant in variants:
        for suite in suites:
            pair = cells.get((variant, suite, "ablation"))
            run = pair["video"] if pair else None
            if not run:
                continue
            full = {strip_suffix(r["qid"]): ((r.get("meta") or {}).get("n_frames"), r["correct"])
                    for r in scored(rows_for(run["rows"], "full"))}
            step = {strip_suffix(r["qid"]): ((r.get("meta") or {}).get("n_frames"), r["correct"])
                    for r in scored(rows_for(run["rows"], "masked_step"))}
            keys = [k for k in set(full) & set(step)
                    if full[k][0] and step[k][0] is not None]
            if not keys:
                continue
            fr = [(full[k][0] - step[k][0]) / full[k][0] for k in keys]
            dose[(variant, suite)] = (sum(fr) / len(fr),
                                      sum(full[k][0] for k in keys) / len(keys))
            sub = ([k for k in keys if full[k][0] - step[k][0] >= 3]
                   if suite == "action" else keys)
            st = paired({k: full[k][1] for k in sub}, {k: step[k][1] for k in sub})
            if st:
                matched[(variant, suite)] = st
                rows.append({"variant": variant, "suite": suite,
                             "frames_shown": round(dose[(variant, suite)][1], 1),
                             "share_removed": round(dose[(variant, suite)][0], 4),
                             "matched_n": st["n"], "matched_drop": round(st["diff"], 4),
                             "matched_p": round(st["p"], 4), "matched_sig": stars(st["p"])})
    if not dose:
        return
    fig, axes = plt.subplots(1, 2, figsize=(2.4 * len(variants) * len(suites) / 2 + 6.0, 4.3))
    w = 0.8 / len(suites)
    ax = axes[0]
    for i, variant in enumerate(variants):
        for k, suite in enumerate(suites):
            if (variant, suite) not in dose:
                continue
            share, nf = dose[(variant, suite)]
            x = i + (k - (len(suites) - 1) / 2) * w
            ax.bar(x, share, width=w * 0.88, color=arm_colours.get(suite, grey),
                   edgecolor="white", zorder=3)
            ax.text(x, share + 0.006, f"{share*100:.1f}%", ha="center", fontsize=8.5,
                    fontweight="bold")
            ax.text(x, 0.006, f"{nf:.0f} frames", ha="center", fontsize=7, color="white",
                    zorder=5)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, fontsize=8.5, rotation=12, ha="right")
    ax.set_ylabel("share of the visual input the mask removes")
    ax.set_title("Dose actually applied", fontweight="bold", fontsize=10)
    ax.grid(axis="x", visible=False)

    ax2 = axes[1]
    for i, variant in enumerate(variants):
        for k, suite in enumerate(suites):
            st = matched.get((variant, suite))
            if not st:
                continue
            x = i + (k - (len(suites) - 1) / 2) * w
            ax2.bar(x, st["diff"], width=w * 0.88, color=arm_colours.get(suite, grey),
                    edgecolor="white", zorder=3)
            ax2.plot([x, x], [st["lo"], st["hi"]], color=dark, lw=1.2, zorder=4)
            ax2.text(x, st["hi"] + 0.008, f"{st['diff']:+.3f}{stars(st['p'])}", ha="center",
                     fontsize=8.5, fontweight="bold")
            ax2.text(x, -0.022, f"n={st['n']}", ha="center", va="top", fontsize=7, color=grey)
        a, t = matched.get((variant, "action")), matched.get((variant, "timed"))
        if a and t and a["diff"] > 0:
            ax2.text(i, ax2.get_ylim()[1] * 0.9, f"x{t['diff']/a['diff']:.1f}", ha="center",
                     fontsize=10, fontweight="bold")
    ax2.axhline(0, color=dark, lw=1)
    ax2.set_xticks(range(len(variants)))
    ax2.set_xticklabels(variants, fontsize=8.5, rotation=12, ha="right")
    ax2.tick_params(axis="x", pad=14)
    ax2.set_ylabel("ablation drop, action restricted to >=3 frames removed")
    ax2.set_title("Drop at comparable dose (post-hoc subset)", fontweight="bold", fontsize=10)
    ax2.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(color=arm_colours[x],
                              label=suite_labels.get(x, x).replace("\n", " "))
                        for x in suites],
               loc="lower center", ncol=len(suites), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("The two suites do not remove the same amount of video",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "03b_ablation_dose.png")
    save_csv(rows, out / "03b_ablation_dose.csv")


def plot_ablation(cells, out: Path):
    # levels behind the drop, including the same-size control window
    suites = suites_with_task(cells, "ablation")
    variants = [v for v in models_in(cells)
                if any(k[0] == v and k[2] == "ablation" for k in cells)]
    if not variants or not suites:
        return
    fig, axes = plt.subplots(1, len(suites), squeeze=False, sharey=True,
                             figsize=(2.0 * len(variants) * len(suites) / 2 + 3.0, 4.2))
    conds = [("full", "all frames"), ("masked_step", "− answer step"),
             ("masked_window", "− control window")]
    for j, suite in enumerate(suites):
        ax = axes[0][j]
        w = 0.26
        for i, variant in enumerate(variants):
            pair = cells.get((variant, suite, "ablation"))
            run = pair["video"] if pair else None
            if not run:
                continue
            st = ablation_result(run)
            ch = chance_level(run["rows"])
            for k, (c, _) in enumerate(conds):
                a = acc(rows_for(run["rows"], c))
                if a is None:
                    continue
                ax.bar(i + (k - 1) * w, a, width=w * 0.9, color=condition_colours[c],
                       edgecolor="white", zorder=3)
            if st and st["all"]:
                topbar = max(a for a in (acc(rows_for(run["rows"], c)) for c, _ in conds)
                             if a is not None)
                ax.text(i, topbar + 0.035,
                        f"{st['all']['diff']:+.3f}{stars(st['all']['p'])}",
                        ha="center", fontsize=8.5, fontweight="bold", color=dark)
                ax.text(i, topbar + 0.005, fmt_p(st["all"]["p"]), ha="center",
                        fontsize=7, color=grey)
            ax.plot([i - 0.45, i + 0.45], [ch, ch], color=grey, ls=(0, (3, 3)), lw=1.1,
                    zorder=4)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants, fontsize=8.5, rotation=12, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(suite_labels.get(suite, suite), fontweight="bold", fontsize=10)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("accuracy")
    fig.legend(handles=[Patch(color=condition_colours[c], label=lab) for c, lab in conds] +
                       [Line2D([], [], color=grey, ls=(0, (3, 3)), label="chance")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Frame ablation: which frames the answer depended on",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "04_ablation_conditions.png")


def plot_by_position(cells, out: Path):
    # the position probe, run twice: with frames and with none
    buckets = ["early", "middle", "late"]
    rows = []
    panels = []
    for suite in suites_with_task(cells, "ablation"):
        for variant in models_in(cells):
            pair = cells.get((variant, suite, "ablation"))
            if not pair or not pair["video"] or not pair["novideo"]:
                continue
            v, nv = pair["video"], pair["novideo"]
            vpos = {strip_suffix(r["qid"]): ((r.get("meta") or {}).get("position"), r["correct"])
                    for r in scored(rows_for(v["rows"], "full"))}
            npos = {strip_suffix(r["qid"]): r["correct"]
                    for r in scored(rows_for(nv["rows"], "full"))}
            shared = set(vpos) & set(npos)
            if not shared:
                continue
            curve = {}
            for b in buckets:
                ks = [k for k in shared if vpos[k][0] == b]
                if not ks:
                    continue
                curve[b] = (sum(vpos[k][1] for k in ks) / len(ks),
                            sum(npos[k] for k in ks) / len(ks), len(ks))
            if len(curve) < 2:
                continue
            panels.append((suite, variant, curve, chance_level(v["rows"])))
            if "early" in curve and "middle" in curve:
                dv = curve["early"][0] - curve["middle"][0]
                dn = curve["early"][1] - curve["middle"][1]
                rows.append({"variant": variant, "suite": suite,
                             **{f"{b}_{c}": round(curve[b][i], 4)
                                for b in curve for i, c in enumerate(("video", "novideo"))},
                             "dip_video": round(dv, 4), "dip_novideo": round(dn, 4),
                             "visual_component": round(dv - dn, 4)})
    if not panels:
        return
    suites_present = [x for x in suite_order if any(p[0] == x for p in panels)]
    ncol = max(len([p for p in panels if p[0] == s]) for s in suites_present)
    fig, axes = plt.subplots(len(suites_present), ncol, squeeze=False,
                             figsize=(3.3 * ncol, 3.1 * len(suites_present)),
                             sharey=True)
    for i, suite in enumerate(suites_present):
        sel = [p for p in panels if p[0] == suite]
        for j in range(ncol):
            ax = axes[i][j]
            if j >= len(sel):
                ax.axis("off"); continue
            _, variant, curve, ch = sel[j]
            bs = [b for b in buckets if b in curve]
            xs = range(len(bs))
            ax.plot(xs, [curve[b][0] for b in bs], marker="o", color=video_colour, lw=2,
                    label="with video", zorder=3)
            ax.plot(xs, [curve[b][1] for b in bs], marker="o", color=novideo_colour, lw=2,
                    ls="--", label="no video", zorder=3)
            ax.axhline(ch, color=grey, ls=(0, (3, 3)), lw=1)
            for x, b in zip(xs, bs):
                ax.text(x, 0.045, f"n={curve[b][2]}", ha="center", fontsize=7, color=grey)
            if "early" in curve and "middle" in curve:
                dv = curve["early"][0] - curve["middle"][0]
                dn = curve["early"][1] - curve["middle"][1]
                ax.text(0.5, 0.97, f"dip {dv:+.3f} vs {dn:+.3f}  →  visual {dv-dn:+.3f}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8,
                        color=dark)
            ax.set_xticks(list(xs)); ax.set_xticklabels(bs)
            ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
            ax.set_title(f"{variant} · {suite}", fontsize=9.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel("accuracy")
            if i == len(suites_present) - 1:
                ax.set_xlabel("position of the answer step")
    fig.legend(handles=[Line2D([], [], color=video_colour, marker="o", lw=2, label="with video"),
                        Line2D([], [], color=novideo_colour, marker="o", lw=2, ls="--",
                               label="no video"),
                        Line2D([], [], color=grey, ls=(0, (3, 3)), label="chance")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Accuracy by position: a visual effect must be present with video "
                 "and flat without it", fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "05_position.png")
    save_csv(rows, out / "05_position.csv")


def plot_answer_bias(cells, out: Path):
    # Emitted-answer mix against the ground-truth balance, for the binary task
    entries = []
    for suite in suites_with_task(cells, "sequence"):
        for variant in models_in(cells):
            pair = cells.get((variant, suite, "sequence"))
            if not pair:
                continue
            for slot, lab in (("video", "video"), ("novideo", "no video")):
                run = pair[slot]
                if not run:
                    continue
                rows = run["rows"]
                n = len(rows)
                yes = sum(1 for r in rows if r.get("idx") == 0)
                no = sum(1 for r in rows if r.get("idx") == 1)
                unk = n - yes - no
                gt = [(r.get("meta") or {}).get("correct_idx") for r in rows]
                gt_yes = sum(1 for g in gt if g == 0) / max(1, sum(1 for g in gt if g in (0, 1)))
                entries.append((f"{variant}\n{suite} · {lab}", yes / n, no / n, unk / n,
                                gt_yes, acc(rows), n))
    if not entries:
        return
    fig, ax = plt.subplots(figsize=(9, 0.46 * len(entries) + 1.8))
    ys = range(len(entries))
    for y, (_, py, pn, pu, gt, a, n) in zip(ys, entries):
        ax.barh(y, py, color="#2f6f8f", zorder=3)
        ax.barh(y, pn, left=py, color="#c0552b", zorder=3)
        ax.barh(y, pu, left=py + pn, color="#9aa5b1", zorder=3)
        ax.plot([gt, gt], [y - .42, y + .42], color=dark, lw=2, zorder=5)
        ax.text(1.02, y, f"acc {a:.3f}  n={n}" if a is not None else f"n={n}",
                va="center", fontsize=8)
    ax.set_yticks(list(ys)); ax.set_yticklabels([e[0] for e in entries], fontsize=8)
    ax.set_xlim(0, 1); ax.set_xlabel("share of emitted answers")
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("Sequence yes/no: what the model actually says",
                 fontweight="bold", loc="left")
    ax.legend(handles=[Patch(color="#2f6f8f", label="answered Yes"),
                       Patch(color="#c0552b", label="answered No"),
                       Patch(color="#9aa5b1", label="unparsed"),
                       Line2D([], [], color=dark, lw=2, label="ground-truth Yes rate")],
              loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.28 / (0.46 * len(entries) / 3)))
    fig.tight_layout()
    save(fig, out / "06_answer_bias.png")


def plot_position_swap(cells, out: Path):
    variants = [v for v in models_in(cells)
                if any(k[0] == v and k[2] == "pos-swap" for k in cells)]
    if not variants:
        return
    suites = suites_with_task(cells, "pos-swap")
    fig, axes = plt.subplots(1, len(suites), squeeze=False, sharey=True,
                             figsize=(2.0 * len(variants) * len(suites) / 2 + 3.0, 4.0))
    rows = []
    for j, suite in enumerate(suites):
        ax = axes[0][j]
        w = 0.34
        for i, variant in enumerate(variants):
            pair = cells.get((variant, suite, "pos-swap"))
            run = pair["video"] if pair else None
            if not run:
                continue
            base = results_by_qid(run["rows"], "baseline")
            swap = results_by_qid(run["rows"], "swapped")
            st = paired(base, swap)
            if not st:
                continue
            ch = chance_level(run["rows"])
            ax.bar(i - w / 2, st["a_acc"], width=w * 0.9, color=condition_colours["baseline"],
                   edgecolor="white", zorder=3)
            ax.bar(i + w / 2, st["b_acc"], width=w * 0.9, color=condition_colours["swapped"],
                   edgecolor="white", zorder=3)
            ax.text(i, max(st["a_acc"], st["b_acc"]) + 0.03,
                    f"{st['diff']:+.3f}{stars(st['p'])}", ha="center", fontsize=8.5)
            ax.plot([i - 0.45, i + 0.45], [ch, ch], color=grey, ls=(0, (3, 3)), lw=1.1)
            rows.append({"variant": variant, "suite": suite, "n_pairs": st["n"],
                         "true_order_acc": round(st["a_acc"], 4),
                         "swapped_acc": round(st["b_acc"], 4),
                         "drop": round(st["diff"], 4), "mcnemar_p": round(st["p"], 4)})
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants, fontsize=8.5, rotation=12, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(suite_labels.get(suite, suite), fontweight="bold", fontsize=10)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("accuracy")
    fig.legend(handles=[Patch(color=condition_colours["baseline"], label="frames in true order"),
                        Patch(color=condition_colours["swapped"], label="answer step relocated to middle"),
                        Line2D([], [], color=grey, ls=(0, (3, 3)), label="chance")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Position swap: does presentation order matter?", fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "07_position_swap.png")
    save_csv(rows, out / "07_position_swap.csv")


def plot_nota_split(cells, out: Path):
    # relational items vs those whose true answer is 'None of the above', plus how often each
    NOTA = "none of the above"
    entries = []
    for variant in models_in(cells):
        pair = cells.get((variant, "action", "step"))
        run = pair["video"] if pair else None
        if not run:
            continue
        rel, nota = [], []
        picks = 0
        tot = 0
        for r in scored(run["rows"]):
            ch = [c.lower() for c in (r.get("meta") or {}).get("choices") or []]
            ci = (r.get("meta") or {}).get("correct_idx")
            tot += 1
            if r.get("idx", -1) >= 0 and r["idx"] < len(ch) and ch[r["idx"]] == NOTA:
                picks += 1
            if ci is not None and 0 <= ci < len(ch) and ch[ci] == NOTA:
                nota.append(r["correct"])
            else:
                rel.append(r["correct"])
        if rel or nota:
            entries.append((variant,
                            sum(rel) / len(rel) if rel else None, len(rel),
                            sum(nota) / len(nota) if nota else None, len(nota),
                            picks / tot if tot else 0,
                            len(nota) / tot if tot else 0,
                            chance_level(run["rows"])))
    if not entries:
        return
    fig, axes = plt.subplots(1, 2, figsize=(4.0 + 1.6 * len(entries), 4.0))
    ax = axes[0]; w = 0.34
    for i, (v, ra, rn, na, nn, _, _, ch) in enumerate(entries):
        if ra is not None:
            ax.bar(i - w / 2, ra, width=w * 0.9, color=video_colour, edgecolor="white", zorder=3)
            ax.text(i - w / 2, ra + 0.02, f"n={rn}", ha="center", fontsize=7, color=grey)
        if na is not None:
            ax.bar(i + w / 2, na, width=w * 0.9, color=novideo_colour, edgecolor="white", zorder=3)
            ax.text(i + w / 2, na + 0.02, f"n={nn}", ha="center", fontsize=7, color=grey)
        ax.plot([i - 0.45, i + 0.45], [ch, ch], color=grey, ls=(0, (3, 3)), lw=1.1)
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels([e[0] for e in entries], fontsize=8.5, rotation=12, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy"); ax.grid(axis="x", visible=False)
    ax.set_title("Step order, by item type", fontweight="bold", fontsize=10)
    ax.legend(handles=[Patch(color=video_colour, label="relational item"),
                       Patch(color=novideo_colour, label="answer is 'none of the above'"),
                       Line2D([], [], color=grey, ls=(0, (3, 3)), label="chance")],
              fontsize=8, loc="upper right")

    ax2 = axes[1]
    for i, (v, _, _, _, _, pick, prev, _) in enumerate(entries):
        ax2.bar(i, pick, width=0.5, color=model_colour(v), edgecolor="white", zorder=3)
        ax2.plot([i - 0.32, i + 0.32], [prev, prev], color=dark, lw=2, zorder=4)
        ax2.text(i, pick + 0.01, f"{pick:.2f}", ha="center", fontsize=8)
    ax2.set_xticks(range(len(entries)))
    ax2.set_xticklabels([e[0] for e in entries], fontsize=8.5, rotation=12, ha="right")
    ax2.set_ylim(0, max(0.45, max(e[5] for e in entries) * 1.3))
    ax2.set_ylabel("share of items where the option was chosen")
    ax2.grid(axis="x", visible=False)
    ax2.set_title("Willingness to answer 'none of the above'", fontweight="bold", fontsize=10)
    ax2.legend(handles=[Line2D([], [], color=dark, lw=2, label="share where it is correct")],
               fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, out / "08_nota_split.png")


def plot_fps_sweep(cells, out: Path):
    series = defaultdict(list)
    for (variant, suite, task), pair in cells.items():
        pts = [(r["fps"], acc(rows_for(r["rows"], base_condition.get(r["exp"]))))
               for r in pair["video_all"] if r["fps"] is not None]
        pts = [(f, a) for f, a in pts if a is not None]
        if len({f for f, _ in pts}) > 1:
            series[(variant, suite, task)] = sorted(pts)
    if not series:
        print("[analyze] 09_fps_sweep skipped: fewer than two fps values present")
        return
    variants = sorted({k[0] for k in series}, key=lambda v: model_order.index(v)
                      if v in model_order else 99)
    fig, axes = plt.subplots(1, len(variants), squeeze=False, sharey=True,
                             figsize=(3.4 * len(variants), 3.4))
    for j, variant in enumerate(variants):
        ax = axes[0][j]
        for (v, suite, task), pts in sorted(series.items()):
            if v != variant:
                continue
            ax.plot([f for f, _ in pts], [a for _, a in pts], marker="o",
                    ls="-" if suite == "timed" else "--", label=f"{suite} · {task}")
        ax.set_xscale("log"); ax.set_ylim(0, 1)
        ax.set_xlabel("frames per second sampled")
        ax.set_title(variant, fontweight="bold", fontsize=10)
        ax.legend(fontsize=7.5)
        if j == 0:
            ax.set_ylabel("accuracy")
    fig.suptitle("Does supplying more frames change the answer?", fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, out / "09_fps_sweep.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval_clean"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures/analysis"))
    ap.add_argument("--config", type=Path, default=Path("configs/temporal_config.yaml"),
                    help="unused; accepted so old invocations keep working")
    ap.add_argument("--clean", action="store_true",
                    help="delete existing PNG/CSV in --out-dir first, so stale "
                         "figures from an earlier eval dir cannot survive")
    args = ap.parse_args()

    if not args.eval_dir.exists():
        raise SystemExit(f"no eval dir at {args.eval_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for f in args.out_dir.glob("*"):
            if f.suffix in (".png", ".csv") and f.is_file():
                f.unlink()
        print(f"[analyze] cleared {args.out_dir}")

    runs = discover(args.eval_dir)
    if not runs:
        raise SystemExit(f"no usable runs under {args.eval_dir}")
    n_nv = sum(1 for r in runs if r["novideo"])
    print(f"[analyze] {len(runs)} runs ({len(runs)-n_nv} video, {n_nv} no-video), "
          f"{len({r['variant'] for r in runs})} variants")

    cells = group_by_cell(runs)
    gains = compute_gains(cells)
    save_csv(gains, args.out_dir / "01_floor_and_gain.csv")

    plot_inventory(runs, args.out_dir)
    plot_floor_and_gain(gains, args.out_dir)
    plot_gain_forest(gains, args.out_dir)
    plot_timestamp_effect(cells, args.out_dir)
    plot_ablation_dose(cells, args.out_dir)
    plot_ablation(cells, args.out_dir)
    plot_by_position(cells, args.out_dir)
    plot_answer_bias(cells, args.out_dir)
    plot_position_swap(cells, args.out_dir)
    plot_nota_split(cells, args.out_dir)
    plot_fps_sweep(cells, args.out_dir)

    missing = [f"{v}/{s}/{t}" for (v, s, t), p in cells.items()
               if not p["video"] or not p["novideo"]]
    if missing:
        print(f"[analyze] note: {len(missing)} cells lack a video+no-video pair "
              f"and are absent from the gain figures: {sorted(missing)[:6]}"
              f"{' ...' if len(missing) > 6 else ''}")


if __name__ == "__main__":
    main()
