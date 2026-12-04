#!/usr/bin/env python3
# demo / figure generator for the temporal-reasoning experiments

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loaders import CoinLoader
from src.loaders.action_loader import ActionLoader
from src.utils.temporal_query import Step
from src.utils.paths import OUT_DIR
from src.models import video_processor as vp

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.labelcolor": "#222",
})
dark = "#1b2733"
grey = "#6b7785"
ACCENT = "#2f6f8f"
WARN = "#c0552b"
GOOD = "#4a8c5a"
STEP_COLORS = ["#dfe8ee", "#cdd9e2", "#bccbd6", "#aabdcb", "#99afc0", "#88a1b5"]
MODEL_COLORS = ["#2f6f8f", "#c0552b", "#4a8c5a", "#8a6fae", "#b08a2e"]
EXP_ORDER = ["step_query", "sequence_query", "frame_ablation", "position_swap_query"]
EXP_LABEL = {"step_query": "step ID", "sequence_query": "sequence Y/N",
             "frame_ablation": "ablation (full)", "position_swap_query": "pos-swap (true)"}

ACTION_ORDER = ["step_action", "sequence_action", "ablation_action", "position_swap_action"]
ACTION_TITLES = {
    "step_action":          "1 . STEP ORDER  (4-way + None-of-the-above, 1 call)",
    "sequence_action":      "2 . SEQUENCE  (Yes/No, 1 call)",
    "ablation_action":      "3 . FRAME ABLATION  (full / masked-step / masked-window)",
    "position_swap_action": "4 . POSITION SWAP  (true order / relocated to middle)"}
ACTION_NOTES = {
    "step_action":          "relational order question, no timestamps, uniform frames",
    "sequence_action":      "does step A come before step B? balanced Yes/No",
    "ablation_action":      "mask the answer step's frames (marked, not over-sampled)",
    "position_swap_action": "answer step's frames relocated to the middle index"}


def mmss(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def get_video(loader: CoinLoader, vid: Optional[str]) -> dict:
    videos = loader.load_videos()
    if not videos:
        raise SystemExit(
            "No COIN videos found. Check coin_dir in your config points at the "
            "dataset (annotations/COIN.json + videos/). Methodology figures need "
            "at least the annotation file.")
    by = {v["vid"]: v for v in videos}
    if vid is None:
        chosen = videos[0]
        print(f"[demo] no --vid given; using first sampled video: {chosen['vid']}")
        return chosen
    if vid in by:
        return by[vid]
    # build from the annotation instead
    ann = loader.dir / "annotations" / "COIN.json"
    db = json.loads(ann.read_text()).get("database", {})
    if vid not in db:
        raise SystemExit(f"video id {vid!r} not in COIN.json. Available e.g.: {list(by)[:5]}")
    entry = db[vid]
    steps = loader._steps(entry.get("annotation", []))
    path = loader._find(loader.dir / "videos", vid)
    return {"vid": vid, "path": path, "duration": entry.get("duration", steps[-1].end if steps else 0.0),
            "domain": str(entry.get("recipe_type", "unknown")), "task": entry.get("class", vid), "steps": steps}


def load_all_metrics() -> dict[str, dict]:
    # combo_dir_name -> metrics.json contents, for every results dir present
    out = {}
    if not OUT_DIR.exists():
        return out
    for d in sorted(p for p in OUT_DIR.iterdir() if p.is_dir()):
        mp = d / "metrics.json"
        if mp.exists():
            try:
                out[d.name] = json.loads(mp.read_text())
            except Exception:
                pass
    return out


def split_combo(name: str) -> tuple[str, str]:
    for exp in EXP_ORDER:
        if name.endswith(exp):
            return name[: -(len(exp) + 1)], exp
    return name, "unknown"


def fig_timeline(video: dict, n_frames: int, out: Path) -> None:
    steps: list[Step] = video["steps"]
    dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur)
    edge = steps[0] if steps else None

    fig, ax = plt.subplots(figsize=(13, 4.6))
    # step bars
    for i, s in enumerate(steps):
        ax.broken_barh([(s.start, max(s.end - s.start, 0.3))], (0.55, 0.32),
                       facecolors=STEP_COLORS[i % len(STEP_COLORS)], edgecolor="#7d8a96")
        lbl = s.label if len(s.label) <= 22 else s.label[:21] + "…"
        ax.text(s.mid(), 0.71, lbl, ha="center", va="center", fontsize=8.5, color=dark, clip_on=True)

    # frame sampling rows
    uni_ts = _uniform_ts(dur, n_frames)
    gua_ts = _guaranteed_ts(dur, n_frames, target)
    ax.scatter(uni_ts, [0.36] * len(uni_ts), marker="v", s=70, color=ACCENT, zorder=5)
    ax.text(0, 0.30, "whole-video sample  → sequence_query", fontsize=9, color=ACCENT, va="top")
    ax.scatter(gua_ts, [0.14] * len(gua_ts), marker="v", s=70, color=GOOD, zorder=5)
    ax.text(0, 0.08, "guaranteed-in-step sample  → step_query / ablation / swap", fontsize=9, color=GOOD, va="top")

    # the masked region (ablation) + anchor
    if target is not None:
        ax.axvspan(target.start, target.end, ymin=0.02, ymax=0.50, color=WARN, alpha=0.12)
        ax.axvline(target.mid(), color=WARN, lw=2, ls="--")
        ax.text(target.mid(), 0.95, f"query anchor\n{mmss(target.mid())} (t={target.mid():.0f}s)",
                ha="center", va="top", fontsize=9, color=WARN, fontweight="bold")
        ax.text(target.mid(), 0.50, "ablation masks\nthis step", ha="center", va="bottom",
                fontsize=8, color=WARN)

    ax.set_xlim(0, dur)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    ax.set_xlabel("time in video (s)")
    ax.set_title(f"How a question is built on one video - {video['vid']}  ({video.get('task')}, {len(steps)} steps, {mmss(dur)})")
    legend = [Patch(facecolor=STEP_COLORS[2], edgecolor="#7d8a96", label="annotated step"),
              plt.Line2D([], [], marker="v", ls="", color=ACCENT, label="frame sent to model"),
              plt.Line2D([], [], color=WARN, ls="--", label="query anchor / masked step")]
    ax.legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[demo] wrote {out}")


def fig_task_cards(loader: CoinLoader, video: dict, out: Path) -> None:
    qs = {
        "step_query": _first(loader.step_queries([video])),
        "sequence_query": _first(loader.sequence_queries([video])),
        "frame_ablation": _first(loader.ablation_queries([video])),
        "position_swap_query": _first(loader.position_swap_queries([video])),
    }
    titles = {"step_query": "1 · STEP ID  (4-way, 1 call)",
              "sequence_query": "2 · SEQUENCE  (Yes/No, 1 call)",
              "frame_ablation": "3 · FRAME ABLATION  (full / masked-step / masked-window)",
              "position_swap_query": "4 · POSITION SWAP  (baseline / swapped order)"}
    notes = {"step_query": "whole-video frames, anchored to a timestamp",
             "sequence_query": "tests temporal ordering across the whole clip",
             "frame_ablation": "does removing the queried step's frames force an error?",
             "position_swap_query": "edge step forced to middle index; timestamps stay truthful"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for ax, exp in zip(axes.ravel(), EXP_ORDER):
        ax.axis("off")
        q = qs[exp]
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                   facecolor="#f5f8fa", edgecolor="#c7d2da", lw=1.2))
        ax.text(0.04, 0.92, titles[exp], transform=ax.transAxes, fontsize=11.5,
                fontweight="bold", color=ACCENT, va="top")
        if q is None:
            ax.text(0.04, 0.6, "(no eligible item for this video)", transform=ax.transAxes,
                    fontsize=10, color=grey)
            continue
        ax.text(0.04, 0.78, _wrap(q.question, 64), transform=ax.transAxes, fontsize=9.5,
                color=dark, va="top")
        y = 0.44
        for i, c in enumerate(q.choices):
            mark = "✓" if i == q.correct else " "
            col = GOOD if i == q.correct else grey
            ax.text(0.06, y, f"({i+1}) {c}  {mark}", transform=ax.transAxes, fontsize=9, color=col)
            y -= 0.085
        ax.text(0.04, 0.06, notes[exp], transform=ax.transAxes, fontsize=8.5,
                color=grey, style="italic", va="bottom")
    fig.suptitle(f"The four tasks, as the model actually sees them - {video['vid']}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[demo] wrote {out}")


def _tiles_from_frameset(fs, hi_fn):
    # frameset -> list of tiles in PRESENTATION (array) order
    out = []
    for f in fs.frames:
        out.append({"ts": f.ts, "path": f.path, "masked": bool(f.masked),
                    "hi": bool(getattr(f, "in_target_step", False)) or hi_fn(f.ts)})
    return out


def _schematic_tiles(kind, target, edge, dur, n):
    # fallback tiles (no video on disk) that still convey each condition
    def in_t(ts, st):
        return st is not None and st.start <= ts <= st.end
    if kind == "sequence":
        ts = _uniform_ts(dur, n)
        return [{"ts": t, "path": None, "masked": False, "hi": in_t(t, target)} for t in ts]
    if kind in ("step", "full", "masked_step"):
        ts = _guaranteed_ts(dur, n, target)
        masked = kind == "masked_step"
        return [{"ts": t, "path": None, "masked": masked and in_t(t, target), "hi": in_t(t, target)} for t in ts]
    if kind == "masked_window":
        ts = _uniform_ts(dur, n)
        mid = len(ts) // 2
        win = {mid - 1, mid, mid + 1}
        return [{"ts": t, "path": None, "masked": i in win, "hi": False} for i, t in enumerate(ts)]
    if kind == "swap_baseline":
        ts = _guaranteed_ts(dur, n, edge)
        return [{"ts": t, "path": None, "masked": False, "hi": in_t(t, edge)} for t in ts]
    if kind == "swap_swapped":
        ts = _guaranteed_ts(dur, n, edge)
        edge_tiles = [{"ts": t, "path": None, "masked": False, "hi": True} for t in ts if in_t(t, edge)]
        rest = [{"ts": t, "path": None, "masked": False, "hi": False} for t in ts if not in_t(t, edge)]
        out, mid = [], len(rest) // 2
        out = rest[:mid] + edge_tiles + rest[mid:]   # edge frames relocated to the middle
        return out[:n]
    return []


def _extract_frameset(video, kind, target, edge, dur, n_frames, min_in_step, tmp):
    path = video["path"]
    if kind in ("step", "full"):
        return vp.extract_guaranteed(path, target.start, target.end, n_frames=n_frames, min_in_step=min_in_step, out_dir=tmp)
    if kind == "masked_step":
        return vp.extract_guaranteed(path, target.start, target.end, n_frames=n_frames, min_in_step=min_in_step, out_dir=tmp).mask_in_target_step()
    if kind == "masked_window":
        w = max(target.end - target.start, 1.0); centre = dur / 2
        return vp.extract_guaranteed(path, max(0.0, centre - w / 2), min(dur, centre + w / 2),
                                     n_frames=n_frames, min_in_step=min_in_step, out_dir=tmp).mask_in_target_step()
    if kind == "sequence":
        return vp.extract_uniform(path, n=n_frames, out_dir=tmp)
    if kind == "swap_baseline":
        return vp.extract_guaranteed(path, edge.start, edge.end, n_frames=n_frames, min_in_step=min_in_step, out_dir=tmp)
    if kind == "swap_swapped":
        return vp.extract_position_swap(path, edge.start, edge.end, n_frames=n_frames, min_in_step=min_in_step, out_dir=tmp)
    return None


def _condition_tiles(video, kind, target, edge, dur, n_frames, min_in_step, tmp):
    path = video.get("path")
    if path and Path(path).exists():
        try:
            fs = _extract_frameset(video, kind, target, edge, dur, n_frames, min_in_step, tmp)
            if fs is not None and getattr(fs, "frames", None):
                hi = ((lambda ts: target is not None and target.start <= ts <= target.end)
                      if kind == "sequence" else (lambda ts: False))
                tiles = _tiles_from_frameset(fs, hi)
                # need at least one readable image
                if tiles and any(t["path"] is not None and Path(t["path"]).exists() and Path(t["path"]).stat().st_size > 0
                                 for t in tiles):
                    return tiles
        except Exception as e:
            print(f"[demo] extraction failed for {kind} ({e}); using schematic tiles")
    return _schematic_tiles(kind, target, edge, dur, n_frames)


def _draw_strip(ax, tiles, label, sublabel, anchor_ts=None):
    ax.set_xlim(0, max(len(tiles), 1)); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-0.15, 0.62, label, transform=ax.transAxes, ha="right", va="center",
            fontsize=10, fontweight="bold", color=dark)
    if sublabel:
        ax.text(-0.15, 0.30, sublabel, transform=ax.transAxes, ha="right", va="center",
                fontsize=8, color=grey)
    for i, t in enumerate(tiles):
        x0 = i + 0.06
        img = None
        if t["path"] is not None and not t["masked"]:
            try:
                img = plt.imread(t["path"])
            except Exception:
                img = None
        if img is not None:
            ax.imshow(img, extent=(x0, x0 + 0.88, 0.30, 0.96), aspect="auto", zorder=1)
        else:
            ax.add_patch(plt.Rectangle((x0, 0.30), 0.88, 0.66,
                         facecolor="#222" if t["masked"] else "#e9eef2",
                         edgecolor="none", zorder=1))
        if t["masked"]:
            ax.add_patch(plt.Rectangle((x0, 0.30), 0.88, 0.66, facecolor="#222", alpha=0.85, zorder=2))
            ax.text(x0 + 0.44, 0.63, "MASK", ha="center", va="center", color="white",
                    fontsize=6.5, fontweight="bold", zorder=3)
        edge_c = GOOD if t["hi"] else "#c7d2da"
        ax.add_patch(plt.Rectangle((x0, 0.30), 0.88, 0.66, fill=False,
                     edgecolor=edge_c, lw=1.8 if t["hi"] else 0.7, zorder=4))
        ax.text(x0 + 0.44, 0.16, f"{t['ts']:.0f}s", ha="center", va="center", fontsize=6.5, color=grey)
    if anchor_ts is not None and tiles:
        j = min(range(len(tiles)), key=lambda k: abs(tiles[k]["ts"] - anchor_ts))
        ax.text(j + 0.5, 1.04, "▼", ha="center", va="bottom", fontsize=10, color=WARN, fontweight="bold")
        ax.text(j + 0.5, 1.22, f"anchor {anchor_ts:.0f}s", ha="center", va="bottom", fontsize=6.5, color=WARN)


def fig_conditions(loader, video, n_frames, min_in_step, out):
    steps = video["steps"]
    dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur)
    edge = steps[0] if steps else None
    tmp = Path(tempfile.mkdtemp())

    # (title, [(kind, label, sublabel, anchor), ...])
    sections = [
        ("step_query  -  whole-video frames, anchored to a timestamp", [
            ("step", "step ID", f"anchor t={target.mid():.0f}s" if target else "", target.mid() if target else None)]),
        ("sequence_query  -  has the named step finished by the anchor?", [
            ("sequence", "sequence", f"step: {target.label[:18]}" if target else "", target.mid() if target else None)]),
        ("frame_ablation  -  remove the queried step's frames vs an equal window elsewhere", [
            ("full", "full", "all frames", target.mid() if target else None),
            ("masked_step", "masked step", "queried step removed", None),
            ("masked_window", "masked window", "control removal", None)]),
        ("position_swap_query  -  edge step relocated to middle index; timestamps stay truthful", [
            ("swap_baseline", "baseline", "true temporal order", None),
            ("swap_swapped", "swapped", "edge step → middle index", None)]),
    ]
    n_strips = sum(len(strips) for _, strips in sections)
    fig_h = 1.05 * n_strips + 1.4
    fig = plt.figure(figsize=(min(1.05 * n_frames + 2.2, 15), fig_h))
    fig.suptitle(f"What each query sends to the model - {video['vid']}",
                 fontsize=14, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(n_strips, 1, hspace=0.95, left=0.20, right=0.985, top=0.90, bottom=0.04)
    row = 0
    for title, strips in sections:
        for j, (kind, label, sub, anchor) in enumerate(strips):
            ax = fig.add_subplot(gs[row])
            tiles = _condition_tiles(video, kind, target, edge, dur, n_frames, min_in_step, tmp)
            _draw_strip(ax, tiles, label, sub, anchor_ts=anchor)
            if j == 0:
                ax.text(-0.15, 1.28, title, transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=10.5, fontweight="bold", color=ACCENT)
            row += 1

    handles = [Patch(facecolor="white", edgecolor=GOOD, lw=1.8, label="queried / edge step"),
               Patch(facecolor="#222", edgecolor="none", label="masked frame"),
               plt.Line2D([], [], marker="v", ls="", color=WARN, label="query anchor")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[demo] wrote {out}")


def fig_results(metrics: dict[str, dict], out: Path, by_pos_out: Path) -> bool:
    if not metrics:
        print("[demo] no metrics.json found under outputs/eval - skipping results figures.")
        return False
    models = sorted({split_combo(n)[0] for n in metrics})
    cmap = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(models)}

    def get(model, exp):
        return metrics.get(f"{model}_{exp}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) headline accuracy vs chance
    ax = axes[0, 0]
    xs = range(len(EXP_ORDER))
    w = 0.8 / max(len(models), 1)
    for mi, m in enumerate(models):
        vals, bases = [], []
        for exp in EXP_ORDER:
            s = get(m, exp) or {}
            if exp == "frame_ablation":
                v = (s.get("ablation", {}).get("masked_step", {}) or {}).get("full_acc")
            elif exp == "position_swap_query":
                v = (s.get("position_effect", {}) or {}).get("true_position_acc")
            else:
                v = s.get("accuracy")
            vals.append(v if v is not None else 0)
            bases.append(s.get("random_base", 0.25 if exp != "sequence_query" else 0.5))
        ax.bar([x + mi * w for x in xs], vals, width=w, color=cmap[m], label=m[:18])
    for x, exp in zip(xs, EXP_ORDER):
        base = 0.5 if exp == "sequence_query" else 0.25
        ax.plot([x - 0.1, x + 0.8], [base, base], color=WARN, ls="--", lw=1.4)
    ax.set_xticks([x + 0.4 - w / 2 for x in xs])
    ax.set_xticklabels([EXP_LABEL[e] for e in EXP_ORDER], fontsize=9)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1)
    ax.set_title("Accuracy vs chance (dashed)")
    ax.legend(fontsize=8, loc="upper right")

    # (B) lost-in-the-middle: by position on step_query
    ax = axes[0, 1]
    poss = ["early", "middle", "late"]
    any_bp = False
    for mi, m in enumerate(models):
        s = get(m, "step_query") or {}
        bp = s.get("by_position", {})
        vals = [(bp.get(p, {}) or {}).get("accuracy") for p in poss]
        if any(v is not None for v in vals):
            any_bp = True
        ax.plot(poss, [v if v is not None else float("nan") for v in vals],
                marker="o", color=cmap[m], label=m[:18])
    ax.axhline(0.25, color=WARN, ls="--", lw=1.4, label="chance")
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
    ax.set_title("Lost-in-the-middle: step_query by position")
    ax.legend(fontsize=8)
    if not any_bp:
        ax.text(0.5, 0.5, "no step_query by_position yet", transform=ax.transAxes,
                ha="center", color=grey)

    # (C) ablation: full vs masked
    ax = axes[1, 0]
    conds = ["full_acc", "masked_step", "masked_window"]
    clabels = ["full", "masked step", "masked window"]
    xs2 = range(len(clabels))
    for mi, m in enumerate(models):
        s = (get(m, "frame_ablation") or {}).get("ablation", {})
        ms = s.get("masked_step", {}) or {}
        mw = s.get("masked_window", {}) or {}
        vals = [ms.get("full_acc"), ms.get("masked_acc"), mw.get("masked_acc")]
        ax.bar([x + mi * w for x in xs2], [v if v is not None else 0 for v in vals],
               width=w, color=cmap[m], label=m[:18])
        p = (ms.get("mcnemar") or {}).get("p_value")
        if p is not None:
            ax.text(0 + mi * w, (vals[0] or 0) + 0.02, f"p={p}", fontsize=7, ha="center", color=dark)
    ax.axhline(0.25, color=WARN, ls="--", lw=1.4)
    ax.set_xticks([x + 0.4 - w / 2 for x in xs2]); ax.set_xticklabels(clabels, fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
    ax.set_title("Frame ablation (McNemar p on full→masked-step)")
    ax.legend(fontsize=8)

    # (D) position swap: true vs swapped
    ax = axes[1, 1]
    xs3 = range(2)
    for mi, m in enumerate(models):
        pe = (get(m, "position_swap_query") or {}).get("position_effect", {}) or {}
        vals = [pe.get("true_position_acc"), pe.get("swapped_acc")]
        ax.bar([x + mi * w for x in xs3], [v if v is not None else 0 for v in vals],
               width=w, color=cmap[m], label=m[:18])
        d = pe.get("drop")
        if d is not None:
            ax.text(0.4 + mi * w, max([v for v in vals if v] or [0]) + 0.03,
                    f"drop={d}", fontsize=7.5, ha="center", color=dark)
    ax.axhline(0.25, color=WARN, ls="--", lw=1.4)
    ax.set_xticks([x + 0.4 - w / 2 for x in xs3]); ax.set_xticklabels(["true position", "swapped→middle"], fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
    ax.set_title("Position swap (order vs stated time)")
    ax.legend(fontsize=8)

    fig.suptitle("Results across tasks", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[demo] wrote {out}")

    # standalone by-position figure (the money chart)
    fig2, ax = plt.subplots(figsize=(7, 4.6))
    for m in models:
        s = metrics.get(f"{m}_step_query", {})
        bp = s.get("by_position", {})
        vals = [(bp.get(p, {}) or {}).get("accuracy") for p in poss]
        ns = [(bp.get(p, {}) or {}).get("n", 0) for p in poss]
        ax.plot(poss, [v if v is not None else float("nan") for v in vals],
                marker="o", lw=2.2, color=cmap[m], label=f"{m[:18]}")
        for p, v, nn in zip(poss, vals, ns):
            if v is not None:
                ax.annotate(f"n={nn}", (p, v), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7, color=grey)
    ax.axhline(0.25, color=WARN, ls="--", lw=1.4, label="chance (0.25)")
    ax.set_ylim(0, 1); ax.set_ylabel("step_query accuracy")
    ax.set_title("Lost-in-the-middle signal: accuracy by target position")
    ax.legend(fontsize=9)
    fig2.tight_layout()
    fig2.savefig(by_pos_out, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"[demo] wrote {by_pos_out}")
    return True


def _first(seq):
    return seq[0] if seq else None


def _middle_step(steps: list[Step], dur: float) -> Optional[Step]:
    if not steps:
        return None
    lo, hi = dur / 3, 2 * dur / 3
    cands = [s for s in steps if lo <= s.mid() <= hi] or steps
    return min(cands, key=lambda s: abs(s.mid() - dur / 2))


def _uniform_ts(dur: float, n: int) -> list[float]:
    if n <= 1:
        return [dur / 2]
    return [round(dur * i / (n - 1), 1) for i in range(n)]


def _guaranteed_ts(dur: float, n: int, target: Optional[Step]) -> list[float]:
    ctx = _uniform_ts(dur, max(n - 3, 1))
    if target is None:
        return _uniform_ts(dur, n)
    inside = [round(target.start + (target.end - target.start) * f, 1) for f in (0.25, 0.5, 0.75)]
    return sorted(set(ctx + inside))[:n]


def _wrap(text: str, width: int) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _build_prompt_text(q, tiles):
    # reconstruct the physical prompt exactly as base_model assembles it: intro line, then a
    from src.models.base_model import BaseModel, ANSWER_INSTRUCTION

    class _Probe(BaseModel):
        name = "probe"
        def _call(self, *a, **k):
            raise NotImplementedError
    probe = _Probe(rpm=0)

    # a lightweight stand-in frameset so _intro_text can report count + duration
    class _FS:
        def __init__(self, tiles, dur):
            self._t = tiles; self.duration = dur
        def active(self):
            return [t for t in self._t if not t["masked"]]
    active = [t for t in tiles if not t["masked"]]
    fs = _FS(tiles, max((t["ts"] for t in tiles), default=0.0))

    lines = [probe._intro_text(fs), ""]
    for n, t in enumerate(active, 1):
        lines.append(probe._frame_caption(n, t["ts"]) + "  [IMAGE]")
    lines.append("")
    lines.append(probe._question_text(q.question, q.choices))
    return "\n".join(lines)


def print_prompts(loader, video, n_frames, min_in_step):
    steps = video["steps"]
    dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur)
    edge = steps[0] if steps else None
    tmp = Path(tempfile.mkdtemp())

    qs = {
        "step_query":          _first(loader.step_queries([video])),
        "sequence_query":      _first(loader.sequence_queries([video])),
        "frame_ablation":      _first(loader.ablation_queries([video])),
        "position_swap_query": _first(loader.position_swap_queries([video])),
    }
    kind_for = {"step_query": "step", "sequence_query": "sequence",
                "frame_ablation": "full", "position_swap_query": "swap_baseline"}

    bar = "=" * 78
    for exp in EXP_ORDER:
        q = qs[exp]
        if q is None:
            continue
        tiles = _condition_tiles(video, kind_for[exp], target, edge, dur, n_frames, min_in_step, tmp)
        print("\n" + bar)
        print(f"  {exp}   (video {video['vid']}, correct = option {q.correct + 1}: {q.choices[q.correct]})")
        print(bar)
        print(_build_prompt_text(q, tiles))
    print("\n" + bar)
    print("  [IMAGE] = the actual JPEG frame sent inline at that position.")
    print("  frame_ablation also runs masked-step / masked-window variants (fewer [IMAGE] lines).")
    print(bar)


def _action_qs(aloader: ActionLoader, video: dict) -> dict:
    return {
        "step_action":          _first(aloader.step_action_queries([video])),
        "sequence_action":      _first(aloader.sequence_action_queries([video])),
        "ablation_action":      _first(aloader.ablation_action_queries([video])),
        "position_swap_action": _first(aloader.position_swap_action_queries([video])),
    }


def _uniform_fs(path, fps, max_frames, min_frames, mark):
    return vp.extract_uniform(path, fps=fps, min_frames=min_frames, max_frames=max_frames, mark_step=mark)


def _action_schematic(kind, target, edge, dur, n):
    def mk(ts, masked=False, hi=False):
        return [{"ts": t, "path": None, "masked": masked, "hi": hi} for t in ts]
    ts = _uniform_ts(dur, n)
    inside = lambda t, st: st is not None and st.start <= t <= st.end
    if kind in ("step", "seq"):
        return mk(ts)
    if kind == "full":
        return [{"ts": t, "path": None, "masked": False, "hi": inside(t, target)} for t in ts]
    if kind == "masked_step":
        return [{"ts": t, "path": None, "masked": inside(t, target), "hi": inside(t, target)} for t in ts]
    if kind == "masked_window":
        c = dur / 2; w = max((target.end - target.start) if target else dur / 8, 1.0)
        return [{"ts": t, "path": None, "masked": (c - w / 2) <= t <= (c + w / 2), "hi": False} for t in ts]
    if kind == "swap_baseline":
        return [{"ts": t, "path": None, "masked": False, "hi": inside(t, edge)} for t in ts]
    if kind == "swap_swapped":
        em = [x for x in ts if inside(x, edge)]; rest = [x for x in ts if not inside(x, edge)]
        m = len(rest) // 2; seq = rest[:m] + em + rest[m:]
        return [{"ts": t, "path": None, "masked": False, "hi": inside(t, edge)} for t in seq]
    return mk(ts)


def _action_tiles(video, kind, target, edge, dur, fps, max_frames, min_frames):
    path = video.get("path")
    if path and Path(path).exists():
        try:
            if kind in ("step", "seq", "full"):
                mark = (target.start, target.end) if (kind == "full" and target) else None
                fs = _uniform_fs(path, fps, max_frames, min_frames, mark)
            elif kind == "masked_step":
                fs = _uniform_fs(path, fps, max_frames, min_frames, (target.start, target.end)).mask_in_target_step()
            elif kind == "masked_window":
                c = dur / 2; w = max(target.end - target.start, 1.0)
                fs = _uniform_fs(path, fps, max_frames, min_frames, (max(0.0, c - w / 2), min(dur, c + w / 2))).mask_in_target_step()
            elif kind == "swap_baseline":
                fs = _uniform_fs(path, fps, max_frames, min_frames, (edge.start, edge.end))
            elif kind == "swap_swapped":
                fs = vp.relocate_marked_to_middle(_uniform_fs(path, fps, max_frames, min_frames, (edge.start, edge.end)))
            else:
                fs = None
            if fs is not None and getattr(fs, "frames", None):
                tiles = _tiles_from_frameset(fs, lambda ts: False)
                if any(t["path"] and Path(t["path"]).exists() and Path(t["path"]).stat().st_size > 0 for t in tiles):
                    return tiles
        except Exception as e:
            print(f"[demo] action extraction failed for {kind} ({e}); using schematic")
    return _action_schematic(kind, target, edge, dur, max_frames)


def fig_timeline_action(video, fps, max_frames, min_frames, out):
    steps = video["steps"]; dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur); edge = steps[0] if steps else None
    n = max(min_frames, min(max_frames, int(round((fps or 0.15) * dur)))) if fps else max_frames
    fig, ax = plt.subplots(figsize=(13, 4.4))
    for i, s in enumerate(steps):
        ax.broken_barh([(s.start, max(s.end - s.start, 0.3))], (0.55, 0.32),
                       facecolors=STEP_COLORS[i % len(STEP_COLORS)], edgecolor="#7d8a96")
        lbl = s.label if len(s.label) <= 22 else s.label[:21] + "…"
        ax.text(s.mid(), 0.71, lbl, ha="center", va="center", fontsize=8.5, color=dark, clip_on=True)
    uni = _uniform_ts(dur, n)
    ax.scatter(uni, [0.30] * len(uni), marker="v", s=70, color=ACCENT, zorder=5)
    ax.text(0, 0.24, f"uniform whole-video sample ({n} frames, NO timestamps shown to model)",
            fontsize=9, color=ACCENT, va="top")
    if target is not None:
        ax.axvspan(target.start, target.end, ymin=0.02, ymax=0.50, color=WARN, alpha=0.13)
        ax.text(target.mid(), 0.50, "ablation masks\nthe answer step", ha="center", va="bottom", fontsize=8, color=WARN)
    if edge is not None:
        ax.axvspan(edge.start, edge.end, ymin=0.02, ymax=0.50, color=GOOD, alpha=0.13)
        ax.text(edge.mid(), 0.06, "swap relocates\nthis step to middle", ha="center", va="bottom", fontsize=8, color=GOOD)
    ax.set_xlim(0, dur); ax.set_ylim(0, 1.05); ax.set_yticks([]); ax.set_xlabel("time in video (s)")
    ax.set_title(f"Action suite on one video - {video['vid']}  ({video.get('task')}, {len(steps)} steps, {mmss(dur)})")
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[demo] wrote {out}")


def fig_task_cards_action(aloader, video, out):
    qs = _action_qs(aloader, video)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for ax, exp in zip(axes.ravel(), ACTION_ORDER):
        ax.axis("off"); q = qs[exp]
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#f5f8fa", edgecolor="#c7d2da", lw=1.2))
        ax.text(0.04, 0.92, ACTION_TITLES[exp], transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=ACCENT, va="top")
        if q is None:
            ax.text(0.04, 0.6, "(no eligible item for this video)", transform=ax.transAxes, fontsize=10, color=grey); continue
        ax.text(0.04, 0.78, _wrap(q.question, 64), transform=ax.transAxes, fontsize=9.5, color=dark, va="top")
        y = 0.44
        for i, c in enumerate(q.choices):
            mark = "✓" if i == q.correct else " "; col = GOOD if i == q.correct else grey
            ax.text(0.06, y, f"({i+1}) {c}  {mark}", transform=ax.transAxes, fontsize=9, color=col); y -= 0.085
        ax.text(0.04, 0.06, ACTION_NOTES[exp], transform=ax.transAxes, fontsize=8.5, color=grey, style="italic", va="bottom")
    fig.suptitle(f"The four ACTION tasks, as the model sees them - {video['vid']}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[demo] wrote {out}")


def fig_conditions_action(video, fps, max_frames, min_frames, out):
    steps = video["steps"]; dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur); edge = steps[0] if steps else None
    sections = [
        ("step_action  -  uniform frames, relational order question, no timestamps",
         [("step", "step order", "uniform sample", None)]),
        ("sequence_action  -  does step A come before step B?",
         [("seq", "sequence", "uniform sample", None)]),
        ("ablation_action  -  mask the answer step vs an equal window elsewhere",
         [("full", "full", "answer step marked", None),
          ("masked_step", "masked step", "answer step removed", None),
          ("masked_window", "masked window", "control removal", None)]),
        ("position_swap_action  -  answer step's frames relocated to the middle index",
         [("swap_baseline", "true order", "frames in real order", None),
          ("swap_swapped", "relocated", "answer step -> middle", None)]),
    ]
    n_strips = sum(len(s) for _, s in sections)
    fig = plt.figure(figsize=(min(1.05 * max_frames + 2.2, 15), 1.05 * n_strips + 1.4))
    fig.suptitle(f"What each ACTION query sends to the model - {video['vid']}", fontsize=14, fontweight="bold", y=0.99)
    gs = fig.add_gridspec(n_strips, 1, hspace=0.95, left=0.20, right=0.985, top=0.90, bottom=0.04)
    row = 0
    for title, strips in sections:
        for j, (kind, label, sub, anchor) in enumerate(strips):
            ax = fig.add_subplot(gs[row])
            tiles = _action_tiles(video, kind, target, edge, dur, fps, max_frames, min_frames)
            _draw_strip(ax, tiles, label, sub, anchor_ts=anchor)
            if j == 0:
                ax.text(-0.15, 1.28, title, transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=10.5, fontweight="bold", color=ACCENT)
            row += 1
    handles = [Patch(facecolor="white", edgecolor=GOOD, lw=1.8, label="answer / edge step"),
               Patch(facecolor="#222", edgecolor="none", label="masked frame")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[demo] wrote {out}")


def print_prompts_action(aloader, video, fps, max_frames, min_frames):
    steps = video["steps"]; dur = video["duration"] or (steps[-1].end if steps else 1.0)
    target = _middle_step(steps, dur); edge = steps[0] if steps else None
    qs = _action_qs(aloader, video)
    kind_for = {"step_action": "step", "sequence_action": "seq", "ablation_action": "full", "position_swap_action": "swap_baseline"}
    bar = "=" * 78
    for exp in ACTION_ORDER:
        q = qs[exp]
        if q is None:
            continue
        tiles = _action_tiles(video, kind_for[exp], target, edge, dur, fps, max_frames, min_frames)
        print("\n" + bar)
        print(f"  {exp}   (video {video['vid']}, correct = option {q.correct + 1}: {q.choices[q.correct]})")
        print(bar)
        print(_build_prompt_text(q, tiles))
    print("\n" + bar)
    print("  [IMAGE] = JPEG frame sent inline (NO '(t=..s)' caption in the action suite).")
    print(bar)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", default=None, help="COIN video id (default: first sampled video)")
    ap.add_argument("--suite", choices=["timed", "action"], default="timed",
                    help="which test suite to illustrate (default: timed)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "temporal_config.yaml")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--no-frames", action="store_true", help="skip the frame contact sheet")
    ap.add_argument("--print-prompts", action="store_true",
                    help="print the exact prompt text for one example per experiment and exit")
    args = ap.parse_args()

    cfg = {}
    if args.config.exists():
        try:
            import yaml
            cfg = yaml.safe_load(args.config.read_text()) or {}
        except Exception:
            cfg = json.loads(args.config.read_text())
    coin_dir = Path(cfg.get("coin_dir", "data/eval/raw/coin"))
    n_frames = cfg.get("n_frames", args.n_frames)
    act = cfg.get("action", {}) if isinstance(cfg.get("action"), dict) else {}
    a_fps = act.get("fps", 0.15)
    a_maxf = act.get("max_frames", 16)
    a_minf = act.get("min_frames", 6)

    loader = CoinLoader(coin_dir, cfg.get("subset", "testing"), max_videos=None)
    video = get_video(loader, args.vid)
    out_dir = args.out_dir or (ROOT / "figures" / f"demo_{args.suite}_{video['vid']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[demo] suite={args.suite} video={video['vid']} task={video.get('task')} "
          f"steps={len(video['steps'])} duration={mmss(video['duration'])}\n[demo] figures -> {out_dir}")

    if args.suite == "action":
        aloader = ActionLoader(loader)
        if args.print_prompts:
            print_prompts_action(aloader, video, a_fps, a_maxf, a_minf)
            return
        fig_timeline_action(video, a_fps, a_maxf, a_minf, out_dir / "01_timeline.png")
        fig_task_cards_action(aloader, video, out_dir / "02_task_cards.png")
        if not args.no_frames:
            fig_conditions_action(video, a_fps, a_maxf, a_minf, out_dir / "03_query_conditions.png")
        print("\n[demo] done (action walkthrough). For results/charts across runs use scripts/analyze_runs.py.")
        return

    if args.print_prompts:
        print_prompts(loader, video, n_frames, cfg.get("min_in_step", 3))
        return

    fig_timeline(video, n_frames, out_dir / "01_timeline.png")
    fig_task_cards(loader, video, out_dir / "02_task_cards.png")
    if not args.no_frames:
        fig_conditions(loader, video, n_frames, cfg.get("min_in_step", 3), out_dir / "03_query_conditions.png")

    print("\n[demo] done (timed walkthrough). For results/charts across runs use scripts/analyze_runs.py.")


if __name__ == "__main__":
    main()
