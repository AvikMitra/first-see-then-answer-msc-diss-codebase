# experiment runner for the COIN temporal-reasoning test bed

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.utils import ensure_dirs, get_logger, TemporalQuery
from src.loaders import CoinLoader
from src.models import MODELS, get_model
from src.models import video_processor as vp
from src.models.base_model import Reply
from src.mitigations import (MITIGATIONS, cot_instruction, LOCALISE_QUESTION, SOFT_MARKER,
                             parse_fraction, spread_evenly, keep_frames)
from src.evaluation import (
    completed_qids, append_reply, load_all_replies, finalise,
    summarise_replies, mcnemar_correctness,
)

log = get_logger("runner")


def load_config(path: Path) -> dict:
    if not path.exists():
        log.warning(f"no config at {path}, using defaults")
        return _defaults()
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
            return yaml.safe_load(path.read_text())
        except ImportError:
            log.warning("pyyaml missing, trying json")
    return json.loads(path.read_text())


def _defaults() -> dict:
    return {
        "coin_dir": "data/eval/raw/coin", "subset": "testing",
        "max_videos": 20, "n_distractors": 3, "n_frames": 12, "min_in_step": 3,
        "models": [
            {"name": "claude", "kwargs": {"variant": "claude-sonnet-4-6"}},
            {"name": "qwen", "kwargs": {"model_id": "Qwen/Qwen2.5-VL-7B-Instruct"}},
        ],
    }


def _filter_pending(queries: List[TemporalQuery], done: set[str],
                    n_sub_calls: int, no_video: bool = False,
                    exp: str = "") -> List[TemporalQuery]:
    # skip queries already fully completed
    if no_video:
        suf = "__full" if exp in ABLATION_EXPS else ("__baseline" if exp in SWAP_EXPS else "")
        return [q for q in queries if f"{q.qid}{suf}" not in done]

    if n_sub_calls == 1:
        return [q for q in queries if q.qid not in done]

    suffix_sets = {
        2: ["__baseline", "__swapped"],
        3: ["__full", "__masked_step", "__masked_window"],
    }
    suffixes = suffix_sets[n_sub_calls]
    pending = []
    for q in queries:
        if not all(f"{q.qid}{suf}" in done for suf in suffixes):
            pending.append(q)
    return pending


ACTION_EXPS = {"step_action", "sequence_action", "ablation_action", "position_swap_action"}
SEQUENCE_EXPS = {"sequence_query", "sequence_action"}
ABLATION_EXPS = {"frame_ablation", "ablation_action"}
SWAP_EXPS = {"position_swap_query", "position_swap_action"}


def _fps_for(exp: str, fps):
    # fps sampling applies only to the action suite; timed suite keeps fixed n_frames
    return fps if (fps and exp in ACTION_EXPS) else None


def _control_window(full_fs, t_start, t_end, target_n_masked):
    # A same-duration time window of the SAME frameset, DISJOINT from the target step
    dur = full_fs.duration
    w = max(t_end - t_start, 1.0)
    cands = [dur / 2, w / 2, dur - w / 2, t_start / 2, (t_end + dur) / 2]
    best = None
    for c in cands:
        lo, hi = c - w / 2, c + w / 2
        if lo < 0 or hi > dur or not (hi <= t_start or lo >= t_end):
            continue
        n = len([f for f in full_fs.frames if lo <= f.ts <= hi])
        score = (abs(n - target_n_masked), abs(c - dur / 2))
        if best is None or score < best[0]:
            best = (score, lo, hi)
    return (best[1], best[2]) if best else None


def _full_frames(q, n_frames, min_in_step, fps, max_frames, matched=False):
    # frames for the 'full' / baseline condition
    if q.exp_type in ACTION_EXPS and not matched:
        return vp.extract_uniform(q.video_path, n=n_frames, fps=_fps_for(q.exp_type, fps),
                                  max_frames=max_frames, mark_step=(q.target.start, q.target.end))
    return vp.extract_guaranteed(q.video_path, q.target.start, q.target.end,
                                 n_frames=n_frames, min_in_step=min_in_step)


def _text_frames(q, label_time: bool):
    # No-video control: identical question, zero frames, no decoding
    duration = max((s.end for s in q.steps), default=0.0)
    return vp.text_only_frameset(q.video_path, duration, label_time=label_time)


_LOCALIZER = None


def _get_localizer():
    global _LOCALIZER
    if _LOCALIZER is None:
        from src.mitigations import SigLipLocalizer
        _LOCALIZER = SigLipLocalizer()
    return _LOCALIZER


def _anchor_text(q) -> str:
    # the step named in the question !answer then fall back to the question
    ref = getattr(q, "ref", None)
    return getattr(ref, "label", None) or q.question


def apply_mitigation(model, q, fs, mit: str, k: int):
    # transform the frameset and/or the question for one mitigation arm
    meta = {"mitigation": mit}
    if mit in ("none", ""):
        return fs, "", meta

    if mit == "cot":
        has_nota = any(c.strip().lower() == "none of the above" for c in q.choices)
        return fs, "\n\n" + cot_instruction(timed=fs.label_time, has_nota=has_nota), meta

    if fs.no_video or not fs.frames:
        meta["degenerate"] = "no frames to select"
        return fs, "", meta

    if mit == "baselinek":
        idx = spread_evenly(fs, k)
        meta.update(localizer="uniform-k", selected_idx=idx, k=k)
        return keep_frames(fs, idx), "", meta

    if mit == "retrieve":
        idx, diag = _get_localizer().select(fs, _anchor_text(q), k=k)
        meta.update(diag); meta["k"] = k
        if diag.get("peak_frac") is not None and getattr(q, "ref", None) and fs.duration:
            true_frac = ((q.ref.start + q.ref.end) / 2) / fs.duration
            meta["ref_true_frac"] = round(true_frac, 4)
            meta["loc_abs_err"] = round(abs(diag["peak_frac"] - true_frac), 4)
        return keep_frames(fs, idx), "", meta

    if mit in ("selfloc", "softloc"):
        # pass 1: localise
        probe = LOCALISE_QUESTION.format(step=_anchor_text(q))
        r1 = model.ask(fs, probe, [], -1, f"{q.qid}__loc")
        frac = parse_fraction(r1.text)
        meta.update(loc_text=(r1.text or "")[:400], loc_frac=frac)
        if frac is None:
            meta["degenerate"] = "unparsed localisation; falling back to uniform-k"
            idx = spread_evenly(fs, k)
        else:
            target_ts = frac * fs.duration
            centre = min(range(len(fs.frames)),
                         key=lambda i: abs(fs.frames[i].ts - target_ts))
            from src.mitigations.localizer import window_around
            idx = window_around(centre, k, len(fs.frames))
            meta.update(loc_target_ts=round(target_ts, 2), peak_idx=centre)
            if getattr(q, "ref", None) and fs.duration:
                true_frac = ((q.ref.start + q.ref.end) / 2) / fs.duration
                meta["ref_true_frac"] = round(true_frac, 4)
                meta["loc_abs_err"] = round(abs(frac - true_frac), 4)
        if mit == "softloc":
            meta.update(localizer="softloc", marked_idx=idx, k=k,
                        n_frames_kept=len(fs.active()))
            if frac is None:
                return fs, "", meta          # no window to name; degenerates to baseline
            hint = SOFT_MARKER.format(step=_anchor_text(q), lo=idx[0] + 1,
                                      hi=idx[-1] + 1, n=len(fs.frames))
            return fs, hint, meta
        meta.update(localizer="selfloc", selected_idx=idx, k=k)
        return keep_frames(fs, idx), "", meta

    raise ValueError(f"unknown mitigation {mit}")


def run_simple(model, queries: List[TemporalQuery], n_frames: int, min_in_step: int, dry: bool,
               fps=None, max_frames: int = 64, no_video: bool = False, matched: bool = False,
               mitigation: str = "none", select_k: int = 8) -> int:
    # step_query / sequence_query / step_action / sequence_action
    n_new = 0
    for i, q in enumerate(queries, 1):
        log.info(f"[{q.exp_type} {i}/{len(queries)}] {q.qid}")
        if dry:
            continue
        try:
            lt = q.exp_type not in ACTION_EXPS   # action suite hides timestamps
            if no_video:
                fs = _text_frames(q, lt)
            elif q.exp_type in SEQUENCE_EXPS:
                fs = vp.extract_uniform(q.video_path, n=n_frames,
                                        fps=_fps_for(q.exp_type, fps), max_frames=max_frames)
                fs.label_time = lt
            else:
                fs = _full_frames(q, n_frames, min_in_step, fps, max_frames, matched)
                fs.label_time = lt
            fs, suffix, mmeta = apply_mitigation(model, q, fs, mitigation, select_k)
            r = model.ask(fs, q.question + suffix, q.choices, q.correct, q.qid)
            r.meta.update(exp_type=q.exp_type, position=q.position, domain=q.domain,
                          no_video=no_video, n_frames_shown=len(fs.active()), **mmeta)
            append_reply(model.name, q.exp_type, r)
            n_new += 1
        except Exception as e:
            log.warning(f"skipping {q.qid}: {e}")
    return n_new


def run_ablation(model, queries: List[TemporalQuery], n_frames: int, min_in_step: int, dry: bool,
                 fps=None, max_frames: int = 64, no_video: bool = False, matched: bool = False) -> int:
    # frame_ablation / ablation_action: full / masked_step / masked_window, written
    n_new = 0
    for i, q in enumerate(queries, 1):
        exp = q.exp_type
        lt = exp not in ACTION_EXPS
        log.info(f"[{exp} {i}/{len(queries)}] {q.qid}")
        if dry:
            continue
        try:
            if no_video:
                fs = _text_frames(q, lt)
                r = model.ask(fs, q.question, q.choices, q.correct, f"{q.qid}__full")
                r.meta.update(exp_type=exp, cond="full", position=q.position, domain=q.domain,
                              no_video=True)
                append_reply(model.name, exp, r)
                n_new += 1
                continue

            full = _full_frames(q, n_frames, min_in_step, fps, max_frames, matched)
            full.label_time = lt
            r_full = model.ask(full, q.question, q.choices, q.correct, f"{q.qid}__full")
            r_full.meta.update(exp_type=exp, cond="full", position=q.position, domain=q.domain)
            append_reply(model.name, exp, r_full)
            n_new += 1

            step_masked = full.mask_in_target_step()
            step_masked.label_time = lt
            s = step_masked.summary()
            log.info(f"  {q.qid} masked_step range={s['masked_range_s']} dur={s['masked_duration_s']}s "
                     f"n_masked={s['n_masked']} (target step [{q.target.start:.1f}-{q.target.end:.1f}])")
            r_step = model.ask(step_masked, q.question, q.choices, q.correct, f"{q.qid}__masked_step")
            r_step.meta.update(exp_type=exp, cond="masked_step", position=q.position, domain=q.domain,
                               masked_range_s=s["masked_range_s"], masked_duration_s=s["masked_duration_s"])
            append_reply(model.name, exp, r_step)
            n_new += 1

            ctrl = _control_window(full, q.target.start, q.target.end,
                                   len(step_masked.masked_frames()))
            if ctrl is None:
                log.info(f"  {q.qid} masked_window SKIPPED (no window disjoint from the "
                         f"target step fits in this video)")
                continue
            lo, hi = ctrl
            window_masked = full.mask_window(lo, hi)
            window_masked.label_time = lt
            sw = window_masked.summary()
            log.info(f"  {q.qid} masked_window range={sw['masked_range_s']} dur={sw['masked_duration_s']}s "
                     f"n_masked={sw['n_masked']} (control window [{lo:.1f}-{hi:.1f}], "
                     f"target [{q.target.start:.1f}-{q.target.end:.1f}])")
            r_window = model.ask(window_masked, q.question, q.choices, q.correct, f"{q.qid}__masked_window")
            r_window.meta.update(exp_type=exp, cond="masked_window", position=q.position, domain=q.domain,
                                 masked_range_s=sw["masked_range_s"], masked_duration_s=sw["masked_duration_s"],
                                 control_window_s=[round(lo, 2), round(hi, 2)],
                                 n_masked_step=len(step_masked.masked_frames()),
                                 n_masked_window=sw["n_masked"])
            append_reply(model.name, exp, r_window)
            n_new += 1
        except Exception as e:
            log.warning(f"skipping {q.qid}: {e}")
    return n_new


def run_position_swap(model, queries: List[TemporalQuery], n_frames: int, min_in_step: int, dry: bool,
                      fps=None, max_frames: int = 64, no_video: bool = False, matched: bool = False) -> int:
    # position_swap_query / position_swap_action: baseline / swapped, written immediately
    n_new = 0
    for i, q in enumerate(queries, 1):
        exp = q.exp_type
        lt = exp not in ACTION_EXPS
        log.info(f"[{exp} {i}/{len(queries)}] {q.qid}")
        if dry:
            continue
        try:
            if no_video:
                fs = _text_frames(q, lt)
                r = model.ask(fs, q.question, q.choices, q.correct, f"{q.qid}__baseline")
                r.meta.update(exp_type=exp, cond="baseline", position=q.position, domain=q.domain,
                              no_video=True)
                append_reply(model.name, exp, r)
                n_new += 1
                continue

            baseline_fs = _full_frames(q, n_frames, min_in_step, fps, max_frames, matched)
            baseline_fs.label_time = lt
            r_base = model.ask(baseline_fs, q.question, q.choices, q.correct, f"{q.qid}__baseline")
            r_base.meta.update(exp_type=exp, cond="baseline", position=q.position, domain=q.domain)
            append_reply(model.name, exp, r_base)
            n_new += 1

            if exp in ACTION_EXPS and not matched:
                # relocate the marked step to the middle
                swapped_fs = vp.relocate_marked_to_middle(baseline_fs)
            else:
                swapped_fs = vp.extract_position_swap(q.video_path, q.target.start, q.target.end,
                                                      n_frames=n_frames, min_in_step=min_in_step)
            swapped_fs.label_time = lt
            r_swap = model.ask(swapped_fs, q.question, q.choices, q.correct, f"{q.qid}__swapped")
            r_swap.meta.update(exp_type=exp, cond="swapped", position=q.position, domain=q.domain)
            append_reply(model.name, exp, r_swap)
            n_new += 1
        except Exception as e:
            log.warning(f"skipping {q.qid}: {e}")
    return n_new


def _dicts_to_replies(dicts: List[dict]) -> List[Reply]:
    return [Reply(qid=d["qid"], text=d["text"], label=d["label"], idx=d["idx"], correct=d.get("correct"),
                  latency=d.get("latency", 0.0), model=d.get("model", ""), error=d.get("error"),
                  meta=d.get("meta", {})) for d in dicts]


def _scored(r: Reply) -> bool:
    # usable for accuracy/flip analysis: a real prediction and a real True/False
    return isinstance(r.correct, bool) and r.idx is not None and r.idx >= 0


def position_effect(replies: List[Reply]) -> dict:
    # pairs baseline/swapped by qid
    pairs: dict[str, dict] = {}
    for r in replies:
        base = r.qid.rsplit("__", 1)[0]
        pairs.setdefault(base, {})[r.meta.get("cond")] = r

    n_pairs = n_flips = n_scored = base_correct = swap_correct = 0
    base_flags, swap_flags = [], []
    for conds in pairs.values():
        b, s = conds.get("baseline"), conds.get("swapped")
        if b is None or s is None:
            continue
        n_pairs += 1
        if b.idx >= 0 and s.idx >= 0:
            n_flips += int(b.idx != s.idx)
        if _scored(b) and _scored(s):
            n_scored += 1
            base_correct += int(b.correct)
            swap_correct += int(s.correct)
            base_flags.append(bool(b.correct))
            swap_flags.append(bool(s.correct))

    base_acc = round(base_correct / n_scored, 4) if n_scored else None
    swap_acc = round(swap_correct / n_scored, 4) if n_scored else None
    drop = round(base_acc - swap_acc, 4) if (base_acc is not None and swap_acc is not None) else None
    mcnemar = mcnemar_correctness(base_flags, swap_flags) if n_scored else None
    return {
        "n_pairs": n_pairs,
        "flip_rate": round(n_flips / n_pairs, 4) if n_pairs else 0.0,
        "true_position_acc": base_acc,
        "swapped_acc": swap_acc,
        "drop": drop,
        "mcnemar": mcnemar,
    }


def flip_rate(replies: List[Reply]) -> dict:
    # pairs full/masked_step/masked_window by qid
    groups: dict[str, dict] = {}
    for r in replies:
        base = r.qid.rsplit("__", 1)[0]
        groups.setdefault(base, {})[r.meta.get("cond")] = r

    def _removed_frames(m: Reply) -> bool:
        # did masking remove at least one frame?
        return m.meta.get("masked_range_s") is not None

    def compare(cond: str) -> dict:
        n_pairs = n_flips = n_scored = full_correct = masked_correct = 0
        durations = []
        full_flags, masked_flags = [], []
        # pairs where masking removed >=1 frame
        eff_pairs = eff_flips = eff_full_correct = eff_masked_correct = 0
        eff_full_flags, eff_masked_flags = [], []
        for conds in groups.values():
            f, m = conds.get("full"), conds.get(cond)
            if f is None or m is None:
                continue
            n_pairs += 1
            flipped = (f.idx >= 0 and m.idx >= 0 and f.idx != m.idx)
            if f.idx >= 0 and m.idx >= 0:
                n_flips += int(flipped)
            scored = _scored(f) and _scored(m)
            if scored:
                n_scored += 1
                full_correct += int(f.correct)
                masked_correct += int(m.correct)
                full_flags.append(bool(f.correct))
                masked_flags.append(bool(m.correct))
            if m.meta.get("masked_duration_s") is not None:
                durations.append(m.meta["masked_duration_s"])
            if scored and _removed_frames(m):
                eff_pairs += 1
                if f.idx >= 0 and m.idx >= 0:
                    eff_flips += int(flipped)
                eff_full_correct += int(f.correct)
                eff_masked_correct += int(m.correct)
                eff_full_flags.append(bool(f.correct))
                eff_masked_flags.append(bool(m.correct))

        def _acc(c, n):
            return round(c / n, 4) if n else None

        def _drop(a, b):
            return round(a - b, 4) if (a is not None and b is not None) else None

        full_acc, masked_acc = _acc(full_correct, n_scored), _acc(masked_correct, n_scored)
        eff_full_acc, eff_masked_acc = _acc(eff_full_correct, eff_pairs), _acc(eff_masked_correct, eff_pairs)
        return {
            "n_pairs": n_pairs,
            "flip_rate": round(n_flips / n_pairs, 4) if n_pairs else 0.0,
            "full_acc": full_acc,
            "masked_acc": masked_acc,
            "drop": _drop(full_acc, masked_acc),
            "avg_masked_duration_s": round(sum(durations) / len(durations), 2) if durations else None,
            "mcnemar": mcnemar_correctness(full_flags, masked_flags) if n_scored else None,
            "effective": {
                "n_pairs": eff_pairs,
                "coverage": round(eff_pairs / n_scored, 4) if n_scored else None,
                "flip_rate": round(eff_flips / eff_pairs, 4) if eff_pairs else None,
                "full_acc": eff_full_acc,
                "masked_acc": eff_masked_acc,
                "drop": _drop(eff_full_acc, eff_masked_acc),
                "mcnemar": mcnemar_correctness(eff_full_flags, eff_masked_flags) if eff_pairs else None,
            },
        }

    return {"masked_step": compare("masked_step"), "masked_window": compare("masked_window")}


def by_position(replies: List[Reply]) -> dict:
    buckets: dict[str, list] = {"early": [], "middle": [], "late": []}
    for r in replies:
        if not _scored(r):
            continue
        buckets.setdefault(r.meta.get("position", "middle"), []).append(r)
    return {b: {"n": len(rs), "accuracy": round(sum(int(r.correct) for r in rs) / len(rs), 4) if rs else None}
            for b, rs in buckets.items()}


_N_SUB_CALLS = {"step_query": 1, "sequence_query": 1, "frame_ablation": 3, "position_swap_query": 2,
                "step_action": 1, "sequence_action": 1, "ablation_action": 3, "position_swap_action": 2}

_TIMED = ["step_query", "sequence_query", "frame_ablation", "position_swap_query"]
_ACTION = ["step_action", "sequence_action", "ablation_action", "position_swap_action"]


def _fmt(x) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "temporal_config.yaml")
    ap.add_argument("--suite", choices=["timed", "action"], default="timed",
                    help="timed = original timestamp-anchored questions; "
                         "action = natural-language order questions, no timestamps")
    ap.add_argument("--experiment", default="all",
                    help="step|sequence|ablation|swap|all")
    ap.add_argument("--model", choices=list(MODELS) + ["all"], default="all")
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--fps", type=float, default=None,
                    help="action suite: n_frames = round(fps*duration), clamped to "
                         "[--min-frames, --max-frames]")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-frames", type=int, default=None)
    ap.add_argument("--distractors", choices=["steps", "random"], default="steps",
                    help="action suite: distractor source")
    ap.add_argument("--mitigation", choices=MITIGATIONS, default="none",
                    help="mitigation arm; writes a separate _mit-<name> dir")
    ap.add_argument("--select-k", type=int, default=8,
                    help="frames kept by retrieve / selfloc / baselinek")
    ap.add_argument("--matched-sampling", action="store_true",
                    help="action suite: use the guaranteed-coverage sampler")
    ap.add_argument("--no-video", action="store_true",
                    help="send the questions with zero frames")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    if args.max_videos is not None:
        cfg["max_videos"] = args.max_videos

    loader = CoinLoader(Path(cfg["coin_dir"]), cfg.get("subset", "testing"), cfg.get("max_videos"))
    videos = loader.load_videos()
    log.info(f"loaded {len(videos)} COIN videos")

    nd = cfg.get("n_distractors", 3)
    # --experiment token -> exp_type(s)
    short = {"step": 0, "sequence": 1, "ablation": 2, "swap": 3}
    names = _ACTION if args.suite == "action" else _TIMED
    if args.experiment == "all":
        wanted = names
    elif args.experiment in short:
        wanted = [names[short[args.experiment]]]
    elif args.experiment in names:                 # also accept the full exp_type
        wanted = [args.experiment]
    else:
        raise SystemExit(f"--experiment {args.experiment!r} not valid; use step|sequence|ablation|swap|all")

    qsets: dict[str, List[TemporalQuery]] = {}
    if args.suite == "action":
        from src.loaders.action_loader import ActionLoader
        al = ActionLoader(loader, distractor_source=args.distractors)
        builders = {
            "step_action": lambda: al.step_action_queries(videos),
            "sequence_action": lambda: al.sequence_action_queries(videos),
            "ablation_action": lambda: al.ablation_action_queries(videos),
            "position_swap_action": lambda: al.position_swap_action_queries(videos),
        }
    else:
        builders = {
            "step_query": lambda: loader.step_queries(videos, nd),
            "sequence_query": lambda: loader.sequence_queries(videos),
            "frame_ablation": lambda: loader.ablation_queries(videos, nd),
            "position_swap_query": lambda: loader.position_swap_queries(videos, nd),
        }
    for exp in wanted:
        qsets[exp] = builders[exp]()

    model_cfgs = cfg["models"] if args.model == "all" else [m for m in cfg["models"] if m["name"] == args.model]
    if not model_cfgs:
        available = [m.get("name") for m in cfg.get("models", [])]
        raise SystemExit(
            f"--model {args.model!r} matched no entry in {args.config}.\n"
            f"    configured models: {available}\n"
            f"    Add a '- name: {args.model}' block under 'models:' in the config "
            f"(the model is registered in code, but the runner takes its kwargs from the config)."
        )
    n_frames, min_in_step = cfg.get("n_frames", 12), cfg.get("min_in_step", 3)
    # CLI overrides config
    fps = args.fps if args.fps is not None else cfg.get("fps")
    max_frames = args.max_frames if args.max_frames is not None else cfg.get("max_frames", 64)
    min_frames = args.min_frames if args.min_frames is not None else cfg.get("min_frames", 4)
    # each fps writes its own combo dir
    fps_suffix = f"_fps{fps:g}" if (fps and args.suite == "action") else ""
    matched = args.matched_sampling and args.suite == "action"
    if args.mitigation in ("cot", "selfloc", "softloc"):
        floors = ((("max_new_tokens", 1536), ("max_tokens", 2048))
                  if args.mitigation == "cot" else
                  (("max_new_tokens", 384), ("max_tokens", 768)))
        for m in cfg.get("models", []):
            kw = m.setdefault("kwargs", {})
            for key, floor in floors:
                if key in kw and kw[key] < floor:
                    log.info(f"{m['name']}: raising {key} {kw[key]} -> {floor} for "
                             f"--mitigation {args.mitigation}")
                    kw[key] = floor
    if args.matched_sampling and args.suite != "action":
        log.warning("--matched-sampling only affects the action suite; ignored for timed")

    for mc in model_cfgs:
        kwargs = dict(mc.get("kwargs", {}))
        if args.dry_run:
            kwargs["load"] = False  # construct without loading weights / touching GPU
        model = get_model(mc["name"])(**kwargs)
        model.name = (f"{model.name}{fps_suffix}"
                      f"{'_matched' if matched else ''}"
                      f"{('_mit-' + args.mitigation + f'-k{args.select_k}')
                         if args.mitigation not in ('none', '') else ''}"
                      f"{'_novideo' if args.no_video else ''}")
        log.info(f"=== {model.name} (suite={args.suite}, fps={fps}, max_frames={max_frames}) ===")

        for exp, queries in qsets.items():
            if not queries:
                log.warning(f"no queries for {exp}, skipping")
                continue

            done = completed_qids(model.name, exp)
            n_sub = 1 if args.no_video else _N_SUB_CALLS[exp]
            pending = _filter_pending(queries, done, n_sub,
                                      no_video=args.no_video, exp=exp)
            n_skipped = len(queries) - len(pending)
            if n_skipped:
                log.info(f"{exp}: {n_skipped}/{len(queries)} already completed, resuming with {len(pending)} pending")

            if args.dry_run:
                log.info(f"[dry-run] would run {exp} on {len(pending)} pending queries ({n_skipped} already done)")
                continue

            if not pending:
                log.info(f"{exp}: nothing pending, all queries already completed")
                n_new = 0
            elif exp in ABLATION_EXPS:
                n_new = run_ablation(model, pending, n_frames, min_in_step, args.dry_run, no_video=args.no_video,
                                     matched=matched,
                                     fps=fps, max_frames=max_frames)
            elif exp in SWAP_EXPS:
                n_new = run_position_swap(model, pending, n_frames, min_in_step, args.dry_run, no_video=args.no_video,
                                     matched=matched,
                                          fps=fps, max_frames=max_frames)
            else:
                n_new = run_simple(model, pending, n_frames, min_in_step, args.dry_run, no_video=args.no_video,
                                     matched=matched, mitigation=args.mitigation, select_k=args.select_k,
                                   fps=fps, max_frames=max_frames)

            # recompute over all replies
            all_dicts = load_all_replies(model.name, exp)
            if not all_dicts:
                continue
            all_replies = _dicts_to_replies(all_dicts)

            n_classes = 2 if exp in SEQUENCE_EXPS else (4 if exp in ACTION_EXPS else nd + 1)
            summary = summarise_replies(all_dicts, model=model.name, exp_type=exp, n_classes=n_classes)
            if args.no_video:
                summary["by_position"] = by_position(all_replies)
                summary["no_video"] = True
            elif exp in ABLATION_EXPS:
                summary["ablation"] = flip_rate(all_replies)
            elif exp in SWAP_EXPS:
                summary["position_effect"] = position_effect(all_replies)
            else:
                summary["by_position"] = by_position(all_replies)

            paths = finalise(model.name, exp, summary, n_new)
            print(f"\n[{model.name}/{exp}] n_total={summary['n_total']} scored={summary['n_scored']} "
                  f"(err={summary['n_error']}, unparsed={summary['n_unparsed']}, n_new={n_new}) "
                  f"acc={_fmt(summary['accuracy'])} (random={summary['random_base']})")
            if args.no_video:
                # no paired conditions: accuracy is the result
                print("  [no-video control] this accuracy is the procedural-prior floor "
                      "for these items -- compare it against the full-video run.")
                bp = summary.get("by_position") or {}
                for pos in ("early", "middle", "late"):
                    d = bp.get(pos) or {}
                    if d.get("n"):
                        print(f"    {pos:<7} n={d['n']:<4} acc={_fmt(d.get('accuracy'))}")
            elif exp in ABLATION_EXPS:
                for strat, a in summary["ablation"].items():
                    m = a.get("mcnemar") or {}
                    sig = "significant" if m.get("significant") else "not significant"
                    print(f"  [{strat}] flip_rate={a['flip_rate']:.3f} full_acc={_fmt(a['full_acc'])} "
                          f"masked_acc={_fmt(a['masked_acc'])} drop={_fmt(a.get('drop'))} "
                          f"avg_masked_s={a['avg_masked_duration_s']}")
                    print(f"    McNemar (all {a['n_pairs']} pairs): p={m.get('p_value')} ({sig}), "
                          f"full-only-correct={m.get('a_only_correct')}, masked-only-correct={m.get('b_only_correct')}")
                    eff = a.get("effective") or {}
                    if eff.get("n_pairs"):
                        em = eff.get("mcnemar") or {}
                        print(f"    effective (mask removed >=1 frame): n={eff['n_pairs']} "
                              f"coverage={_fmt(eff.get('coverage'))} full_acc={_fmt(eff.get('full_acc'))} "
                              f"masked_acc={_fmt(eff.get('masked_acc'))} drop={_fmt(eff.get('drop'))} "
                              f"flip_rate={_fmt(eff.get('flip_rate'))}; McNemar p={em.get('p_value')} "
                              f"(same discordant pairs as above)")
                    else:
                        print(f"    effective: 0 pairs masked >=1 frame "
                              f"(uniform sampling caught no target-step frames -- raise --fps or --max-frames)")
            elif exp in SWAP_EXPS:
                pe = summary["position_effect"]
                m = pe.get("mcnemar") or {}
                sig = "significant" if m.get("significant") else "not significant"
                print(f"  [true-position acc]     = {pe['true_position_acc']}")
                print(f"  [swapped-to-middle acc] = {pe['swapped_acc']}")
                print(f"  [drop attributable to presentation order] = {pe['drop']}")
                print(f"  McNemar: p={m.get('p_value')} ({sig}), "
                      f"baseline-only-correct={m.get('a_only_correct')}, swapped-only-correct={m.get('b_only_correct')}")
            else:
                bp = summary["by_position"]
                for pos in ("early", "middle", "late"):
                    cell = bp.get(pos, {})
                    print(f"  [{pos:6}] n={cell.get('n', 0)} acc={_fmt(cell.get('accuracy'))}")
            log.info(f"saved -> {paths['run_dir']}")


if __name__ == "__main__":
    main()
