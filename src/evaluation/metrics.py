# accuracy, F1, ECE, McNemar

import math
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger("metrics")


def accuracy(y_true: List[int], y_pred: List[int], balanced: bool = True) -> float:
    if len(y_true) != len(y_pred) or not y_true:
        return 0.0
    if not balanced:
        return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

    correct, total = defaultdict(int), defaultdict(int)
    for t, p in zip(y_true, y_pred):
        total[t] += 1
        correct[t] += int(t == p)
    recalls = [correct[c] / total[c] for c in total]
    return sum(recalls) / len(recalls)


def macro_f1(y_true: List[int], y_pred: List[int], labels: Optional[List[int]] = None) -> float:
    labels = labels or sorted(set(y_true))
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def ece(y_true: List[int], y_pred: List[int], conf: List[float], n_bins: int = 10) -> float:
    # expected Calibration Error - a confidently-wrong model scores worse than an unsure one
    if not (len(y_true) == len(y_pred) == len(conf)) or not y_true:
        return 0.0
    bin_size, n, total = 1.0 / n_bins, len(y_true), 0.0
    for b in range(n_bins):
        lo, hi = b * bin_size, (b + 1) * bin_size
        last = b == n_bins - 1
        idx = [i for i, c in enumerate(conf) if lo <= c <= hi] if last else \
              [i for i, c in enumerate(conf) if lo <= c < hi]
        if not idx:
            continue
        acc = sum(y_true[i] == y_pred[i] for i in idx) / len(idx)
        avg_conf = sum(conf[i] for i in idx) / len(idx)
        total += (len(idx) / n) * abs(acc - avg_conf)
    return total


def mcnemar(y_true: List[int], pred_a: List[int], pred_b: List[int]) -> Tuple[float, float]:
    # paired test for comparing two models on the same items
    n01 = sum(a != t and b == t for t, a, b in zip(y_true, pred_a, pred_b))
    n10 = sum(a == t and b != t for t, a, b in zip(y_true, pred_a, pred_b))
    if n01 + n10 == 0:
        return 0.0, 1.0
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return chi2, _chi2_sf(chi2)


def mcnemar_correctness(correct_a: List[bool], correct_b: List[bool]) -> dict:
    # paired test directly on correctness flags, for comparing two CONDITIONS (e.g.
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have the same length (paired)")
    n10 = sum(a and not b for a, b in zip(correct_a, correct_b))
    n01 = sum(b and not a for a, b in zip(correct_a, correct_b))
    n_pairs = len(correct_a)
    if n01 + n10 == 0:
        return {"n_pairs": n_pairs, "n_discordant": 0, "a_only_correct": n10, "b_only_correct": n01,
                "chi2": 0.0, "p_value": 1.0, "significant": False}
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = _chi2_sf(chi2)
    return {"n_pairs": n_pairs, "n_discordant": n01 + n10, "a_only_correct": n10, "b_only_correct": n01,
            "chi2": round(chi2, 4), "p_value": round(p, 4), "significant": p < 0.05}


def random_baseline(n_classes: int = 2) -> float:
    return 1.0 / n_classes


def human_gap(human_acc: float, vlm_acc: float) -> float:
    return human_acc - vlm_acc


def summarise(y_true, y_pred, conf=None, human_acc=None, model="model", phase="eval", n_classes: int = 2) -> dict:
    s = {
        "phase": phase, "model": model, "n": len(y_true),
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "random_base": round(random_baseline(n_classes), 4),
    }
    if conf is not None:
        s["ece"] = round(ece(y_true, y_pred, conf), 4)
    if human_acc is not None:
        gap = human_gap(human_acc, s["accuracy"])
        s["human_acc"], s["human_gap"], s["significant"] = round(human_acc, 4), round(gap, 4), gap >= 0.15
    log.info(f"[{phase}] {model} - acc={s['accuracy']:.3f} f1={s['macro_f1']:.3f}")
    return s


def _chi2_sf(x: float) -> float:
    # Chi-squared survival function for df=1, no scipy dependency
    z = math.sqrt(x / 2)
    t = 1 / (1 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return poly * math.exp(-(z ** 2))


def _is_scored(r: dict) -> bool:
    # A reply counts toward accuracy only if it produced a real True/False
    return isinstance(r.get("correct"), bool)


def score_replies(replies: List[dict]) -> dict:
    scored = [r for r in replies if _is_scored(r)]
    n_total = len(replies)
    n_scored = len(scored)
    n_error = sum(1 for r in replies if r.get("error"))
    n_unparsed = sum(1 for r in replies if not r.get("error") and not _is_scored(r))
    n_correct = sum(1 for r in scored if r["correct"])
    acc = round(n_correct / n_scored, 4) if n_scored else None
    return {
        "n_total": n_total, "n_scored": n_scored, "n_error": n_error,
        "n_unparsed": n_unparsed, "n_correct": n_correct, "accuracy": acc,
    }


def summarise_replies(replies: List[dict], model: str = "model",
                      exp_type: str = "", n_classes: int = 2) -> dict:
    # headline summary for an experiment, scored over usable replies only
    s = score_replies(replies)
    s.update({
        "phase": "eval", "model": model, "exp_type": exp_type,
        "n": s["n_total"], "random_base": round(random_baseline(n_classes), 4),
    })
    acc = s["accuracy"]
    log.info(f"[eval] {model}/{exp_type} acc={acc if acc is not None else 'n/a'} "
             f"(scored {s['n_scored']}/{s['n_total']}, {s['n_error']} err, {s['n_unparsed']} unparsed)")
    return s
