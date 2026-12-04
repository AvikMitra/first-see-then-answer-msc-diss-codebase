#!/usr/bin/env python3
# report scored/unscored counts per run and flag missing video or no-video twins
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_runs import discover, scored, rows_for, base_condition, acc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--min-coverage", type=float, default=0.90,
                    help="flag combos scoring below this fraction of their rows")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    runs = discover(args.eval_dir)
    if not runs:
        raise SystemExit(f"no runs under {args.eval_dir}")

    rows, bad = [], []
    for r in sorted(runs, key=lambda r: r["combo"]):
        rw = r["rows"]
        n = len(rw)
        sc = len(scored(rw))
        err = sum(1 for x in rw if x.get("error"))
        unp = sum(1 for x in rw if not x.get("error")
                  and not isinstance(x.get("correct"), bool))
        trunc = sum(1 for x in rw if (x.get("meta") or {}).get("likely_truncated"))
        degen = sum(1 for x in rw if (x.get("meta") or {}).get("degenerate"))
        cov = sc / n if n else 0.0
        rec = {"combo": r["combo"], "variant": r["variant"], "suite": r["suite"],
               "task": r["task"], "arm": r["mitigation"],
               "condition": "no-video" if r["novideo"] else "video",
               "n_rows": n, "n_scored": sc, "coverage": round(cov, 4),
               "n_error": err, "n_unparsed": unp, "n_truncated": trunc,
               "n_degenerate": degen,
               "accuracy": round(acc(rw), 4) if sc else ""}
        rows.append(rec)
        if cov < args.min_coverage:
            bad.append(rec)

    # missing twins
    cells = defaultdict(dict)
    for r in runs:
        cells[(r["variant"], r["suite"], r["task"], r["mitigation"])][
            "novideo" if r["novideo"] else "video"] = r["combo"]
    orphans = [(k, list(v)[0]) for k, v in cells.items() if len(v) < 2]

    w = max(len(r["combo"]) for r in rows)
    print(f"\n{'combo':{w}}  {'cond':8} {'rows':>5} {'scored':>6} {'cov':>6} "
          f"{'err':>4} {'unp':>4} {'trunc':>5} {'degen':>5}  acc")
    for r in rows:
        flag = "  <-- LOW" if r["coverage"] < args.min_coverage else ""
        print(f"{r['combo']:{w}}  {r['condition']:8} {r['n_rows']:>5} {r['n_scored']:>6} "
              f"{r['coverage']:>6.3f} {r['n_error']:>4} {r['n_unparsed']:>4} "
              f"{r['n_truncated']:>5} {r['n_degenerate']:>5}  {r['accuracy']}{flag}")

    print(f"\n{'='*70}")
    if bad:
        print(f"\n{len(bad)} combo(s) below {args.min_coverage:.0%} coverage - DO NOT REPORT:")
        for r in bad:
            why = ("truncation" if r["n_truncated"] > r["n_error"]
                   else "errors" if r["n_error"] else "unparsed")
            print(f"  {r['combo']}")
            print(f"     scored {r['n_scored']}/{r['n_rows']} ({r['coverage']:.1%}), "
                  f"cause looks like {why}")
            if r["n_truncated"]:
                print(f"     -> raise max_new_tokens, delete the dir, re-run "
                      f"(resume keeps the truncated rows)")
    else:
        print("\nAll combos above the coverage threshold.")

    if orphans:
        print(f"\n{len(orphans)} cell(s) missing a twin - absent from every lift figure:")
        for (variant, suite, task, arm), have in orphans:
            print(f"  {variant} / {suite} / {task} / arm={arm}: only the "
                  f"{'no-video' if 'novideo' in have else 'video'} run exists")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        print(f"\nwrote {args.csv}")

    print()
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
