# loads COIN videos + step annotations, generates TemporalQuery objects

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional

from src.utils.logger import get_logger
from src.utils.temporal_query import TemporalQuery, Step

log = get_logger("coin")

MIN_STEPS = 4


def _mmss(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


class CoinLoader:
    def __init__(self, data_dir: Path, subset: str = "testing",
                 max_videos: Optional[int] = None, min_steps: int = MIN_STEPS, seed: int = 42,
                 frozen_vids: Optional[list[str]] = None):
        self.dir = Path(data_dir)
        self.subset = subset
        self.max_videos = max_videos
        self.min_steps = min_steps
        self.seed_value = seed
        self.rng = random.Random(seed)
        self.frozen_vids = frozen_vids
        if not self.dir.exists():
            log.warning(f"COIN dir not found: {self.dir}")

    def load_videos(self) -> List[dict]:
        ann_path = self.dir / "annotations" / "COIN.json"
        if not ann_path.exists():
            log.warning(f"missing {ann_path}")
            return []

        db = json.loads(ann_path.read_text()).get("database", {})
        video_dir = self.dir / "videos"
        out = []

        for vid, entry in db.items():
            if entry.get("subset", self.subset) != self.subset:
                continue
            steps = self._steps(entry.get("annotation", []))
            if len(steps) < self.min_steps:
                continue
            path = self._find(video_dir, vid)
            if path is None:
                continue
            out.append({
                "vid": vid, "path": path,
                "duration": entry.get("duration", steps[-1].end),
                "domain": str(entry.get("recipe_type", "unknown")),
                "task": entry.get("class", vid),
                "steps": steps,
            })

        if self.frozen_vids is not None:
            by_vid = {v["vid"]: v for v in out}
            frozen = [by_vid[vid] for vid in self.frozen_vids if vid in by_vid]
            missing = [vid for vid in self.frozen_vids if vid not in by_vid]
            if missing:
                log.warning(f"{len(missing)} frozen vids not found on disk (skipped): {missing[:5]}{'...' if len(missing) > 5 else ''}")
            log.info(f"loaded {len(frozen)}/{len(self.frozen_vids)} frozen videos (subset={self.subset})")
            return frozen

        def sort_key(v: dict) -> float:
            local_rng = random.Random(f"{self.seed_value}:{v['vid']}")
            return local_rng.random()

        out.sort(key=sort_key)

        if self.max_videos:
            out = out[: self.max_videos]
        log.info(f"loaded {len(out)} videos (subset={self.subset}, seed-stable sample)")
        return out

    def sample_vids(self) -> List[str]:
        # run load_videos() and return just the vid list, in selection order
        return [v["vid"] for v in self.load_videos()]


    @staticmethod
    def _step_question(ts: float) -> str:
        return (
            f"This is an instructional video. Considering the entire video and the "
            f"frame timestamps, which step is being performed at {_mmss(ts)} (t={ts:.1f}s)?"
        )

    @staticmethod
    def _sequence_question(label: str, anchor: float, dur: float) -> str:
        return (
            f"This is an instructional video of total duration {_mmss(dur)}. Considering "
            f"the entire video and the frame timestamps, has the step \"{label}\" been "
            f"completed at or before {_mmss(anchor)} (t={anchor:.1f}s)?"
        )


    def step_queries(self, videos: Optional[List[dict]] = None, n_distractors: int = 3) -> List[TemporalQuery]:
        # localized multiple-choice step identification
        videos = videos if videos is not None else self.load_videos()
        out = []
        for v in videos:
            steps, dur = v["steps"], v["duration"]
            if len(steps) < n_distractors + 1:
                continue
            for position, target in self._targets_by_position(steps, dur).items():
                pool = [s for s in steps if s.id != target.id]
                if len(pool) < n_distractors:
                    continue
                distractors = self.rng.sample(pool, n_distractors)

                choices = [target.label] + [d.label for d in distractors]
                order = list(range(len(choices)))
                self.rng.shuffle(order)
                shuffled = [choices[i] for i in order]
                correct = order.index(0)

                ts = target.mid()
                out.append(TemporalQuery(
                    qid=f"coin_{v['vid']}_step_{target.id:03d}", vid=v["vid"], video_path=v["path"],
                    task=str(v["task"]), domain=str(v["domain"]), exp_type="step_query",
                    steps=steps, target=target, ts=ts,
                    question=self._step_question(ts),
                    choices=shuffled, correct=correct, position=position,
                ))
        log.info(f"generated {len(out)} step_query items")
        return out

    def sequence_queries(self, videos: Optional[List[dict]] = None) -> List[TemporalQuery]:
        # binary yes/no over the WHOLE video
        videos = videos if videos is not None else self.load_videos()
        out = []
        for v in videos:
            steps, dur = v["steps"], v["duration"]
            target = self._middle_step(steps, dur)
            if target is None:
                continue

            earlier = [s for s in steps if s.end <= target.start]
            later = [s for s in steps if s.start >= target.end]
            if not earlier and not later:
                continue

            use_earlier = bool(earlier) and (not later or self.rng.random() < 0.5)
            ref = self.rng.choice(earlier) if use_earlier else self.rng.choice(later)
            anchor = ref.mid()
            happened = target.end <= anchor

            out.append(TemporalQuery(
                qid=f"coin_{v['vid']}_seq_{target.id:03d}_{ref.id:03d}", vid=v["vid"], video_path=v["path"],
                task=str(v["task"]), domain=str(v["domain"]), exp_type="sequence_query",
                steps=steps, target=target, ts=anchor, ref=ref,
                question=self._sequence_question(target.label, anchor, dur),
                choices=["Yes", "No"], correct=0 if happened else 1,
                position=self._bucket(target.mid(), dur),
                meta={"ref_relation": "before" if use_earlier else "after"},
            ))
        log.info(f"generated {len(out)} sequence_query items")
        return out

    def ablation_queries(self, videos: Optional[List[dict]] = None, n_distractors: int = 3) -> List[TemporalQuery]:
        # same localized items as step_queries, tagged frame_ablation for the full+masked passes
        qs = self.step_queries(videos, n_distractors)
        for q in qs:
            q.exp_type = "frame_ablation"
            q.qid = q.qid.replace("_step_", "_ablation_")
        log.info(f"generated {len(qs)} frame_ablation items")
        return qs

    def position_swap_queries(self, videos: Optional[List[dict]] = None, n_distractors: int = 3) -> List[TemporalQuery]:
        # targets the FIRST (edge) step of each video and asks the same localized question
        videos = videos if videos is not None else self.load_videos()
        out = []
        for v in videos:
            steps, dur = v["steps"], v["duration"]
            if len(steps) < n_distractors + 1:
                continue
            edge = steps[0]

            pool = [s for s in steps if s.id != edge.id]
            distractors = self.rng.sample(pool, n_distractors)
            choices = [edge.label] + [d.label for d in distractors]
            order = list(range(len(choices)))
            self.rng.shuffle(order)
            shuffled = [choices[i] for i in order]
            correct = order.index(0)

            ts = edge.mid()
            out.append(TemporalQuery(
                qid=f"coin_{v['vid']}_swap_{edge.id:03d}", vid=v["vid"], video_path=v["path"],
                task=str(v["task"]), domain=str(v["domain"]), exp_type="position_swap_query",
                steps=steps, target=edge, ts=ts,
                question=self._step_question(ts),
                choices=shuffled, correct=correct,
                position="early",
            ))
        log.info(f"generated {len(out)} position_swap_query items")
        return out

    def all_queries(self, n_distractors: int = 3) -> dict[str, List[TemporalQuery]]:
        videos = self.load_videos()
        return {
            "step_query": self.step_queries(videos, n_distractors),
            "sequence_query": self.sequence_queries(videos),
            "frame_ablation": self.ablation_queries(videos, n_distractors),
            "position_swap_query": self.position_swap_queries(videos, n_distractors),
        }


    def _steps(self, annotation: list) -> List[Step]:
        steps = [Step(i, a.get("label", f"step_{i}"), *a.get("segment", [0.0, 0.0])) for i, a in enumerate(annotation)]
        steps.sort(key=lambda s: s.start)
        for i, s in enumerate(steps):
            s.id = i
        return steps

    def _targets_by_position(self, steps: List[Step], dur: float) -> dict[str, Step]:
        # one target step per position bucket: the step whose midpoint is closest to that
        if dur <= 0:
            return {}
        centres = {"early": dur / 6, "middle": dur / 2, "late": 5 * dur / 6}
        chosen: dict[str, Step] = {}
        for pos, centre in centres.items():
            cands = [s for s in steps if self._bucket(s.mid(), dur) == pos]
            if cands:
                chosen[pos] = min(cands, key=lambda s: abs(s.mid() - centre))
        return chosen

    def _middle_step(self, steps: List[Step], dur: float) -> Optional[Step]:
        lo, hi = dur / 3, 2 * dur / 3
        cands = [s for s in steps if lo <= s.mid() <= hi]
        if not cands:
            return None
        centre = dur / 2
        return min(cands, key=lambda s: abs(s.mid() - centre))

    def _bucket(self, t: float, dur: float) -> str:
        if dur <= 0:
            return "middle"
        frac = t / dur
        return "early" if frac < 1 / 3 else "late" if frac > 2 / 3 else "middle"

    def _find(self, video_dir: Path, vid: str) -> Optional[Path]:
        for ext in (".mp4", ".mkv", ".webm", ".avi"):
            p = video_dir / f"{vid}{ext}"
            if p.exists():
                return p
        return None
