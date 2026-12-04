# action query suite

from __future__ import annotations

import random
from typing import List, Optional

from src.loaders.coin_loader import CoinLoader
from src.utils.logger import get_logger
from src.utils.temporal_query import TemporalQuery, Step

log = get_logger("action_loader")

NOTA = "None of the above"


class ActionLoader:
    # builds the four no-timestamp experiments from COIN videos

    def __init__(self, coin: CoinLoader, seed: int = 1234,
                 distractor_source: str = "steps"):
        # coin : a configured CoinLoader (used only to load videos + reuse Step parsing)
        self.coin = coin
        self.rng = random.Random(seed)
        self.distractor_source = distractor_source
        self._label_pool: Optional[list[str]] = None


    @staticmethod
    def _after_q(ref: str) -> str:
        return (f"This is an instructional video showing a sequence of steps. Watching the "
                f"whole video, which step is performed IMMEDIATELY AFTER this step: \"{ref}\"?")

    @staticmethod
    def _before_q(ref: str) -> str:
        return (f"This is an instructional video showing a sequence of steps. Watching the "
                f"whole video, which step is performed IMMEDIATELY BEFORE this step: \"{ref}\"?")

    @staticmethod
    def _order_q(a: str, b: str) -> str:
        return (f"This is an instructional video showing a sequence of steps. Watching the "
                f"whole video, does the step \"{a}\" happen BEFORE the step \"{b}\"?")


    def step_action_queries(self, videos: Optional[List[dict]] = None) -> List[TemporalQuery]:
        # 'Which step comes immediately after/before X?' 4-way MC incl
        videos = self._videos(videos)
        out = []
        for v in videos:
            steps = v["steps"]
            if len(steps) < 3:
                continue
            # one relational item per bucket
            for position, target in self._targets_by_position(steps, v["duration"]).items():
                item = self._relational_item(v, target, position, "step_action", "stepact")
                if item is not None:
                    out.append(item)
            # one edge item whose answer is None-of-the-above
            out.append(self._nota_item(v, "step_action", "stepactNOTA"))
        out = [q for q in out if q is not None]
        log.info(f"generated {len(out)} step_action items")
        return out

    def sequence_action_queries(self, videos: Optional[List[dict]] = None) -> List[TemporalQuery]:
        # 'Does step A happen before step B?'  Yes/No, balanced
        videos = self._videos(videos)
        out = []
        for v in videos:
            steps, dur = v["steps"], v["duration"]
            mid = self._middle_step(steps, dur)
            others = [s for s in steps if s.id != mid.id] if mid else []
            if mid is None or not others:
                continue
            other = self.rng.choice(others)
            earlier, later = (mid, other) if mid.start < other.start else (other, mid)
            if self.rng.random() < 0.5:
                a, b, yes = earlier, later, True
            else:
                a, b, yes = later, earlier, False
            out.append(TemporalQuery(
                qid=f"coin_{v['vid']}_seqact_{a.id:03d}_{b.id:03d}", vid=v["vid"], video_path=v["path"],
                task=str(v["task"]), domain=str(v["domain"]), exp_type="sequence_action",
                steps=steps, target=a, ref=b, ts=a.mid(),
                question=self._order_q(a.label, b.label),
                choices=["Yes", "No"], correct=0 if yes else 1,
                position=self._bucket(a.mid(), dur), meta={"a_id": a.id, "b_id": b.id},
            ))
        log.info(f"generated {len(out)} sequence_action items")
        return out

    def ablation_action_queries(self, videos: Optional[List[dict]] = None) -> List[TemporalQuery]:
        # same items as step_action (excluding the NOTA-edge items, which have no single target
        qs = [q for q in self.step_action_queries(videos) if q.meta.get("answer") != NOTA]
        for q in qs:
            q.exp_type = "ablation_action"
            q.qid = q.qid.replace("_stepact_", "_ablact_")
        log.info(f"generated {len(qs)} ablation_action items")
        return qs

    def position_swap_action_queries(self, videos: Optional[List[dict]] = None) -> List[TemporalQuery]:
        # relational question whose answer is the EDGE step; its frames get relocated to the
        videos = self._videos(videos)
        out = []
        for v in videos:
            steps = v["steps"]
            if len(steps) < 3:
                continue
            edge = steps[0]
            item = self._relational_item(v, edge, "early", "position_swap_action", "swapact")
            if item is not None:
                out.append(item)
        log.info(f"generated {len(out)} position_swap_action items")
        return out

    def all_action_queries(self) -> dict[str, List[TemporalQuery]]:
        videos = self._videos(None)
        return {
            "step_action": self.step_action_queries(videos),
            "sequence_action": self.sequence_action_queries(videos),
            "ablation_action": self.ablation_action_queries(videos),
            "position_swap_action": self.position_swap_action_queries(videos),
        }


    def _relational_item(self, v: dict, target: Step, position: str,
                         exp_type: str, qid_tag: str) -> Optional[TemporalQuery]:
        # MC item whose correct answer is `target` (a real adjacent step)
        steps = v["steps"]
        has_pred = target.id - 1 >= 0
        has_succ = target.id + 1 < len(steps)
        if not (has_pred or has_succ):
            return None
        use_after = self.rng.random() < 0.5 if (has_pred and has_succ) else has_pred
        if use_after:
            ref = steps[target.id - 1]; question = self._after_q(ref.label)
        else:
            ref = steps[target.id + 1]; question = self._before_q(ref.label)

        distractors = self._distractors(v, exclude={target.label, ref.label}, k=2)
        if len(distractors) < 2:
            return None
        choices = [target.label] + distractors + [NOTA]
        correct = self._shuffle(choices, answer=target.label)
        return TemporalQuery(
            qid=f"coin_{v['vid']}_{qid_tag}_{target.id:03d}", vid=v["vid"], video_path=v["path"],
            task=str(v["task"]), domain=str(v["domain"]), exp_type=exp_type,
            steps=steps, target=target, ref=ref, ts=target.mid(),
            question=question, choices=choices, correct=correct, position=position,
            meta={"relation": "after" if use_after else "before", "ref_id": ref.id,
                  "answer": target.label},
        )

    def _nota_item(self, v: dict, exp_type: str, qid_tag: str) -> Optional[TemporalQuery]:
        # edge item whose correct answer is 'None of the above' (nothing after last / before
        steps = v["steps"]
        if len(steps) < 3:
            return None
        if self.rng.random() < 0.5:
            ref = steps[-1]; question = self._after_q(ref.label)   # nothing after the last step
        else:
            ref = steps[0]; question = self._before_q(ref.label)   # nothing before the first step
        distractors = self._distractors(v, exclude={ref.label}, k=3)
        if len(distractors) < 3:
            distractors = self._distractors(v, exclude={ref.label}, k=2)
            if len(distractors) < 2:
                return None
        choices = distractors + [NOTA]
        correct = self._shuffle(choices, answer=NOTA)
        return TemporalQuery(
            qid=f"coin_{v['vid']}_{qid_tag}_{ref.id:03d}", vid=v["vid"], video_path=v["path"],
            task=str(v["task"]), domain=str(v["domain"]), exp_type=exp_type,
            steps=steps, target=ref, ref=ref, ts=ref.mid(),
            question=question, choices=choices, correct=correct,
            position=self._bucket(ref.mid(), v["duration"]),
            meta={"relation": "edge", "ref_id": ref.id, "answer": NOTA},
        )

    def _distractors(self, v: dict, exclude: set[str], k: int) -> list[str]:
        if self.distractor_source == "random":
            pool = [l for l in self._labels() if l not in exclude]
        else:
            pool = [s.label for s in v["steps"] if s.label not in exclude]
        pool = list(dict.fromkeys(pool))  # dedupe, keep order-stability
        if len(pool) <= k:
            return pool
        return self.rng.sample(pool, k)

    def _shuffle(self, choices: list[str], answer: str) -> int:
        order = list(range(len(choices)))
        self.rng.shuffle(order)
        shuffled = [choices[i] for i in order]
        choices[:] = shuffled
        return choices.index(answer)


    def _videos(self, videos: Optional[List[dict]]) -> List[dict]:
        return videos if videos is not None else self.coin.load_videos()

    def _labels(self) -> list[str]:
        if self._label_pool is None:
            self._label_pool = sorted({s.label for v in self.coin.load_videos() for s in v["steps"]})
        return self._label_pool

    def _bucket(self, t: float, dur: float) -> str:
        if dur <= 0:
            return "middle"
        frac = t / dur
        return "early" if frac < 1 / 3 else "late" if frac > 2 / 3 else "middle"

    def _middle_step(self, steps: List[Step], dur: float) -> Optional[Step]:
        if not steps:
            return None
        lo, hi = dur / 3, 2 * dur / 3
        cands = [s for s in steps if lo <= s.mid() <= hi] or steps
        return min(cands, key=lambda s: abs(s.mid() - dur / 2))

    def _targets_by_position(self, steps: List[Step], dur: float) -> dict[str, Step]:
        if dur <= 0:
            return {}
        centres = {"early": dur / 6, "middle": dur / 2, "late": 5 * dur / 6}
        chosen: dict[str, Step] = {}
        for pos, centre in centres.items():
            cands = [s for s in steps if self._bucket(s.mid(), dur) == pos]
            if cands:
                chosen[pos] = min(cands, key=lambda s: abs(s.mid() - centre))
        return chosen
