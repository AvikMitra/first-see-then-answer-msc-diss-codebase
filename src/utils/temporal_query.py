# TemporalQuery - one test item for the Lost-in-the-Middle experiments

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal, Optional

ExpType = Literal["step_query", "sequence_query", "frame_ablation", "position_swap_query",
                  "step_action", "sequence_action", "ablation_action", "position_swap_action"]


@dataclass
class Step:
    # one annotated COIN step
    id: int
    label: str
    start: float
    end: float

    def mid(self) -> float:
        return (self.start + self.end) / 2

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        return cls(**d)


@dataclass
class TemporalQuery:
    qid: str
    vid: str
    video_path: Path
    task: str
    domain: str
    exp_type: ExpType
    steps: list[Step]
    target: Step
    question: str
    choices: list[str]
    correct: int
    ts: Optional[float] = None        # anchor timestamp (sequence_query only)
    ref: Optional[Step] = None        # reference step (sequence_query only)
    mask_n: Optional[int] = None      # frames masked (frame_ablation only)
    position: Literal["early", "middle", "late"] = "middle"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.video_path = Path(self.video_path)
        if self.exp_type not in ("step_query", "sequence_query", "frame_ablation", "position_swap_query",
                                 "step_action", "sequence_action", "ablation_action", "position_swap_action"):
            raise ValueError(f"bad exp_type {self.exp_type!r}")
        if not (0 <= self.correct < len(self.choices)):
            raise ValueError(f"correct={self.correct} out of range for {len(self.choices)} choices")
        if self.exp_type == "sequence_query" and self.ts is None:
            raise ValueError("sequence_query needs ts")

    def duration(self) -> float:
        return max((s.end for s in self.steps), default=0.0)

    def exists(self) -> bool:
        return self.video_path.exists()

    def answer(self) -> str:
        return self.choices[self.correct]

    def to_dict(self) -> dict:
        d = {
            "qid": self.qid, "vid": self.vid, "video_path": str(self.video_path),
            "task": self.task, "domain": self.domain, "exp_type": self.exp_type,
            "steps": [s.to_dict() for s in self.steps], "target": self.target.to_dict(),
            "question": self.question, "choices": self.choices, "correct": self.correct,
            "ts": self.ts, "ref": self.ref.to_dict() if self.ref else None,
            "mask_n": self.mask_n, "position": self.position, "meta": self.meta,
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TemporalQuery":
        d = dict(d)
        d["video_path"] = Path(d["video_path"])
        d["steps"] = [Step.from_dict(s) for s in d["steps"]]
        d["target"] = Step.from_dict(d["target"])
        if d.get("ref"):
            d["ref"] = Step.from_dict(d["ref"])
        return cls(**d)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "TemporalQuery":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        return f"TemporalQuery({self.qid}, {self.exp_type}, {self.position})"
