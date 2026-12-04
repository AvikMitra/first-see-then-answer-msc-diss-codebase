# base class for the model wrappers

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from src.utils.logger import get_logger

# answers end with \"(N)\"
ANSWER_INSTRUCTION = (
    "Think about the whole video, then give your final answer as the option "
    "number in parentheses, e.g. (2). Output exactly one option number as your "
    "final answer."
)

NO_VIDEO_ANSWER_INSTRUCTION = (
    "Choose the option you judge most likely, then give your final answer as the "
    "option number in parentheses, e.g. (2). Output exactly one option number as "
    "your final answer."
)


@dataclass
class Reply:
    qid: str
    text: str
    label: str
    idx: int
    correct: Optional[bool] = None
    latency: float = 0.0
    model: str = ""
    error: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "qid": self.qid, "text": self.text, "label": self.label, "idx": self.idx,
            "correct": self.correct, "latency": self.latency, "model": self.model,
            "error": self.error, "meta": self.meta,
        }


class BaseModel(ABC):
    name = "base"

    def __init__(self, rpm: int = 20, retries: int = 3, retry_delay: float = 5.0):
        self.rpm = rpm
        self.retries = retries
        self.retry_delay = retry_delay
        self.log = get_logger(f"model.{self.name}")
        self._min_gap = 60.0 / rpm if rpm > 0 else 0.0
        self._last_call = 0.0

    def ask(self, frameset, question: str, choices: list[str], correct: int = -1, qid: str = "") -> Reply:
        # send a FrameSet + question to the model, with rate limiting and retries
        self._wait()
        reply: Optional[Reply] = None
        err: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                reply = self._call(frameset, question, choices, qid)
                self._last_call = time.monotonic()
                break
            except Exception as e:
                err = e
                self.log.warning(f"attempt {attempt}/{self.retries} failed for {qid}: {e}")
                if attempt < self.retries:
                    time.sleep(self.retry_delay)

        if reply is None:
            self.log.error(f"all retries failed for {qid}")
            reply = Reply(qid=qid, text="", label="unknown", idx=-1, model=self.name, error=str(err))

        if correct is not None and correct >= 0:
            reply.correct = (reply.idx == correct) if reply.idx >= 0 else None

        if reply.idx < 0 and len(reply.text or "") > 200 and "(" not in (reply.text or "")[-40:]:
            reply.meta["likely_truncated"] = True

        reply.meta.setdefault("choices", list(choices))
        reply.meta["correct_idx"] = correct
        return reply

    @abstractmethod
    def _call(self, frameset, question: str, choices: list[str], qid: str) -> Reply:
        ...

    def _wait(self) -> None:
        gap = self._min_gap - (time.monotonic() - self._last_call)
        if gap > 0:
            time.sleep(gap)


    def _intro_text(self, frameset) -> str:
        if getattr(frameset, "no_video", False):
            base = (
                "You are asked about a single instructional video, but NO frames "
                "from the video are provided and you cannot see it. Answer using "
                "only your general knowledge of how such tasks are usually carried "
                "out, and the wording of the question itself. Give your best answer "
                "even though the video is not available."
            )
            if getattr(frameset, "label_time", True) and frameset.duration:
                base += f" The video's total duration is {frameset.duration:.0f} seconds."
            return base
        n = len(frameset.active())
        if getattr(frameset, "label_time", True):
            return (
                f"You are shown {n} still frames sampled in temporal order from a single "
                f"video whose total duration is {frameset.duration:.0f} seconds. Each frame "
                f"is labelled with its timestamp in the video. Moments between the labelled "
                f"timestamps are not shown; reason about them from the surrounding frames."
            )
        return (
            f"You are shown {n} still frames taken from a single video, presented in the "
            f"order they occur. Reason about the order of actions purely from the frames."
        )

    @staticmethod
    def _frame_caption(display_num: int, ts: float, label_time: bool = True) -> str:
        return f"Frame {display_num} (t={ts:.1f}s):" if label_time else f"Frame {display_num}:"

    def _question_text(self, question: str, choices: list[str], no_video: bool = False) -> str:
        if not choices:
            return question
        opts = "\n".join(f"({i + 1}) {c}" for i, c in enumerate(choices))
        instruction = NO_VIDEO_ANSWER_INSTRUCTION if no_video else ANSWER_INSTRUCTION
        return f"{question}\n\nOptions:\n{opts}\n\n{instruction}"


    @staticmethod
    def _parse(text: str, choices: list[str]) -> tuple[str, int]:
        # map free-text model output to a choice index
        if not text:
            return "unknown", -1
        n = len(choices)
        if n == 0:
            return "unknown", -1

        def ok(v: int) -> bool:
            return 1 <= v <= n

        # last in-range \"(N)\"
        paren = [int(t) for t in re.findall(r"\((\d{1,2})\)", text)]
        for v in reversed(paren):
            if ok(v):
                return choices[v - 1].lower(), v - 1

        # 2) "option 3" / "answer: 3" / "choice #3"
        kw = [int(t) for t in re.findall(r"(?:option|answer|choice)\s*[:#]?\s*(\d{1,2})", text, re.I)]
        for v in reversed(kw):
            if ok(v):
                return choices[v - 1].lower(), v - 1

        if len(text) <= 200:
            bare = {int(t) for t in re.findall(r"(?<!\d)(\d{1,2})(?!\d)", text) if ok(int(t))}
            if len(bare) == 1:
                v = bare.pop()
                return choices[v - 1].lower(), v - 1

        if len(text) <= 200:
            low = text.lower()
            hits = [(len(c), i, c) for i, c in enumerate(choices) if c.lower() in low]
            if hits:
                hits.sort(reverse=True)
                _, i, c = hits[0]
                return c.lower(), i

        return "unknown", -1

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name})"
