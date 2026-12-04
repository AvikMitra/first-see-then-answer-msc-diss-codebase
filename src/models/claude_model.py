# claude wrapper via the Anthropic Messages API

from __future__ import annotations

import os
import time
from typing import Optional

from src.models.base_model import BaseModel, Reply

try:
    import anthropic
    _HAS_SDK = True
except ImportError:
    _HAS_SDK = False

SYSTEM = (
    "You are a precise visual analysis assistant evaluating a video presented as "
    "a sequence of timestamp-labelled frames. Use the whole sequence and the "
    "timestamps to reason about temporal order. For multiple-choice questions, "
    "finish with exactly one option number in parentheses, e.g. (2)."
)


class ClaudeModel(BaseModel):
    name = "claude"

    def __init__(
        self, api_key: Optional[str] = None, variant: str = "claude-sonnet-4-6",
        rpm: int = 20, retries: int = 3, retry_delay: float = 5.0,
        max_tokens: int = 256, temperature: float = 0.0, load: bool = True,
        **_ignored,
    ):
        super().__init__(rpm, retries, retry_delay)
        self.variant = variant
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.name = f"claude_{variant}"

        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not _HAS_SDK:
            self.log.warning("anthropic not installed: pip install anthropic")
            self.client = None
            return
        if not key:
            self.log.warning("no ANTHROPIC_API_KEY set")
        self.client = anthropic.Anthropic(api_key=key)
        self.log.info(f"Claude ready: {variant}")

    def _call(self, frameset, question: str, choices: list[str], qid: str) -> Reply:
        if self.client is None:
            raise RuntimeError("Claude client not initialised")

        frames = frameset.active()
        no_video = getattr(frameset, "no_video", False)
        if not frames and not no_video:
            raise ValueError(f"no active frames for {qid}")

        content = [{"type": "text", "text": self._intro_text(frameset)}]
        for n, f in enumerate(frames, 1):
            content.append({"type": "text", "text": self._frame_caption(n, f.ts, frameset.label_time)})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": f.b64()},
            })
        content.append({"type": "text", "text": self._question_text(question, choices, no_video=no_video)})

        t0 = time.monotonic()
        resp = self.client.messages.create(
            model=self.variant, max_tokens=self.max_tokens, temperature=self.temperature,
            system=SYSTEM, messages=[{"role": "user", "content": content}],
        )
        latency = time.monotonic() - t0

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        label, idx = self._parse(text, choices)

        return Reply(
            qid=qid, text=text, label=label, idx=idx, latency=latency, model=self.name,
            meta={"n_frames": len(frames), "n_masked": len(frameset.masked_frames())},
        )
