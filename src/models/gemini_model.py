# gemini wrapper via the Google Generative AI API

from __future__ import annotations

import base64
import os
import re
import time
from typing import Optional

from src.models.base_model import BaseModel, Reply

_SDK = None
try:
    from google import genai as _genai_new           # google-genai
    from google.genai import types as _genai_types
    _SDK = "new"
except ImportError:
    try:
        import google.generativeai as _genai_old      # google-generativeai (legacy)
        _SDK = "old"
    except ImportError:
        _SDK = None

SYSTEM = (
    "You are a precise visual analysis assistant evaluating a video presented as "
    "a sequence of frames in temporal order. Use the whole sequence to reason "
    "about temporal order. For multiple-choice questions, finish with exactly one "
    "option number in parentheses, e.g. (2)."
)

_DAILY_CAP_THRESHOLD_S = 300.0
# max per-item 429 retries
_RATE_LIMIT_RETRIES = 4


class GeminiModel(BaseModel):
    name = "gemini"

    def __init__(
        self, api_key: Optional[str] = None, variant: str = "gemini-3.1-flash-lite",
        rpm: int = 15, retries: int = 3, retry_delay: float = 5.0,
        max_tokens: int = 256, temperature: float = 0.0, load: bool = True,
        **_ignored,
    ):
        super().__init__(rpm, retries, retry_delay)
        self.variant = variant
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.name = f"gemini_{variant}"

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.client = None
        self._model = None
        if _SDK is None:
            self.log.warning("google-genai not installed: pip install google-genai")
            return
        if not key:
            self.log.warning("no GEMINI_API_KEY / GOOGLE_API_KEY set")
        if not load:
            self.log.info(f"Gemini dry mode (no client): {variant}")
            return
        if _SDK == "new":
            self.client = _genai_new.Client(api_key=key)
        else:  # legacy
            _genai_old.configure(api_key=key)
            self._model = _genai_old.GenerativeModel(variant, system_instruction=SYSTEM)
        self.log.info(f"Gemini ready ({_SDK} SDK): {variant}")

    def _call(self, frameset, question: str, choices: list[str], qid: str) -> Reply:
        if self.client is None and self._model is None:
            raise RuntimeError("Gemini client not initialised (missing SDK or key)")

        frames = frameset.active()
        no_video = getattr(frameset, "no_video", False)
        if not frames and not no_video:
            raise ValueError(f"no active frames for {qid}")

        parts: list[tuple[str, object]] = [("text", self._intro_text(frameset))]
        for n, f in enumerate(frames, 1):
            parts.append(("text", self._frame_caption(n, f.ts, frameset.label_time)))
            parts.append(("image", base64.b64decode(f.b64())))
        parts.append(("text", self._question_text(question, choices, no_video=no_video)))

        t0 = time.monotonic()
        text = self._generate_with_backoff(parts, qid)
        latency = time.monotonic() - t0

        label, idx = self._parse(text, choices)
        return Reply(
            qid=qid, text=text, label=label, idx=idx, latency=latency, model=self.name,
            meta={"n_frames": len(frames), "n_masked": len(frameset.masked_frames())},
        )

    def _generate_with_backoff(self, parts, qid: str) -> str:
        for attempt in range(1, _RATE_LIMIT_RETRIES + 1):
            try:
                return self._generate(parts)
            except Exception as e:
                if not _is_rate_limit(e):
                    raise  # real error -> let BaseModel.ask retry/record it
                delay = _retry_delay_from(e, self.retry_delay)
                if delay > _DAILY_CAP_THRESHOLD_S or attempt == _RATE_LIMIT_RETRIES:
                    # daily cap: emit a resumable error row
                    raise RuntimeError(
                        f"gemini rate limit not clearing for {qid} "
                        f"(suggested {delay:.0f}s); stop and resume after reset"
                    ) from e
                self.log.warning(f"429 on {qid}; honouring retry delay {delay:.0f}s "
                                 f"(attempt {attempt}/{_RATE_LIMIT_RETRIES})")
                time.sleep(delay)
        raise RuntimeError(f"gemini rate limit exhausted for {qid}")

    def _generate(self, parts) -> str:
        if _SDK == "new":
            contents = []
            for kind, payload in parts:
                if kind == "text":
                    contents.append(_genai_types.Part.from_text(text=payload))
                else:
                    contents.append(_genai_types.Part.from_bytes(data=payload, mime_type="image/jpeg"))
            resp = self.client.models.generate_content(
                model=self.variant, contents=contents,
                config=_genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM, max_output_tokens=self.max_tokens,
                    temperature=self.temperature,
                ),
            )
            return (getattr(resp, "text", "") or "").strip()
        # legacy SDK
        contents = []
        for kind, payload in parts:
            contents.append(payload if kind == "text" else {"mime_type": "image/jpeg", "data": payload})
        resp = self._model.generate_content(
            contents,
            generation_config={"max_output_tokens": self.max_tokens, "temperature": self.temperature},
        )
        return (getattr(resp, "text", "") or "").strip()


def _is_rate_limit(err: Exception) -> bool:
    if getattr(err, "code", None) == 429:
        return True
    s = f"{type(err).__name__}: {err}"
    return ("429" in s) or ("RESOURCE_EXHAUSTED" in s) or ("ResourceExhausted" in s) \
        or ("rate limit" in s.lower()) or ("quota" in s.lower())


def _retry_delay_from(err: Exception, default: float) -> float:
    s = str(err)
    m = re.search(r"retry.?delay['\":\s]*(?:seconds?['\":\s]*)?(\d+(?:\.\d+)?)", s, re.I)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*s(?:econds)?\b", s, re.I)
    return float(m.group(1)) if m else default
