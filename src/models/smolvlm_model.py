# SmolVLM wrapper via HuggingFace Transformers - small, fast, runs locally

from __future__ import annotations

import time
from typing import Optional

from src.models.base_model import BaseModel, Reply

try:
    import torch
    from transformers import AutoProcessor
    # transformers 5 renamed this class
    try:
        from transformers import AutoModelForImageTextToText as _AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as _AutoVLM
    from PIL import Image
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

SYSTEM = (
    "You are a precise visual analysis assistant. You are shown timestamp-"
    "labelled frames from a video in temporal order. Use the whole sequence and "
    "the timestamps to reason about order. For multiple-choice questions, finish "
    "with exactly one option number in parentheses, e.g. (2)."
)


class SmolVLMModel(BaseModel):
    name = "smolvlm"

    def __init__(
        self, model_id: str = "HuggingFaceTB/SmolVLM-Instruct", device: str = "auto",
        rpm: int = 60, retries: int = 2, retry_delay: float = 2.0,
        max_new_tokens: int = 128, load: bool = True, **_ignored,
    ):
        super().__init__(rpm, retries, retry_delay)
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        suffix = f"_{device}" if device and device != "auto" else ""
        self.name = f"smolvlm_{model_id.split('/')[-1]}{suffix}"
        self.proc = None
        self.model = None

        if not load:
            self.log.info(f"{self.name}: constructed without loading weights (dry mode)")
            return
        if not _HAS_TF:
            self.log.warning("install: pip install 'transformers>=4.46' accelerate pillow torch")
            return
        self._load()

    def _device_map(self):
        d = (self.device or "auto").lower()
        if d in ("mps", "mac"):
            return {"": "mps"}
        if d == "cpu":
            return "cpu"
        return "auto"  # cuda / auto

    def _load(self) -> None:
        self.log.info(f"loading {self.model_id} on {self.device}")
        self.proc = AutoProcessor.from_pretrained(self.model_id)
        # one image per frame, no tiling
        try:
            self.proc.image_processor.do_image_splitting = False
        except Exception:
            self.log.warning("could not disable image splitting; token counts may be high")
        dtype = torch.float32 if self._device_map() == {"": "mps"} else torch.bfloat16
        kw = {"device_map": self._device_map()}
        try:
            import inspect
            from transformers import PreTrainedModel
            params = inspect.signature(PreTrainedModel.from_pretrained).parameters
            kw["dtype" if "dtype" in params else "torch_dtype"] = dtype
        except Exception:
            kw["torch_dtype"] = dtype
        self.model = _AutoVLM.from_pretrained(self.model_id, **kw)
        self.model.eval()
        self.log.info("SmolVLM ready")

    def _call(self, frameset, question: str, choices: list[str], qid: str) -> Reply:
        if self.model is None:
            raise RuntimeError("SmolVLM not loaded")

        frames = frameset.active()
        no_video = getattr(frameset, "no_video", False)
        if not frames and not no_video:
            raise ValueError(f"no active frames for {qid}")
        imgs = [Image.open(f.path).convert("RGB") for f in frames]

        # intro, then caption+image per frame, then question
        content = [{"type": "text", "text": f"{SYSTEM}\n\n{self._intro_text(frameset)}"}]
        for n, f in enumerate(frames, 1):
            content.append({"type": "text", "text": self._frame_caption(n, f.ts, frameset.label_time)})
            content.append({"type": "image"})
        content.append({"type": "text", "text": self._question_text(question, choices, no_video=no_video)})

        messages = [{"role": "user", "content": content}]
        prompt = self.proc.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.proc(text=prompt, images=(imgs or None), return_tensors="pt").to(self.model.device)

        t0 = time.monotonic()
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        latency = time.monotonic() - t0

        gen = out_ids[0][inputs["input_ids"].shape[1]:]
        text = self.proc.decode(gen, skip_special_tokens=True).strip()
        label, idx = self._parse(text, choices)

        return Reply(
            qid=qid, text=text, label=label, idx=idx, latency=latency, model=self.name,
            meta={"n_frames": len(frames), "n_masked": len(frameset.masked_frames())},
        )
