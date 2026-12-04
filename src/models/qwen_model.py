# Qwen-VL wrapper via HuggingFace Transformers - runs locally on GPU

from __future__ import annotations

import time
from typing import Optional

from src.models.base_model import BaseModel, Reply

try:
    import torch
    from transformers import AutoProcessor
    from PIL import Image

    try:
        from transformers import AutoModelForImageTextToText as _AutoVLM   # transformers >= 4.5x / 5.x
    except ImportError:                                                     # very old transformers
        from transformers import AutoModelForVision2Seq as _AutoVLM
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

SYSTEM = (
    "You are a precise visual analysis assistant. You will be shown timestamp-"
    "labelled frames from a video clip in temporal order. Use the whole sequence "
    "and the timestamps to reason about order. For multiple-choice questions, "
    "finish with exactly one option number in parentheses, e.g. (2)."
)


def _dtype_kwarg() -> str:
    # `torch_dtype` was renamed to `dtype` in transformers 5.x
    try:
        import inspect
        from transformers import PreTrainedModel
        params = inspect.signature(PreTrainedModel.from_pretrained).parameters
        if "dtype" in params:
            return "dtype"
        if "torch_dtype" in params:
            return "torch_dtype"
        # fall back on the version number
        import transformers
        return "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    except Exception:
        return "torch_dtype"


class QwenModel(BaseModel):
    name = "qwen"

    def __init__(
        self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", device: str = "auto",
        rpm: int = 60, retries: int = 2, retry_delay: float = 2.0,
        max_new_tokens: int = 128, force_4bit: bool = False, load: bool = True,
        max_pixels: Optional[int] = None, min_pixels: Optional[int] = None,
        **_ignored,
    ):
        # device : "auto" | "cuda" | "cpu" | "mps"/"mac"
        super().__init__(rpm, retries, retry_delay)
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        suffix = f"_{device}" if device and device != "auto" else ""
        self.name = f"qwen_{model_id.split('/')[-1]}{suffix}"
        self.proc = None
        self.model = None

        if not load:
            self.log.info(f"{self.name}: constructed without loading weights (dry mode)")
            return
        if not _HAS_TF:
            self.log.warning("install: pip install transformers accelerate pillow torch")
            return
        self._load(force_4bit)

    def _device_map(self):
        d = (self.device or "auto").lower()
        if d in ("mps", "mac"):
            return {"": "mps"}
        if d == "cpu":
            return "cpu"
        return "auto"  # cuda / auto

    def _load(self, force_4bit: bool) -> None:
        use_4bit = force_4bit or self._low_vram()
        self.log.info(f"loading {self.model_id} on {self.device} ({'4bit' if use_4bit else 'bf16'})")

        kw = {"trust_remote_code": True, "device_map": self._device_map()}
        if use_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        else:
            kw[_dtype_kwarg()] = torch.bfloat16

        self.proc = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True, **self._pixel_kwargs())
        try:
            self.model = _AutoVLM.from_pretrained(self.model_id, **kw)
        except (ValueError, KeyError, OSError) as e:
            # auto dispatch failed
            raise RuntimeError(
                f"could not load {self.model_id} with {_AutoVLM.__name__}: {e}\n"
                f"    Qwen3-VL needs a recent transformers (>=4.57). Upgrade with:\n"
                f"      pip install -U transformers\n"
                f"    (Qwen2.5-VL checkpoints work on older versions.)"
            ) from e
        self.model.eval()
        try:
            gb = self.model.get_memory_footprint() / 1e9
            self.log.info(f"weights resident: {gb:.2f} GB ({'4bit' if use_4bit else 'bf16'} requested)")
            if use_4bit and gb > 5.0:
                self.log.warning(
                    f"4-bit was requested but weights occupy {gb:.2f} GB -- quantization did NOT apply. "
                    f"Check `pip install -U bitsandbytes accelerate`. With bf16 weights there is little "
                    f"VRAM left for activations and every item will OOM."
                )
        except Exception:
            pass
        self.log.info(f"Qwen ready (max_pixels={self.max_pixels}, min_pixels={self.min_pixels})")

    def _pixel_kwargs(self) -> dict:
        out = {}
        if self.max_pixels is not None:
            out["max_pixels"] = int(self.max_pixels)
        if self.min_pixels is not None:
            out["min_pixels"] = int(self.min_pixels)
        return out

    @staticmethod
    def _low_vram() -> bool:
        try:
            if not torch.cuda.is_available():
                return False
            return torch.cuda.get_device_properties(0).total_memory / 1e9 < 40
        except Exception:
            return True

    def _cap_image(self, im):
        # Hard-enforce max_pixels by resizing the PIL image ourselves
        if not self.max_pixels:
            return im
        w, h = im.size
        if w * h <= self.max_pixels:
            return im
        scale = (self.max_pixels / float(w * h)) ** 0.5
        nw = max(28, int(round(w * scale / 28)) * 28)
        nh = max(28, int(round(h * scale / 28)) * 28)
        return im.resize((nw, nh), Image.BICUBIC)

    def _call(self, frameset, question: str, choices: list[str], qid: str) -> Reply:
        if self.model is None:
            raise RuntimeError("Qwen not loaded")

        frames = frameset.active()
        no_video = getattr(frameset, "no_video", False)
        if not frames and not no_video:
            raise ValueError(f"no active frames for {qid}")
        imgs = [self._cap_image(Image.open(f.path).convert("RGB")) for f in frames]

        user_content = [{"type": "text", "text": self._intro_text(frameset)}]
        for n, (f, im) in enumerate(zip(frames, imgs), 1):
            user_content.append({"type": "text", "text": self._frame_caption(n, f.ts, frameset.label_time)})
            user_content.append({"type": "image", "image": im})
        user_content.append({"type": "text", "text": self._question_text(question, choices, no_video=no_video)})

        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_content},
        ]
        text_in = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text_in], images=(imgs or None), return_tensors="pt").to(self.model.device)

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
