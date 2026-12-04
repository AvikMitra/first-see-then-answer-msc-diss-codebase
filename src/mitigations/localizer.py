# Query-anchored frame selection
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from src.models.video_processor import FrameSet, Frame
from src.utils.logger import get_logger

log = get_logger(__name__)

_DEFAULT_MODEL = "google/siglip-base-patch16-224"


def keep_frames(fs: FrameSet, keep_idx: List[int]) -> FrameSet:
    # new FrameSet holding only `keep_idx` frames, renumbered, order preserved
    keep = sorted(set(keep_idx))
    frames = [replace(fs.frames[i], idx=n) for n, i in enumerate(keep)
              if 0 <= i < len(fs.frames)]
    return FrameSet(fs.video_path, fs.duration, frames,
                    label_time=fs.label_time, no_video=fs.no_video)


def spread_evenly(fs: FrameSet, k: int) -> List[int]:
    # k indices spread uniformly over the frameset
    n = len(fs.frames)
    if k >= n:
        return list(range(n))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)] if k > 1 else [n // 2]


def window_around(centre_idx: int, k: int, n: int) -> List[int]:
    # contiguous run of k frames centred on centre_idx, clamped to [0, n)
    half = k // 2
    lo = max(0, min(centre_idx - half, n - k))
    return list(range(lo, min(lo + k, n)))


class SigLipLocalizer:
    # frozen image-text encoder used for frame retrieval

    def __init__(self, model_id: str = _DEFAULT_MODEL, device: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info(f"loading localizer {model_id} on {self.device}")
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self._cache: dict[str, "object"] = {}

    @staticmethod
    def as_tensor(out):
        # transformers changed get_*_features to sometimes return a model-output object rather
        for attr in ("pooler_output", "last_hidden_state", "image_embeds", "text_embeds"):
            if hasattr(out, attr):
                t = getattr(out, attr)
                if t is not None:
                    return t.mean(dim=1) if t.dim() == 3 else t
        return out

    def _image_feats(self, fs: FrameSet):
        from PIL import Image
        key = f"{fs.video_path}:{len(fs.frames)}:{fs.frames[0].ts if fs.frames else 0}"
        if key in self._cache:
            return self._cache[key]
        imgs = [Image.open(f.path).convert("RGB") for f in fs.frames]
        with self.torch.no_grad():
            inp = self.proc(images=imgs, return_tensors="pt").to(self.device)
            feats = self.as_tensor(self.model.get_image_features(**inp))
            feats = feats / feats.norm(dim=-1, keepdim=True)
        self._cache[key] = feats
        if len(self._cache) > 8:
            self._cache.pop(next(iter(self._cache)))
        return feats

    def scores(self, fs: FrameSet, text: str):
        with self.torch.no_grad():
            t = self.proc(text=[text], padding="max_length", return_tensors="pt").to(self.device)
            tf = self.as_tensor(self.model.get_text_features(**t))
            tf = tf / tf.norm(dim=-1, keepdim=True)
            return (self._image_feats(fs) @ tf.T).squeeze(-1)

    def select(self, fs: FrameSet, anchor: str, k: int = 8,
               mode: str = "window") -> tuple[List[int], dict]:
        # return (frame indices, diagnostics)
        n = len(fs.frames)
        if n == 0 or k >= n:
            return list(range(n)), {"localizer": "passthrough"}
        s = self.scores(fs, anchor)
        best = int(s.argmax().item())
        if mode == "topk":
            idx = sorted(int(i) for i in s.topk(k).indices.tolist())
        else:
            idx = window_around(best, k, n)
        return idx, {
            "localizer": f"siglip:{mode}",
            "anchor": anchor,
            "peak_idx": best,
            "peak_ts": round(fs.frames[best].ts, 2),
            "peak_frac": round(fs.frames[best].ts / fs.duration, 4) if fs.duration else None,
            "peak_score": round(float(s.max().item()), 4),
            "selected_idx": idx,
        }
