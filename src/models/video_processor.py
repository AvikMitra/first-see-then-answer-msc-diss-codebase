# frame extraction with timestamp targeting and middle-masking for ablation tests

from __future__ import annotations

import base64
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.utils.logger import get_logger

log = get_logger("video_processor")


@dataclass
class Frame:
    idx: int
    ts: float
    path: Path
    masked: bool = False
    in_target_step: bool = False
    swapped: bool = False   # True if this frame's position was deliberately reordered

    def b64(self) -> str:
        return base64.b64encode(self.path.read_bytes()).decode()


@dataclass
class FrameSet:
    video_path: Path
    duration: float
    frames: List[Frame] = field(default_factory=list)
    label_time: bool = True   # False -> frames sent without timestamp captions (action suite)
    no_video: bool = False    # True -> NO frames sent at all (text-only prior baseline)

    def __len__(self) -> int:
        return len(self.frames)

    def active(self) -> List[Frame]:
        if self.no_video:
            return []
        return [f for f in self.frames if not f.masked]

    def masked_frames(self) -> List[Frame]:
        return [f for f in self.frames if f.masked]

    def mask_middle(self, n: int) -> "FrameSet":
        # mask the n most central frames by index. Returns a new FrameSet; original untouched
        total = len(self.frames)
        if n <= 0:
            return self._clone(set())
        if n >= total:
            log.warning(f"mask_middle: n={n} >= total={total}; capping")
            n = max(total - 2, 0)

        mid, half = total / 2, n / 2
        lo = max(0, int(round(mid - half)))
        hi = min(total, lo + n)
        return self._clone(set(range(lo, hi)))

    def mask_window(self, start: float, end: float) -> "FrameSet":
        # mask every frame whose timestamp falls in [start, end]. Time-based, not index-based
        idxs = {f.idx for f in self.frames if start <= f.ts <= end}
        return self._clone(idxs)

    def mask_step(self, step) -> "FrameSet":
        # mask every frame whose timestamp falls inside a Step's [start, end]
        return self.mask_window(step.start, step.end)

    def mask_centred_window(self, window: float) -> "FrameSet":
        # mask a fixed-length window centred on the video's temporal midpoint
        centre = self.duration / 2
        return self.mask_window(centre - window / 2, centre + window / 2)

    def mask_in_target_step(self) -> "FrameSet":
        # mask every frame flagged in_target_step=True (set by extract_guaranteed)
        idxs = {f.idx for f in self.frames if f.in_target_step}
        return self._clone(idxs)

    def mask_idx(self, idxs: set[int]) -> "FrameSet":
        return self._clone(idxs)

    def _clone(self, masked_idxs: set[int]) -> "FrameSet":
        frames = [
            Frame(f.idx, f.ts, f.path, f.idx in masked_idxs, f.in_target_step, f.swapped)
            for f in self.frames
        ]
        return FrameSet(self.video_path, self.duration, frames,
                        label_time=self.label_time, no_video=self.no_video)

    def summary(self) -> dict:
        masked = self.masked_frames()
        masked_ts = sorted(f.ts for f in masked)
        return {
            "video": str(self.video_path), "duration": round(self.duration, 2),
            "n_total": len(self.frames), "n_active": len(self.active()),
            "n_masked": len(masked),
            "masked_idx": sorted(f.idx for f in masked),
            "active_ts": [round(f.ts, 2) for f in self.active()],
            "masked_range_s": [round(masked_ts[0], 2), round(masked_ts[-1], 2)] if masked_ts else None,
            "masked_duration_s": round(masked_ts[-1] - masked_ts[0], 2) if len(masked_ts) > 1 else 0.0,
        }


def _n_from_fps(dur: float, fps: Optional[float], n: int, min_frames: int, max_frames: int) -> int:
    # resolve a frame COUNT. If fps is given, n = clamp(round(fps*duration)); else use n
    if fps and fps > 0:
        return max(min_frames, min(max_frames, int(round(fps * dur))))
    return n


def extract_uniform(video: Path, n: int = 12, out_dir: Optional[Path] = None,
                    fps: Optional[float] = None, min_frames: int = 4, max_frames: int = 64,
                    mark_step: Optional[tuple] = None) -> FrameSet:
    # uniform whole-video sample
    video = Path(video)
    out_dir = _out_dir(out_dir, video)
    dur = _duration(video)
    k = _n_from_fps(dur, fps, n, min_frames, max_frames)
    frames = _grab(video, _uniform_ts(dur, k), out_dir)
    if mark_step is not None:
        s, e = mark_step
        for f in frames:
            if s <= f.ts <= e:
                f.in_target_step = True
    return FrameSet(video, dur, frames)


def relocate_marked_to_middle(fs: "FrameSet") -> "FrameSet":
    # return a copy of `fs` with all in_target_step frames moved to the MIDDLE index
    marked = [f for f in fs.frames if f.in_target_step]
    rest = [f for f in fs.frames if not f.in_target_step]
    mid = len(rest) // 2
    ordered = rest[:mid] + marked + rest[mid:]
    reindexed = [Frame(i, f.ts, f.path, f.masked, f.in_target_step, swapped=True)
                 for i, f in enumerate(ordered)]
    return FrameSet(fs.video_path, fs.duration, reindexed, label_time=fs.label_time)


def extract_around(
    video: Path, target_ts: float, n: int = 8,
    window: Optional[float] = None, out_dir: Optional[Path] = None,
) -> FrameSet:
    # frames clustered around target_ts - used for sequence_query
    video = Path(video)
    out_dir = _out_dir(out_dir, video)
    dur = _duration(video)
    window = window or max(dur * 0.2, 4.0)
    half = window / 2
    lo, hi = max(0.0, target_ts - half), min(dur, target_ts + half)

    if n == 1:
        ts = [target_ts]
    else:
        step = (hi - lo) / (n - 1)
        ts = [lo + step * i for i in range(n)]

    return FrameSet(video, dur, _grab(video, ts, out_dir))


def extract_for_step(
    video: Path, step_start: float, step_end: float,
    n_in: int = 4, n_ctx: int = 4, out_dir: Optional[Path] = None,
) -> FrameSet:
    # frames inside [step_start, step_end] plus context frames from the rest of the video
    video = Path(video)
    out_dir = _out_dir(out_dir, video)
    dur = _duration(video)
    step_start, step_end = max(0.0, step_start), min(dur, step_end)
    if step_end <= step_start:
        raise ValueError(f"bad step window {step_start}-{step_end}")

    if n_in == 1:
        in_ts = [(step_start + step_end) / 2]
    else:
        gap = (step_end - step_start) / (n_in + 1)
        in_ts = [step_start + gap * (i + 1) for i in range(n_in)]

    ctx_ts = _uniform_ts_excl(dur, n_ctx, step_start, step_end)
    ts = sorted(in_ts + ctx_ts)
    return FrameSet(video, dur, _grab(video, ts, out_dir))


def extract_guaranteed(
    video: Path, step_start: float, step_end: float,
    n_frames: int = 12, min_in_step: int = 3, out_dir: Optional[Path] = None,
) -> FrameSet:
    # same total frame budget as extract_uniform, but guarantees at least `min_in_step`
    video = Path(video)
    out_dir = _out_dir(out_dir, video)
    dur = _duration(video)
    step_start, step_end = max(0.0, step_start), min(dur, step_end)
    if step_end <= step_start:
        raise ValueError(f"bad step window {step_start}-{step_end}")

    n_in = min(min_in_step, n_frames)
    n_ctx = n_frames - n_in

    if n_in == 1:
        in_ts = [(step_start + step_end) / 2]
    else:
        gap = (step_end - step_start) / (n_in + 1)
        in_ts = [step_start + gap * (i + 1) for i in range(n_in)]

    ctx_ts = _uniform_ts_excl(dur, n_ctx, step_start, step_end) if n_ctx > 0 else []
    ts = sorted(in_ts + ctx_ts)
    frames = _grab(video, ts, out_dir)

    in_step_ts = set(round(t, 3) for t in in_ts)
    for f in frames:
        f.in_target_step = round(f.ts, 3) in in_step_ts

    return FrameSet(video, dur, frames)


def extract_position_swap(
    video: Path, edge_step_start: float, edge_step_end: float,
    n_frames: int = 12, min_in_step: int = 3, out_dir: Optional[Path] = None,
) -> FrameSet:
    # tests position-induced blindness directly: takes a step that would normally sit at the
    video = Path(video)
    out_dir = _out_dir(out_dir, video)
    dur = _duration(video)
    edge_step_start, edge_step_end = max(0.0, edge_step_start), min(dur, edge_step_end)
    if edge_step_end <= edge_step_start:
        raise ValueError(f"bad step window {edge_step_start}-{edge_step_end}")

    n_in = min(min_in_step, n_frames)
    n_ctx = n_frames - n_in

    if n_in == 1:
        in_ts = [(edge_step_start + edge_step_end) / 2]
    else:
        gap = (edge_step_end - edge_step_start) / (n_in + 1)
        in_ts = [edge_step_start + gap * (i + 1) for i in range(n_in)]

    ctx_ts = _uniform_ts_excl(dur, n_ctx, edge_step_start, edge_step_end) if n_ctx > 0 else []

    all_ts = sorted(in_ts + ctx_ts)
    frames = _grab(video, all_ts, out_dir)

    in_step_ts = set(round(t, 3) for t in in_ts)
    edge_frames = [f for f in frames if round(f.ts, 3) in in_step_ts]
    ctx_frames = [f for f in frames if round(f.ts, 3) not in in_step_ts]

    half_ctx = len(ctx_frames) // 2
    ordered = ctx_frames[:half_ctx] + edge_frames + ctx_frames[half_ctx:]

    reindexed = []
    for new_idx, f in enumerate(ordered):
        is_edge = f in edge_frames
        reindexed.append(Frame(new_idx, f.ts, f.path, f.masked, is_edge, swapped=True))

    log.info(
        f"position_swap: edge step [{edge_step_start:.1f}-{edge_step_end:.1f}]s "
        f"relocated to indices {[f.idx for f in reindexed if f.in_target_step]} "
        f"of {len(reindexed)}"
    )
    return FrameSet(video, dur, reindexed)


def _out_dir(out_dir: Optional[Path], video: Path) -> Path:
    if out_dir is None:
        return Path(tempfile.mkdtemp(prefix=f"frames_{video.stem}_"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _uniform_ts(dur: float, n: int) -> List[float]:
    if n == 1:
        return [dur / 2]
    step = dur / (n + 1)
    return [step * (i + 1) for i in range(n)]


def _uniform_ts_excl(dur: float, n: int, lo: float, hi: float) -> List[float]:
    # sample n timestamps outside [lo, hi], proportional to space before/after
    if n <= 0:
        return []
    before, after = max(0.0, lo), max(0.0, dur - hi)
    total = before + after
    if total <= 0:
        return [0.0] * n

    n_before = round(n * before / total)
    n_after = n - n_before
    ts = []
    if n_before:
        step = before / (n_before + 1)
        ts += [step * (i + 1) for i in range(n_before)]
    if n_after:
        step = after / (n_after + 1)
        ts += [hi + step * (i + 1) for i in range(n_after)]
    return ts


def _grab(video: Path, ts_list: List[float], out_dir: Path) -> List[Frame]:
    frames = []
    for i, t in enumerate(ts_list):
        out = out_dir / f"frame_{i:04d}.jpg"
        _ffmpeg(video, t, out)
        if out.exists() and out.stat().st_size > 0:
            frames.append(Frame(i, t, out))
        else:
            log.warning(f"frame extract failed t={t:.2f}s {video.name}")
    return frames


def _duration(video: Path) -> float:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, timeout=15,
        )
        return float(r.stdout.strip())
    except Exception as e:
        log.warning(f"ffprobe failed ({e}); defaulting to 10s")
        return 10.0


def _ffmpeg(video: Path, t: float, out: Path) -> None:
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", str(video),
             "-vframes", "1", "-q:v", "2", str(out)],
            capture_output=True, timeout=30,
        )
    except Exception as e:
        log.warning(f"ffmpeg error: {e}")


def text_only_frameset(video_path, duration: float, label_time: bool = True) -> FrameSet:
    # build a FrameSet that carries NO frames at all (the no-video control)
    return FrameSet(video_path=Path(video_path), duration=float(duration or 0.0),
                    frames=[], label_time=label_time, no_video=True)
