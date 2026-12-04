# regression tests for resume, masking and parsing
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_temporal_experiments import _filter_pending, _control_window
from src.models.video_processor import FrameSet, Frame
from src.models.base_model import BaseModel
from src.utils.temporal_query import Step


class Q:
    def __init__(self, qid): self.qid = qid


def test_novideo_resume():
    qs = [Q("a"), Q("b")]
    done = {"a__full"}
    p = _filter_pending(qs, done, 1, no_video=True, exp="ablation_action")
    assert [q.qid for q in p] == ["b"], "no-video ablation resume must skip completed items"
    done = {"a__baseline"}
    p = _filter_pending(qs, done, 1, no_video=True, exp="position_swap_query")
    assert [q.qid for q in p] == ["b"]
    # simple experiments unchanged
    p = _filter_pending(qs, {"a"}, 1, no_video=True, exp="step_action")
    assert [q.qid for q in p] == ["b"]
    # video path unchanged
    p = _filter_pending(qs, {"a__full", "a__masked_step", "a__masked_window"}, 3)
    assert [q.qid for q in p] == ["b"]


def _fs(n=12, dur=120.0):
    return FrameSet(Path("v.mp4"), dur,
                    [Frame(i, dur * (i + 1) / (n + 1), Path(f"{i}.jpg")) for i in range(n)])


def test_control_window_disjoint():
    fs = _fs()
    for start, end in [(5.0, 15.0), (55.0, 65.0), (105.0, 118.0)]:
        w = _control_window(fs, start, end, 3)
        assert w is not None, f"no control window for target {start}-{end}"
        lo, hi = w
        assert hi <= start or lo >= end, f"control {w} overlaps target {start}-{end}"
        assert 0 <= lo and hi <= fs.duration


def test_clone_preserves_flags():
    fs = _fs()
    fs.label_time = False
    c = fs.mask_window(50, 70)
    assert c.label_time is False, "mask must not re-enable timestamp captions"


def test_parse_ignores_truncated_reasoning():
    choices = ["cut the pipe", "fit the seal", "tighten the nut", "None of the above"]
    trunc = ("To determine the step performed immediately before, we analyze the frames: "
             "1. Frames 1-2: preparation. 2. Frames 3-4: the technician removes the old "
             "seal. 3. Frames 5-8: the pipe is measured and marked before being cut into "
             "sections of roughly 30 cm, after which the fitting is offered up and")
    label, idx = BaseModel._parse(trunc, choices)
    assert idx == -1, f"truncated reasoning must not be guessed at, got {idx}"
    # a real answer still parses
    assert BaseModel._parse("Looking at the frames, the answer is (3)", choices)[1] == 2
    assert BaseModel._parse("(2)", choices)[1] == 1
    assert BaseModel._parse("Answer: 4", choices)[1] == 3
    # short text with one bare integer still parses
    assert BaseModel._parse("3", choices)[1] == 2


