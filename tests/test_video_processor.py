import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.video_processor import Frame, FrameSet, _uniform_ts, _uniform_ts_excl


def mk(n, dur=100.0):
    frames = [Frame(i, dur * i / (n - 1) if n > 1 else dur / 2, Path(f"/tmp/f{i:04d}.jpg")) for i in range(n)]
    return FrameSet(Path("/tmp/fake.mp4"), dur, frames)


class TestFrameSet:
    def test_len(self):
        assert len(mk(10)) == 10

    def test_all_active_by_default(self):
        fs = mk(10)
        assert len(fs.active()) == 10
        assert len(fs.masked_frames()) == 0


class TestMaskMiddle:
    def test_count(self):
        m = mk(12).mask_middle(4)
        assert len(m.masked_frames()) == 4
        assert len(m.active()) == 8

    def test_centred(self):
        m = mk(12).mask_middle(4)
        assert sorted(f.idx for f in m.masked_frames()) == [4, 5, 6, 7]

    def test_no_mutation(self):
        fs = mk(12)
        fs.mask_middle(4)
        assert len(fs.masked_frames()) == 0

    def test_zero_masks_nothing(self):
        m = mk(10).mask_middle(0)
        assert len(m.masked_frames()) == 0

    def test_excessive_caps_safely(self):
        m = mk(5).mask_middle(10)
        assert len(m.active()) >= 2

    def test_active_order_preserved(self):
        m = mk(10).mask_middle(4)
        ts = [f.ts for f in m.active()]
        assert ts == sorted(ts)


class TestMaskIdx:
    def test_explicit(self):
        m = mk(10).mask_idx({0, 1, 9})
        assert len(m.masked_frames()) == 3
        assert len(m.active()) == 7

    def test_empty(self):
        m = mk(10).mask_idx(set())
        assert len(m.masked_frames()) == 0


class TestMaskWindow:
    def test_masks_frames_in_range(self):
        fs = mk(11, dur=100.0)  # frames at 0,10,20,...,100
        m = fs.mask_window(40.0, 60.0)
        assert sorted(f.ts for f in m.masked_frames()) == [40.0, 50.0, 60.0]

    def test_no_mutation(self):
        fs = mk(11, dur=100.0)
        fs.mask_window(40.0, 60.0)
        assert len(fs.masked_frames()) == 0

    def test_empty_window_masks_nothing(self):
        fs = mk(11, dur=100.0)
        m = fs.mask_window(45.0, 45.5)  # falls between frame timestamps
        assert len(m.masked_frames()) == 0

    def test_full_range_masks_all(self):
        fs = mk(11, dur=100.0)
        m = fs.mask_window(0.0, 100.0)
        assert len(m.masked_frames()) == 11


class TestMaskStep:
    def test_masks_frames_inside_step(self):
        fs = mk(11, dur=100.0)

        class FakeStep:
            start, end = 30.0, 50.0

        m = fs.mask_step(FakeStep())
        assert sorted(f.ts for f in m.masked_frames()) == [30.0, 40.0, 50.0]


class TestMaskCentredWindow:
    def test_centred_on_midpoint(self):
        fs = mk(11, dur=100.0)  # midpoint = 50
        m = fs.mask_centred_window(20.0)  # masks [40, 60]
        assert sorted(f.ts for f in m.masked_frames()) == [40.0, 50.0, 60.0]

    def test_zero_window_masks_at_most_one(self):
        fs = mk(11, dur=100.0)
        m = fs.mask_centred_window(0.0)
        assert len(m.masked_frames()) <= 1


class TestSummary:
    def test_keys(self):
        s = mk(8).summary()
        assert {"n_total", "n_active", "n_masked", "masked_idx", "masked_range_s", "masked_duration_s"} <= s.keys()

    def test_reflects_masking(self):
        s = mk(8).mask_middle(2).summary()
        assert s["n_masked"] == 2
        assert s["n_active"] == 6

    def test_masked_range_reported(self):
        fs = mk(11, dur=100.0)
        s = fs.mask_window(40.0, 60.0).summary()
        assert s["masked_range_s"] == [40.0, 60.0]
        assert s["masked_duration_s"] == 20.0

    def test_masked_range_none_when_nothing_masked(self):
        s = mk(8).summary()
        assert s["masked_range_s"] is None
        assert s["masked_duration_s"] == 0.0


class TestMaskInTargetStep:
    def test_masks_flagged_frames(self):
        frames = [Frame(i, float(i * 10), Path(f"/tmp/f{i}.jpg"), in_target_step=(i in (4, 5))) for i in range(10)]
        fs = FrameSet(Path("/tmp/fake.mp4"), 100.0, frames)
        m = fs.mask_in_target_step()
        assert sorted(f.idx for f in m.masked_frames()) == [4, 5]

    def test_flag_preserved_through_clone(self):
        frames = [Frame(0, 0.0, Path("/tmp/f0.jpg"), in_target_step=True)]
        fs = FrameSet(Path("/tmp/fake.mp4"), 100.0, frames)
        m = fs.mask_middle(0)  # any clone operation
        assert m.frames[0].in_target_step is True

    def test_no_flagged_frames_masks_nothing(self):
        frames = [Frame(i, float(i), Path(f"/tmp/f{i}.jpg")) for i in range(5)]
        fs = FrameSet(Path("/tmp/fake.mp4"), 100.0, frames)
        m = fs.mask_in_target_step()
        assert len(m.masked_frames()) == 0


class TestUniformTs:
    def test_count(self):
        assert len(_uniform_ts(100.0, 10)) == 10

    def test_within_bounds(self):
        assert all(0 <= t <= 100.0 for t in _uniform_ts(100.0, 10))

    def test_single_is_midpoint(self):
        assert _uniform_ts(100.0, 1) == [50.0]

    def test_increasing(self):
        ts = _uniform_ts(100.0, 10)
        assert ts == sorted(ts) and len(set(ts)) == len(ts)


class TestUniformTsExcl:
    def test_avoids_window(self):
        ts = _uniform_ts_excl(100.0, 8, 40.0, 60.0)
        assert all(t <= 40.0 or t >= 60.0 for t in ts)

    def test_count(self):
        assert len(_uniform_ts_excl(100.0, 8, 40.0, 60.0)) == 8

    def test_proportional_split(self):
        ts = _uniform_ts_excl(100.0, 8, 40.0, 60.0)
        assert sum(t < 40.0 for t in ts) == 4
        assert sum(t > 60.0 for t in ts) == 4

    def test_window_at_start(self):
        ts = _uniform_ts_excl(100.0, 6, 0.0, 20.0)
        assert all(t >= 20.0 for t in ts) and len(ts) == 6
