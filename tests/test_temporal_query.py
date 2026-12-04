import sys
import tempfile
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.temporal_query import TemporalQuery, Step


def steps():
    return [
        Step(0, "crack eggs", 0.0, 10.0),
        Step(1, "whisk eggs", 10.0, 25.0),
        Step(2, "heat the pan", 25.0, 35.0),
        Step(3, "pour into pan", 35.0, 45.0),
        Step(4, "serve the dish", 45.0, 55.0),
    ]


def mk_query(**over):
    s = steps()
    d = dict(
        qid="coin_test_step_002", vid="test_vid", video_path=Path("/tmp/test.mp4"),
        task="Make Omelette", domain="Cooking", exp_type="step_query",
        steps=s, target=s[2], question="What step is being performed?",
        choices=["heat the pan", "crack eggs", "serve the dish"], correct=0, position="middle",
    )
    d.update(over)
    return TemporalQuery(**d)


class TestStep:
    def test_mid(self):
        assert Step(0, "x", 10.0, 20.0).mid() == 15.0

    def test_contains(self):
        s = Step(0, "x", 10.0, 20.0)
        assert s.contains(15.0) and s.contains(10.0) and s.contains(20.0)
        assert not s.contains(9.9) and not s.contains(20.1)

    def test_round_trip(self):
        s = Step(2, "whisk", 5.0, 15.0)
        assert Step.from_dict(s.to_dict()) == s


class TestValidation:
    def test_valid(self):
        assert mk_query().exp_type == "step_query"

    def test_bad_exp_type(self):
        with pytest.raises(ValueError, match="bad exp_type"):
            mk_query(exp_type="nope")

    def test_correct_out_of_range(self):
        with pytest.raises(ValueError, match="correct"):
            mk_query(correct=99)

    def test_sequence_needs_ts(self):
        with pytest.raises(ValueError, match="ts"):
            mk_query(exp_type="sequence_query", ts=None)

    def test_sequence_with_ts_ok(self):
        assert mk_query(exp_type="sequence_query", ts=30.0).ts == 30.0

    def test_path_coerced(self):
        assert isinstance(mk_query(video_path="/tmp/v.mp4").video_path, Path)


class TestHelpers:
    def test_answer(self):
        assert mk_query().answer() == "heat the pan"

    def test_duration(self):
        assert mk_query().duration() == 55.0

    def test_exists_false(self):
        assert not mk_query(video_path=Path("/nope.mp4")).exists()


class TestSerialisation:
    def test_dict_round_trip(self):
        q = mk_query()
        r = TemporalQuery.from_dict(q.to_dict())
        assert r.qid == q.qid and r.target.label == q.target.label and len(r.steps) == len(q.steps)

    def test_json_round_trip(self):
        q = mk_query()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            p = Path(f.name)
        q.to_json(p)
        assert TemporalQuery.from_json(p).qid == q.qid
        p.unlink()

    def test_ref_round_trip(self):
        s = steps()
        q = TemporalQuery(
            qid="coin_test_seq_002_000", vid="test_vid", video_path=Path("/tmp/t.mp4"),
            task="Omelette", domain="Cooking", exp_type="sequence_query",
            steps=s, target=s[2], ts=5.0, ref=s[0],
            question="Has it happened?", choices=["Yes", "No"], correct=1,
        )
        r = TemporalQuery.from_dict(q.to_dict())
        assert r.ref is not None and r.ref.label == "crack eggs"
