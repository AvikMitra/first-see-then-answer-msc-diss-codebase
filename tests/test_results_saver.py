import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.base_model import Reply
from src.evaluation import results_saver as rs


@pytest.fixture(autouse=True)
def _isolate_out_dir(tmp_path, monkeypatch):
    # redirect OUT_DIR to a tmp_path for every test so we never touch real outputs/
    monkeypatch.setattr(rs, "OUT_DIR", tmp_path)
    yield tmp_path


def _reply(qid: str, correct: bool = True) -> Reply:
    return Reply(qid=qid, text="x", label="x", idx=0, correct=correct, model="test")


class TestComboDir:
    def test_creates_directory(self, tmp_path):
        d = rs.combo_dir("claude", "step_query")
        assert d.exists()
        assert d.name == "claude_step_query"

    def test_idempotent(self, tmp_path):
        d1 = rs.combo_dir("claude", "step_query")
        d2 = rs.combo_dir("claude", "step_query")
        assert d1 == d2


class TestAppendReply:
    def test_creates_file_on_first_write(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        p = rs.combo_dir("claude", "step_query") / "replies.jsonl"
        assert p.exists()
        assert len(p.read_text().splitlines()) == 1

    def test_appends_not_overwrites(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("claude", "step_query", _reply("q2"))
        p = rs.combo_dir("claude", "step_query") / "replies.jsonl"
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["qid"] == "q1"
        assert json.loads(lines[1])["qid"] == "q2"

    def test_survives_across_separate_calls(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("claude", "step_query", _reply("q2"))
        rs.append_reply("claude", "step_query", _reply("q3"))
        replies = rs.load_all_replies("claude", "step_query")
        assert [r["qid"] for r in replies] == ["q1", "q2", "q3"]


class TestCompletedQids:
    def test_empty_when_no_file(self, tmp_path):
        assert rs.completed_qids("claude", "step_query") == set()

    def test_returns_all_written_qids(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("claude", "step_query", _reply("q2"))
        assert rs.completed_qids("claude", "step_query") == {"q1", "q2"}

    def test_ignores_malformed_lines(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        p = rs.combo_dir("claude", "step_query") / "replies.jsonl"
        with open(p, "a") as f:
            f.write("not valid json\n")
        # should not raise, and should still pick up the valid line
        assert rs.completed_qids("claude", "step_query") == {"q1"}

    def test_isolated_per_combo(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("claude", "sequence_query", _reply("q2"))
        assert rs.completed_qids("claude", "step_query") == {"q1"}
        assert rs.completed_qids("claude", "sequence_query") == {"q2"}

    def test_isolated_per_model(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("qwen", "step_query", _reply("q2"))
        assert rs.completed_qids("claude", "step_query") == {"q1"}
        assert rs.completed_qids("qwen", "step_query") == {"q2"}


class TestLoadAllReplies:
    def test_empty_when_no_file(self, tmp_path):
        assert rs.load_all_replies("claude", "step_query") == []

    def test_preserves_full_dict_shape(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1", correct=True))
        replies = rs.load_all_replies("claude", "step_query")
        assert replies[0]["correct"] is True
        assert replies[0]["model"] == "test"


class TestFinalise:
    def test_writes_metrics_and_table(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.append_reply("claude", "step_query", _reply("q2"))
        paths = rs.finalise("claude", "step_query", {"accuracy": 0.5}, n_new=2)
        assert paths["metrics"].exists()
        assert paths["table"].exists()
        assert json.loads(paths["metrics"].read_text()) == {"accuracy": 0.5}

    def test_table_reflects_full_accumulated_set(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.finalise("claude", "step_query", {"accuracy": 1.0}, n_new=1)

        rs.append_reply("claude", "step_query", _reply("q2"))
        rs.finalise("claude", "step_query", {"accuracy": 1.0}, n_new=1)

        table = (rs.combo_dir("claude", "step_query") / "table.csv").read_text()
        assert "q1" in table
        assert "q2" in table

    def test_runs_log_appends_one_line_per_call(self, tmp_path):
        rs.append_reply("claude", "step_query", _reply("q1"))
        rs.finalise("claude", "step_query", {}, n_new=1)
        rs.append_reply("claude", "step_query", _reply("q2"))
        rs.finalise("claude", "step_query", {}, n_new=1)

        log_path = rs.combo_dir("claude", "step_query") / "runs.log"
        lines = log_path.read_text().splitlines()
        assert len(lines) == 2
        assert "n_new=1" in lines[0]
        assert "n_total=1" in lines[0]
        assert "n_total=2" in lines[1]


class TestResumeScenario:
    def test_simulated_crash_and_resume(self, tmp_path):
        # End-to-end simulation of the exact scenario that motivated this feature: a run writes
        # First "run": completes q1, q2, then crashes before q3
        rs.append_reply("claude", "frame_ablation", _reply("v1__full"))
        rs.append_reply("claude", "frame_ablation", _reply("v1__masked_step"))
        rs.append_reply("claude", "frame_ablation", _reply("v1__masked_window"))
        rs.append_reply("claude", "frame_ablation", _reply("v2__full"))
        # crash here -- v2's masked_step/masked_window never got written

        done = rs.completed_qids("claude", "frame_ablation")
        assert "v1__full" in done
        assert "v1__masked_step" in done
        assert "v1__masked_window" in done
        assert "v2__full" in done
        assert "v2__masked_step" not in done   # correctly NOT marked done

        # Second "run": resumes, re-completes v2 fully
        rs.append_reply("claude", "frame_ablation", _reply("v2__full"))   # retried in full
        rs.append_reply("claude", "frame_ablation", _reply("v2__masked_step"))
        rs.append_reply("claude", "frame_ablation", _reply("v2__masked_window"))

        all_replies = rs.load_all_replies("claude", "frame_ablation")
        v2_full_count = sum(1 for r in all_replies if r["qid"] == "v2__full")
        assert v2_full_count == 2
