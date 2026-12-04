# tests for the natural-language (no-timestamp) action suite

import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders.coin_loader import CoinLoader
from src.loaders.action_loader import ActionLoader, NOTA

STEPS = [["boil water", 0, 20], ["add tea", 20, 45], ["steep", 45, 80],
         ["pour", 80, 115], ["add milk", 115, 150]]


def fixture(tmp_path, n_videos=2):
    root = tmp_path / "coin"
    (root / "annotations").mkdir(parents=True)
    (root / "videos").mkdir(parents=True)
    db = {}
    for i in range(n_videos):
        vid = f"vid{i}"
        db[vid] = {"duration": 150.0, "subset": "testing", "class": "MakeTea", "recipe_type": "Drinks",
                   "annotation": [{"segment": [s, e], "label": l} for l, s, e in STEPS]}
        (root / "videos" / f"{vid}.mp4").write_bytes(b"")
    (root / "annotations" / "COIN.json").write_text(json.dumps({"database": db}))
    return root


def loader(tmp_path, n=2):
    return ActionLoader(CoinLoader(fixture(tmp_path, n), "testing", seed=1), seed=7)


NO_TIME = re.compile(r"t\s*=|\d+\s*s\b|\d+:\d{2}|second|timestamp", re.I)


class TestStepAction:
    def test_four_options_incl_nota(self, tmp_path):
        for q in loader(tmp_path).step_action_queries():
            assert len(q.choices) == 4
            assert NOTA in q.choices

    def test_questions_have_no_time(self, tmp_path):
        for q in loader(tmp_path).step_action_queries():
            assert not NO_TIME.search(q.question), f"time leaked: {q.question}"

    def test_correct_matches_answer(self, tmp_path):
        for q in loader(tmp_path).step_action_queries():
            assert q.choices[q.correct] == q.meta["answer"]

    def test_has_a_nota_correct_item(self, tmp_path):
        qs = loader(tmp_path).step_action_queries()
        assert any(q.meta.get("answer") == NOTA for q in qs), "expected at least one edge/None-of-the-above item"

    def test_options_distinct(self, tmp_path):
        for q in loader(tmp_path).step_action_queries():
            assert len(set(q.choices)) == len(q.choices)


class TestSequenceAction:
    def test_binary(self, tmp_path):
        for q in loader(tmp_path).sequence_action_queries():
            assert q.choices == ["Yes", "No"]
            assert not NO_TIME.search(q.question)

    def test_ground_truth(self, tmp_path):
        # "does A happen before B?" correct must reflect real order
        for q in loader(tmp_path).sequence_action_queries():
            a = next(s for s in q.steps if s.id == q.meta["a_id"])
            b = next(s for s in q.steps if s.id == q.meta["b_id"])
            yes = a.start < b.start
            assert q.correct == (0 if yes else 1)


class TestAblationAction:
    def test_excludes_nota_and_tagged(self, tmp_path):
        qs = loader(tmp_path).ablation_action_queries()
        assert qs and all(q.exp_type == "ablation_action" for q in qs)
        assert all(q.meta.get("answer") != NOTA for q in qs)  # masking needs a real target step
        assert all("_ablact_" in q.qid for q in qs)


class TestPositionSwapAction:
    def test_targets_edge(self, tmp_path):
        qs = loader(tmp_path).position_swap_action_queries()
        assert qs and all(q.target.id == 0 for q in qs)
        assert all(len(q.choices) == 4 and NOTA in q.choices for q in qs)
        assert all(not NO_TIME.search(q.question) for q in qs)
