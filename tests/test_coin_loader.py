import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders.coin_loader import CoinLoader


def fixture(tmp_path: Path, n_videos: int = 2) -> Path:
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir(parents=True)
    video_dir = tmp_path / "videos"
    video_dir.mkdir(parents=True)

    db = {}
    for i in range(n_videos):
        vid = f"vid{i:03d}"
        db[vid] = {
            "duration": 100.0, "subset": "testing", "class": "Cooking", "recipe_type": "Make Omelette",
            "annotation": [
                {"segment": [0.0, 18.0], "label": "crack eggs"},
                {"segment": [18.0, 38.0], "label": "whisk eggs"},
                {"segment": [38.0, 58.0], "label": "heat the pan"},
                {"segment": [58.0, 78.0], "label": "pour into pan"},
                {"segment": [78.0, 100.0], "label": "serve the dish"},
            ],
        }
        (video_dir / f"{vid}.mp4").write_bytes(b"")
    (ann_dir / "COIN.json").write_text(json.dumps({"database": db}))
    return tmp_path


class TestVideoParsing:
    def test_loads(self, tmp_path):
        f = fixture(tmp_path, 3)
        assert len(CoinLoader(f, "testing").load_videos()) == 3

    def test_steps_sorted(self, tmp_path):
        f = fixture(tmp_path, 1)
        steps = CoinLoader(f, "testing").load_videos()[0]["steps"]
        starts = [s.start for s in steps]
        assert starts == sorted(starts)

    def test_min_steps_filter(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", min_steps=10).load_videos() == []

    def test_subset_filter(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "training").load_videos() == []

    def test_max_videos(self, tmp_path):
        f = fixture(tmp_path, 5)
        assert len(CoinLoader(f, "testing", max_videos=2).load_videos()) == 2

    def test_missing_file(self, tmp_path):
        assert CoinLoader(tmp_path, "testing").load_videos() == []

    def test_skips_missing_video(self, tmp_path):
        f = fixture(tmp_path, 1)
        (f / "videos" / "vid000.mp4").unlink()
        assert CoinLoader(f, "testing").load_videos() == []


class TestSeedStability:
    def test_same_seed_same_data_reproducible(self, tmp_path):
        f = fixture(tmp_path, 10)
        a = [v["vid"] for v in CoinLoader(f, "testing", max_videos=5, seed=1).load_videos()]
        b = [v["vid"] for v in CoinLoader(f, "testing", max_videos=5, seed=1).load_videos()]
        assert a == b

    def test_different_seed_can_differ(self, tmp_path):
        f = fixture(tmp_path, 10)
        a = [v["vid"] for v in CoinLoader(f, "testing", max_videos=5, seed=1).load_videos()]
        b = [v["vid"] for v in CoinLoader(f, "testing", max_videos=5, seed=2).load_videos()]
        assert a != b  # not guaranteed in principle, but true for this fixture/seed pair

    def test_max_videos_respected_after_sampling(self, tmp_path):
        f = fixture(tmp_path, 10)
        out = CoinLoader(f, "testing", max_videos=4, seed=1).load_videos()
        assert len(out) == 4

    def test_existing_video_ranking_unaffected_by_pool_growth(self, tmp_path):
        f = fixture(tmp_path, 5)
        full_order_before = [v["vid"] for v in CoinLoader(f, "testing", seed=7).load_videos()]

        # simulate downloading 3 more videos into the same annotation set
        ann_path = f / "annotations" / "COIN.json"
        db = json.loads(ann_path.read_text())["database"]
        for i in range(5, 8):
            vid = f"vid{i:03d}"
            db[vid] = dict(db["vid000"])  # reuse same annotation shape
            (f / "videos" / f"{vid}.mp4").write_bytes(b"")
        ann_path.write_text(json.dumps({"database": db}))

        full_order_after = [v["vid"] for v in CoinLoader(f, "testing", seed=7).load_videos()]
        original_five_after = [vid for vid in full_order_after if vid in full_order_before]
        assert original_five_after == full_order_before


class TestFrozenVids:
    def test_returns_exact_requested_set(self, tmp_path):
        f = fixture(tmp_path, 10)
        frozen = ["vid002", "vid005", "vid007"]
        out = CoinLoader(f, "testing", frozen_vids=frozen).load_videos()
        assert [v["vid"] for v in out] == frozen

    def test_missing_frozen_vid_skipped_not_crashed(self, tmp_path):
        f = fixture(tmp_path, 3)
        frozen = ["vid000", "vid999"]  # vid999 doesn't exist
        out = CoinLoader(f, "testing", frozen_vids=frozen).load_videos()
        assert [v["vid"] for v in out] == ["vid000"]

    def test_sample_vids_round_trips_into_frozen(self, tmp_path):
        f = fixture(tmp_path, 6)
        loader = CoinLoader(f, "testing", max_videos=3, seed=1)
        sampled = loader.sample_vids()
        assert len(sampled) == 3

        frozen_loader = CoinLoader(f, "testing", frozen_vids=sampled)
        refrozen = [v["vid"] for v in frozen_loader.load_videos()]
        assert refrozen == sampled


class TestStepQueries:
    def test_three_positions_per_video(self, tmp_path):
        # fixture has a step in each third, so 3 queries per video
        f = fixture(tmp_path, 3)
        assert len(CoinLoader(f, "testing", seed=1).step_queries()) == 9

    def test_positions_cover_all_three(self, tmp_path):
        f = fixture(tmp_path, 1)
        qs = CoinLoader(f, "testing", seed=1).step_queries()
        assert {q.position for q in qs} == {"early", "middle", "late"}

    def test_middle_target_is_central_step(self, tmp_path):
        f = fixture(tmp_path, 1)
        qs = CoinLoader(f, "testing", seed=1).step_queries()
        mid = [q for q in qs if q.position == "middle"][0]
        assert mid.target.label == "heat the pan"

    def test_correct_in_choices(self, tmp_path):
        f = fixture(tmp_path, 1)
        for q in CoinLoader(f, "testing", seed=1).step_queries():
            assert q.choices[q.correct] == q.target.label

    def test_choice_count(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).step_queries(n_distractors=3)[0]
        assert len(q.choices) == 4

    def test_has_anchor_ts(self, tmp_path):
        f = fixture(tmp_path, 1)
        for q in CoinLoader(f, "testing", seed=1).step_queries():
            assert q.ts is not None

    def test_question_is_localized(self, tmp_path):
        # the timestamp anchor must appear in the question text
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).step_queries()[0]
        assert "t=" in q.question

    def test_exp_type(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).step_queries()[0].exp_type == "step_query"


class TestSequenceQueries:
    def test_generates(self, tmp_path):
        f = fixture(tmp_path, 2)
        assert len(CoinLoader(f, "testing", seed=1).sequence_queries()) == 2

    def test_has_ts(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).sequence_queries()[0].ts is not None

    def test_has_ref(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).sequence_queries()[0].ref is not None

    def test_binary_choices(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).sequence_queries()[0].choices == ["Yes", "No"]

    def test_ground_truth_consistency(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).sequence_queries()[0]
        if q.meta["ref_relation"] == "before":
            assert q.correct == 1
        else:
            assert q.correct == 0


class TestAblationQueries:
    def test_tagged(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).ablation_queries()[0].exp_type == "frame_ablation"

    def test_qid_tag(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert "_ablation_" in CoinLoader(f, "testing", seed=1).ablation_queries()[0].qid

    def test_reuses_step_structure(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).ablation_queries(n_distractors=3)[0]
        assert len(q.choices) == 4


class TestAllQueries:
    def test_all_four_types(self, tmp_path):
        f = fixture(tmp_path, 2)
        out = CoinLoader(f, "testing", seed=1).all_queries()
        assert set(out) == {"step_query", "sequence_query", "frame_ablation", "position_swap_query"}
        assert all(len(v) > 0 for v in out.values())


class TestPositionSwapQueries:
    def test_one_per_video(self, tmp_path):
        f = fixture(tmp_path, 2)
        assert len(CoinLoader(f, "testing", seed=1).position_swap_queries()) == 2

    def test_targets_first_step(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).position_swap_queries()[0]
        assert q.target.id == 0
        assert q.target.label == "crack eggs"

    def test_position_marked_early(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).position_swap_queries()[0]
        assert q.position == "early"

    def test_exp_type(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).position_swap_queries()[0]
        assert q.exp_type == "position_swap_query"

    def test_has_anchor_ts(self, tmp_path):
        f = fixture(tmp_path, 1)
        assert CoinLoader(f, "testing", seed=1).position_swap_queries()[0].ts is not None

    def test_correct_in_choices(self, tmp_path):
        f = fixture(tmp_path, 1)
        q = CoinLoader(f, "testing", seed=1).position_swap_queries()[0]
        assert q.choices[q.correct] == q.target.label
