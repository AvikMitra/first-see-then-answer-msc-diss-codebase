import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import accuracy, macro_f1, ece, mcnemar, mcnemar_correctness, random_baseline, human_gap, summarise


class TestAccuracy:
    def test_perfect(self):
        assert accuracy([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    def test_all_wrong(self):
        assert accuracy([1, 1, 1], [0, 0, 0]) == 0.0

    def test_random_near_half(self):
        import random
        random.seed(42)
        t = [random.randint(0, 1) for _ in range(1000)]
        p = [random.randint(0, 1) for _ in range(1000)]
        assert 0.4 < accuracy(t, p) < 0.6

    def test_empty(self):
        assert accuracy([], []) == 0.0


class TestMacroF1:
    def test_perfect(self):
        assert macro_f1([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0)

    def test_all_wrong(self):
        assert macro_f1([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(0.0)

    def test_partial(self):
        assert 0.0 < macro_f1([0, 0, 1, 1], [0, 1, 1, 1]) < 1.0


class TestECE:
    def test_perfect_calibration(self):
        assert ece([1, 1, 1, 1], [1, 1, 1, 1], [1.0] * 4) == pytest.approx(0.0)

    def test_overconfident_wrong(self):
        assert ece([0, 0, 0, 0], [1, 1, 1, 1], [1.0] * 4) > 0.5


class TestMcNemar:
    def test_identical_no_diff(self):
        chi2, p = mcnemar([0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0, 1, 1, 1, 0])
        assert chi2 == pytest.approx(0.0) and p == pytest.approx(1.0)

    def test_significant_diff(self):
        _, p = mcnemar([1] * 100, [0] * 100, [1] * 100)
        assert p < 0.05


class TestMcNemarCorrectness:
    def test_identical_not_significant(self):
        a = [True, False, True, False, True]
        b = [True, False, True, False, True]
        r = mcnemar_correctness(a, b)
        assert r["n_discordant"] == 0
        assert r["p_value"] == pytest.approx(1.0)
        assert r["significant"] is False

    def test_clear_difference_significant(self):
        # condition A correct, condition B wrong, on every single item
        a = [True] * 50
        b = [False] * 50
        r = mcnemar_correctness(a, b)
        assert r["a_only_correct"] == 50
        assert r["b_only_correct"] == 0
        assert r["significant"] is True
        assert r["p_value"] < 0.05

    def test_small_real_difference_like_frame_ablation(self):
        import random
        random.seed(0)
        n = 228
        a = [random.random() < 0.2544 for _ in range(n)]
        b = [random.random() < 0.1842 for _ in range(n)]
        r = mcnemar_correctness(a, b)
        assert r["n_pairs"] == n
        assert isinstance(r["p_value"], float)

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            mcnemar_correctness([True, False], [True])

    def test_returns_required_keys(self):
        r = mcnemar_correctness([True, False], [False, True])
        assert {"n_pairs", "n_discordant", "a_only_correct", "b_only_correct",
                "chi2", "p_value", "significant"} <= r.keys()

    def test_empty_input(self):
        r = mcnemar_correctness([], [])
        assert r["n_pairs"] == 0
        assert r["significant"] is False


class TestHelpers:
    def test_random_baseline(self):
        assert random_baseline(2) == pytest.approx(0.5)
        assert random_baseline(4) == pytest.approx(0.25)

    def test_human_gap(self):
        assert human_gap(0.82, 0.45) == pytest.approx(0.37)


class TestSummarise:
    def test_keys(self):
        s = summarise([1, 0, 1, 0], [1, 0, 1, 0], model="test")
        assert "accuracy" in s and "macro_f1" in s and "n" in s

    def test_with_human_acc(self):
        s = summarise([1, 0, 1, 0], [1, 1, 0, 0], human_acc=0.9, model="test")
        assert "human_gap" in s and "significant" in s

    def test_default_n_classes_is_binary(self):
        s = summarise([1, 0], [1, 0], model="test")
        assert s["random_base"] == pytest.approx(0.5)

    def test_n_classes_four_way(self):
        s = summarise([1, 0], [1, 0], model="test", n_classes=4)
        assert s["random_base"] == pytest.approx(0.25)

    def test_n_classes_affects_only_random_base(self):
        s2 = summarise([1, 0, 1, 1], [1, 0, 0, 1], model="test", n_classes=2)
        s4 = summarise([1, 0, 1, 1], [1, 0, 0, 1], model="test", n_classes=4)
        assert s2["accuracy"] == s4["accuracy"]
        assert s2["random_base"] != s4["random_base"]
