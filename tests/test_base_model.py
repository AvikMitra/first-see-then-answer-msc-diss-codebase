# tests for the robust answer parser and the score-exclusion behaviour

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.base_model import BaseModel


CHOICES = ["pour the orange juice", "pour the ingredients into the bowl",
           "whisk the eggs", "heat the pan"]


class TestParseExplicitNumber:
    def test_terse_paren(self):
        assert BaseModel._parse("(4) heat the pan", CHOICES)[1] == 3

    def test_verbose_prefers_explicit_number_over_substring(self):
        txt = ("Looking at the frames I see a yellow liquid being poured into a bowl, "
               "which could be confused with pour the ingredients into the bowl, but "
               "the action shown is heating. Final answer: (4)")
        assert BaseModel._parse(txt, CHOICES)[1] == 3

    def test_last_number_wins_when_options_restated(self):
        txt = "The options are (1), (2), (3), (4). I choose (2)."
        assert BaseModel._parse(txt, CHOICES)[1] == 1

    def test_option_keyword(self):
        assert BaseModel._parse("I think the answer is option 3.", CHOICES)[1] == 2

    def test_out_of_range_number_ignored(self):
        # (9) is out of range; should fall through, not crash or mis-map
        assert BaseModel._parse("Maybe (9)? Actually (1).", CHOICES)[1] == 0


class TestParseFallback:
    def test_substring_when_no_number(self):
        assert BaseModel._parse("the answer is heat the pan", CHOICES)[1] == 3

    def test_longest_choice_preferred(self):
        c = ["add water", "add water and salt"]
        # both substrings present; longer (more specific) one should win
        assert BaseModel._parse("you add water and salt here", c)[1] == 1

    def test_unparseable_returns_minus_one(self):
        assert BaseModel._parse("I cannot tell from these frames.", CHOICES)[1] == -1

    def test_empty_text(self):
        assert BaseModel._parse("", CHOICES) == ("unknown", -1)

    def test_empty_choices(self):
        assert BaseModel._parse("(1)", []) == ("unknown", -1)


class TestYesNoUnaffected:
    def test_yes(self):
        assert BaseModel._parse("(1) Yes", ["Yes", "No"])[1] == 0

    def test_no_word(self):
        assert BaseModel._parse("No, it has not happened yet. (2)", ["Yes", "No"])[1] == 1
