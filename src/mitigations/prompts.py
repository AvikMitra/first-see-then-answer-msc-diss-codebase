# prompts for the cot and selfloc arms
from __future__ import annotations
import re

_STEP1_TIMED = ("List the frames in order. For each, give at most 6 words naming the action "
                "or object visible, prefixed by its timestamp. Write 'unclear' for a frame "
                "you cannot read rather than guessing.")
_STEP1_ACTION = ("List the frames in order. For each, give at most 6 words naming the action "
                 "or object visible. Write 'unclear' for a frame you cannot read rather than "
                 "guessing.")

ANTI_PRIOR = (
    "You are analysing a sequence of still frames sampled in temporal order from a single "
    "instructional video. The frames are your only evidence. Do not rely on general "
    "assumptions about how such tasks are usually done - base your answer on what is "
    "actually visible in these specific frames."
)


def cot_instruction(timed: bool, has_nota: bool) -> str:
    # Describe-then-answer instruction, appended after question + options
    step5 = ("5. Decide. If the frames genuinely do not contain enough information to answer, "
             "choose the \"None of the above\" option rather than guessing from prior knowledge."
             if has_nota else
             "5. Decide. Commit to the option best supported by the frames.")
    return (
        "Work through this step by step before answering:\n"
        f"1. {_STEP1_TIMED if timed else _STEP1_ACTION}\n"
        "2. Locate the evidence. Identify which specific frame(s) are relevant to this "
        "question, and what in them supports an answer.\n"
        "3. Reason about order. Using only what you observed, work out the temporal "
        "relationship the question asks about.\n"
        "4. Check against the options. Compare your conclusion to each option. Rule out the "
        "ones the frames contradict.\n"
        f"{step5}\n\n"
        "Keep steps 2-4 to one or two sentences each.\n"
        "After your reasoning, end with your final answer as the option number in "
        "parentheses, e.g. (2). Output exactly one option number on the final line."
    )


LOCALISE_QUESTION = (
    "At roughly what point in this video does the following step occur?\n\n"
    "  Step: \"{step}\"\n\n"
    "Answer with a single percentage of the way through the video, from 0% (very "
    "beginning) to 100% (very end). Base your answer on the frames, not on how such "
    "tasks are usually ordered.\n"
    "Output only the percentage in the form <NN%> on the final line, e.g. <35%>."
)

SOFT_MARKER = (
    "\n\nHint: the step referred to in the question - \"{step}\" - most likely appears "
    "around frame {lo} to frame {hi} of the {n} frames shown (numbered in order). Use that "
    "as a starting point, but verify it against the frames themselves."
)

_ANGLE = re.compile(r"<\s*([0-9]{1,3})\s*%?\s*>")
_PCT = re.compile(r"([0-9]{1,3}(?:\.[0-9]+)?)\s*%")


def parse_fraction(text: str) -> float | None:
    # model output -> fraction in [0, 1], or None. Last match wins
    if not text:
        return None
    for pat in (_ANGLE, _PCT):
        m = pat.findall(text)
        if m:
            try:
                v = float(m[-1])
            except ValueError:
                continue
            if 0.0 <= v <= 100.0:
                return v / 100.0
    # bare number on the final line, short outputs only
    tail = text.strip().splitlines()[-1].strip() if text.strip() else ""
    if len(tail) <= 8:
        m = re.fullmatch(r"([0-9]{1,3}(?:\.[0-9]+)?)", tail)
        if m and 0.0 <= float(m.group(1)) <= 100.0:
            return float(m.group(1)) / 100.0
    return None
