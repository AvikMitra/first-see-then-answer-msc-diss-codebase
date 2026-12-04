# mitigation arms
from .prompts import cot_instruction, LOCALISE_QUESTION, parse_fraction, SOFT_MARKER
from .localizer import SigLipLocalizer, spread_evenly, keep_frames

MITIGATIONS = ["none", "cot", "retrieve", "selfloc", "softloc", "baselinek"]

__all__ = ["MITIGATIONS", "cot_instruction", "LOCALISE_QUESTION", "parse_fraction",
           "SOFT_MARKER",
           "SigLipLocalizer", "spread_evenly", "keep_frames"]
