"""The contamination rule: turns a mask into clean / needs review / contaminated.

Why three outcomes instead of two
---------------------------------
The training notebook flagged a photo as soon as 20 or more pixels were
predicted non-organic. On the 67-photo locked test that rule found 47 of 48
contaminated photos (sensitivity 97.92%) but also flagged 7 of 18 clean organic
photos (specificity 61.11%): too many false alarms for a real site.

`ml/tune_contamination_rule.py` picked a second threshold using only the 383
out-of-fold development photos (rule: highest specificity while sensitivity
stays at or above 95%). The answer was 450 pixels. Photos between 20 and 449
pixels go to a person instead of being flagged automatically, so nothing the
old rule caught is silently dropped.

Measured once afterwards on the locked test (5-fold ensemble predictions):
  * automatic flags: 47 of 48 contaminated photos (97.92%), unchanged
  * clean organic photos wrongly flagged: 4 of 18, down from 7 (specificity
    77.78%, up from 61.11%)
  * photos sent to a person: 3 of 67

The thresholds are pixel counts on the 1152 x 648 model input, which is why
the service always resizes to that size first.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    CLEAN = "clean"
    NEEDS_REVIEW = "needs_review"
    CONTAMINATED = "contaminated"


@dataclass(frozen=True)
class ContaminationRule:
    clean_below_px: int = 20
    flag_at_px: int = 450
    version: str = "rule-v2-oof-tuned"

    def __post_init__(self) -> None:
        if not 0 < self.clean_below_px <= self.flag_at_px:
            raise ValueError("need 0 < clean_below_px <= flag_at_px")

    def decide(self, non_organic_px: int) -> Decision:
        if non_organic_px < self.clean_below_px:
            return Decision.CLEAN
        if non_organic_px < self.flag_at_px:
            return Decision.NEEDS_REVIEW
        return Decision.CONTAMINATED

    def to_dict(self) -> dict:
        return {"version": self.version, "clean_below_px": self.clean_below_px, "flag_at_px": self.flag_at_px}


def advice(decision: Decision, pieces_total: int) -> str:
    """One plain sentence telling the person what to do."""
    if decision is Decision.CLEAN:
        return "No non-organic waste found. This bin can go to composting."
    if decision is Decision.NEEDS_REVIEW:
        return "A small possible non-organic item was found. A reviewer will confirm before anyone acts."
    item = "item" if pieces_total == 1 else "items"
    return f"Remove the {pieces_total} marked non-organic {item} before this bin goes to composting."
