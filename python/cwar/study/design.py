"""Within-subjects designs: balanced Latin squares and study configuration (Section 6)."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..util import load_json


def williams_design(n: int) -> list[list[int]]:
    """Balanced Latin square (Williams, 1949).

    Every condition appears once in every position, and every ordered pair of conditions appears
    in adjacent positions equally often (first-order carry-over balance). For odd n this needs 2n
    sequences: the square and its mirror.
    """
    if n < 1:
        return []
    first = [0]
    lo, hi, take_lo = 1, n - 1, True
    while len(first) < n:
        if take_lo:
            first.append(lo)
            lo += 1
        else:
            first.append(hi)
            hi -= 1
        take_lo = not take_lo
    rows = [[(c + r) % n for c in first] for r in range(n)]
    if n % 2 == 1:
        rows += [list(reversed(row)) for row in rows]
    return rows


def latin_square(n: int) -> list[list[int]]:
    return [[(c + r) % n for c in range(n)] for r in range(n)]


def balance_report(rows: list[list[int]]) -> dict:
    n = len(rows[0]) if rows else 0
    pos = Counter((p, c) for row in rows for p, c in enumerate(row))
    carry = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
    pos_counts = set(pos.values())
    carry_counts = set(carry.values())
    return {"n_conditions": n, "n_sequences": len(rows), "position_balanced": len(pos_counts) == 1,
            "carryover_balanced": len(carry_counts) == 1 and len(carry) == n * (n - 1),
            "position_counts": sorted(pos_counts), "carryover_counts": sorted(carry_counts)}


def participants_for_full_balance(n_conditions: int) -> int:
    """Smallest N that runs every sequence of the Williams design equally often."""
    return len(williams_design(n_conditions))


@dataclass
class StudyConfig:
    id: str
    title: str
    factor: str  # "anchoring" (Study 1) | "technique" (Study 2)
    conditions: list[str]
    tasks: list[str]  # task ids "<guidance id>@<category>/<target instance>"
    technique: str = "plain"  # fixed technique for Study 1
    steps_per_block: int = 10
    errors_per_block: int = 3  # Study 1: manipulated steps in an error block
    first_error_after: int = 1  # no manipulation on the first k steps of a block
    min_gap: int = 1  # at least this many correct steps between manipulated steps
    min_correct_frac: float = 0.6  # Study 2: majority of steps correct
    geometric_levels: dict = field(default_factory=lambda: {"small": "0.5", "large": "0.9"})  # profile quantiles
    confirm_threshold: float = 0.6
    topk: int = 3
    n_participants: int = 18
    seed: int = 2026
    profile: str = ""  # path to an error profile (empty: literature default)
    questionnaires: dict = field(default_factory=lambda: {"pre": ["demographics"], "after_block": ["nasa_tlx", "trust_jian"],
                                                           "post": ["post_study"]})

    @staticmethod
    def load(path: str | Path) -> "StudyConfig":
        return StudyConfig(**load_json(path))

    def to_dict(self) -> dict:
        return asdict(self)

    def sequences(self) -> list[list[int]]:
        return williams_design(len(self.conditions))

    def balance_warnings(self) -> list[str]:
        k = len(self.sequences())
        out = []
        if self.n_participants % k:
            lo = (self.n_participants // k) * k
            out.append(f"N={self.n_participants} is not a multiple of the {k} Williams sequences for "
                       f"{len(self.conditions)} conditions; order effects are only fully balanced at N="
                       f"{lo or k} or {lo + k}.")
        if len(self.tasks) < len(self.conditions):
            out.append(f"{len(self.tasks)} tasks for {len(self.conditions)} blocks: tasks will repeat within a session.")
        return out


STUDY1 = StudyConfig(
    id="study1", title="Study 1 - anchoring error type (RQ1)", factor="anchoring",
    conditions=["correct", "geo_small", "geo_large", "semantic", "gross"], tasks=[], technique="plain",
    steps_per_block=10, errors_per_block=3, n_participants=18)

STUDY2 = StudyConfig(
    id="study2", title="Study 2 - uncertainty communication technique (RQ2)", factor="technique",
    conditions=["plain", "confidence", "candidates", "reference", "confirm"], tasks=[], steps_per_block=10,
    min_correct_frac=0.6, n_participants=24)
