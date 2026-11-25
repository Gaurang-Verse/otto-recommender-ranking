"""Common interface for Stage-1 candidate generators."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

Event = dict  # {"aid": int, "ts": int, "type": str, ...}
Candidate = tuple[int, float]  # (aid, source-specific score)


@runtime_checkable
class CandidateGenerator(Protocol):
    """A candidate generator fits on training sessions and proposes items for a session prefix."""

    name: str

    def fit(self, train_df: pd.DataFrame) -> CandidateGenerator: ...

    def candidates(self, prefix: list[Event], k: int) -> list[Candidate]:
        """Return up to ``k`` (aid, score) candidates for the given session prefix."""
        ...

    def save(self, path: str) -> None: ...

    @classmethod
    def load(cls, path: str) -> CandidateGenerator: ...
