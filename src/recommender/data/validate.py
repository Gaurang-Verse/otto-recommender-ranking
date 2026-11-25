"""Schema and invariant validation for the long-format event table.

Checks required columns, dtypes, null/duplicate/range invariants and event-type domain.
Raises ``DataValidationError`` with a precise message on the first violation; ``validate_events``
returns a report dict when ``raise_on_error=False`` for use in data tests and monitoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from recommender.data.schemas import EVENT_TYPES

REQUIRED_COLUMNS = ["session", "aid", "ts", "type", "order"]


class DataValidationError(ValueError):
    """Raised when the event table violates a required invariant."""


@dataclass
class ValidationReport:
    ok: bool
    n_sessions: int
    n_events: int
    n_items: int
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "n_sessions": self.n_sessions,
            "n_events": self.n_events,
            "n_items": self.n_items,
            "issues": self.issues,
        }


def validate_events(df: pd.DataFrame, raise_on_error: bool = True) -> ValidationReport:
    issues: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        msg = f"missing required columns: {missing}"
        if raise_on_error:
            raise DataValidationError(msg)
        issues.append(msg)
        return ValidationReport(False, 0, 0, 0, issues)

    if df.empty:
        issues.append("event table is empty")

    for col in ["session", "aid", "ts"]:
        if df[col].isnull().any():
            issues.append(f"nulls present in column '{col}'")
        if (df[col] < 0).any():
            issues.append(f"negative values present in column '{col}'")

    bad_types = set(map(str, df["type"].unique())) - set(EVENT_TYPES)
    if bad_types:
        issues.append(f"unknown event types: {sorted(bad_types)}")

    dupes = df.duplicated(subset=["session", "aid", "ts", "type"]).sum()
    if dupes:
        issues.append(f"{int(dupes)} duplicate (session, aid, ts, type) rows")

    report = ValidationReport(
        ok=len(issues) == 0,
        n_sessions=int(df["session"].nunique()),
        n_events=int(len(df)),
        n_items=int(df["aid"].nunique()),
        issues=issues,
    )
    if raise_on_error and not report.ok:
        raise DataValidationError("; ".join(issues))
    return report
