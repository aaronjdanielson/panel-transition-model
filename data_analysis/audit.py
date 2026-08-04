"""Integrity audit of the registry panel -- runs before any model is fit.

Confirms the data satisfy every assumption the panel and likelihood rely on, so
the later fit is a controlled experiment rather than an ad hoc application.

Example
-------
>>> report = audit("data/synthetic_example.csv")
>>> bool(report["pass"].all())
True
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from data_analysis.registry import MAX_STATE, SCHEDULE


def audit(path: str) -> pd.DataFrame:
    """Return a table of integrity checks for the long registry CSV."""

    frame = pd.read_csv(path)
    baseline = frame[frame["month"] == SCHEDULE[0]]
    observed = frame["raw_count"].notna().to_numpy()
    response = frame["response"].astype(bool).to_numpy()
    count = pd.to_numeric(frame["raw_count"], errors="coerce")
    invariant_columns = (
        "cannabis_at_baseline",
        "registry_cohort",
        "age",
        "baseline_total_medication_count",
    )
    invariant = all(
        frame.groupby("roc_uuid")[column].nunique(dropna=False).le(1).all()
        for column in invariant_columns
    )
    count_agrees = int(
        (baseline["raw_count"] == baseline["baseline_total_medication_count"]).sum()
    )

    checks = [
        ("input sha256", True, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]),
        ("unique participant-wave", not frame.duplicated(["roc_uuid", "month"]).any(), ""),
        ("complete grid", len(frame) == frame["roc_uuid"].nunique() * len(SCHEDULE), f"{len(frame)} rows"),
        ("waves match schedule", set(frame["month"].unique()) == set(SCHEDULE), ""),
        ("baseline outcome present", baseline["raw_count"].notna().all(), ""),
        ("response == observation", bool((response == observed).all()), ""),
        ("baseline covariates invariant", invariant, ""),
        ("baseline count == month-0 count", count_agrees == len(baseline), f"{count_agrees}/{len(baseline)}"),
        ("no count above max_state", int((count > MAX_STATE).sum()) == 0, f"max={count.max():.0f}"),
    ]
    return pd.DataFrame(checks, columns=["check", "pass", "detail"])


def main(path: str = "data/private/medication_panel_level_long.csv") -> None:
    """Print the audit table and a single pass/fail line."""

    report = audit(path)
    print(report.to_string(index=False))
    print("ALL PASS" if report["pass"].all() else "FAILURES PRESENT")


if __name__ == "__main__":
    main()
