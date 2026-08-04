"""Write the six prespecified dropout tables for the paper.

Examples
--------
>>> # from data_analysis.dropout import write_dropout_tables
>>> # write_dropout_tables(
>>> #     panel,
>>> #     "data_analysis/out",
>>> #     cannabis="cannabis_baseline",
>>> #     cohort="cohort",
>>> # )
"""

from __future__ import annotations

from pathlib import Path

from panel_transition import PanelData, dropout_tables


def write_dropout_tables(
    panel: PanelData,
    output_dir: str | Path,
    *,
    cannabis: str,
    cohort: str,
) -> None:
    """Write each prespecified dropout table to a separate CSV file."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    report = dropout_tables(panel, cannabis=cannabis, cohort=cohort)
    for name, table in report.as_dict().items():
        table.to_csv(directory / f"{name}.csv", index=False)
