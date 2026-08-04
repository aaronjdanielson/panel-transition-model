"""Enrich the medication panel with wave-specific cannabis product and dose.

Paper 1 carried only baseline cannabis status. The source registry file has
visit-level cannabis for the same participants (roc_respondent_uuid == the panel's
roc_uuid, a perfect join). This script joins wave-specific product and dose onto the
scheduled-visit panel, producing the data foundation for the joint medication-count
and cannabis-status model (Paper 2). Output stays in data/private/ (git-ignored).

Run from the panel-transition-model repository root:
    python data_analysis/enrich_cannabis_panel.py
"""

import numpy as np
import pandas as pd

PANEL = "data/private/medication_panel_level_long.csv"
MEDS = "../research-cannabis/out/research_meds_v1v2.csv"
OUTPUT = "data/private/medication_cannabis_panel_long.csv"
SCHEDULE = (0, 3, 6, 9, 12)
PROFILE = {1.0: "cbd_only", 2.0: "both", 3.0: "thc_only", 4.0: "none"}
THC_COLS = ["total_oral_thc", "total_inhaled_thc", "total_topical_thc"]
CBD_COLS = ["total_oral_cbd", "total_inhaled_cbd", "total_topical_cbd"]


def cannabis_by_visit(meds):
    """One row per (participant, scheduled wave): self-reported use, product, dose.

    The primary exposure is ``cannabis_user`` = ``current_cannabis_use != 0``, the
    same self-reported construct that defines the validated ``cannabis_at_baseline``
    (98 = "user, code missing" is product-confirmed and counts as a user). Product
    category and dose are secondary (product sensitivity and dose-response analyses).
    """

    visit = meds[meds["time_months"].isin(SCHEDULE)].copy()
    visit["ccu"] = pd.to_numeric(visit["current_cannabis_use"], errors="coerce")
    visit["cannabis_user"] = (visit["ccu"] != 0).astype("Int64")
    visit["product"] = visit["cannabinoid_profile"].map(PROFILE)
    visit["cannabis_any"] = visit["product"].isin(["cbd_only", "thc_only", "both"]).astype("Int64")
    visit["thc_mg"] = visit[THC_COLS].sum(axis=1, min_count=1)
    visit["cbd_mg"] = visit[CBD_COLS].sum(axis=1, min_count=1)
    grouped = visit.groupby(["roc_respondent_uuid", "time_months"], as_index=False)
    summary = grouped.agg(
        cannabis_user=("cannabis_user", "max"),
        current_cannabis_use=("ccu", "first"),
        product=("product", "first"),
        cannabis_any=("cannabis_any", "max"),
        uses_cbd=("uses_cbd", "max"),
        uses_thc=("uses_thc", "max"),
        thc_mg=("thc_mg", "max"),
        cbd_mg=("cbd_mg", "max"),
    )
    summary["cannabis_observed"] = 1  # every source visit row is an observed response
    return summary.rename(columns={"roc_respondent_uuid": "roc_uuid", "time_months": "month"})


def main():
    panel = pd.read_csv(PANEL)
    cannabis = cannabis_by_visit(pd.read_csv(MEDS, low_memory=False))
    enriched = panel.merge(cannabis, on=["roc_uuid", "month"], how="left")
    enriched["cannabis_observed"] = enriched["cannabis_observed"].fillna(0).astype(int)
    enriched.to_csv(OUTPUT, index=False)

    total = len(enriched)
    observed = int(enriched["cannabis_observed"].sum())
    print(f"wrote {OUTPUT}: {total} rows, cannabis observed at {observed} "
          f"({100 * observed / total:.1f}%) participant-waves")
    seen = enriched[enriched.cannabis_observed == 1]
    base_users = int(seen.loc[seen.month == 0, "cannabis_user"].sum())
    print(f"baseline cannabis users (current_cannabis_use != 0): {base_users}  "
          f"(validated cannabis_at_baseline: 2304)")
    print("cannabis_user rate by wave (where observed):")
    print(seen.groupby("month")["cannabis_user"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
