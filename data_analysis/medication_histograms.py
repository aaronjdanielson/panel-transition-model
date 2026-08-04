"""2x2 small-multiples of the medication-count distribution at months 0, 3, 6, 9.

Response falls sharply across waves, so each panel shows the share of respondents
(a comparable distribution) rather than a raw frequency, with its respondent count.
Run from the repository root:

    PYTHONPATH=src:. python -m data_analysis.medication_histograms
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from data_analysis.registry import load_panel

PANEL = "data/private/medication_panel_level_long.csv"
MAX_STATE = 10
OUTPUT = "medication_count_by_visit.png"
VISITS = ((0, "Baseline (month 0)"), (1, "Month 3"), (2, "Month 6"), (3, "Month 9"))
BLUE, INK, MUTED, GRID = "#285f8f", "#22303c", "#6b7885", "#dfe4ea"


def observed_shares(panel, wave):
    """Return the medication-count shares among respondents and the respondent count."""

    observed = panel.observed[:, wave]
    counts = np.bincount(panel.states[observed, wave], minlength=panel.n_states)
    return counts / observed.sum(), int(observed.sum())


def figure(panel):
    """Draw the 2x2 grid of visit-specific medication-count distributions."""

    grid = np.arange(panel.n_states)
    shares = {wave: observed_shares(panel, wave) for wave, _ in VISITS}
    ymax = max(share.max() for share, _ in shares.values()) * 1.12

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True, sharey=True)
    for ax, (wave, title) in zip(axes.ravel(), VISITS):
        share, n = shares[wave]
        ax.bar(grid, share, width=0.82, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_title(f"{title}   (n = {n:,} respondents)", fontsize=10.5, color=INK, loc="left", pad=6)
        ax.set_ylim(0, ymax)
        ax.set_xticks(grid, panel.state_labels)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=MUTED, length=0)
        for side, color in (("top", None), ("right", None), ("left", GRID), ("bottom", GRID)):
            ax.spines[side].set_visible(color is not None)
            if color:
                ax.spines[side].set_color(color)

    for ax in axes[-1, :]:
        ax.set_xlabel("medication count", color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of respondents", color=INK)

    fig.suptitle("Concomitant-medication count distribution by visit",
                 fontsize=13, fontweight="bold", color=INK, x=0.012, ha="left", y=0.99)
    fig.text(0.012, 0.945, "Share among observed participants; the last category is 10+ medications.",
             fontsize=9.5, color=MUTED, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def main():
    panel, _ = load_panel(PANEL, max_state=MAX_STATE)
    figure(panel).savefig(OUTPUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
