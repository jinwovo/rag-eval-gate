"""Render the social preview cards (og:image) for both repositories.

A link pasted into Slack, X or Discord unfurls into a card, and GitHub's default card is the
repository name over a grey grid — indistinguishable from every other repository. The card is
often the only thing anyone sees, so it should carry the one claim worth carrying.

Both cards are the same finding, aimed differently: the tool's card leads with what the tool
prints, and the system's card leads with the audit that produced it.

    python docs/make_social.py

Needs matplotlib. Like plot_anytime.py in the sibling repository, this makes documentation
and gates nothing, so it is outside the zero-dependency promise the package itself keeps.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import FancyBboxPatch                          # noqa: E402

# GitHub renders social previews at 1280x640 and crops aggressively at small sizes, so the
# type is large and the margins are wide.
WIDTH, HEIGHT, DPI = 1280, 640, 100
INK = "#f5f5ef"
INK_2 = "#c3c2b7"
INK_3 = "#8d8c83"
SURFACE = "#14140f"
PANEL = "#1c1c18"
ACCENT = "#f08a5d"        # the "this is wrong" colour, reused from the dark chart theme
GOOD = "#6aa5ec"


def card(path: Path, kicker: str, headline: list[str], detail: list[tuple[str, str]],
         footer: str) -> None:
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_facecolor(SURFACE)

    ax.text(0.06, 0.86, kicker, fontsize=13, color=ACCENT, family="monospace",
            fontweight="bold", va="top")

    y = 0.735
    for line in headline:
        ax.text(0.06, y, line, fontsize=34, color=INK, va="top", fontweight="bold",
                linespacing=1.1)
        y -= 0.135

    # The numbers, in a panel so they read as output rather than as more prose.
    panel_top = y - 0.02
    panel_height = 0.055 + 0.085 * len(detail)
    ax.add_patch(FancyBboxPatch((0.06, panel_top - panel_height), 0.88, panel_height,
                                boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=PANEL, edgecolor="#33332c", linewidth=1.2))
    row = panel_top - 0.062
    for label, value in detail:
        ax.text(0.09, row, label, fontsize=15, color=INK_3, family="monospace", va="center")
        ax.text(0.91, row, value, fontsize=17, color=GOOD, family="monospace",
                va="center", ha="right", fontweight="bold")
        row -= 0.085

    ax.text(0.06, 0.075, footer, fontsize=14, color=INK_2, va="center", family="monospace")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}  ({WIDTH}x{HEIGHT})")


def main() -> int:
    out = Path(__file__).resolve().parent
    card(
        out / "social-tool.png",
        kicker="retrieval-eval-gate",
        headline=["Your eval number is wider", "than you think."],
        detail=[
            ("Recall@5 = 1.00 on 10 queries", "[0.69, 1.00]"),
            ("that +0.30 lift over BM25", "p floor 0.25"),
            ("could it ever be significant?", "no"),
        ],
        footer="pip install retrieval-eval-gate   ·   jinwovo.github.io/rag-eval-gate",
    )
    card(
        out / "social-recall.png",
        kicker="recall",
        headline=["I audited my own README.", "Three claims failed."],
        detail=[
            ("a perfect score, honestly", "[0.69, 1.00]"),
            ("the headline lift", "unresolvable"),
            ("the nightly tuner needed", "~7,000 queries"),
        ],
        footer="hybrid search · grounded RAG · and the tools that checked it",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
