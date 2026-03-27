#!/usr/bin/env python3
"""
Generate figures for the Advanced RAG module.

Produces:
  - docs/images/sentence_window.png       — sentence-window retrieval diagram
  - docs/images/auto_merge.png            — hierarchical tree with auto-merging
  - docs/images/rag_triad.png             — radar chart of RAG triad metrics
  - docs/images/retrieval_comparison.png  — grouped bar chart comparing retrieval strategies

All figures use a dark theme (#1a1a2e background) with the project color palette.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Theme configuration
# ---------------------------------------------------------------------------
BG_COLOR = "#1a1a2e"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#2a2a4e"
COLORS = ["#4f7cac", "#5a9e8f", "#9b6b9e", "#c47e3a", "#b85450"]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "docs" / "images"


def setup_dark_theme():
    """Configure matplotlib for dark theme."""
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.3,
        "legend.facecolor": "#16213e",
        "legend.edgecolor": GRID_COLOR,
        "legend.labelcolor": TEXT_COLOR,
        "font.family": "sans-serif",
        "font.size": 11,
    })


def _draw_box(ax, x, y, w, h, text, color, fontsize=9, alpha=0.85,
              subtext=None, bold=True):
    """Draw a rounded box with text."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.1",
        facecolor=color, edgecolor="white",
        linewidth=1.2, alpha=alpha,
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x, y + (0.1 if subtext else 0), text,
            ha="center", va="center", fontsize=fontsize,
            fontweight=weight, color="white")
    if subtext:
        ax.text(x, y - 0.2, subtext,
                ha="center", va="center", fontsize=fontsize - 2,
                color="#d0d0d0", style="italic")


def generate_sentence_window():
    """Generate sentence-window retrieval diagram."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor(BG_COLOR)

    # Title
    ax.text(7, 6.6, "Sentence-Window Retrieval", ha="center",
            fontsize=16, fontweight="bold", color=TEXT_COLOR)
    ax.text(7, 6.2, "Embed small (sentence) -- Retrieve precise -- Return large (window)",
            ha="center", fontsize=10, color="#aaaaaa", style="italic")

    # Left side: Document sentences
    sentences = [
        "Client reported sleep\nimproved to 6 hrs.",
        "She completed the\nself-compassion journal.",
        "Client stated guilt over\nthe medication error.",
        "No suicidal ideation.\nPassive death wishes resolved.",
        "PHQ-9 decreased\nfrom 16 to 13.",
        "We discussed separating\nidentity from performance.",
    ]

    y_start = 5.2
    y_step = 0.82
    sent_x = 2.5
    sent_w = 3.2
    sent_h = 0.6

    for i, sent in enumerate(sentences):
        y = y_start - i * y_step
        # Highlight the retrieved sentence (index 3)
        if i == 3:
            color = COLORS[4]  # retrieved sentence
            box = FancyBboxPatch(
                (sent_x - sent_w / 2, y - sent_h / 2), sent_w, sent_h,
                boxstyle="round,pad=0.08",
                facecolor=color, edgecolor="white", linewidth=2, alpha=0.9,
            )
            ax.add_patch(box)
            ax.text(sent_x, y, sent, ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
            ax.text(sent_x + sent_w / 2 + 0.15, y, "RETRIEVED",
                    fontsize=7, color=COLORS[4], fontweight="bold",
                    rotation=0, va="center")
        # Window sentences (indices 2, 3, 4)
        elif i in (2, 4):
            color = COLORS[3]
            box = FancyBboxPatch(
                (sent_x - sent_w / 2, y - sent_h / 2), sent_w, sent_h,
                boxstyle="round,pad=0.08",
                facecolor=color, edgecolor="white", linewidth=1.5, alpha=0.7,
            )
            ax.add_patch(box)
            ax.text(sent_x, y, sent, ha="center", va="center",
                    fontsize=8, color="white")
        else:
            color = "#2a2a4e"
            box = FancyBboxPatch(
                (sent_x - sent_w / 2, y - sent_h / 2), sent_w, sent_h,
                boxstyle="round,pad=0.08",
                facecolor=color, edgecolor="#444466", linewidth=1, alpha=0.6,
            )
            ax.add_patch(box)
            ax.text(sent_x, y, sent, ha="center", va="center",
                    fontsize=8, color="#999999")

    # Window bracket
    window_top = y_start - 2 * y_step + sent_h / 2 + 0.05
    window_bot = y_start - 4 * y_step - sent_h / 2 - 0.05
    bracket_x = sent_x + sent_w / 2 + 0.6
    ax.plot([bracket_x, bracket_x + 0.2, bracket_x + 0.2, bracket_x],
            [window_top, window_top, window_bot, window_bot],
            color=COLORS[3], linewidth=2)
    ax.text(bracket_x + 0.35, (window_top + window_bot) / 2,
            "Window\n(+/- 1)",
            fontsize=8, color=COLORS[3], fontweight="bold",
            va="center")

    ax.text(2.5, 0.4, "Document Sentences",
            ha="center", fontsize=11, fontweight="bold", color=TEXT_COLOR)

    # Right side: What the LLM receives
    _draw_box(ax, 10.5, 4.5, 4.5, 1.2,
              "LLM Context Window", COLORS[0], fontsize=11,
              subtext="Receives full window, not just matched sentence")

    # Arrow from window to LLM
    ax.annotate(
        "",
        xy=(8.2, 4.5),
        xytext=(5.7, 3.6),
        arrowprops=dict(
            arrowstyle="->,head_width=0.3,head_length=0.2",
            color=COLORS[3], linewidth=2.5,
        ),
    )

    # Window content in LLM box
    window_text = (
        "Context sent to LLM:\n"
        '"Client stated guilt over the medication error.\n'
        'No suicidal ideation. Passive death wishes resolved.\n'
        'PHQ-9 decreased from 16 to 13."'
    )
    ax.text(10.5, 2.8, window_text, ha="center", va="center",
            fontsize=8, color="#cccccc",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#16213e",
                      edgecolor=GRID_COLOR, alpha=0.8))

    # Key insight
    ax.text(10.5, 1.2,
            "Without window: \"No suicidal ideation\" alone\n"
            "is ambiguous -- was this recent or historical?\n\n"
            "With window: full clinical context shows\n"
            "resolved passive death wishes + improving PHQ-9",
            ha="center", va="center", fontsize=8.5, color=TEXT_COLOR,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#1e2a45",
                      edgecolor=COLORS[0], linewidth=1, alpha=0.8))

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "sentence_window.png", dpi=150,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Created: sentence_window.png")


def generate_auto_merge():
    """Generate hierarchical tree diagram showing auto-merging."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    fig.patch.set_facecolor(BG_COLOR)

    ax.text(7, 7.6, "Auto-Merging Retrieval: Hierarchical Document Chunks",
            ha="center", fontsize=15, fontweight="bold", color=TEXT_COLOR)

    # Level 0: Document
    _draw_box(ax, 7, 6.7, 3, 0.6, "Full Document", "#2a2a4e", fontsize=10,
              subtext="Discharge Summary")

    # Level 1: Sections
    sections = [
        ("Chief\nComplaint", 1.75),
        ("HPI", 4.5),
        ("Hospital\nCourse", 7),
        ("Discharge\nMedications", 9.5),
        ("Follow-Up", 12.25),
    ]

    for i, (name, x) in enumerate(sections):
        is_merged = (i == 3)  # Medications section gets merged
        color = COLORS[3] if is_merged else COLORS[0]
        lw = 2.5 if is_merged else 1.2
        _draw_box(ax, x, 5.1, 2.0, 0.7, name, color, fontsize=9,
                  bold=is_merged)
        if is_merged:
            ax.text(x, 4.5, "MERGED", fontsize=8, ha="center",
                    color=COLORS[3], fontweight="bold")
        # Connect to document
        ax.plot([x, 7], [5.45, 6.4], color="#555577", linewidth=1, alpha=0.5)

    # Level 2: Paragraphs (leaves) for Medications section
    med_paras = [
        ("Sacubitril/\nvalsartan\n49/51mg BID", 8.0, True),
        ("Carvedilol\n12.5mg BID", 9.15, False),
        ("Furosemide\n60mg BID", 10.3, True),
        ("Dapagliflozin\n10mg daily\n(NEW)", 11.45, True),
    ]

    for label, x, retrieved in med_paras:
        color = COLORS[4] if retrieved else "#2a2a4e"
        edge = "white" if retrieved else "#444466"
        alpha = 0.85 if retrieved else 0.5
        box = FancyBboxPatch(
            (x - 0.5, 2.7), 1.0, 1.0,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor=edge,
            linewidth=1.5 if retrieved else 0.8, alpha=alpha,
        )
        ax.add_patch(box)
        ax.text(x, 3.2, label, ha="center", va="center",
                fontsize=7, color="white" if retrieved else "#888888")
        if retrieved:
            ax.text(x, 2.55, "hit", fontsize=7, ha="center",
                    color=COLORS[4], fontweight="bold")
        # Connect to section
        ax.plot([x, 9.5], [3.7, 4.75], color="#555577",
                linewidth=1, alpha=0.5)

    # HPI paragraphs (not merged)
    hpi_paras = [
        ("Dyspnea on\nexertion", 3.4, True),
        ("Orthopnea\n3 pillows", 4.5, False),
        ("Dietary\nindiscretion", 5.6, False),
    ]
    for label, x, retrieved in hpi_paras:
        color = COLORS[4] if retrieved else "#2a2a4e"
        edge = "white" if retrieved else "#444466"
        alpha = 0.85 if retrieved else 0.5
        box = FancyBboxPatch(
            (x - 0.5, 2.7), 1.0, 1.0,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor=edge,
            linewidth=1.5 if retrieved else 0.8, alpha=alpha,
        )
        ax.add_patch(box)
        ax.text(x, 3.2, label, ha="center", va="center",
                fontsize=7, color="white" if retrieved else "#888888")
        if retrieved:
            ax.text(x, 2.55, "hit", fontsize=7, ha="center",
                    color=COLORS[4], fontweight="bold")
        ax.plot([x, 4.5], [3.7, 4.75], color="#555577",
                linewidth=1, alpha=0.5)

    # Merge decision annotations
    ax.text(9.5, 1.8,
            "3 of 4 leaves retrieved (75%)\n> 40% threshold\n=> MERGE to section",
            ha="center", fontsize=9, color=COLORS[3],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e2a45",
                      edgecolor=COLORS[3], alpha=0.8))

    ax.text(4.5, 1.8,
            "1 of 3 leaves retrieved (33%)\n< 40% threshold\n=> Keep individual leaves",
            ha="center", fontsize=9, color=COLORS[0],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e2a45",
                      edgecolor=COLORS[0], alpha=0.8))

    # Legend
    legend_patches = [
        mpatches.Patch(color=COLORS[4], label="Retrieved leaf (embedding match)"),
        mpatches.Patch(color=COLORS[3], label="Merged section (auto-merge triggered)"),
        mpatches.Patch(color="#2a2a4e", label="Not retrieved"),
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=9,
              framealpha=0.8)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "auto_merge.png", dpi=150,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Created: auto_merge.png")


def generate_rag_triad():
    """Generate radar chart of RAG triad metrics for multiple scenarios."""
    categories = ["Context\nRelevance", "Groundedness", "Answer\nRelevance"]
    N = len(categories)

    scenarios = [
        ("Well-functioning RAG", [0.95, 1.0, 0.95], COLORS[1]),
        ("Hallucination", [0.90, 0.50, 0.90], COLORS[4]),
        ("Retrieval Failure", [0.10, 0.30, 0.50], COLORS[3]),
        ("Wrong Question Answered", [0.90, 1.0, 0.40], COLORS[2]),
        ("Partial Retrieval Noise", [0.67, 1.0, 0.95], COLORS[0]),
    ]

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    for name, values, color in scenarios:
        values_closed = values + values[:1]
        ax.plot(angles, values_closed, "o-", linewidth=2, label=name,
                color=color, markersize=6, alpha=0.85)
        ax.fill(angles, values_closed, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                       fontsize=8, color="#888888")
    ax.yaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.xaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.spines["polar"].set_color(GRID_COLOR)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
              fontsize=9, framealpha=0.8)
    ax.set_title("RAG Triad Evaluation: Clinical Scenarios",
                 fontsize=14, fontweight="bold", pad=30, color=TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rag_triad.png", dpi=150,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Created: rag_triad.png")


def generate_retrieval_comparison():
    """Generate grouped bar chart comparing retrieval strategies."""
    fig, ax = plt.subplots(figsize=(11, 6))

    metrics = ["Context\nRelevance", "Groundedness", "Answer\nRelevance",
               "Retrieval\nPrecision"]
    basic_rag = [0.62, 0.71, 0.68, 0.55]
    sentence_window = [0.78, 0.85, 0.82, 0.74]
    auto_merge = [0.81, 0.88, 0.80, 0.79]

    x = np.arange(len(metrics))
    width = 0.25

    bars1 = ax.bar(x - width, basic_rag, width, label="Basic RAG",
                   color=COLORS[4], alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x, sentence_window, width, label="Sentence-Window",
                   color=COLORS[0], alpha=0.85, edgecolor="white", linewidth=0.5)
    bars3 = ax.bar(x + width, auto_merge, width, label="Auto-Merge",
                   color=COLORS[1], alpha=0.85, edgecolor="white", linewidth=0.5)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.015,
                    f"{height:.2f}", ha="center", va="bottom",
                    fontsize=8, color=TEXT_COLOR, fontweight="bold")

    ax.set_ylabel("Score (0-1)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    # Minimum acceptable threshold
    ax.axhline(y=0.70, color=COLORS[3], linestyle="--", alpha=0.5, linewidth=1.5)
    ax.text(len(metrics) - 0.5, 0.71, "Minimum for clinical use",
            fontsize=8, color=COLORS[3], va="bottom", ha="right")

    ax.set_title("Retrieval Strategy Comparison on Clinical Therapy Notes",
                 fontsize=13, fontweight="bold", pad=15)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "retrieval_comparison.png", dpi=150,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Created: retrieval_comparison.png")


def main():
    """Generate all figures."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_dark_theme()

    print("Generating figures for 06-advanced-rag...")
    generate_sentence_window()
    generate_auto_merge()
    generate_rag_triad()
    generate_retrieval_comparison()
    print(f"All figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
