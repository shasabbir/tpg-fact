"""Plot two complementary MOCHEG development diagnostics using frozen means.

Sources: research/calibration_corrected_study/validation_reachability.csv
and robustness_effects.csv. These are original-packet descriptive results.
The full precision values are stored here for standalone figure reproduction.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator


# Group, number of eligible claims, fixed top-5, threshold, expected-F1.
STRATA = (
    ("None", 211, 0.0, 0.0, 0.0),
    ("Partial", 1200, 0.18413103651264637, 0.1964551974108401, 0.18385340613642023),
    ("Complete", 79, 0.3593015282888701, 0.42365545115750863, 0.5239621559874724),
)
# Condition, paired F1 difference, lower and upper descriptive 95% bounds.
EFFECTS = (
    ("Original", 0.008506733648804188, 0.0030193047419093313, 0.014210516003997335),
    ("Text only", 0.010272570763105122, 0.004717980654448421, 0.016120092121589918),
    ("Image only", -0.0020669845509859066, -0.004001090644618682, -0.00016480817068046064),
    ("Temperature 0.5", -0.019254694224118, -0.026931608912249466, -0.01166441037561882),
    ("Temperature 2.0", -0.0221285801851318, -0.027857504272699705, -0.016509780325460306),
)

INK = "#132f42"
GRAY = "#43596b"
BLUE = "#24557a"
TEAL = "#006d68"
ORANGE = "#a4480b"
GRID = "#dce3e7"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0,
        "pdf.fonttype": 42, "axes.labelcolor": INK, "xtick.color": GRAY,
        "ytick.color": GRAY, "text.color": INK, "hatch.linewidth": 0.45,
    })
    fig = plt.figure(figsize=(7.4, 2.72), facecolor="white")
    ax = fig.add_axes([0.079, 0.205, 0.40, 0.59])
    bx = fig.add_axes([0.704, 0.205, 0.267, 0.59])
    ax.set_title("(a) F1 by gold-evidence reachability", loc="left",
                 fontweight="bold", fontsize=10.0, pad=19)
    bx.set_title("(b) Sensitivity to evidence and scores", loc="right",
                 fontweight="bold", fontsize=10.0, pad=19)

    groups = np.arange(len(STRATA))
    width = 0.23
    styles = (
        ("Fixed top-5", "#c1d1dd", BLUE, "//"),
        ("Threshold", "#f0cfb6", ORANGE, None),
        ("Expected-F1", TEAL, TEAL, None),
    )
    for idx, (label, color, edge, hatch) in enumerate(styles):
        values = [100 * entry[idx + 2] for entry in STRATA]
        bars = ax.bar(groups + (idx - 1) * width, values, width,
                      label=label, color=color, edgecolor=edge,
                      linewidth=0.6, hatch=hatch, zorder=3)
        for group, (bar, value) in enumerate(zip(bars, values, strict=True)):
            if value > 0:
                label_offset = 7 if group == 1 and idx == 1 else 3
                ax.annotate(f"{value:.1f}", (bar.get_x() + width / 2, value),
                            xytext=(0, label_offset), textcoords="offset points",
                            ha="center", fontsize=8.0, color=edge)
    ax.text(groups[0], 2.1, "All 0", ha="center", fontsize=8, color=GRAY)
    ax.set_xticks(groups)
    ax.set_xticklabels([f"{name}\n{n:,} ({n / 1490:.1%})" for name, n, *_ in STRATA])
    ax.set_ylabel("Mean evidence F1 (%)", fontsize=8.5)
    ax.set_ylim(0, 60)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), frameon=False,
              ncols=3, fontsize=8.1, handlelength=1.1, columnspacing=0.55)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)

    labels = [entry[0] for entry in EFFECTS]
    y = np.arange(len(EFFECTS))[::-1]
    for position, (_, mean, low, high) in zip(y, EFFECTS, strict=True):
        positive = mean > 0
        color, marker = (TEAL, "s") if positive else (ORANGE, "o")
        bx.errorbar(100 * mean, position,
                    xerr=[[100 * (mean - low)], [100 * (high - mean)]],
                    fmt=marker, color=color, ecolor=color, elinewidth=1.35,
                    ms=5, capsize=2.4, zorder=4)
        bx.annotate(f"{100 * mean:+.2f}", (100 * mean, position),
                    xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=8.2, color=color, fontweight="bold")
    bx.axvline(0, color=GRAY, ls="--", lw=0.75, zorder=2)
    bx.axhline(1.5, color=GRID, lw=0.65)
    bx.set_yticks(y, labels)
    bx.set_xlim(-3.05, 1.85)
    bx.set_ylim(-0.48, 4.68)
    bx.xaxis.set_major_locator(MultipleLocator(1))
    bx.set_xlabel("Expected-F1 minus fixed top-5 (pp)", labelpad=7, fontsize=8.1)
    bx.grid(axis="x", color=GRID, lw=0.6)
    bx.set_axisbelow(True)
    bx.spines[["top", "right", "left"]].set_visible(False)
    bx.spines["bottom"].set_color(GRID)
    bx.tick_params(axis="both", length=0)

    fig.savefig(Path(__file__).with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
