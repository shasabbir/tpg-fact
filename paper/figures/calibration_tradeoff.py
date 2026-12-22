"""Draw the frozen AVerImaTeC calibration comparison.

Exact-source values come from the manuscript selector table. Semantic
values are the repository-rule means in the semantic run record.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METRICS = {
    "Precision": ((3.06, 11.98), (4.71, 8.08)),
    "Recall": ((16.14, 12.14), (17.03, 9.05)),
    "F1": ((4.97, 10.29), (3.81, 3.48)),
}
POLICIES = (
    (0.03, "#a4480b", "o", 1, "Uncalibrated", 9.93),
    (0.525, "#006d68", "s", -1, "Calibrated", 3.20),
)
INK = "#132f42"
GRAY = "#43596b"


def main():
    figure = plt.figure(figsize=(9.5, 2.95), facecolor="white")

    for x, color, marker, _, policy, items in POLICIES:
        figure.add_artist(Line2D([x], [0.90], linestyle="none", marker=marker,
                                 ms=8, color=color, transform=figure.transFigure))
        figure.text(x + 0.017, 0.90, f"{policy}   ·   {items:.2f} items per claim",
                    fontsize=11, fontweight="bold", va="center", color=color)

    for column, (metric, values) in enumerate(METRICS.items()):
        left = 0.208 + column * 0.265
        axis = figure.add_axes([left, 0.15, 0.233, 0.52])
        axis.set(xlim=(-0.8, 20.8), ylim=(-0.55, 1.55), xticks=[0, 10, 20],
                 xticklabels=["0", "10", "20%"], yticks=[])
        axis.tick_params(axis="x", labelsize=9, colors=GRAY, length=0, pad=5)
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dce3e7", lw=0.8)
        figure.text(left + 0.1165, 0.755, metric, fontsize=12, fontweight="bold",
                    color=INK, ha="center", va="center")
        for row, (uncalibrated, calibrated) in enumerate(values):
            center = 1 - row
            axis.plot([uncalibrated, calibrated], [center + 0.115, center - 0.115],
                      color="#9eafb9", lw=1.5, zorder=2)
            for value, (_, color, marker, offset, _, _) in zip(
                (uncalibrated, calibrated), POLICIES, strict=True
            ):
                y = center + offset * 0.115
                axis.plot(value, y, marker=marker, ms=7, color=color,
                          mec="white", mew=0.6, zorder=4)
                axis.annotate(f"{value:.2f}", (value, y), xytext=(0, offset * 10),
                              textcoords="offset points", color=color, fontsize=10,
                              ha="center", va="center", weight="bold")

    figure.text(0.02, 0.525, "Exact source", fontsize=11, fontweight="bold",
                color=INK, va="center")
    figure.text(0.02, 0.274, "Semantic match", fontsize=11, fontweight="bold",
                color=INK, va="center")
    figure.text(0.02, 0.210, "Gemma-3-27B", fontsize=9.5, color=GRAY, va="center")
    figure.savefig(Path(__file__).with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    main()
