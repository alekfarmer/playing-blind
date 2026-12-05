# AI-GENERATED (Claude): learning-curve plot for the report (non-core).
# Only draws numbers computed elsewhere; no training or evaluation happens here.

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np

# Categorical colors in fixed order (validated for color-vision deficiency on white).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"
GRID_COLOR = "#e6e6e6"
BASELINE_COLOR = "#7a7a7a"


def plot_learning_curves(
    curves,
    checkpoint_size,
    baseline=None,
    baseline_label="Conservative",
    path="learning_curve.png",
    title="Learning curve",
):
    """Plot eval points against training deals, one color per variant.

    curves: dict mapping variant name -> array-like of shape (num_seeds, num_checkpoints),
        where entry [s][c] is the mean eval points of seed s after checkpoint c.
    checkpoint_size: training deals between checkpoints (x = (c + 1) * checkpoint_size).
    baseline: optional number drawn as a horizontal reference line (e.g. Conservative).
    path: output image path (.png or .pdf).
    """
    if len(curves) > len(SERIES_COLORS):
        raise ValueError(
            f"At most {len(SERIES_COLORS)} variants per plot; split into several plots."
        )

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    last_x = None
    end_labels = []
    for (name, data), color in zip(curves.items(), SERIES_COLORS):
        data = np.asarray(data, dtype=float)
        if data.ndim == 1:
            data = data[None, :]
        x = (np.arange(data.shape[1]) + 1) * checkpoint_size
        last_x = x[-1]

        # Thin, faint line per seed shows the spread between training runs.
        for seed_curve in data:
            ax.plot(x, seed_curve, color=color, linewidth=0.8, alpha=0.3, zorder=2)

        # Thick line for the mean across seeds.
        mean = data.mean(axis=0)
        ax.plot(
            x,
            mean,
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=1,
            label=f"{name} (mean of {data.shape[0]} seeds)",
            zorder=3,
        )
        end_labels.append([mean[-1], name, color])

    if baseline is not None:
        ax.axhline(
            baseline, color=BASELINE_COLOR, linewidth=1.2, linestyle="--", zorder=1
        )
        ax.annotate(
            f"{baseline_label} {baseline:.2f}",
            xy=(0, baseline),
            xycoords=("axes fraction", "data"),
            xytext=(4, 4),
            textcoords="offset points",
            color=TEXT_SECONDARY,
            fontsize=8,
        )

    # Direct labels at the right end of each mean line, nudged apart so they don't overlap.
    if end_labels:
        end_labels.sort(key=lambda e: e[0])
        y_min, y_max = ax.get_ylim()
        min_gap = (y_max - y_min) * 0.05
        for k in range(1, len(end_labels)):
            if end_labels[k][0] - end_labels[k - 1][0] < min_gap:
                end_labels[k][0] = end_labels[k - 1][0] + min_gap
        for y, name, color in end_labels:
            ax.annotate(
                name,
                xy=(last_x, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=TEXT_PRIMARY,
                fontsize=8,
                annotation_clip=False,
            )
        ax.set_xlim(right=last_x * 1.02)

    ax.set_xlabel("Training deals", color=TEXT_PRIMARY)
    ax.set_ylabel("Eval points per hand (lower is better)", color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)

    if len(curves) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
