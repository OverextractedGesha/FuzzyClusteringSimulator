"""Matplotlib figures for 2D Fuzzy C-Means results (object-oriented API, no pyplot state)."""

from __future__ import annotations

import io

from matplotlib.figure import Figure

from fcm import FCMResult

CLUSTER_COLORS: tuple[str, ...] = (
    "red",
    "orange",
    "green",
    "blue",
    "purple",
    "brown",
    "teal",
    "magenta",
)

TEXT_COLOR = "#1f2328"
GRID_COLOR = "#d0d7de"


def _style_axis(ax, title: str, x_label: str, y_label: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=8)
    ax.set_xlabel(x_label, fontsize=9.5, color=TEXT_COLOR)
    ax.set_ylabel(y_label, fontsize=9.5, color=TEXT_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def _cluster_color(idx: int) -> str:
    return CLUSTER_COLORS[idx % len(CLUSTER_COLORS)]


def _max_membership(result: FCMResult) -> list[float]:
    n = len(result.labels)
    return [max(result.membership[i][k] for i in range(result.c)) for k in range(n)]


def plot_fcm_scatter(
    data: list[tuple[float, float]],
    result: FCMResult,
    x_label: str,
    y_label: str,
) -> Figure:
    """Side-by-side raw data and FCM clustering scatter plots with centroids marked 'x'."""
    fig = Figure(figsize=(12, 5))
    ax_raw, ax_fcm = fig.subplots(1, 2)

    xs = [pt[0] for pt in data]
    ys = [pt[1] for pt in data]
    ax_raw.scatter(xs, ys, color="blue", alpha=0.7, s=28)
    _style_axis(ax_raw, "Data", x_label, y_label)

    for idx in range(result.c):
        color = _cluster_color(idx)
        members = [k for k, lbl in enumerate(result.labels) if lbl == idx]
        ax_fcm.scatter(
            [data[k][0] for k in members],
            [data[k][1] for k in members],
            color=color,
            alpha=0.7,
            s=28,
            label=f"Cluster {idx}",
        )
        cx, cy = result.centers[idx]
        ax_fcm.scatter([cx], [cy], color=color, marker="x", s=120, linewidths=2.5)

    _style_axis(ax_fcm, "FCM Clustering", x_label, y_label)
    ax_fcm.legend(frameon=True, framealpha=0.95, edgecolor=GRID_COLOR)
    fig.tight_layout()
    return fig


def plot_membership_certainty(
    data: list[tuple[float, float]],
    result: FCMResult,
    x_label: str,
    y_label: str,
) -> Figure:
    """Left: max membership per point over the 2D space. Right: size and mean certainty per cluster."""
    fig = Figure(figsize=(12, 5))
    ax_map, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})

    certainty = _max_membership(result)
    floor = 1.0 / result.c
    order = sorted(range(len(data)), key=lambda k: -certainty[k])
    sc = ax_map.scatter(
        [data[k][0] for k in order],
        [data[k][1] for k in order],
        c=[certainty[k] for k in order],
        cmap="viridis",
        vmin=floor,
        vmax=1.0,
        s=34,
        alpha=0.9,
        edgecolors="none",
    )
    for idx in range(result.c):
        cx, cy = result.centers[idx]
        ax_map.scatter([cx], [cy], color="red", marker="x", s=120, linewidths=2.5)
    cbar = fig.colorbar(sc, ax=ax_map, pad=0.02)
    cbar.set_label("Max membership (max μ)", fontsize=9.5, color=TEXT_COLOR)
    _style_axis(ax_map, "Membership certainty (dark = fuzzy boundary)", x_label, y_label)

    sizes = [sum(1 for lbl in result.labels if lbl == i) for i in range(result.c)]
    means = []
    for i in range(result.c):
        vals = [certainty[k] for k, lbl in enumerate(result.labels) if lbl == i]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    positions = list(range(result.c))
    bars = ax_bar.bar(
        positions,
        means,
        color=[_cluster_color(i) for i in positions],
        alpha=0.85,
    )
    for bar, size, mean in zip(bars, sizes, means):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            mean + 0.015,
            f"{mean:.3f}\nn={size}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT_COLOR,
        )
    ax_bar.set_xticks(positions)
    ax_bar.set_xticklabels([f"Cluster {i}" for i in positions], fontsize=9)
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.axhline(floor, color="#6e7781", linestyle=":", linewidth=1.0)
    ax_bar.text(
        -0.45, floor + 0.01, f"1/c = {floor:.2f}", ha="left", va="bottom",
        fontsize=8, color="#57606a",
    )
    _style_axis(ax_bar, "Mean certainty per cluster", "", "Mean max membership")
    ax_bar.grid(False, axis="x")

    fig.tight_layout()
    return fig


def plot_convergence(result: FCMResult) -> Figure:
    """Objective J_m against iteration with the final value annotated."""
    fig = Figure(figsize=(9, 4.5))
    ax = fig.subplots()

    history = result.objective_history
    iters = list(range(1, len(history) + 1))
    ax.plot(iters, history, color="#0969da", linewidth=2.0, marker="o", markersize=3)
    ax.scatter([iters[-1]], [history[-1]], color="red", s=50, zorder=3)
    ax.annotate(
        f"Final $J_m$ = {history[-1]:,.4f}",
        xy=(iters[-1], history[-1]),
        xytext=(-12, 22),
        textcoords="offset points",
        ha="right",
        fontsize=9.5,
        color=TEXT_COLOR,
        arrowprops={"arrowstyle": "-", "color": "#6e7781"},
    )
    _style_axis(ax, "Objective function convergence", "Iteration", r"$J_m$")
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig: Figure, dpi: int = 150) -> bytes:
    """Render a Figure to PNG bytes and release it (figures are not registered with pyplot)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    fig.clear()
    return buf.getvalue()
