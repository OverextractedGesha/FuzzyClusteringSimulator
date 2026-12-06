"""Streamlit GUI for pure-Python Fuzzy C-Means clustering on UCI Heart Disease."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import streamlit as st

from fcm import FEATURE_LABELS, FCMResult, fuzzy_c_means, load_heart_disease_2d
from plotting import (
    figure_to_png_bytes,
    plot_convergence,
    plot_fcm_scatter,
    plot_membership_certainty,
)

DATA_PATH = str(Path(__file__).resolve().parent / "data" / "processed.cleveland.data")
FEATURES = list(FEATURE_LABELS.values())
TOL_OPTIONS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
VIEWS = ["Cluster scatter", "Fuzzy memberships", "Convergence & formulas"]

DEFAULTS = {
    "x_feature": "Thalach",
    "y_feature": "OldPeak",
    "c": 3,
    "m": 2.0,
    "max_iter": 200,
    "tol": 1e-5,
    "seed": 42,
    "active_view": VIEWS[0],
    "cluster_filter": "All",
}

st.set_page_config(
    page_title="Heart disease fuzzy C-means clustering",
    layout="wide",
    initial_sidebar_state="expanded",
)

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_preset(x_feature: str, y_feature: str, c: int) -> None:
    st.session_state["x_feature"] = x_feature
    st.session_state["y_feature"] = y_feature
    st.session_state["c"] = c


@st.cache_data(max_entries=64)
def run_fcm_cached(
    x_feature: str,
    y_feature: str,
    c: int,
    m: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> tuple[list[tuple[float, float]], FCMResult]:
    data = load_heart_disease_2d(DATA_PATH, x_feature=x_feature, y_feature=y_feature)
    result = fuzzy_c_means(data, c=c, m=m, tol=tol, max_iter=max_iter, seed=seed)
    return data, result


@st.cache_data(max_entries=32)
def render_scatter_png(
    x_feature: str,
    y_feature: str,
    c: int,
    m: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> bytes:
    data, result = run_fcm_cached(x_feature, y_feature, c, m, tol, max_iter, seed)
    return figure_to_png_bytes(plot_fcm_scatter(data, result, x_feature, y_feature))


@st.cache_data(max_entries=32)
def render_certainty_png(
    x_feature: str,
    y_feature: str,
    c: int,
    m: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> bytes:
    data, result = run_fcm_cached(x_feature, y_feature, c, m, tol, max_iter, seed)
    return figure_to_png_bytes(plot_membership_certainty(data, result, x_feature, y_feature))


@st.cache_data(max_entries=32)
def render_convergence_png(
    x_feature: str,
    y_feature: str,
    c: int,
    m: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> bytes:
    _, result = run_fcm_cached(x_feature, y_feature, c, m, tol, max_iter, seed)
    return figure_to_png_bytes(plot_convergence(result))


def cluster_sizes(result: FCMResult) -> list[int]:
    return [sum(1 for lbl in result.labels if lbl == i) for i in range(result.c)]


def membership_rows(
    data: list[tuple[float, float]], result: FCMResult, x_label: str, y_label: str
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for k, (x, y) in enumerate(data):
        mus = [result.membership[i][k] for i in range(result.c)]
        row: dict[str, float | int | str] = {"#": k + 1, x_label: x, y_label: y}
        for i, mu in enumerate(mus):
            row[f"μ_{i}"] = round(mu, 4)
        row["Max μ"] = round(max(mus), 4)
        row["Cluster"] = result.labels[k]
        rows.append(row)
    return rows


def rows_to_csv(rows: list[dict[str, float | int | str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


with st.sidebar:
    st.header("Clustering inputs")
    st.caption("Pure-Python FCM on the UCI Cleveland heart disease data.")

    st.selectbox("X-axis feature", FEATURES, key="x_feature")
    st.selectbox("Y-axis feature", FEATURES, key="y_feature")
    st.slider("Clusters (c)", min_value=2, max_value=8, step=1, key="c")
    st.slider("Fuzzifier (m)", min_value=1.1, max_value=4.0, step=0.1, key="m")
    st.slider("Max iterations", min_value=20, max_value=500, step=10, key="max_iter")
    st.selectbox("Tolerance", TOL_OPTIONS, format_func=lambda t: f"{t:.0e}", key="tol")
    st.number_input("Random seed", min_value=0, step=1, key="seed")

    st.divider()
    st.subheader("Quick presets")
    st.button(
        "Assignment default (Thalach vs OldPeak, c=3)",
        key="preset_default",
        on_click=set_preset,
        args=("Thalach", "OldPeak", 3),
        width="stretch",
    )
    st.button(
        "Age vs Cholesterol (c=3)",
        key="preset_age_chol",
        on_click=set_preset,
        args=("Age", "Chol", 3),
        width="stretch",
    )
    st.button(
        "Blood Pressure vs Thalach (c=4)",
        key="preset_bp_thalach",
        on_click=set_preset,
        args=("Trestbps", "Thalach", 4),
        width="stretch",
    )

x_label = st.session_state["x_feature"]
y_label = st.session_state["y_feature"]

st.title("Heart disease fuzzy C-means clustering")

if x_label == y_label:
    st.warning("Select two different features for the X-axis and Y-axis.")
    st.stop()

params = (
    x_label,
    y_label,
    int(st.session_state["c"]),
    float(st.session_state["m"]),
    float(st.session_state["tol"]),
    int(st.session_state["max_iter"]),
    int(st.session_state["seed"]),
)

try:
    data, result = run_fcm_cached(*params)
except ValueError as exc:
    st.error(f"Clustering failed: {exc}")
    st.stop()

sizes = cluster_sizes(result)
largest = max(range(result.c), key=lambda i: sizes[i])

kpi_cols = st.columns(4)
with kpi_cols[0]:
    with st.container(border=True):
        st.metric(
            "Points clustered",
            f"{len(data)}",
            delta=f"{x_label} vs {y_label}",
            delta_color="off",
        )
with kpi_cols[1]:
    with st.container(border=True):
        st.metric(
            "Convergence" if result.converged else "Stopped at max iterations",
            f"{result.iterations} iterations",
            delta=f"Final ||dU|| = {result.delta:.2e}",
            delta_color="off",
        )
with kpi_cols[2]:
    with st.container(border=True):
        st.metric(
            "Final objective J_m",
            f"{result.objective_history[-1]:,.4f}",
            delta=f"c={result.c}, m={result.m}",
            delta_color="off",
        )
with kpi_cols[3]:
    with st.container(border=True):
        st.metric(
            "Largest cluster",
            f"Cluster {largest}",
            delta=f"{sizes[largest]} points ({sizes[largest] / len(data):.1%})",
            delta_color="off",
        )

st.divider()

view = (
    st.segmented_control(
        "Inspection view",
        options=VIEWS,
        selection_mode="single",
        key="active_view",
    )
    or VIEWS[0]
)

if view == "Cluster scatter":
    png_bytes = render_scatter_png(*params)
    st.image(
        png_bytes,
        width="stretch",
        alt=f"Side-by-side scatter plots of raw {x_label} and {y_label} data and the FCM clustering with cluster centers marked",
    )

    st.subheader("Cluster centers and sizes")
    st.table(
        [
            {
                "Cluster": i,
                f"Center {x_label}": f"{result.centers[i][0]:.4f}",
                f"Center {y_label}": f"{result.centers[i][1]:.4f}",
                "Size": sizes[i],
                "Share": f"{sizes[i] / len(data):.1%}",
            }
            for i in range(result.c)
        ],
        alt="Cluster centers, sizes and share of the dataset",
    )

    st.download_button(
        "Download cluster scatter PNG",
        data=png_bytes,
        file_name="fcm_cluster_scatter.png",
        mime="image/png",
        icon=":material/download:",
        key="dl_scatter",
    )

elif view == "Fuzzy memberships":
    png_bytes = render_certainty_png(*params)
    st.image(
        png_bytes,
        width="stretch",
        alt="Maximum membership certainty across the feature space and mean certainty per cluster",
    )

    filter_options = ["All"] + [f"Cluster {i}" for i in range(result.c)]
    if st.session_state["cluster_filter"] not in filter_options:
        st.session_state["cluster_filter"] = "All"
    st.selectbox("Cluster filter", filter_options, key="cluster_filter")

    all_rows = membership_rows(data, result, x_label, y_label)
    selected = st.session_state["cluster_filter"]
    if selected == "All":
        rows = all_rows
    else:
        wanted = int(selected.split()[-1])
        rows = [r for r in all_rows if r["Cluster"] == wanted]

    st.subheader("Membership table")
    st.caption(f"{len(rows)} of {len(all_rows)} points shown.")
    if rows:
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            alt="Membership degree of every point in each cluster with its maximum membership and assigned cluster",
        )
    else:
        st.info("No points are assigned to this cluster.")

    dl_cols = st.columns(2)
    with dl_cols[0]:
        st.download_button(
            "Download memberships CSV",
            data=rows_to_csv(rows) if rows else "",
            file_name="fcm_memberships.csv",
            mime="text/csv",
            icon=":material/download:",
            disabled=not rows,
            width="stretch",
            key="dl_csv",
        )
    with dl_cols[1]:
        st.download_button(
            "Download membership certainty PNG",
            data=png_bytes,
            file_name="fcm_membership_certainty.png",
            mime="image/png",
            icon=":material/download:",
            width="stretch",
            key="dl_certainty",
        )

else:
    png_bytes = render_convergence_png(*params)
    st.image(
        png_bytes,
        width="stretch",
        alt="Line plot of the FCM objective function J_m against iteration number",
    )

    st.subheader("FCM equations")
    st.caption("Cluster center")
    st.latex(
        r"v_{ij} = \frac{\sum_{k=1}^{n} \mu_{ik}^{m}\, x_{kj}}{\sum_{k=1}^{n} \mu_{ik}^{m}}"
    )
    st.caption("Distance")
    st.latex(r"d_{ik} = \lVert x_k - v_i \rVert = \sqrt{\sum_{j} \left(x_{kj} - v_{ij}\right)^{2}}")
    st.caption("Membership update")
    st.latex(
        r"\mu_{ik} = \frac{1}{\sum_{j=1}^{c} \left(\frac{d_{ik}}{d_{jk}}\right)^{\frac{2}{m-1}}}"
    )
    st.caption("Objective function")
    st.latex(r"J_m = \sum_{k=1}^{n} \sum_{i=1}^{c} \mu_{ik}^{m}\, d_{ik}^{2}")

    st.download_button(
        "Download convergence PNG",
        data=png_bytes,
        file_name="fcm_convergence.png",
        mime="image/png",
        icon=":material/download:",
        key="dl_convergence",
    )
