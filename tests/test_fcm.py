"""Tests for pure-Python Fuzzy C-Means implementation."""

import ast
from pathlib import Path

import pytest

from fcm import (
    compute_objective,
    fuzzy_c_means,
    init_membership_matrix,
    load_heart_disease_2d,
    update_membership,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_lecture_slides_worked_example():
    """Verify Lecture 4 Slides 22-24 1-iteration worked example."""
    data = [(1.0, 3.0), (1.5, 3.2), (1.3, 2.8), (3.0, 1.0)]
    u_init = [
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    res = fuzzy_c_means(
        data,
        c=2,
        m=2.0,
        tol=1e-5,
        max_iter=1,
        u_init=u_init,
        sort_clusters=False,
    )

    assert res.centers[0] == pytest.approx((1.2667, 3.0), abs=1e-4)
    assert res.centers[1] == pytest.approx((3.0, 1.0), abs=1e-6)
    assert res.membership[0] == pytest.approx([0.991, 0.986, 0.993, 0.0], abs=1e-3)
    assert res.membership[1] == pytest.approx([0.009, 0.014, 0.007, 1.0], abs=1e-3)


def test_membership_constraints_and_monotonic_objective():
    """Verify column sums = 1, entries in [0, 1], and non-increasing J_m."""
    data = [(0.0, 0.0), (0.2, 0.1), (5.0, 5.0), (5.3, 4.9), (10.0, 0.0), (9.8, 0.2)]
    u0 = init_membership_matrix(3, len(data), seed=42)
    for k in range(len(data)):
        col = [u0[i][k] for i in range(3)]
        assert sum(col) == pytest.approx(1.0, abs=1e-12)
        assert all(0.0 < val < 1.0 for val in col)

    res = fuzzy_c_means(data, c=3, m=2.0, tol=1e-6, max_iter=100, seed=42)
    assert res.converged is True
    for k in range(len(data)):
        col = [res.membership[i][k] for i in range(3)]
        assert sum(col) == pytest.approx(1.0, abs=1e-12)
        assert all(0.0 <= val <= 1.0 for val in col)

    for idx in range(1, len(res.objective_history)):
        assert res.objective_history[idx] <= res.objective_history[idx - 1] + 1e-12


def test_zero_distance_singularity():
    """Verify exact zero-distance handling assigns 1/count_zero to zero-distance clusters."""
    distances = [
        [0.0, 2.0, 0.0],
        [3.0, 4.0, 0.0],
        [5.0, 2.0, 7.0],
    ]
    u = update_membership(distances, m=2.0)

    # Point 0: cluster 0 has d=0
    assert u[0][0] == 1.0
    assert u[1][0] == 0.0
    assert u[2][0] == 0.0

    # Point 1: no zero distances
    assert sum(u[i][1] for i in range(3)) == pytest.approx(1.0, abs=1e-12)

    # Point 2: clusters 0 and 1 both have d=0
    assert u[0][2] == 0.5
    assert u[1][2] == 0.5
    assert u[2][2] == 0.0

    # Objective helper sanity
    assert compute_objective(distances, u, m=2.0) >= 0.0


def test_invalid_arguments():
    """Verify input validation raises ValueError for invalid parameters."""
    data = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]
    with pytest.raises(ValueError):
        fuzzy_c_means(data, c=1)
    with pytest.raises(ValueError):
        fuzzy_c_means(data, c=3)  # c must be < len(data)
    with pytest.raises(ValueError):
        fuzzy_c_means(data, c=2, m=1.0)
    with pytest.raises(ValueError):
        fuzzy_c_means(data, c=2, tol=0.0)
    with pytest.raises(ValueError):
        fuzzy_c_means(data, c=2, max_iter=0)
    with pytest.raises(ValueError):
        load_heart_disease_2d(
            str(PROJECT_ROOT / "data" / "processed.cleveland.data"),
            x_feature="nonexistent",
        )


def test_uci_heart_disease_thalach_oldpeak():
    """Verify 303 points, convergence, and sorted cluster centers on UCI Heart Disease."""
    data_path = PROJECT_ROOT / "data" / "processed.cleveland.data"
    data = load_heart_disease_2d(str(data_path), x_feature="Thalach", y_feature="OldPeak")
    assert len(data) == 303

    res = fuzzy_c_means(data, c=3, m=2.0, tol=1e-5, max_iter=200, seed=42)
    assert res.converged is True
    assert len(res.centers) == 3

    # Centers sorted left-to-right by Thalach: ~115/1.55, ~147/1.22, ~172/0.55
    assert res.centers[0][0] == pytest.approx(115.0, abs=3.0)
    assert res.centers[0][1] == pytest.approx(1.55, abs=0.2)

    assert res.centers[1][0] == pytest.approx(147.0, abs=3.0)
    assert res.centers[1][1] == pytest.approx(1.22, abs=0.2)

    assert res.centers[2][0] == pytest.approx(172.0, abs=3.0)
    assert res.centers[2][1] == pytest.approx(0.55, abs=0.2)


def test_fcm_ast_imports_pure_python():
    """Verify fcm.py imports ONLY allowed stdlib modules (zero numpy/pandas/scipy/sklearn/skfuzzy/math)."""
    fcm_source = (PROJECT_ROOT / "fcm.py").read_text(encoding="utf-8")
    tree = ast.parse(fcm_source)

    forbidden = {"numpy", "pandas", "scipy", "sklearn", "skfuzzy", "math", "matplotlib"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported.isdisjoint(forbidden), f"Forbidden imports found: {imported & forbidden}"
    assert imported <= {"dataclasses", "random"}
