"""Pure-Python 2D Fuzzy C-Means (FCM) clustering for UCI Heart Disease."""

from dataclasses import dataclass
import random

FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
)

FEATURE_LABELS: dict[str, str] = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Cp",
    "trestbps": "Trestbps",
    "chol": "Chol",
    "fbs": "Fbs",
    "restecg": "Restecg",
    "thalach": "Thalach",
    "exang": "Exang",
    "oldpeak": "OldPeak",
    "slope": "Slope",
    "ca": "Ca",
    "thal": "Thal",
    "num": "Num",
}

_FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


@dataclass
class FCMResult:
    """Result container for Fuzzy C-Means clustering."""

    centers: list[tuple[float, ...]]
    membership: list[list[float]]
    labels: list[int]
    iterations: int
    converged: bool
    delta: float
    objective_history: list[float]
    c: int
    m: float
    tol: float


def resolve_feature(name: str) -> tuple[int, str]:
    """Return (column_index, display_label) for a case-insensitive UCI feature name."""
    key = name.strip().lower()
    if key not in _FEATURE_INDEX:
        valid = ", ".join(FEATURE_LABELS[n] for n in FEATURE_NAMES)
        raise ValueError(f"Unknown feature {name!r}. Valid features: {valid}")
    return _FEATURE_INDEX[key], FEATURE_LABELS[key]


def load_heart_disease_2d(
    path: str,
    x_feature: str = "Thalach",
    y_feature: str = "OldPeak",
) -> list[tuple[float, float]]:
    """Load 2D feature pairs from UCI Heart Disease CSV, skipping '?' rows in selected columns."""
    x_idx, _ = resolve_feature(x_feature)
    y_idx, _ = resolve_feature(y_feature)

    points: list[tuple[float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) != len(FEATURE_NAMES):
                continue
            x_raw, y_raw = parts[x_idx], parts[y_idx]
            if x_raw == "?" or y_raw == "?":
                continue
            points.append((float(x_raw), float(y_raw)))
    return points


def init_membership_matrix(c: int, n: int, seed: int = 42) -> list[list[float]]:
    """Initialize c x n membership matrix U^(0)."""
    if c < 2 or n <= c:
        raise ValueError(f"Require 2 <= c < n, got c={c}, n={n}")
    rng = random.Random(seed)
    u: list[list[float]] = [[0.0] * n for _ in range(c)]
    for k in range(n):
        weights = [rng.uniform(0.05, 1.0) for _ in range(c)]
        total = sum(weights)
        for i in range(c):
            u[i][k] = weights[i] / total  # Step 1: initial mu_ik with column sum = 1
    return u


def compute_centers(
    data: list[tuple[float, ...]],
    u: list[list[float]],
    m: float,
) -> list[tuple[float, ...]]:
    """Compute cluster center vectors v_i^(r)."""
    c = len(u)
    n = len(data)
    dim = len(data[0])
    centers: list[tuple[float, ...]] = []
    for i in range(c):
        weights = [u[i][k] ** m for k in range(n)]  # (mu_ik)^m'
        denom = sum(weights)  # sum_k (mu_ik)^m'
        if denom == 0.0:
            raise ValueError(f"Cluster {i} has zero total membership weight.")
        # Step 2: v_ij = sum_k ((mu_ik)^m' * x_kj) / sum_k (mu_ik)^m'
        center = tuple(
            sum(weights[k] * data[k][j] for k in range(n)) / denom
            for j in range(dim)
        )
        centers.append(center)
    return centers


def compute_distances(
    data: list[tuple[float, ...]],
    centers: list[tuple[float, ...]],
) -> list[list[float]]:
    """Compute Euclidean distance matrix d_ik."""
    dim = len(data[0])
    distances: list[list[float]] = []
    for center in centers:
        # Step 3a: d_ik = sqrt(sum_j (x_kj - v_ij)^2)
        row = [
            sum((point[j] - center[j]) ** 2 for j in range(dim)) ** 0.5
            for point in data
        ]
        distances.append(row)
    return distances


def update_membership(distances: list[list[float]], m: float) -> list[list[float]]:
    """Update membership matrix U^(r+1) from distances."""
    c = len(distances)
    n = len(distances[0])
    exponent = 2.0 / (m - 1.0)  # 2 / (m' - 1)
    u_new: list[list[float]] = [[0.0] * n for _ in range(c)]

    for k in range(n):
        # Zero-distance case (I_k != empty -> avoid division by 0)
        zero_clusters = [i for i in range(c) if distances[i][k] == 0.0]
        if zero_clusters:
            share = 1.0 / len(zero_clusters)
            for i in zero_clusters:
                u_new[i][k] = share
            continue

        # Step 3b: mu_ik = [ sum_j (d_ik / d_jk)^(2 / (m' - 1)) ]^(-1)
        for i in range(c):
            d_ik = distances[i][k]
            denom = sum((d_ik / distances[j][k]) ** exponent for j in range(c))
            u_new[i][k] = 1.0 / denom
    return u_new


def matrix_diff_norm(u_new: list[list[float]], u_old: list[list[float]]) -> float:
    """Compute ||U^(r+1) - U^(r)||_F for stopping check."""
    return (
        sum(
            (u_new[i][k] - u_old[i][k]) ** 2
            for i in range(len(u_new))
            for k in range(len(u_new[0]))
        )
        ** 0.5
    )


def compute_objective(
    distances: list[list[float]],
    u: list[list[float]],
    m: float,
) -> float:
    """Compute FCM objective J_m = sum_k sum_i (mu_ik)^m' * d_ik^2."""
    c = len(u)
    n = len(u[0])
    return sum(
        (u[i][k] ** m) * (distances[i][k] ** 2)
        for i in range(c)
        for k in range(n)
    )


def assign_clusters(u: list[list[float]]) -> list[int]:
    """Assign each point k to argmax_i mu_ik."""
    c = len(u)
    n = len(u[0])
    return [max(range(c), key=lambda i: u[i][k]) for k in range(n)]


def fuzzy_c_means(
    data: list[tuple[float, ...]],
    c: int = 3,
    m: float = 2.0,
    tol: float = 1e-5,
    max_iter: int = 200,
    seed: int = 42,
    u_init: list[list[float]] | None = None,
    sort_clusters: bool = True,
) -> FCMResult:
    """Run Fuzzy C-Means clustering on a list of feature tuples."""
    n = len(data)
    if c < 2 or c >= n:
        raise ValueError(f"Require 2 <= c < len(data), got c={c}, n={n}")
    if m <= 1.0:
        raise ValueError(f"Fuzzifier m must be > 1.0, got {m}")
    if tol <= 0.0:
        raise ValueError(f"Tolerance tol must be > 0, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    # Step 1: initialize U^(0)
    if u_init is not None:
        if len(u_init) != c or any(len(row) != n for row in u_init):
            raise ValueError(f"u_init must have shape ({c}, {n})")
        u = [list(row) for row in u_init]
    else:
        u = init_membership_matrix(c, n, seed=seed)

    centers: list[tuple[float, ...]] = []
    objective_history: list[float] = []
    delta = 0.0
    converged = False
    iterations = 0

    for iterations in range(1, max_iter + 1):
        centers = compute_centers(data, u, m)  # Step 2: cluster centers v
        distances = compute_distances(data, centers)  # Step 3a: distances d
        u_new = update_membership(distances, m)  # Step 3b: update U
        objective_history.append(compute_objective(distances, u_new, m))  # J_m
        delta = matrix_diff_norm(u_new, u)  # Step 4: ||U^(r+1) - U^(r)||
        u = u_new
        if delta <= tol:
            converged = True
            break

    if sort_clusters:
        order = sorted(range(c), key=lambda i: centers[i][0])
        centers = [centers[i] for i in order]
        u = [u[i] for i in order]

    labels = assign_clusters(u)
    return FCMResult(
        centers=centers,
        membership=u,
        labels=labels,
        iterations=iterations,
        converged=converged,
        delta=delta,
        objective_history=objective_history,
        c=c,
        m=m,
        tol=tol,
    )
