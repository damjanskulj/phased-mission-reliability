from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog


Array = np.ndarray


def _as_functional_matrix(functionals: Any) -> Array:
    """Return a FunctionalSet-like object as a numeric matrix with shape (k, n)."""
    matrix = getattr(functionals, "matrix", functionals)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("functionals must be a 2D array with shape (k, n).")
    return matrix


def upper_expectation_lp(
    iqm: Any,
    h: Array,
    *,
    kind: str = "probability",  # "probability" or "qline"
    qline_state: int | None = None,
    nonnegative_offdiag: bool = True,
    tol: float = 1e-10,
) -> tuple[float, Array]:
    """
    Compute max_q q @ h subject to q @ f_j <= u_j.

    Parameters
    ----------
    iqm:
        Object with attributes:
          - functionals: FunctionalSet or array with shape (k, n)
          - upper_bounds: array with shape (k,)

        This is usually a one-row view of an ImpreciseQMatrix, because one LP
        solves one feasible q-line. For a full matrix with bounds shape (n, k),
        use upper_operator_lp.
    h:
        Target functional, shape (n,).
    kind:
        "probability" enforces sum(q) = 1 and q >= 0.
        "qline" enforces sum(q) = 0 and optionally q[j] >= 0 for j != qline_state.
    qline_state:
        Diagonal/negative coordinate when kind="qline".
    nonnegative_offdiag:
        If True and kind="qline", enforce q[j] >= 0 for j != qline_state.
    tol:
        Numerical cleanup tolerance.
    """
    F = _as_functional_matrix(iqm.functionals)  # shape: (k, n)
    u = np.asarray(iqm.upper_bounds, dtype=float).reshape(-1)  # shape: (k,)
    h = np.asarray(h, dtype=float).reshape(-1)  # shape: (n,)

    k, n = F.shape

    if u.shape != (k,):
        raise ValueError(f"upper_bounds must have shape ({k},), got {u.shape}.")
    if h.shape != (n,):
        raise ValueError(f"h must have shape ({n},), got {h.shape}.")
    if kind not in {"probability", "qline"}:
        raise ValueError("kind must be either 'probability' or 'qline'.")

    # scipy minimizes, so maximize q @ h by minimizing -q @ h.
    c = -h

    # q @ f_j <= u_j for each functional row f_j.
    # With q as a column variable, this is F @ q <= u.
    A_ub = F
    b_ub = u

    if kind == "probability":
        A_eq = np.ones((1, n))
        b_eq = np.array([1.0])
        bounds = [(0.0, None)] * n
    else:
        A_eq = np.ones((1, n))
        b_eq = np.array([0.0])
        bounds = [(None, None)] * n

        if nonnegative_offdiag:
            if qline_state is None:
                raise ValueError("qline_state is required when nonnegative_offdiag=True.")
            if not 0 <= qline_state < n:
                raise ValueError(f"qline_state must be between 0 and {n - 1}.")
            bounds = [
                (None, None) if j == qline_state else (0.0, None)
                for j in range(n)
            ]

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Linear program failed: {result.message}")

    q_star = np.asarray(result.x, dtype=float)
    q_star[np.abs(q_star) < tol] = 0.0

    return float(q_star @ h), q_star


def upper_operator_lp(
    iqm: Any,
    h: Array,
    *,
    kind: str = "qline",
    nonnegative_offdiag: bool = True,
) -> tuple[Array, Array]:
    """
    Compute the upper operator U h row by row.

    iqm must have:
      - functionals.matrix with shape (k, n)
      - upper_bounds with shape (n, k), one row of bounds per q-line/state

    Returns
    -------
    Uh:
        Upper operator values, shape (n,).
    Q:
        Maximizing Q-matrix, shape (n, n).
    """
    F = _as_functional_matrix(iqm.functionals)
    bounds_matrix = np.asarray(iqm.upper_bounds, dtype=float)
    h = np.asarray(h, dtype=float).reshape(-1)

    k, n = F.shape
    if bounds_matrix.shape != (n, k):
        raise ValueError(
            f"iqm.upper_bounds must have shape ({n}, {k}), got {bounds_matrix.shape}."
        )
    if h.shape != (n,):
        raise ValueError(f"h must have shape ({n},), got {h.shape}.")

    values = np.zeros(n, dtype=float)
    q_matrix = np.zeros((n, n), dtype=float)

    class RowModel:
        def __init__(self, functionals: Any, upper_bounds: Array) -> None:
            self.functionals = functionals
            self.upper_bounds = upper_bounds

    for state in range(n):
        row_model = RowModel(iqm.functionals, bounds_matrix[state])
        value, q_star = upper_expectation_lp(
            row_model,
            h,
            kind=kind,
            qline_state=state if kind == "qline" else None,
            nonnegative_offdiag=nonnegative_offdiag,
        )
        values[state] = value
        q_matrix[state] = q_star

    return values, q_matrix
