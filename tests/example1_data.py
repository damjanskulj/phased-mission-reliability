"""
Data for Example 1 from Skulj, "Application of normal cones to the
computation of solutions of the nonlinear Kolmogorov backward equation".

The paper states lower-bound constraints of the form
    q_k @ f_i >= L[k, i]
for each state/row k and functional f_i.

Most of the translated CTIMC Python code works with upper-bound constraints
    q_k @ g_i <= U[k, i].
Using U(g) = -L(-g), each lower-bound constraint q @ f >= l is represented as
    q @ (-f) <= -l.
"""

from __future__ import annotations

import numpy as np


# Number of states.
N_STATES = 3

# Functionals f_1, ..., f_6 from Example 1.
# Rows are functionals; columns are states 1, 2, 3.
EXAMPLE1_LOWER_FUNCTIONALS = np.array(
    [
        [-1.0, 0.5, 0.5],
        [0.5, -1.0, 0.5],
        [-0.5, -0.5, 1.0],
        [0.5, 0.5, -1.0],
        [-0.5, 1.0, -0.5],
        [1.0, -0.5, -0.5],
    ],
    dtype=float,
)

EXAMPLE1_FUNCTIONAL_NAMES = ["f1", "f2", "f3", "f4", "f5", "f6"]

# Lower-bound matrix L from Example 1.
# Rows correspond to Q-matrix rows/states k = 1, 2, 3.
# Columns correspond to f_1, ..., f_6.
EXAMPLE1_LOWER_BOUNDS = np.array(
    [
        [0.76, -0.69, 0.15, -0.24, 0.60, -0.92],
        [-0.99, 1.21, 0.30, -0.39, -1.37, 0.90],
        [-0.24, -0.54, -0.76, 0.61, 0.45, 0.15],
    ],
    dtype=float,
)

# Initial gamble h from Example 1.
EXAMPLE1_H = np.array([-0.7, 1.7, -1.0], dtype=float)

# Time horizon and error value used in the paper's comparison discussion.
EXAMPLE1_T = 1.0
EXAMPLE1_ERROR_TOL = 0.001

# Matrix reported in the paper as an extremal/minimizing Q-matrix for the
# initial gamble h under the lower-bound formulation.
EXAMPLE1_REPORTED_INITIAL_Q = np.array(
    [
        [-0.560, 0.460, 0.100],
        [0.607, -0.807, 0.200],
        [0.147, 0.360, -0.507],
    ],
    dtype=float,
)

# Reported approximate/exact endpoint from the paper after the full interval.
EXAMPLE1_REPORTED_H_AT_T1 = np.array([-0.108, 0.552, -0.366], dtype=float)


def example1_lower_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return the paper's lower-bound representation: F, L, h, t, error_tol."""
    return (
        EXAMPLE1_LOWER_FUNCTIONALS.copy(),
        EXAMPLE1_LOWER_BOUNDS.copy(),
        EXAMPLE1_H.copy(),
        EXAMPLE1_T,
        EXAMPLE1_ERROR_TOL,
    )


def example1_upper_bounded_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Return Example 1 in upper-bound-only form expected by the translated CTIMC code.

    Lower constraints q @ f_i >= L[k, i] are converted to upper constraints
    q @ (-f_i) <= -L[k, i].

    Returns
    -------
    ufnals:
        Shape (6, 3). Rows are upper-bounded functionals -f_i.
    ubounds:
        Shape (3, 6). Rows are states/Q-matrix rows, columns are functionals.
    h:
        Initial gamble.
    t:
        Time horizon.
    error_tol:
        Error tolerance.
    """
    ufnals = -EXAMPLE1_LOWER_FUNCTIONALS
    ubounds = -EXAMPLE1_LOWER_BOUNDS
    return ufnals.copy(), ubounds.copy(), EXAMPLE1_H.copy(), EXAMPLE1_T, EXAMPLE1_ERROR_TOL


def example1_using_functionals_helper():
    """
    Same conversion using functionals.to_upper_bounded_functionals, when available.

    This function is optional; it is kept separate so importing this data file does
    not require functionals.py unless you explicitly call it.
    """
    from functionals import FunctionalSet, to_upper_bounded_functionals

    fs, bounds = to_upper_bounded_functionals(
        lower_functionals=FunctionalSet(EXAMPLE1_LOWER_FUNCTIONALS, EXAMPLE1_FUNCTIONAL_NAMES),
        lower_bounds=EXAMPLE1_LOWER_BOUNDS,
        bounds_axis=1,
    )
    return fs.matrix, bounds, EXAMPLE1_H.copy(), EXAMPLE1_T, EXAMPLE1_ERROR_TOL


if __name__ == "__main__":
    np.set_printoptions(precision=12, suppress=False)
    F, L, h, t, error_tol = example1_lower_data()
    ufnals, ubounds, _, _, _ = example1_upper_bounded_data()

    print("Lower-bound functionals F:")
    print(F)
    print("Lower bounds L:")
    print(L)
    print("Initial gamble h:")
    print(h)
    print("Upper-bound-only functionals -F:")
    print(ufnals)
    print("Upper bounds -L:")
    print(ubounds)
    print("t:", t)
    print("error_tol:", error_tol)
