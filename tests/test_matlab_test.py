from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import generation.perturbation as gen
from algorithms.upper_expectation import upper_expectation_lp


def upper_operator_from_iqm(
    iqm: gen.ImpreciseQMatrix,
    h: np.ndarray,
    *,
    nonnegative_offdiag: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the upper q-line operator row by row for the simplified IQM model."""
    h = np.asarray(h, dtype=float).reshape(-1)

    values = np.zeros(iqm.n, dtype=float)
    q_matrix = np.zeros((iqm.n, iqm.n), dtype=float)

    for state in range(iqm.n):
        row_model = SimpleNamespace(
            functionals=iqm.functionals,
            upper_bounds=iqm.upper_bounds[state],
        )
        value, q_star = upper_expectation_lp(
            row_model,
            h,
            kind="qline",
            qline_state=state,
            nonnegative_offdiag=nonnegative_offdiag,
        )
        values[state] = value
        q_matrix[state] = q_star

    return values, q_matrix


def main() -> None:
    n = 3
    mx = 3.0
    eps = 0.05
    ep = 150
    seed = 42
    data_path = Path("data/test_data.npz")

    # Basic q-line sanity check.
    rng = np.random.default_rng(seed)
    q = gen.rand_q_line(n=n, state=2, mx=5.0, rng=rng)
    assert q.shape == (n,)
    assert np.isclose(q.sum(), 0.0)
    assert np.all(np.delete(q, 2) >= 0.0)
    assert q[2] <= 0.0

    # Generate and save exactly: h, FunctionalSet, and upper-bound matrix.
    # h, iqm = gen.generate_data_perturbation(
    #     ep=ep,
    #     n=n,
    #     mx=mx,
    #     eps=eps,
    #     seed=seed,
    #     save_path=data_path,
    # )

    # Reload and reconstruct the simplified ImpreciseQMatrix.
    loaded = gen.load_npz_data(data_path)
    h = loaded["h"]
    functionals = loaded["functionals"]
    bounds = loaded["bounds"]
    iqm = gen.ImpreciseQMatrix(
        functionals=functionals,
        upper_bounds=bounds,
    )

    # Compute the upper operator with the current LP routine.
    fmax, qmax = upper_operator_from_iqm(iqm, h)

    assert fmax.shape == (n,)
    assert qmax.shape == (n, n)
    assert np.allclose(qmax.sum(axis=1), 0.0, atol=1e-8)
    for state in range(n):
        assert np.all(np.delete(qmax[state], state) >= -1e-8)
        assert qmax[state, state] <= 1e-8

    print("h:", h)
    print("functionals:\n", iqm.functionals.matrix)
    print("bounds:\n", iqm.upper_bounds)
    print("fmax:", fmax)
    print("qmax:\n", qmax)


if __name__ == "__main__":
    main()
