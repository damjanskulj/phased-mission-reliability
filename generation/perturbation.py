from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from core.functionals import FunctionalSet

Array = np.ndarray
FunctionalMode = Literal["all_sets", "singletons_complements"]


@dataclass(frozen=True)
class ImpreciseQMatrix:
    """
    Separately specified imprecise Q-matrix constraints.

    The same FunctionalSet is used for every row.  upper_bounds has shape
    (n, k), where n is the number of states and k is the number of
    functionals.  Entry upper_bounds[i, j] is the constraint
    q_i(functional_j) <= upper_bounds[i, j].
    """

    functionals: FunctionalSet
    upper_bounds: Array

    def __post_init__(self) -> None:
        bounds = np.asarray(self.upper_bounds, dtype=float)
        expected_shape = (self.functionals.n, self.functionals.k)
        if bounds.shape != expected_shape:
            raise ValueError(
                f"upper_bounds must have shape {expected_shape}, got {bounds.shape}"
            )
        object.__setattr__(self, "upper_bounds", bounds)

    @property
    def n(self) -> int:
        return self.functionals.n

    @property
    def k(self) -> int:
        return self.functionals.k


def rand_q_line(
    n: int,
    state: int,
    mx: float,
    rng: np.random.Generator | None = None,
) -> Array:
    """Generate one Q-matrix row: off-diagonal entries are nonnegative and sum is zero."""
    if not 0 <= state < n:
        raise IndexError(state)
    if rng is None:
        rng = np.random.default_rng()

    offdiag = mx * (np.power(3.0, rng.random(n - 1)) - 1.0)

    q = np.empty(n, dtype=float)
    q[:state] = offdiag[:state]
    q[state] = -np.sum(offdiag)
    q[state + 1 :] = offdiag[state:]
    return q


def random_functional(
    n: int,
    *,
    normalize: bool = False,
    rng: np.random.Generator | None = None,
) -> Array:
    """Generate a random functional h."""
    if rng is None:
        rng = np.random.default_rng()

    h = rng.random(n)
    if not normalize:
        return h

    h = h - np.mean(h)
    scale = np.max(np.abs(h))
    return h if scale == 0 else h / scale


def default_functionals(
    n: int,
    mode: FunctionalMode = "all_sets",
    *,
    centered: bool = False,
) -> FunctionalSet:
    """Create the default FunctionalSet used by the perturbation generator."""
    if mode == "all_sets":
        functionals = FunctionalSet.all_set_indicators(n)
    elif mode == "singletons_complements":
        functionals = FunctionalSet.singleton_and_complement_indicators(n)
    else:
        raise ValueError(f"unknown functional mode: {mode}")

    return functionals.centered() if centered else functionals


def _q_line_samples(
    n: int,
    state: int,
    mx: float,
    eps: float,
    perturbation_count: int,
    rng: np.random.Generator,
) -> Array:
    if perturbation_count < 0:
        raise ValueError("perturbation_count must be nonnegative")

    base = rand_q_line(n, state, mx, rng)
    samples = np.empty((perturbation_count + 1, n), dtype=float)
    samples[0] = base

    for idx in range(perturbation_count):
        samples[idx + 1] = base + eps * rand_q_line(n, state, 1.0, rng)

    # Restore the exact row-sum identity after floating-point perturbations.
    samples[:, state] = -np.sum(np.delete(samples, state, axis=1), axis=1)
    return samples


def generate_q_line_bounds(
    n: int,
    state: int,
    mx: float,
    eps: float,
    perturbation_count: int,
    *,
    functionals: FunctionalSet,
    decimals: int | None = 2,
    rng: np.random.Generator | None = None,
) -> Array:
    """Generate upper bounds for one q-line over the given functionals."""
    if functionals.n != n:
        raise ValueError("functionals dimension does not match q-line dimension")
    if rng is None:
        rng = np.random.default_rng()

    samples = _q_line_samples(n, state, mx, eps, perturbation_count, rng)
    bounds = np.max(samples @ functionals.matrix.T, axis=0)

    if decimals is not None:
        bounds = np.round(bounds, decimals)
    return bounds


def generate_imprecise_q_matrix(
    n: int,
    mx: float,
    eps: float,
    perturbation_count: int,
    *,
    functionals: FunctionalSet | None = None,
    functional_mode: FunctionalMode = "all_sets",
    centered_functionals: bool = False,
    decimals: int | None = 2,
    seed: int | None = None,
) -> ImpreciseQMatrix:
    """Generate an imprecise Q-matrix constraint model."""
    rng = np.random.default_rng(seed)
    if functionals is None:
        functionals = default_functionals(
            n,
            functional_mode,
            centered=centered_functionals,
        )
    elif functionals.n != n:
        raise ValueError("functionals dimension does not match q-matrix dimension")

    bounds = np.vstack(
        [
            generate_q_line_bounds(
                n=n,
                state=state,
                mx=mx,
                eps=eps,
                perturbation_count=perturbation_count,
                functionals=functionals,
                decimals=decimals,
                rng=rng,
            )
            for state in range(n)
        ]
    )
    return ImpreciseQMatrix(functionals=functionals, upper_bounds=bounds)


def generate_data_perturbation(
    ep: int,
    n: int,
    mx: float,
    eps: float,
    *,
    decimals: int | None = 2,
    seed: int | None = None,
    save_path: str | None = "qdata_IP_pert.npz",
    normalize_h: bool = False,
    functionals: FunctionalSet | None = None,
    functional_mode: FunctionalMode = "all_sets",
    centered_functionals: bool = False,
) -> tuple[Array, ImpreciseQMatrix]:
    """
    Generate h and imprecise Q-matrix constraints.

    ep is the number of generated q-lines per row, including the base row.
    Therefore ep=1 means no perturbations.
    """
    if ep <= 0:
        raise ValueError("ep must be positive")

    rng = np.random.default_rng(seed)
    iqm = generate_imprecise_q_matrix(
        n=n,
        mx=mx,
        eps=eps,
        perturbation_count=ep - 1,
        functionals=functionals,
        functional_mode=functional_mode,
        centered_functionals=centered_functionals,
        decimals=decimals,
        seed=seed,
    )
    h = random_functional(n, normalize=normalize_h, rng=rng)

    if save_path is not None:
        save_npz_data(save_path, h=h, functionals=iqm.functionals, bounds=iqm.upper_bounds)

    return h, iqm


def save_npz_data(
    path: str | Path,
    *,
    h: Array,
    functionals: FunctionalSet,
    bounds: Array,
) -> None:
    """Save exactly h, the FunctionalSet data, and the upper-bound matrix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    names = None if functionals.names is None else np.asarray(functionals.names, dtype=object)
    np.savez_compressed(
        path,
        h=np.asarray(h, dtype=float).reshape(-1),
        functionals=functionals.matrix,
        functional_names=names,
        bounds=np.asarray(bounds, dtype=float),
    )


def load_npz_data(path: str | Path) -> dict[str, Array | FunctionalSet]:
    """Load data saved by save_npz_data."""
    with np.load(path, allow_pickle=True) as data:
        names = data.get("functional_names")
        if names is not None and names.shape == () and names.item() is None:
            names_list = None
        elif names is None:
            names_list = None
        else:
            names_list = [str(name) for name in names.tolist()]

        functionals = FunctionalSet(data["functionals"], names_list)
        bounds = np.asarray(data["bounds"], dtype=float)
        h = np.asarray(data["h"], dtype=float).reshape(-1)

    return {"h": h, "functionals": functionals, "bounds": bounds}
