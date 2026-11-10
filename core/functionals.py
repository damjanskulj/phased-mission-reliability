from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal
import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Functional:
    values: Array
    name: str | None = None

    def __post_init__(self):
        v = np.asarray(self.values, dtype=float).reshape(-1)
        object.__setattr__(self, "values", v)

    @property
    def n(self) -> int:
        return self.values.size

    def centered(self) -> "Functional":
        return Functional(self.values - self.values.mean(), self.name)

    def normalized(self, norm: Literal["max", "sum", "var"] = "max") -> "Functional":
        v = self.values.copy()
        if norm == "max":
            scale = np.max(np.abs(v))
        elif norm == "sum":
            scale = np.sum(np.abs(v))
        elif norm == "var":
            scale = np.max(v) - np.min(v)
        else:
            raise ValueError(f"Unknown norm: {norm}")

        if scale == 0:
            return Functional(v, self.name)

        return Functional(v / scale, self.name)


@dataclass(frozen=True)
class FunctionalSet:
    matrix: Array
    names: list[str] | None = None

    def __post_init__(self):
        mat = np.asarray(self.matrix, dtype=float)
        if mat.ndim != 2:
            raise ValueError("FunctionalSet.matrix must be 2D: shape (k, n)")
        object.__setattr__(self, "matrix", mat)

    @property
    def k(self) -> int:
        return self.matrix.shape[0]

    @property
    def n(self) -> int:
        return self.matrix.shape[1]

    @classmethod
    def from_functionals(cls, functionals: Iterable[Functional]) -> "FunctionalSet":
        fs = list(functionals)
        return cls(
            np.vstack([f.values for f in fs]),
            [f.name or f"f{i}" for i, f in enumerate(fs)],
        )

    @classmethod
    def singleton_indicators(cls, n: int) -> "FunctionalSet":
        return cls(np.eye(n), [f"{{{i}}}" for i in range(n)])

    @classmethod
    def singleton_and_complement_indicators(cls, n: int) -> "FunctionalSet":
        eye = np.eye(n)
        comp = 1.0 - eye
        return cls(
            np.vstack([eye, comp]),
            [f"{{{i}}}" for i in range(n)]
            + [f"X\\{{{i}}}" for i in range(n)],
        )

    @classmethod
    def all_set_indicators(cls, n: int, include_empty: bool = False, include_full: bool = False) -> "FunctionalSet":
        rows = []
        names = []

        start = 0 if include_empty else 1
        stop = 2**n if include_full else 2**n - 1

        for mask in range(start, stop):
            row = np.array([(mask >> i) & 1 for i in range(n)], dtype=float)
            rows.append(row)
            names.append(bin(mask))

        return cls(np.vstack(rows), names)

    def centered(self) -> "FunctionalSet":
        return FunctionalSet(
            self.matrix - self.matrix.mean(axis=1, keepdims=True),
            self.names,
        )




def to_upper_bounded_functionals(
    lower_functionals: FunctionalSet | Array | None = None,
    lower_bounds: Array | None = None,
    upper_functionals: FunctionalSet | Array | None = None,
    upper_bounds: Array | None = None,
    *,
    bounds_axis: int | Literal["auto"] = "auto",
) -> tuple[FunctionalSet, Array]:
    """
    Combine lower- and upper-bounded functional assessments into upper bounds only.

    A lower bound L(g) >= l is converted to the equivalent upper-bound
    assessment U(-g) <= -l, using the conjugacy relation U(f) = -L(-f).

    Parameters
    ----------
    lower_functionals:
        Functionals with lower bounds, shape (k_lower, n), or a FunctionalSet.
    lower_bounds:
        Lower-bound values corresponding to ``lower_functionals``.
    upper_functionals:
        Functionals with upper bounds, shape (k_upper, n), or a FunctionalSet.
    upper_bounds:
        Upper-bound values corresponding to ``upper_functionals``.
    bounds_axis:
        Axis of the bounds array that indexes functionals. Use ``"auto"`` to
        infer it. For 2D ambiguous square cases, ``"auto"`` defaults to the last
        axis, matching MATLAB-style arrays such as ``[ubound, lbound]`` where
        columns correspond to functionals.

    Returns
    -------
    functionals:
        A FunctionalSet whose rows are all upper-bounded functionals. Rows from
        ``lower_functionals`` are negated.
    bounds:
        Upper bounds corresponding to ``functionals``. The output is
        concatenated along the functional axis.
    """

    def _as_functional_set(value: FunctionalSet | Array | None) -> FunctionalSet | None:
        if value is None:
            return None
        if isinstance(value, FunctionalSet):
            return value
        return FunctionalSet(value)

    lower_fs = _as_functional_set(lower_functionals)
    upper_fs = _as_functional_set(upper_functionals)

    if lower_fs is None and upper_fs is None:
        raise ValueError("At least one of lower_functionals or upper_functionals must be provided.")
    if (lower_fs is None) != (lower_bounds is None):
        raise ValueError("lower_functionals and lower_bounds must be provided together.")
    if (upper_fs is None) != (upper_bounds is None):
        raise ValueError("upper_functionals and upper_bounds must be provided together.")

    dims = [fs.n for fs in (upper_fs, lower_fs) if fs is not None]
    if len(set(dims)) != 1:
        raise ValueError("All functional sets must have the same vector dimension.")

    matrices: list[Array] = []
    names: list[str] = []
    bounds_parts: list[Array] = []
    chosen_axis: int | None = None

    def _infer_axis(bounds: Array, k: int) -> int:
        if bounds_axis != "auto":
            axis = int(bounds_axis)
            if axis < 0:
                axis += bounds.ndim
            if axis < 0 or axis >= bounds.ndim:
                raise ValueError(f"bounds_axis {bounds_axis} is invalid for shape {bounds.shape}.")
            if bounds.shape[axis] != k:
                raise ValueError(
                    f"bounds_axis {bounds_axis} has length {bounds.shape[axis]}, "
                    f"but there are {k} functionals."
                )
            return axis

        candidate_axes = [axis for axis, size in enumerate(bounds.shape) if size == k]
        if not candidate_axes:
            raise ValueError(
                f"Bounds for {k} functionals must have an axis of length {k}; got shape {bounds.shape}."
            )
        if bounds.ndim == 1:
            return 0
        # In ambiguous 2D square cases, prefer the last axis because MATLAB code
        # stores row/state-specific bounds with functionals in columns.
        return candidate_axes[-1]

    def _append(fs: FunctionalSet, bounds: Array, *, transform_lower: bool) -> None:
        nonlocal chosen_axis
        b = np.asarray(bounds, dtype=float)
        if b.ndim == 0:
            raise ValueError("Bounds must be at least 1D.")

        part_axis = _infer_axis(b, fs.k)
        if chosen_axis is None:
            chosen_axis = part_axis
        elif chosen_axis != part_axis:
            raise ValueError(
                "Lower and upper bounds must use the same functional axis. "
                "Pass bounds_axis explicitly if auto-inference is ambiguous."
            )

        if transform_lower:
            matrices.append(-fs.matrix)
            bounds_parts.append(-b)
            names.extend([f"-({name})" for name in (fs.names or [f"lower_f{i}" for i in range(fs.k)])])
        else:
            matrices.append(fs.matrix)
            bounds_parts.append(b)
            names.extend(fs.names or [f"upper_f{i}" for i in range(fs.k)])

    if upper_fs is not None:
        _append(upper_fs, upper_bounds, transform_lower=False)
    if lower_fs is not None:
        _append(lower_fs, lower_bounds, transform_lower=True)

    combined_functionals = FunctionalSet(np.vstack(matrices), names)
    combined_bounds = np.concatenate(bounds_parts, axis=chosen_axis if chosen_axis is not None else 0)
    return combined_functionals, combined_bounds
