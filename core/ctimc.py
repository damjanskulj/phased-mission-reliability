"""
Library implementation of the CTIMC normal-cone algorithm translated from the MATLAB code.

Requires:
    numpy
    scipy

Run:
    python ctimc_test_paper2_equivalent.py

This is a direct translation of these MATLAB files:
    - test_paper2.m
    - ctimc1.m
    - normalCone.m
    - QMatrixMult.m

Notes:
    * MATLAB's fnalsPRI(n) is implemented here as the n singleton indicator
      functionals, i.e. eye(n). This matches test_paper2.m because Uq and Lq
      have n columns and are paired with [fnalsPRI(n); -fnalsPRI(n)].
    * Indices are 0-based internally.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm, null_space
from scipy.optimize import linprog

Array = NDArray[np.float64]


def fnals_pri(n: int) -> Array:
    """Equivalent of the MATLAB fnalsPRI(n) used by test_paper2.m."""
    return np.eye(n, dtype=float)


def _as_vector(x: Array | list[float]) -> Array:
    return np.asarray(x, dtype=float).reshape(-1)


@dataclass
class CTIMCResult:
    ht: Array
    max_err: float
    n_uniform_ops: int
    n_adaptive_ops: int


def q_matrix_mult(
    upfnals: Array,
    ubound: Array,
    eqfnals: Array,
    eqs: Array | float,
    h: Array,
    qin: Array | None = None,
    *,
    tol: float = 1e-10,
) -> tuple[Array, Array]:
    """
    Python equivalent of QMatrixMult.m.

    Computes row-wise maxima of q @ h over transformed nonnegative variables,
    then flips the diagonal coordinate back to a negative Q-matrix diagonal.
    """
    upfnals = np.asarray(upfnals, dtype=float)
    ubound = np.asarray(ubound, dtype=float)
    eqfnals = np.asarray(eqfnals, dtype=float)
    eqs = np.asarray(eqs, dtype=float).reshape(-1)
    h = _as_vector(h)

    n = h.size
    rows = ubound.shape[0]
    th = np.zeros(rows, dtype=float)
    tmat = np.zeros((rows, n), dtype=float)

    for j in range(rows):
        fnals = upfnals.copy()
        fnals[:, j] = -fnals[:, j]

        eqfn = eqfnals.copy()
        eqfn[:, j] = -eqfn[:, j]

        ubnds = ubound[j, :].astype(float).copy()
        keep = ~np.isinf(ubnds)
        ubnds = ubnds[keep]
        fnals = fnals[keep, :]

        hopt = h.copy()
        hopt[j] = -hopt[j]

        # scipy linprog minimizes. MATLAB linprog(-hopt, ...).
        res = linprog(
            c=-hopt,
            A_ub=fnals,
            b_ub=ubnds,
            A_eq=eqfn,
            b_eq=eqs,
            bounds=[(0.0, None)] * n,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"q_matrix_mult row {j} LP failed: {res.message}")

        popt = res.x.copy()
        popt[np.abs(popt) < tol] = 0.0
        xmin = float(res.fun)

        th[j] = -xmin
        tmat[j, :] = popt
        tmat[j, j] = -tmat[j, j]

    return th, tmat


def positive_independent_combination(fn: Array, h: Array, *, eps: float = 1e-7) -> Array:
    """Python equivalent of the nested positiveIndependentCombination."""
    fn = np.asarray(fn, dtype=float)
    h = _as_vector(h)
    nf = fn.shape[0]

    res = linprog(
        c=np.ones(nf),
        A_eq=fn.T,
        b_eq=h,
        bounds=[(0.0, None)] * nf,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"positive combination LP failed: {res.message}")

    coef = res.x.copy()
    coef[np.abs(coef) < eps] = 0.0

    ir = np.flatnonzero(np.abs(coef) > eps)
    nr = ir.size
    target_nonzero = fn.shape[1] - 1

    while nr > target_nonzero:
        fns = np.column_stack([fn[ir, :], np.ones(nr)])
        ns = null_space(fns.T)
        if ns.size == 0:
            break
        bx = ns[:, 0]
        nz = np.abs(bx) > eps
        if not np.any(nz):
            break
        quot = np.full_like(bx, np.inf, dtype=float)
        quot[nz] = coef[ir][nz] / bx[nz]
        mq = int(np.argmin(np.abs(quot)))
        alpha = quot[mq]
        coef[ir] = coef[ir] - alpha * bx
        coef[np.abs(coef) < eps] = 0.0
        ir = np.flatnonzero(np.abs(coef) > eps)
        nr = ir.size

    coef = coef * (coef > eps)
    return coef


def normal_cone(ufnals: Array, ubounds: Array, h: Array, *, eps: float = 1e-8) -> tuple[Array, Array, Array, Array]:
    """Python equivalent of normalCone.m."""
    ufnals = np.asarray(ufnals, dtype=float)
    ubounds = np.asarray(ubounds, dtype=float)
    h = _as_vector(h)
    n = ufnals.shape[1]

    eqfnals = np.ones((1, n), dtype=float)
    eqs = np.array([0.0])

    th, tmat = q_matrix_mult(ufnals, ubounds, eqfnals, eqs, h)

    indx = np.zeros((n, n - 1), dtype=int)
    coefs = np.zeros((n, n - 1), dtype=float)

    for i in range(n):
        residual = np.abs(tmat[i, :] @ ufnals.T - ubounds[i, :])
        active = np.flatnonzero(residual < eps)
        if active.size == 0:
            raise RuntimeError(f"normal_cone row {i}: no active constraints found")

        # Numerical LP solvers may return a point that is only nearly active;
        # MATLAB's linprog/simplex behavior is often a bit different. If the
        # exact active set does not positively span h, gradually include
        # near-active constraints.
        last_error: Exception | None = None
        pcoefs = None
        for tol_active in (eps, 1e-7, 1e-6, 1e-5, 1e-4, math.inf):
            active = np.flatnonzero(residual < tol_active)
            cfnals = ufnals[active, :]
            try:
                pcoefs = positive_independent_combination(cfnals, h)
                break
            except RuntimeError as exc:
                last_error = exc
        if pcoefs is None:
            raise RuntimeError(f"normal_cone row {i}: positive combination failed after active-set widening: {last_error}")

        nonzero_local = np.flatnonzero(pcoefs > eps)

        if nonzero_local.size == n - 1:
            chosen_local = nonzero_local
            chosen_coef = pcoefs[chosen_local]
        else:
            zero_local = list(np.flatnonzero(pcoefs <= eps))
            need = n - 1 - nonzero_local.size
            chosen_extra: list[int] = []
            base_rows = list(nonzero_local)
            for cand in zero_local:
                trial = base_rows + chosen_extra + [int(cand)]
                mat = np.vstack([cfnals[trial, :], np.ones(n)])
                if np.linalg.matrix_rank(mat, tol=1e-9) == len(trial) + 1:
                    chosen_extra.append(int(cand))
                    if len(chosen_extra) == need:
                        break
            if len(chosen_extra) < need:
                # Final fallback: choose the first available rows. This may be
                # singular later, but preserves a clear error path.
                chosen_extra = zero_local[:need]
            chosen_local = np.concatenate([nonzero_local, np.asarray(chosen_extra, dtype=int)])
            chosen_coef = np.concatenate([pcoefs[nonzero_local], np.zeros(len(chosen_extra))])

        indx[i, :] = active[chosen_local]
        coefs[i, :] = chosen_coef

    return tmat, th, indx, coefs


def unique_rows_with_first_indices(a: Array) -> tuple[Array, Array]:
    """Mimic MATLAB unique(indx,'rows') enough for this algorithm."""
    a = np.asarray(a)
    seen: dict[tuple[int, ...], int] = {}
    rows = []
    inds = []
    for idx, row in enumerate(a):
        key = tuple(int(x) for x in row)
        if key not in seen:
            seen[key] = idx
            rows.append(row.copy())
            inds.append(idx)
    return np.asarray(rows, dtype=a.dtype), np.asarray(inds, dtype=int)


def in_dt(fnals: Array, indx: Array, coefx: Array, tmat: Array, dt_in: float) -> tuple[float, Array]:
    """Python equivalent of nested inDt."""
    fnals = np.asarray(fnals, dtype=float)
    indx = np.asarray(indx, dtype=int)
    coefx = np.asarray(coefx, dtype=float)
    n = fnals.shape[1]
    dt = float(dt_in)
    mats = []

    for c in range(indx.shape[0]):
        mi = np.vstack([fnals[indx[c, :], :], np.ones(n)])
        coef = np.concatenate([coefx[c, :], np.array([0.0])])
        qi = np.linalg.solve(mi.T, tmat @ mi.T)
        co_qih = qi @ coef
        denom = co_qih[: n - 1] + 1e-8
        quoc = -coef[: n - 1] / denom
        candidates = list(quoc[co_qih[: n - 1] < 0]) + [1.0]
        dt = min(min(candidates), dt)
        mats.append(qi)

    return dt, np.asarray(mats)


def epsilon_value(fnals: Array, indx: Array, coefx: Array, tmat: Array, dt: float) -> float:
    """Python equivalent of nested epsilon."""
    fnals = np.asarray(fnals, dtype=float)
    indx = np.asarray(indx, dtype=int)
    coefx = np.asarray(coefx, dtype=float)
    n = fnals.shape[1]
    eps_val = 0.0

    for c in range(indx.shape[0]):
        mi = np.vstack([fnals[indx[c, :], :], np.ones(n)])
        alpha0 = np.concatenate([coefx[c, :], np.array([0.0])])
        qi = np.linalg.solve(mi.T, tmat @ mi.T)
        a = np.eye(n)
        alpha = alpha0.copy()

        for r in range(1, 15):
            a = (a @ (dt * qi)) / r
            alpha = alpha + a @ alpha0
            alpha_neg = -np.minimum(alpha, 0.0)
            candidate = mi.T @ np.concatenate([alpha_neg[: n - 1], np.array([0.0])])
            eps_val = max(eps_val, float(np.max(candidate)))

    return eps_val


def ctimc1(fnals: Array, bounds: Array, h: Array, t: float, E: float, mx: float, *, verbose: bool = False) -> CTIMCResult:
    """Python equivalent of ctimc1.m."""
    n_ad_ops = 0
    n_uniform_ops = 0
    Er = float(E)

    fnals = np.asarray(fnals, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    h = _as_vector(h)

    maxit = 20
    n = fnals.shape[1]
    eqfnals = np.ones((1, n), dtype=float)
    eqs = np.array([0.0])
    min_dt = 1e-8
    min_initial_dt = 0.2

    norm_q = float(mx)
    max_err = 0.0

    hconst = float(np.mean(h))
    hh = h - np.mean(h)

    tstart = 0.0
    tend = float(t)
    tiny = 1e-14

    while tstart < tend - tiny:
        tmat, th, indx, coefs = normal_cone(fnals, bounds, hh)
        indR, ic = unique_rows_with_first_indices(indx)
        coefR = coefs[ic, :]

        dt, _ = in_dt(fnals, indR, coefR, tmat, tend - tstart)
        if not np.isfinite(dt):
            dt = 0.0

        err = 1.0
        dt = max(dt, min_initial_dt) * 0.99
        dt = 2.0 * min(dt, tend - tstart)
        met = 1
        eps_val = 0.0

        while (err > min(Er * dt / (tend - tstart), 0.5)) and (dt > min_dt):
            dt = dt / 2.0
            eps_val = epsilon_value(fnals, indR, coefR, tmat, dt)
            
            try:
                exp_factor = math.exp(norm_q * dt) - 1.0
            except OverflowError:
                exp_factor = math.inf
            err = 2.0 * exp_factor * eps_val

            if (err > Er * dt / (tend - tstart)) and (dt < min_dt):
                normh = float(np.max(np.abs(hh)))
                met = 2
                itr = min(math.ceil(normh * norm_q**2 * dt * (tend - tstart) / Er), maxit)
                itr = max(1, int(itr))
                err = 2.0 * dt**2 / itr * normh * norm_q**2

        # MATLAB condition: if dt <= tend-tstart - eps, with eps being the
        # last scalar epsilon value computed above.
        if dt <= (tend - tstart - eps_val):
            met = 1
            err = 0.0

        if met == 1:
            max_err += err
            Er -= err
            hh = expm(dt * tmat) @ hh
            n_ad_ops += 1
            hconst += float(np.mean(hh))
            hh = hh - np.mean(hh)
            tstart += dt
            if verbose:
                print(f"adaptive step: t={tstart:.12g}, dt={dt:.12g}, err={err:.3g}, Er={Er:.3g}")
        else:
            itr = locals().get("itr", 1)
            delta = dt / itr
            for step in range(itr):
                _, tmat = q_matrix_mult(fnals, bounds, eqfnals, eqs, hh, tmat)
                n_uniform_ops += 1
                hh = expm(delta * tmat) @ hh
                hconst += float(np.mean(hh))
                hh = hh - np.mean(hh)
            max_err += err
            Er -= err
            tstart += dt
            if verbose:
                print(f"uniform block: t={tstart:.12g}, dt={dt:.12g}, itr={itr}, err={err:.3g}, Er={Er:.3g}")

        if Er <= -1e-8:
            raise RuntimeError("error budget became negative")

    ht = hh + hconst
    return CTIMCResult(ht=ht, max_err=max_err, n_uniform_ops=n_uniform_ops, n_adaptive_ops=n_ad_ops)
