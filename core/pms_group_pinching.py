"""Group-pinching sensitivity analysis for the imprecise PMS CTMC model.

This module is deliberately a thin layer around
``backward_imprecise_failure_probabilities``: it changes uncertainty inputs,
not the ICTMC calculation itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from core.pms_imprecise_ctmc import (
    FAIL_STATE,
    ImpreciseRateModel,
    Interval,
    PhaseStructure,
    aggregate_phase_states,
    all_binary_states,
    backward_imprecise_failure_probabilities,
    state_label,
)


PinchStrategy = Literal["lower", "midpoint", "upper"]
Group = Literal["failure", "repair", "initial_distribution"]


@dataclass(frozen=True)
class ReliabilityParameters:
    """All inputs required for one state-aggregated mission calculation.

    Initial probability bounds, when supplied, are aligned with the phase-1
    aggregated state order returned by the model. If omitted, the mission is
    assumed to start with every component working with probability one.
    """

    k: int
    phases: tuple[PhaseStructure, ...]
    phase_durations: tuple[float, ...]
    rate_model: ImpreciseRateModel
    initial_probability_lower: tuple[float, ...] | None = None
    initial_probability_upper: tuple[float, ...] | None = None
    error_tolerance: float = 1e-4


def pinch_interval(interval: Interval, strategy: PinchStrategy) -> Interval:
    """Pinch an unconstrained interval (use ``pinch_rate_groups`` for rates)."""
    value = {
        "lower": interval.lower,
        "midpoint": interval.midpoint(),
        "upper": interval.upper,
    }[strategy]
    return Interval(value, value)


def _rate_variables(k: int) -> list[tuple[str, int]]:
    return [(event, component) for event in ("failure", "repair") for component in range(1, k + 1)]


def _rate_constraints(
    rate_model: ImpreciseRateModel, k: int, variables: Sequence[tuple[str, int]],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    index = {variable: i for i, variable in enumerate(variables)}
    rows: list[np.ndarray] = []
    bounds: list[float] = []
    for constraint in rate_model.linear_constraints:
        row = np.zeros(len(variables))
        for variable, coefficient in constraint.coefficients.items():
            if variable not in index:
                raise ValueError(f"constraint refers to unknown rate variable {variable!r}")
            row[index[variable]] = float(coefficient)
        rows.extend((row, -row))
        bounds.extend((constraint.interval.upper, -constraint.interval.lower))
    return (np.vstack(rows), np.asarray(bounds)) if rows else (None, None)


def pinch_rate_groups(
    rate_model: ImpreciseRateModel,
    k: int,
    *,
    failure_strategy: PinchStrategy | None = None,
    repair_strategy: PinchStrategy | None = None,
) -> ImpreciseRateModel:
    """Precisely pinch selected rate groups while retaining joint feasibility.

    ``lower`` minimizes the *sum* of the selected rates and ``upper``
    maximizes it, subject to all individual intervals and linear constraints.
    This provides a jointly feasible extreme when componentwise endpoints are
    incompatible. ``midpoint`` is the feasible vector closest in L1 distance
    to the selected componentwise interval midpoints.
    """
    selected = {
        "failure": failure_strategy,
        "repair": repair_strategy,
    }
    if all(strategy is None for strategy in selected.values()):
        return rate_model

    variables = _rate_variables(k)
    selected_indices = [i for i, (event, _) in enumerate(variables) if selected[event] is not None]
    rate_bounds = [
        (rate_model.interval_for(event, component).lower, rate_model.interval_for(event, component).upper)
        for event, component in variables
    ]
    a_ub, b_ub = _rate_constraints(rate_model, k, variables)
    strategies = [selected[event] for event, _ in variables]

    if all(strategy == "midpoint" or strategy is None for strategy in strategies):
        # Minimize sum_j |x_j - midpoint_j| using auxiliary LP variables.
        n = len(variables)
        objective = np.concatenate((np.zeros(n), np.ones(len(selected_indices))))
        deviations = {index: n + position for position, index in enumerate(selected_indices)}
        midpoint_rows: list[np.ndarray] = []
        midpoint_bounds: list[float] = []
        for index in selected_indices:
            midpoint = (rate_bounds[index][0] + rate_bounds[index][1]) / 2
            d_index = deviations[index]
            row = np.zeros(n + len(selected_indices)); row[index] = 1; row[d_index] = -1
            midpoint_rows.append(row); midpoint_bounds.append(midpoint)
            row = np.zeros(n + len(selected_indices)); row[index] = -1; row[d_index] = -1
            midpoint_rows.append(row); midpoint_bounds.append(-midpoint)
        if a_ub is not None:
            padded = np.hstack((a_ub, np.zeros((len(a_ub), len(selected_indices)))))
            a_ub = np.vstack((padded, midpoint_rows))
            b_ub = np.concatenate((b_ub, midpoint_bounds))
        else:
            a_ub, b_ub = np.vstack(midpoint_rows), np.asarray(midpoint_bounds)
        bounds = rate_bounds + [(0.0, None)] * len(selected_indices)
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    else:
        # One directional objective covers ordinary and favourable/adverse cases.
        objective = np.zeros(len(variables))
        for index in selected_indices:
            strategy = strategies[index]
            objective[index] = 1.0 if strategy == "lower" else -1.0
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, bounds=rate_bounds, method="highs")

    if not result.success:
        raise ValueError(f"could not find feasible pinched rates: {result.message}")
    values = result.x[:len(variables)]
    failure = {
        component: Interval(values[variables.index(("failure", component))], values[variables.index(("failure", component))])
        if failure_strategy is not None else interval
        for component, interval in rate_model.failure_intervals.items()
    }
    repair = {
        component: Interval(values[variables.index(("repair", component))], values[variables.index(("repair", component))])
        if repair_strategy is not None else interval
        for component, interval in rate_model.repair_intervals.items()
    }
    return ImpreciseRateModel(failure, repair, rate_model.linear_constraints)


def feasible_rate_model(rate_model: ImpreciseRateModel, k: int) -> tuple[bool, str | None]:
    """Check feasibility of interval rates and all joint linear constraints."""
    variables = _rate_variables(k)
    bounds = [
        (rate_model.interval_for(event, component).lower, rate_model.interval_for(event, component).upper)
        for event, component in variables
    ]
    try:
        a_ub, b_ub = _rate_constraints(rate_model, k, variables)
    except ValueError as error:
        return False, str(error)

    result = linprog(
        c=np.zeros(len(variables)),
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )
    return (True, None) if result.success else (False, result.message)


def _initial_bounds(params: ReliabilityParameters, states: Sequence[object]) -> tuple[np.ndarray, np.ndarray]:
    n = len(states)
    if params.initial_probability_lower is None and params.initial_probability_upper is None:
        full_state = frozenset(range(1, params.k + 1))
        p = np.zeros(n)
        p[states.index(full_state)] = 1.0
        return p, p.copy()
    if params.initial_probability_lower is None or params.initial_probability_upper is None:
        raise ValueError("provide both initial_probability_lower and initial_probability_upper")
    lower = np.asarray(params.initial_probability_lower, dtype=float)
    upper = np.asarray(params.initial_probability_upper, dtype=float)
    if lower.shape != (n,) or upper.shape != (n,):
        labels = [state_label(state) for state in states]
        raise ValueError(f"initial probability bounds must have {n} entries in this order: {labels}")
    if np.any(lower < 0) or np.any(upper < lower):
        raise ValueError("initial probability bounds must satisfy 0 <= lower <= upper")
    if lower.sum() > 1 + 1e-10 or upper.sum() < 1 - 1e-10:
        raise ValueError("initial probability bounds do not contain a distribution summing to one")
    return lower, upper


def midpoint_initial_distribution(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return a feasible precise representative of initial probability bounds."""
    candidate = (lower + upper) / 2
    if candidate.sum() > 0:
        candidate /= candidate.sum()
    if np.all(candidate >= lower - 1e-10) and np.all(candidate <= upper + 1e-10):
        return candidate
    result = linprog(
        c=np.zeros(len(lower)), A_eq=np.ones((1, len(lower))), b_eq=np.array([1.0]),
        bounds=list(zip(lower, upper)), method="highs",
    )
    if not result.success:
        raise ValueError(f"could not find a feasible initial distribution: {result.message}")
    return result.x


def pinch_group(params: ReliabilityParameters, group: Group, strategy: PinchStrategy) -> ReliabilityParameters:
    """Return params with exactly one named uncertainty group made precise."""
    if group == "failure":
        return replace(params, rate_model=pinch_rate_groups(params.rate_model, params.k, failure_strategy=strategy))
    if group == "repair":
        return replace(params, rate_model=pinch_rate_groups(params.rate_model, params.k, repair_strategy=strategy))
    if group == "initial_distribution":
        # State-vector length is checked when the model is evaluated.
        if params.initial_probability_lower is None:
            return params
        p = midpoint_initial_distribution(np.asarray(params.initial_probability_lower), np.asarray(params.initial_probability_upper))
        precise = tuple(float(value) for value in p)
        return replace(params, initial_probability_lower=precise, initial_probability_upper=precise)
    raise ValueError(f"unknown group {group!r}")


def compute_reliability(params: ReliabilityParameters) -> tuple[float, float]:
    """Return lower and upper mission reliability for ``params``.

    With imprecise initial probabilities, lower reliability minimizes the
    statewise lower reliability and upper reliability maximizes the statewise
    upper reliability over the initial probability bounds.
    """
    feasible, message = feasible_rate_model(params.rate_model, params.k)
    if not feasible:
        raise ValueError(f"infeasible rate model: {message}")
    result = backward_imprecise_failure_probabilities(
        phase_durations=params.phase_durations, k=params.k, rate_model=params.rate_model,
        phases=params.phases, error_tolerance=params.error_tolerance,
    )
    failure_lower, failure_upper = result.lower, result.upper
    reliability_lower = 1.0 - failure_upper
    reliability_upper = 1.0 - failure_lower
    p_lower, p_upper = _initial_bounds(params, result.states)
    constraints = {"A_eq": np.ones((1, len(result.states))), "b_eq": np.array([1.0])}
    lower_result = linprog(reliability_lower, bounds=list(zip(p_lower, p_upper)), method="highs", **constraints)
    upper_result = linprog(-reliability_upper, bounds=list(zip(p_lower, p_upper)), method="highs", **constraints)
    if not lower_result.success or not upper_result.success:
        raise ValueError("initial probability bounds are infeasible")
    return float(lower_result.fun), float(-upper_result.fun)


def initial_probability_states(params: ReliabilityParameters) -> tuple[object, ...]:
    """State order required by the initial-probability input vectors."""
    return aggregate_phase_states(params.phases[0], all_binary_states(params.k))


def _metrics(lower: float, upper: float, base_width: float, base_midpoint: float) -> dict[str, float]:
    width = upper - lower
    midpoint = (lower + upper) / 2
    return {
        "lower_reliability": lower, "upper_reliability": upper,
        "interval_width": width,
        "RIR": np.nan if base_width == 0 else 1 - width / base_width,
        "midpoint": midpoint, "midpoint_shift": midpoint - base_midpoint,
    }


def run_group_pinching(base_params: ReliabilityParameters) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run baseline, all group pinches, and favourable/adverse scenarios."""
    base_lower, base_upper = compute_reliability(base_params)
    base_width = base_upper - base_lower
    base_midpoint = (base_lower + base_upper) / 2
    rows: list[dict[str, object]] = [
        {"group": "baseline", "pinch_strategy": "none", "status": "ok",
         **_metrics(base_lower, base_upper, base_width, base_midpoint)}
    ]

    scenarios: list[tuple[str, str, ReliabilityParameters, bool]] = []
    for group in ("failure", "repair"):
        for strategy in ("lower", "midpoint", "upper"):
            scenarios.append((group, strategy, pinch_group(base_params, group, strategy), True))
    scenarios.append(("initial_distribution", "midpoint", pinch_group(base_params, "initial_distribution", "midpoint"), True))
    scenarios.extend((
        ("favourable", "failure_lower_repair_upper", replace(base_params, rate_model=pinch_rate_groups(base_params.rate_model, base_params.k, failure_strategy="lower", repair_strategy="upper")), False),
        ("adverse", "failure_upper_repair_lower", replace(base_params, rate_model=pinch_rate_groups(base_params.rate_model, base_params.k, failure_strategy="upper", repair_strategy="lower")), False),
    ))

    for group, strategy, scenario, calculate_rir in scenarios:
        feasible, message = feasible_rate_model(scenario.rate_model, scenario.k)
        if not feasible:
            rows.append({"group": group, "pinch_strategy": strategy, "status": "infeasible", "warning": message,
                         "lower_reliability": np.nan, "upper_reliability": np.nan, "interval_width": np.nan,
                         "RIR": np.nan, "midpoint": np.nan, "midpoint_shift": np.nan})
            continue
        try:
            lower, upper = compute_reliability(scenario)
            metrics = _metrics(lower, upper, base_width, base_midpoint)
            if not calculate_rir:
                metrics["RIR"] = np.nan
            rows.append({"group": group, "pinch_strategy": strategy, "status": "ok", **metrics})
        except ValueError as error:
            rows.append({"group": group, "pinch_strategy": strategy, "status": "infeasible", "warning": str(error),
                         "lower_reliability": np.nan, "upper_reliability": np.nan, "interval_width": np.nan,
                         "RIR": np.nan, "midpoint": np.nan, "midpoint_shift": np.nan})

    detailed = pd.DataFrame(rows)
    summaries = []
    for group in ("failure", "repair", "initial_distribution"):
        rir = detailed.loc[(detailed.group == group) & (detailed.status == "ok"), "RIR"].dropna()
        midpoint_rir = detailed.loc[(detailed.group == group) & (detailed.pinch_strategy == "midpoint"), "RIR"].iloc[0]
        summaries.append({"group": group, "RIR_min": rir.min() if not rir.empty else np.nan,
                          "RIR_midpoint": midpoint_rir, "RIR_max": rir.max() if not rir.empty else np.nan})
    summary = pd.DataFrame(summaries).sort_values("RIR_midpoint", ascending=False, na_position="last").reset_index(drop=True)
    return detailed, summary
