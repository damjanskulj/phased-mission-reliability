"""
Imprecise state-based CTMC model for a repairable phased mission system.

This module generalizes the precise model to interval-valued failure/repair
rates with optional general linear constraints, for example:

    lambda_1, lambda_2 in [0.2, 0.3]
    lambda_1 + lambda_2 in [0.45, 0.55]

All phase-fail states are merged into one absorbing fail state "F".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np


Component = int
State = frozenset[Component]
AggState = Union[State, str]
Event = str
RateVar = Tuple[Event, Component]
FAIL_STATE = "F"


@dataclass(frozen=True)
class PhaseStructure:
    """Phase structure represented by minimal path sets."""

    name: str
    path_sets: Tuple[State, ...]

    def works(self, state: State) -> bool:
        return any(path_set <= state for path_set in self.path_sets)

    def working_states(self, all_states: Sequence[State]) -> Tuple[State, ...]:
        return tuple(state for state in all_states if self.works(state))

    def fail_states(self, all_states: Sequence[State]) -> Tuple[State, ...]:
        return tuple(state for state in all_states if not self.works(state))


@dataclass(frozen=True)
class Interval:
    """Closed numeric interval [lower, upper]."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(f"Invalid interval [{self.lower}, {self.upper}]")

    def midpoint(self) -> float:
        return 0.5 * (self.lower + self.upper)


@dataclass(frozen=True)
class LinearRateConstraint:
    """Constraint on a sum of rate variables."""

    variables: Tuple[RateVar, ...]
    interval: Interval


@dataclass(frozen=True)
class ImpreciseRateModel:
    """Interval-valued rates with optional general linear constraints."""

    failure_intervals: Mapping[Component, Interval]
    repair_intervals: Mapping[Component, Interval]
    linear_constraints: Tuple[LinearRateConstraint, ...] = field(default_factory=tuple)

    def interval_for(self, event: Event, component: Component) -> Interval:
        if event == "failure":
            return self.failure_intervals[component]
        if event == "repair":
            return self.repair_intervals[component]
        raise ValueError("event must be 'failure' or 'repair'")

    @classmethod
    def from_vectors(
        cls,
        lambda_lower: Sequence[float],
        lambda_upper: Sequence[float],
        mu_lower: Sequence[float],
        mu_upper: Sequence[float],
        linear_constraints: Sequence[LinearRateConstraint] = (),
    ) -> "ImpreciseRateModel":
        if not (len(lambda_lower) == len(lambda_upper) == len(mu_lower) == len(mu_upper)):
            raise ValueError("All rate vectors must have the same length")

        failure = {
            i + 1: Interval(float(lambda_lower[i]), float(lambda_upper[i]))
            for i in range(len(lambda_lower))
        }
        repair = {
            i + 1: Interval(float(mu_lower[i]), float(mu_upper[i]))
            for i in range(len(mu_lower))
        }
        return cls(failure, repair, tuple(linear_constraints))

    @classmethod
    def default_paper_intervals(cls, half_width: float = 0.0) -> "ImpreciseRateModel":
        """Paper rates as degenerate intervals when half_width=0."""
        lam = np.array([0.1, 0.2, 0.3], dtype=float)
        mu = np.array([0.2, 0.3, 0.4], dtype=float)
        return cls.from_vectors(
            lambda_lower=np.maximum(0.0, lam - half_width),
            lambda_upper=lam + half_width,
            mu_lower=np.maximum(0.0, mu - half_width),
            mu_upper=mu + half_width,
        )


@dataclass(frozen=True)
class LinearConstraint:
    """lower <= sum(coefficients[var] * var) <= upper"""

    coefficients: Mapping[RateVar, float]
    interval: Interval


@dataclass(frozen=True)
class ImpreciseQRow:
    """
    Feasible set for one Q-matrix row.

    Variables are component failure/repair rates. Aggregated transition rates
    are linear sums of these variables. The diagonal is minus the off-diagonal
    row sum.
    """

    source: AggState
    targets: Tuple[AggState, ...]
    target_coefficients: Mapping[AggState, Mapping[RateVar, float]]
    constraints: Tuple[LinearConstraint, ...]

    def midpoint_rates(self, rate_model: ImpreciseRateModel) -> Dict[AggState, float]:
        midpoint_by_var: Dict[RateVar, float] = {}
        for constraint in self.constraints:
            for var in constraint.coefficients:
                if var not in midpoint_by_var:
                    event, component = var
                    midpoint_by_var[var] = rate_model.interval_for(event, component).midpoint()

        out: Dict[AggState, float] = {}
        for target, coeffs in self.target_coefficients.items():
            out[target] = sum(coeff * midpoint_by_var[var] for var, coeff in coeffs.items())
        return out


@dataclass(frozen=True)
class ImpreciseQMatrix:
    """Imprecise Q-matrix for one phase."""

    phase_name: str
    states: Tuple[AggState, ...]
    rows: Mapping[AggState, ImpreciseQRow]

    def midpoint_matrix(self, rate_model: ImpreciseRateModel) -> np.ndarray:
        index = {state: i for i, state in enumerate(self.states)}
        q = np.zeros((len(self.states), len(self.states)), dtype=float)

        for source, row in self.rows.items():
            if source == FAIL_STATE:
                continue
            i = index[source]
            rates = row.midpoint_rates(rate_model)
            for target, rate in rates.items():
                if target != source:
                    q[i, index[target]] += rate
            q[i, i] = -np.sum(q[i, :])

        return q


def all_binary_states(k: int) -> Tuple[State, ...]:
    components = range(1, k + 1)
    states: List[State] = []
    for r in range(k, -1, -1):
        for combo in combinations(components, r):
            states.append(frozenset(combo))
    return tuple(states)


def paper_phase_structures() -> Tuple[PhaseStructure, ...]:
    return (
        PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
        PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
        PhaseStructure("phase_3", (frozenset({1, 2, 3}),)),
    )


def aggregate_phase_states(
    phase: PhaseStructure,
    all_states: Sequence[State],
    include_fail_state: bool = True,
) -> Tuple[AggState, ...]:
    states: List[AggState] = list(phase.working_states(all_states))
    if include_fail_state:
        states.append(FAIL_STATE)
    return tuple(states)


def state_label(state: AggState) -> str:
    if state == FAIL_STATE:
        return FAIL_STATE
    if not state:
        return "{}"
    return "{" + ",".join(str(x) for x in sorted(state)) + "}"


def raw_transition_variables(state: State, k: int) -> Dict[State, RateVar]:
    """Raw one-component transitions and their underlying rate variables."""
    transitions: Dict[State, RateVar] = {}

    for component in state:
        target = frozenset(set(state) - {component})
        transitions[target] = ("failure", component)

    for component in range(1, k + 1):
        if component not in state:
            target = frozenset(set(state) | {component})
            transitions[target] = ("repair", component)

    return transitions


def aggregate_target_coefficients(
    phase: PhaseStructure,
    state: State,
    k: int,
) -> Dict[AggState, Dict[RateVar, float]]:
    """
    Map component-level rate variables into aggregated target rates.

    If several raw transitions lead to phase-fail states, their rates are
    summed into the single absorbing target "F".
    """
    out: Dict[AggState, Dict[RateVar, float]] = {}

    for raw_target, var in raw_transition_variables(state, k).items():
        target: AggState = raw_target if phase.works(raw_target) else FAIL_STATE
        out.setdefault(target, {})
        out[target][var] = out[target].get(var, 0.0) + 1.0

    return out


def applicable_constraints_for_state(
    state: State,
    k: int,
    rate_model: ImpreciseRateModel,
) -> Tuple[LinearConstraint, ...]:
    """
    Create interval constraints for rates active in a given row.

    Componentwise intervals always apply. General linear constraints are
    restricted to active variables in this row.

    Example:
        0.1 <= repair_1 + 2 repair_2 <= 0.3

    is represented by

        LinearRateConstraint(
            coefficients={("repair", 1): 1.0, ("repair", 2): 2.0},
            interval=Interval(0.1, 0.3),
        )
    """
    active_vars = set(raw_transition_variables(state, k).values())
    constraints: List[LinearConstraint] = []

    for var in sorted(active_vars):
        event, component = var
        constraints.append(
            LinearConstraint(
                coefficients={var: 1.0},
                interval=rate_model.interval_for(event, component),
            )
        )

    for linear_constraint in rate_model.linear_constraints:
        active_coeffs = {
            var: float(coeff)
            for var, coeff in linear_constraint.coefficients.items()
            if var in active_vars and float(coeff) != 0.0
        }
        if active_coeffs:
            constraints.append(
                LinearConstraint(
                    coefficients=active_coeffs,
                    interval=linear_constraint.interval,
                )
            )

    return tuple(constraints)


def build_imprecise_phase_q_matrix(
    phase: PhaseStructure,
    k: int,
    rate_model: ImpreciseRateModel,
) -> ImpreciseQMatrix:
    all_states = all_binary_states(k)
    states = aggregate_phase_states(phase, all_states, include_fail_state=True)
    rows: Dict[AggState, ImpreciseQRow] = {}

    for source in states:
        if source == FAIL_STATE:
            rows[source] = ImpreciseQRow(source, tuple(), {}, tuple())
            continue

        if not isinstance(source, frozenset):
            raise TypeError(f"Unexpected source state: {source!r}")

        coeffs = aggregate_target_coefficients(phase, source, k)
        constraints = applicable_constraints_for_state(source, k, rate_model)

        rows[source] = ImpreciseQRow(
            source=source,
            targets=tuple(coeffs.keys()),
            target_coefficients=coeffs,
            constraints=constraints,
        )

    return ImpreciseQMatrix(phase.name, states, rows)


def build_all_imprecise_phase_q_matrices(
    k: int = 3,
    rate_model: ImpreciseRateModel | None = None,
    phases: Sequence[PhaseStructure] | None = None,
) -> Dict[str, ImpreciseQMatrix]:
    if rate_model is None:
        rate_model = ImpreciseRateModel.default_paper_intervals()
    if phases is None:
        phases = paper_phase_structures()

    return {
        phase.name: build_imprecise_phase_q_matrix(phase, k, rate_model)
        for phase in phases
    }


def row_constraints_as_text(row: ImpreciseQRow) -> List[str]:
    lines: List[str] = []
    for constraint in row.constraints:
        lhs = " + ".join(
            f"{coef:g}*{event}_{component}"
            for (event, component), coef in constraint.coefficients.items()
        )
        lines.append(f"{constraint.interval.lower:g} <= {lhs} <= {constraint.interval.upper:g}")
    return lines


def print_imprecise_q_description(iqm: ImpreciseQMatrix) -> None:
    print(f"\n{iqm.phase_name}")
    print("states:", [state_label(s) for s in iqm.states])

    for source in iqm.states:
        row = iqm.rows[source]
        print(f"\nrow {state_label(source)}")
        if source == FAIL_STATE:
            print("  absorbing")
            continue

        for target, coeffs in row.target_coefficients.items():
            terms = " + ".join(f"{event}_{component}" for event, component in coeffs)
            print(f"  q({state_label(source)} -> {state_label(target)}) = {terms}")

        for line in row_constraints_as_text(row):
            print("  constraint:", line)


def example_rate_model_with_joint_constraints() -> ImpreciseRateModel:
    """
    Example with general linear constraints.

    Joint examples:
        0.4 <= lambda_1 + lambda_2 <= 0.5
        0.7 <= repair_1 + 2 repair_2 <= 1.1
    """
    return ImpreciseRateModel.from_vectors(
        lambda_lower=[0.1, 0.2, 0.3],
        lambda_upper=[0.2, 0.3, 0.4],
        mu_lower=[0.2, 0.3, 0.4],
        mu_upper=[0.3, 0.4, 0.5],
        linear_constraints=[
            LinearRateConstraint(
                coefficients={
                    ("failure", 1): 1.0,
                    ("failure", 2): 1.0,
                },
                interval=Interval(0.4, 0.5),
            ),
            LinearRateConstraint(
                coefficients={
                    ("repair", 1): 1.0,
                    ("repair", 2): 2.0,
                },
                interval=Interval(0.7, 1.1),
            ),
        ],
    )


def demo() -> None:
    rate_model = example_rate_model_with_joint_constraints()
    q_by_phase = build_all_imprecise_phase_q_matrices(rate_model=rate_model)

    for iqm in q_by_phase.values():
        print_imprecise_q_description(iqm)

    q1_mid = q_by_phase["phase_1"].midpoint_matrix(rate_model)
    print("\nphase_1 midpoint representative Q:")
    print(q1_mid)



# ---------------------------------------------------------------------------
# CTIMC calculation with the uploaded normal-cone code
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PhaseBoundResult:
    """
    Lower/upper failure-probability bounds for one backward phase step.
    """

    phase_name: str
    states: Tuple[AggState, ...]
    lower: np.ndarray
    upper: np.ndarray
    lower_error: float
    upper_error: float
    lower_uniform_ops: int
    lower_adaptive_ops: int
    upper_uniform_ops: int
    upper_adaptive_ops: int


@dataclass(frozen=True)
class BackwardImpreciseResult:
    """
    Result of the full PMS backward-induction calculation.
    """

    states: Tuple[AggState, ...]
    lower: np.ndarray
    upper: np.ndarray
    phase_results: Tuple[PhaseBoundResult, ...]

    def lower_for(self, state: AggState) -> float:
        return float(self.lower[self.states.index(state)])

    def upper_for(self, state: AggState) -> float:
        return float(self.upper[self.states.index(state)])


def _ctimc1():
    """
    Import the CTIMC solver.

    Preferred project layout:
        project/
          algorithms/ctimc.py
          core/pms_imprecise_ctmc.py

    Run from project root:
        python -m core.pms_imprecise_ctmc
    """
    try:
        from algorithms.ctimc import ctimc1
        return ctimc1
    except Exception:
        pass

    try:
        from ctimc import ctimc1
        return ctimc1
    except Exception as exc:
        raise ImportError(
            "Could not import ctimc1. Run from the project root with "
            "`python -m core.pms_imprecise_ctmc`, or ensure that "
            "`algorithms/ctimc.py` is importable."
        ) from exc


def _interval_sum(intervals: Sequence[Interval]) -> Interval:
    return Interval(
        lower=sum(interval.lower for interval in intervals),
        upper=sum(interval.upper for interval in intervals),
    )


def _indicator_functional(n: int, indices: Sequence[int]) -> np.ndarray:
    f = np.zeros(n, dtype=float)
    for idx in indices:
        f[int(idx)] = 1.0
    return f


def _center_functionals(functionals: np.ndarray) -> np.ndarray:
    """
    Center functionals row-wise. Since every q-line satisfies q @ 1 = 0,
    centering does not change any q @ f value but improves compatibility
    with the normal-cone implementation.
    """
    return functionals - functionals.mean(axis=1, keepdims=True)


def imprecise_q_to_upper_bounded_functionals(
    iqm: ImpreciseQMatrix,
    rate_model: ImpreciseRateModel,
    *,
    center: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert an ImpreciseQMatrix into the (functionals, upper-bounds) form
    expected by ctimc1.

    Output
    ------
    fnals:
        Array of functionals, shape (number_of_constraints, number_of_states).
    bounds:
        Row-specific upper bounds, shape (number_of_states, number_of_constraints).

    Notes
    -----
    The CTIMC solver works with q-line constraints of the form

        q_row @ f <= bound.

    Therefore:
    - upper transition-rate bounds q(i,j) <= u are encoded by f = I_{j};
    - lower transition-rate bounds q(i,j) >= l are encoded by f = -I_{j},
      bound = -l;
    - linear bounds such as q(i,a) + q(i,b) <= u are encoded by
      f = I_{a,b};
    - linear lower bounds are encoded by -I_{a,b}.

    Because the phase model merges all fail states into one absorbing state,
    several component-level rates can map to the same target "F". In that
    case this converter imposes the induced aggregate interval on the total
    transition rate to "F".
    """
    n = len(iqm.states)
    state_index = {state: i for i, state in enumerate(iqm.states)}

    functionals: List[np.ndarray] = []
    bounds_columns: List[np.ndarray] = []

    def add_constraint(row_idx: int, functional: np.ndarray, bound: float) -> None:
        functionals.append(functional.astype(float))
        col = np.full(n, np.inf, dtype=float)
        col[row_idx] = float(bound)
        bounds_columns.append(col)

    for row_idx, source in enumerate(iqm.states):
        row = iqm.rows[source]

        if source == FAIL_STATE:
            # Absorbing fail row: every off-diagonal rate is fixed to zero.
            for target_idx, target in enumerate(iqm.states):
                if target_idx != row_idx:
                    f_zero = _indicator_functional(n, [target_idx])
                    add_constraint(row_idx, f_zero, 0.0)
                    add_constraint(row_idx, -f_zero, 0.0)
            continue

        # Active variables grouped by their aggregated target.
        vars_by_target: Dict[AggState, List[RateVar]] = {
            target: list(coeffs.keys())
            for target, coeffs in row.target_coefficients.items()
        }

        # Individual/aggregate target intervals.
        possible_targets = set(vars_by_target.keys())
        for target_idx, target in enumerate(iqm.states):
            if target_idx == row_idx:
                continue

            f_single = _indicator_functional(n, [target_idx])

            if target not in possible_targets:
                # No one-step transition to this target from this row:
                # encode q(source,target) = 0 by both q <= 0 and -q <= 0.
                add_constraint(row_idx, f_single, 0.0)
                add_constraint(row_idx, -f_single, 0.0)
                continue

            intervals = [
                rate_model.interval_for(event, component)
                for event, component in vars_by_target[target]
            ]
            interval = _interval_sum(intervals)

            # q(source,target) <= upper
            add_constraint(row_idx, f_single, interval.upper)
            # q(source,target) >= lower  <=>  -q(source,target) <= -lower
            add_constraint(row_idx, -f_single, -interval.lower)

        # Optional general linear constraints.
        for linear_constraint in rate_model.linear_constraints:
            # Convert a component-rate expression sum a_var * var into an
            # aggregated-state functional q_row @ f whenever this is exactly
            # representable after state aggregation.
            #
            # Important aggregation rule:
            # If lambda_1 and lambda_2 both lead to the same aggregated target F,
            # then lambda_1 + lambda_2 is exactly q(source, F), so the functional
            # coefficient of F must be 1, not 2.
            target_to_constraint_coeffs: Dict[AggState, List[float]] = {}
            exact = True

            for var, coeff in linear_constraint.coefficients.items():
                coeff = float(coeff)
                if coeff == 0.0:
                    continue

                matches = [
                    target
                    for target, vars_for_target in vars_by_target.items()
                    if var in vars_for_target
                ]
                if len(matches) != 1:
                    exact = False
                    break

                target = matches[0]
                target_to_constraint_coeffs.setdefault(target, []).append(coeff)

            if not exact or not target_to_constraint_coeffs:
                continue

            active_var_set = {
                var
                for var, coeff in linear_constraint.coefficients.items()
                if float(coeff) != 0.0
            }

            f_linear = np.zeros(n, dtype=float)

            for target, coeffs_on_target in target_to_constraint_coeffs.items():
                vars_for_target = set(vars_by_target[target])
                constrained_vars_for_target = {
                    var for var in vars_for_target if var in active_var_set
                }

                # The aggregate target rate q(source,target) equals the sum of
                # all component variables leading to this target. Therefore the
                # linear expression can be represented by one target coefficient
                # only if:
                #   1. all variables leading to this target are included, and
                #   2. they all have the same coefficient.
                #
                # Example:
                #   lambda_1 + lambda_2 -> F gives coefficient 1 on F.
                #   lambda_1 + 2 lambda_2 -> F is not representable after
                #   aggregation, because q(source,F) cannot distinguish the two.
                if constrained_vars_for_target != vars_for_target:
                    exact = False
                    break

                first_coeff = coeffs_on_target[0]
                if any(abs(c - first_coeff) > 1e-12 for c in coeffs_on_target):
                    exact = False
                    break

                f_linear[state_index[target]] += first_coeff

            if not exact:
                continue

            add_constraint(row_idx, f_linear, linear_constraint.interval.upper)
            add_constraint(row_idx, -f_linear, -linear_constraint.interval.lower)

    fnals = np.vstack(functionals)
    if center:
        fnals = _center_functionals(fnals)

    bounds = np.column_stack(bounds_columns)
    return fnals, bounds


def apply_imprecise_transition_upper(
    iqm: ImpreciseQMatrix,
    rate_model: ImpreciseRateModel,
    h: np.ndarray,
    duration: float,
    *,
    error_tolerance: float = 1e-4,
    mx: float | None = None,
    verbose: bool = False,
):
    """
    Apply the upper transition operator to h over one phase duration.

    This is a direct wrapper around the uploaded ctimc1 implementation.
    """
    ctimc1 = _ctimc1()
    fnals, bounds = imprecise_q_to_upper_bounded_functionals(iqm, rate_model)

    if mx is None:
        finite = bounds[np.isfinite(bounds)]
        mx = 2.0 * float(np.max(np.abs(finite))) if finite.size else 1.0
        mx = max(mx, 1e-12)

    return ctimc1(fnals, bounds, h, float(duration), float(error_tolerance), float(mx), verbose=verbose)


def apply_imprecise_transition_bounds(
    iqm: ImpreciseQMatrix,
    rate_model: ImpreciseRateModel,
    h_lower: np.ndarray,
    h_upper: np.ndarray,
    duration: float,
    *,
    error_tolerance: float = 1e-4,
    mx: float | None = None,
    verbose: bool = False,
):
    """
    Apply lower and upper imprecise transition operators over one phase.

    Upper:
        U_t h = ctimc1(h)

    Lower by conjugacy:
        L_t h = - U_t(-h)
    """
    upper_result = apply_imprecise_transition_upper(
        iqm,
        rate_model,
        h_upper,
        duration,
        error_tolerance=error_tolerance,
        mx=mx,
        verbose=verbose,
    )

    lower_result_on_negative = apply_imprecise_transition_upper(
        iqm,
        rate_model,
        -np.asarray(h_lower, dtype=float),
        duration,
        error_tolerance=error_tolerance,
        mx=mx,
        verbose=verbose,
    )

    lower_values = -lower_result_on_negative.ht
    upper_values = upper_result.ht

    return lower_values, upper_values, lower_result_on_negative, upper_result


def expand_bounds_to_previous_phase(
    lower_next: np.ndarray,
    upper_next: np.ndarray,
    states_next: Sequence[AggState],
    phase_next: PhaseStructure,
    states_previous: Sequence[AggState],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand lower/upper value vectors from a later phase to the previous
    phase state space.
    """
    lower_next = np.asarray(lower_next, dtype=float)
    upper_next = np.asarray(upper_next, dtype=float)

    if lower_next.shape != (len(states_next),) or upper_next.shape != (len(states_next),):
        raise ValueError("lower_next and upper_next must match states_next")

    next_index = {state: i for i, state in enumerate(states_next)}
    fail_index = next_index[FAIL_STATE]

    lower_prev = np.zeros(len(states_previous), dtype=float)
    upper_prev = np.zeros(len(states_previous), dtype=float)

    for i, state in enumerate(states_previous):
        if state == FAIL_STATE:
            lower_prev[i] = 1.0
            upper_prev[i] = 1.0
            continue

        if not isinstance(state, frozenset):
            raise TypeError(f"Unexpected state type: {state!r}")

        target: AggState = state if phase_next.works(state) else FAIL_STATE
        j = next_index.get(target, fail_index)
        lower_prev[i] = lower_next[j]
        upper_prev[i] = upper_next[j]

    return lower_prev, upper_prev


def backward_imprecise_failure_probabilities(
    phase_durations: Sequence[float],
    k: int = 3,
    rate_model: ImpreciseRateModel | None = None,
    phases: Sequence[PhaseStructure] | None = None,
    *,
    error_tolerance: float = 1e-4,
    verbose: bool = False,
) -> BackwardImpreciseResult:
    """
    Compute lower and upper absorption/failure probabilities by backward
    induction with imprecise transition rates.

    Procedure
    ---------
    1. In the last phase, start with h0 = indicator(F).
    2. Compute lower/upper h_tn using the CTIMC solver.
    3. Expand the resulting bounds to the previous phase state space.
    4. Repeat until the start of phase 1.

    Returns
    -------
    BackwardImpreciseResult
        lower[state] and upper[state] are lower/upper probabilities of
        eventual absorption in the fail state, starting from that state at
        the beginning of phase 1.
    """
    if rate_model is None:
        rate_model = ImpreciseRateModel.default_paper_intervals()
    if phases is None:
        phases = paper_phase_structures()

    phases = tuple(phases)
    durations = tuple(float(t) for t in phase_durations)

    if len(durations) != len(phases):
        raise ValueError("phase_durations must have one duration per phase")

    iqm_by_phase = build_all_imprecise_phase_q_matrices(
        k=k,
        rate_model=rate_model,
        phases=phases,
    )

    phase_results_reverse: List[PhaseBoundResult] = []

    # Last phase.
    last_phase = phases[-1]
    iqm_last = iqm_by_phase[last_phase.name]
    h0 = np.array([1.0 if state == FAIL_STATE else 0.0 for state in iqm_last.states], dtype=float)

    lower, upper, lower_ctimc, upper_ctimc = apply_imprecise_transition_bounds(
        iqm_last,
        rate_model,
        h0,
        h0,
        durations[-1],
        error_tolerance=error_tolerance,
        verbose=verbose,
    )

    current_states = iqm_last.states
    phase_results_reverse.append(
        PhaseBoundResult(
            phase_name=last_phase.name,
            states=current_states,
            lower=lower,
            upper=upper,
            lower_error=lower_ctimc.max_err,
            upper_error=upper_ctimc.max_err,
            lower_uniform_ops=lower_ctimc.n_uniform_ops,
            lower_adaptive_ops=lower_ctimc.n_adaptive_ops,
            upper_uniform_ops=upper_ctimc.n_uniform_ops,
            upper_adaptive_ops=upper_ctimc.n_adaptive_ops,
        )
    )

    # Previous phases.
    for phase_index in range(len(phases) - 2, -1, -1):
        phase = phases[phase_index]
        next_phase = phases[phase_index + 1]
        iqm = iqm_by_phase[phase.name]

        lower, upper = expand_bounds_to_previous_phase(
            lower_next=lower,
            upper_next=upper,
            states_next=current_states,
            phase_next=next_phase,
            states_previous=iqm.states,
        )

        lower, upper, lower_ctimc, upper_ctimc = apply_imprecise_transition_bounds(
            iqm,
            rate_model,
            lower,
            upper,
            durations[phase_index],
            error_tolerance=error_tolerance,
            verbose=verbose,
        )

        current_states = iqm.states
        phase_results_reverse.append(
            PhaseBoundResult(
                phase_name=phase.name,
                states=current_states,
                lower=lower,
                upper=upper,
                lower_error=lower_ctimc.max_err,
                upper_error=upper_ctimc.max_err,
                lower_uniform_ops=lower_ctimc.n_uniform_ops,
                lower_adaptive_ops=lower_ctimc.n_adaptive_ops,
                upper_uniform_ops=upper_ctimc.n_uniform_ops,
                upper_adaptive_ops=upper_ctimc.n_adaptive_ops,
            )
        )

    return BackwardImpreciseResult(
        states=current_states,
        lower=lower,
        upper=upper,
        phase_results=tuple(reversed(phase_results_reverse)),
    )


def initial_all_working_imprecise_failure_probability(
    phase_durations: Sequence[float],
    k: int = 3,
    rate_model: ImpreciseRateModel | None = None,
    phases: Sequence[PhaseStructure] | None = None,
    *,
    error_tolerance: float = 1e-4,
    verbose: bool = False,
) -> Tuple[float, float]:
    """
    Convenience wrapper: lower/upper failure probabilities when all components
    work at the start of phase 1.
    """
    result = backward_imprecise_failure_probabilities(
        phase_durations=phase_durations,
        k=k,
        rate_model=rate_model,
        phases=phases,
        error_tolerance=error_tolerance,
        verbose=verbose,
    )
    all_working = frozenset(range(1, k + 1))
    return result.lower_for(all_working), result.upper_for(all_working)


def demo_backward_imprecise_failure_probabilities() -> None:
    """
    Demo using the example interval model with the linear constraint
    lambda_1 + lambda_2 in [0.45, 0.55].
    """
    rate_model = example_rate_model_with_joint_constraints()
    result = backward_imprecise_failure_probabilities(
        phase_durations=[1.0, 1.0, 1.0],
        rate_model=rate_model,
        error_tolerance=1e-4,
        verbose=False,
    )

    print("\nBackward imprecise failure probabilities at start of phase 1")
    for state, lo, hi in zip(result.states, result.lower, result.upper):
        print(f"{state_label(state):>8s}: [{lo:.8f}, {hi:.8f}]")

    lo, hi = initial_all_working_imprecise_failure_probability(
        phase_durations=[1.0, 1.0, 1.0],
        rate_model=rate_model,
        error_tolerance=1e-4,
    )
    print(f"\nInitial all-working failure probability: [{lo:.8f}, {hi:.8f}]")
    print(f"Initial all-working reliability: [{1.0 - hi:.8f}, {1.0 - lo:.8f}]")

if __name__ == "__main__":
    demo()
    demo_backward_imprecise_failure_probabilities()
