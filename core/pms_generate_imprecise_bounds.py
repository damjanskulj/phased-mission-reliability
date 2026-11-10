
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linprog

Component = int
State = frozenset[Component]
AggState = Union[State, str]
RateVar = Tuple[str, Component]
FAIL_STATE = "F"


@dataclass(frozen=True)
class PhaseStructure:
    name: str
    path_sets: Tuple[State, ...]

    def works(self, state: State) -> bool:
        return any(path <= state for path in self.path_sets)

    def working_states(self, all_states: Sequence[State]) -> Tuple[State, ...]:
        return tuple(s for s in all_states if self.works(s))


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True)
class LinearRateConstraint:
    coefficients: Mapping[RateVar, float]
    interval: Interval


@dataclass(frozen=True)
class ImpreciseRateModel:
    failure_intervals: Mapping[Component, Interval]
    repair_intervals: Mapping[Component, Interval]
    linear_constraints: Tuple[LinearRateConstraint, ...] = field(default_factory=tuple)

    def interval_for(self, event: str, component: Component) -> Interval:
        return self.failure_intervals[component] if event == "failure" else self.repair_intervals[component]


def all_binary_states(k: int) -> Tuple[State, ...]:
    out = []
    for r in range(k, -1, -1):
        for c in combinations(range(1, k + 1), r):
            out.append(frozenset(c))
    return tuple(out)


def state_label(s: AggState) -> str:
    if s == FAIL_STATE:
        return "F"
    return "{" + ",".join(map(str, sorted(s))) + "}"


def aggregate_states(phase: PhaseStructure, k: int) -> Tuple[AggState, ...]:
    return phase.working_states(all_binary_states(k)) + (FAIL_STATE,)


def raw_transitions(state: State, k: int) -> Dict[State, RateVar]:
    out = {}
    for c in state:
        out[frozenset(set(state) - {c})] = ("failure", c)
    for c in range(1, k + 1):
        if c not in state:
            out[frozenset(set(state) | {c})] = ("repair", c)
    return out


def vars_by_target(phase: PhaseStructure, source: State, k: int) -> Dict[AggState, List[RateVar]]:
    out: Dict[AggState, List[RateVar]] = {}
    for raw_target, var in raw_transitions(source, k).items():
        target = raw_target if phase.works(raw_target) else FAIL_STATE
        out.setdefault(target, []).append(var)
    return out


def exact_functional_from_constraint(
    constraint: LinearRateConstraint,
    vbt: Mapping[AggState, Sequence[RateVar]],
    state_index: Mapping[AggState, int],
    n: int,
) -> np.ndarray | None:
    """Return f such that Q_row(f) equals the linear constraint, if exact."""
    active_vars = {v for vs in vbt.values() for v in vs}
    cvars = {v for v, c in constraint.coefficients.items() if abs(float(c)) > 0}
    if not cvars <= active_vars:
        return None

    f = np.zeros(n)
    for target, target_vars_seq in vbt.items():
        target_vars = set(target_vars_seq)
        included = target_vars & cvars
        if not included:
            continue
        if included != target_vars:
            return None
        coeffs = [float(constraint.coefficients[v]) for v in included]
        if any(abs(c - coeffs[0]) > 1e-12 for c in coeffs):
            return None
        f[state_index[target]] = coeffs[0]
    return f


def phase_functionals(phase: PhaseStructure, states: Sequence[AggState], k: int, rm: ImpreciseRateModel):
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    functionals = []
    names = []

    for i, s in enumerate(states):
        f = np.zeros(n)
        f[i] = 1.0
        functionals.append(f)
        names.append(f"I_{state_label(s)}")

    for source in states:
        if source == FAIL_STATE:
            continue
        vbt = vars_by_target(phase, source, k)
        for lc in rm.linear_constraints:
            f = exact_functional_from_constraint(lc, vbt, idx, n)
            if f is None:
                continue
            if not any(np.allclose(f, old) for old in functionals):
                functionals.append(f)
                terms = [
                    f"{coef:g} I_{state_label(states[j])}"
                    for j, coef in enumerate(f)
                    if abs(coef) > 1e-12
                ]
                names.append(" + ".join(terms))

    return np.vstack(functionals), tuple(names)


def row_lp_bounds(
    phase: PhaseStructure,
    states: Sequence[AggState],
    source: AggState,
    k: int,
    rm: ImpreciseRateModel,
    functionals: np.ndarray,
):
    if source == FAIL_STATE:
        return np.zeros(functionals.shape[0]), np.zeros(functionals.shape[0])

    source = source  # type: ignore
    vbt = vars_by_target(phase, source, k)
    active_vars = sorted({v for vs in vbt.values() for v in vs})
    vidx = {v: i for i, v in enumerate(active_vars)}

    A = []
    b = []

    def add(coeffs, bound):
        row = np.zeros(len(active_vars))
        for v, c in coeffs.items():
            row[vidx[v]] = float(c)
        A.append(row)
        b.append(float(bound))

    for v in active_vars:
        interval = rm.interval_for(*v)
        add({v: 1.0}, interval.upper)
        add({v: -1.0}, -interval.lower)

    active_set = set(active_vars)
    for lc in rm.linear_constraints:
        cvars = {v for v, c in lc.coefficients.items() if abs(float(c)) > 0}
        if cvars <= active_set:
            coeffs = {v: float(lc.coefficients[v]) for v in cvars}
            add(coeffs, lc.interval.upper)
            add({v: -c for v, c in coeffs.items()}, -lc.interval.lower)

    A = np.vstack(A)
    b = np.array(b)

    state_index = {s: i for i, s in enumerate(states)}
    target_coeff = {}
    for target, vs in vbt.items():
        j = state_index[target]
        for v in vs:
            target_coeff[v] = j

    lower = []
    upper = []
    for f in functionals:
        c = np.zeros(len(active_vars))
        for v in active_vars:
            c[vidx[v]] = f[target_coeff[v]]

        lo = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * len(active_vars), method="highs")
        hi = linprog(-c, A_ub=A, b_ub=b, bounds=[(None, None)] * len(active_vars), method="highs")
        if not lo.success or not hi.success:
            raise RuntimeError("LP failed")
        lower.append(lo.fun)
        upper.append(-hi.fun)

    return np.array(lower), np.array(upper)


def generate_phase_bounds(phase: PhaseStructure, k: int, rm: ImpreciseRateModel):
    states = aggregate_states(phase, k)
    fnals, names = phase_functionals(phase, states, k, rm)
    lower = []
    upper = []
    for s in states:
        lo, hi = row_lp_bounds(phase, states, s, k, rm, fnals)
        lower.append(lo)
        upper.append(hi)
    return states, fnals, names, np.vstack(lower), np.vstack(upper)


def example_rate_model():
    return ImpreciseRateModel(
        failure_intervals={
            1: Interval(0.1, 0.1),
            2: Interval(0.1, 0.2),
            3: Interval(0.1, 0.3),
        },
        repair_intervals={
            1: Interval(0.2, 0.5),
            2: Interval(0.3, 0.5),
            3: Interval(0.4, 0.5),
        },
        linear_constraints=(
            LinearRateConstraint(
                coefficients={("failure", 1): 1.0, ("failure", 2): 1.0},
                interval=Interval(0.23, 0.25),
            ),
            LinearRateConstraint(
                coefficients={("repair", 1): 1.0, ("repair", 2): 2.0},
                interval=Interval(1.1, 1.5),
            ),
        ),
    )


def example_phases():
    return (
        PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
        PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
    )


def print_phase(phase, k, rm):
    states, fnals, names, lo, hi = generate_phase_bounds(phase, k, rm)
    np.set_printoptions(precision=4, suppress=True)
    print(f"\n{phase.name}")
    print("states:", [state_label(s) for s in states])
    print("functionals:")
    for i, name in enumerate(names):
        print(i, name, fnals[i].tolist())
    print("lower bounds:")
    print(lo)
    print("upper bounds:")
    print(hi)


if __name__ == "__main__":
    rm = example_rate_model()
    for p in example_phases():
        print_phase(p, 3, rm)
