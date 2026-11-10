"""
State-based CTMC model for the repairable three-component three-phase
mission system from Yilmaz & Elmastas Gultekin ("MyReliability").

Conventions
-----------
- Components are numbered 1, ..., k.
- A state is represented internally as a frozenset of working components.
  Example: frozenset({1, 3}) means X1 and X3 work, X2 is failed.
- In each phase, all phase-fail states are merged into one joint absorbing
  state named "F".
- A transition caused by failure of working component i has rate lambda_i.
- A transition caused by repair of failed component j has rate mu_j.
- Repair transitions are included only while the current aggregated state is
  a working state of the current phase. Transitions that would lead to any
  phase-fail state are sent to "F". State "F" is absorbing.

Default paper rates
-------------------
lambda = [0.1, 0.2, 0.3]
mu     = [0.2, 0.3, 0.4]
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple, Union

import numpy as np


Component = int
State = frozenset[Component]
AggState = Union[State, str]
RateSpec = Union[
    Sequence[float],
    Mapping[Tuple[State, Component, str], float],
    Mapping[Tuple[str, State, Component, str], float],
    Callable[[State, Component, str, str | None], float],
]
FAIL_STATE = "F"


# Default two-level failure and repair rates used in the paper's Section 4 example.
DEFAULT_LAMBDA = np.array([0.1, 0.2, 0.3], dtype=float)
DEFAULT_MU = np.array([0.2, 0.3, 0.4], dtype=float)


@dataclass(frozen=True)
class PhaseStructure:
    """
    Phase structure represented by minimal path sets.

    The system works in a phase if at least one path set is fully contained
    in the set of currently working components.
    """

    name: str
    path_sets: Tuple[State, ...]

    def works(self, state: State) -> bool:
        return any(path_set <= state for path_set in self.path_sets)

    def working_states(self, all_states: Sequence[State]) -> Tuple[State, ...]:
        return tuple(state for state in all_states if self.works(state))

    def fail_states(self, all_states: Sequence[State]) -> Tuple[State, ...]:
        return tuple(state for state in all_states if not self.works(state))


def all_binary_states(k: int) -> Tuple[State, ...]:
    """
    Generate all 2^k binary component states, ordered by decreasing number
    of working components.
    """
    components = range(1, k + 1)
    states: List[State] = []
    for r in range(k, -1, -1):
        for combo in combinations(components, r):
            states.append(frozenset(combo))
    return tuple(states)


def paper_phase_structures() -> Tuple[PhaseStructure, ...]:
    """
    Three-component, three-phase structure from Figure 1 / Table 1.

    Phase 1 works when X1 is in series with either X2 or X3:
        (X1 and X2) OR (X1 and X3)

    Phase 2 works when either X3 works alone or X1 and X2 work together:
        X3 OR (X1 and X2)

    Phase 3 works only when all three components work:
        X1 and X2 and X3
    """
    return (
        PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
        PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
        # PhaseStructure("phase_3", (frozenset({1, 2, 3}),)),
    )


def aggregate_phase_states(
    phase: PhaseStructure,
    all_states: Sequence[State],
    include_fail_state: bool = True,
) -> Tuple[AggState, ...]:
    """
    Return phase state space: all working states plus one absorbing fail state.
    """
    states: List[AggState] = list(phase.working_states(all_states))
    if include_fail_state:
        states.append(FAIL_STATE)
    return tuple(states)


def get_rate(
    rates: RateSpec,
    state: State,
    component: Component,
    event: str,
    phase_name: str | None = None,
) -> float:
    """
    Get a failure or repair rate.

    Supported rate specifications
    -----------------------------
    1. Component vector:
       [r1, r2, r3]
       The rate depends only on component.

    2. State-dependent dictionary:
       {(state, component, event): rate}
       where event is "failure" or "repair".

    3. Phase-and-state-dependent dictionary:
       {(phase_name, state, component, event): rate}

    4. Callable:
       rate = f(state, component, event, phase_name)

    Missing dictionary entries default to 0.0.
    """
    if event not in {"failure", "repair"}:
        raise ValueError("event must be 'failure' or 'repair'")

    if callable(rates):
        return float(rates(state, component, event, phase_name))

    if isinstance(rates, Mapping):
        if phase_name is not None:
            phase_key = (phase_name, state, component, event)
            if phase_key in rates:
                return float(rates[phase_key])
        state_key = (state, component, event)
        return float(rates.get(state_key, 0.0))

    return float(rates[component - 1])



def next_component_states(
    state: State,
    k: int,
    lambda_rates: RateSpec,
    mu_rates: RateSpec,
    phase_name: str | None = None,
) -> Dict[State, float]:
    """
    Return raw one-component transition rates from a non-aggregated state.

    From a state W:
    - for each working component i in W, W -> W \\ {i} at failure rate;
    - for each failed component j not in W, W -> W union {j} at repair rate.

    Rates may be component-only vectors, state-dependent dictionaries,
    phase-and-state-dependent dictionaries, or callables. See get_rate().
    """
    if not isinstance(lambda_rates, Mapping) and not callable(lambda_rates) and len(lambda_rates) != k:
        raise ValueError("lambda_rates vector must have length k")
    if not isinstance(mu_rates, Mapping) and not callable(mu_rates) and len(mu_rates) != k:
        raise ValueError("mu_rates vector must have length k")

    transitions: Dict[State, float] = {}

    # Failure of a working component.
    for comp in state:
        rate = get_rate(lambda_rates, state, comp, "failure", phase_name)
        if rate == 0.0:
            continue
        next_state = frozenset(set(state) - {comp})
        transitions[next_state] = transitions.get(next_state, 0.0) + rate

    # Repair of a failed component.
    for comp in range(1, k + 1):
        if comp not in state:
            rate = get_rate(mu_rates, state, comp, "repair", phase_name)
            if rate == 0.0:
                continue
            next_state = frozenset(set(state) | {comp})
            transitions[next_state] = transitions.get(next_state, 0.0) + rate

    return transitions

def phase_transition_rates(
    phase: PhaseStructure,
    state: AggState,
    k: int,
    lambda_rates: RateSpec = DEFAULT_LAMBDA,
    mu_rates: RateSpec = DEFAULT_MU,
) -> Dict[AggState, float]:
    """
    Calculate transition rates out of one aggregated phase state.

    If a raw next state is a fail state for the phase, its rate is merged into
    the joint absorbing fail state "F".
    """
    if state == FAIL_STATE:
        return {}

    if not isinstance(state, frozenset):
        raise TypeError(f"state must be a frozenset or {FAIL_STATE!r}")

    if not phase.works(state):
        # Non-working raw states should not appear separately in an aggregated
        # phase model; they are represented by FAIL_STATE.
        return {FAIL_STATE: 0.0}

    aggregated: Dict[AggState, float] = {}
    for raw_next, rate in next_component_states(state, k, lambda_rates, mu_rates, phase.name).items():
        target: AggState = raw_next if phase.works(raw_next) else FAIL_STATE
        aggregated[target] = aggregated.get(target, 0.0) + rate

    # Remove zero rates, if any.
    return {target: rate for target, rate in aggregated.items() if rate != 0.0}


def build_phase_q_matrix(
    phase: PhaseStructure,
    k: int,
    lambda_rates: RateSpec = DEFAULT_LAMBDA,
    mu_rates: RateSpec = DEFAULT_MU,
) -> Tuple[np.ndarray, Tuple[AggState, ...]]:
    """
    Build the CTMC generator Q for one phase with one absorbing fail state.

    Returns
    -------
    Q:
        Square generator matrix. Off-diagonal entries are transition rates.
        Diagonal entries are negative row sums. The fail-state row is all zero.
    states:
        Tuple of aggregated states corresponding to rows/columns of Q.
    """
    all_states = all_binary_states(k)
    states = aggregate_phase_states(phase, all_states, include_fail_state=True)
    index = {state: pos for pos, state in enumerate(states)}

    q = np.zeros((len(states), len(states)), dtype=float)

    for source in states:
        i = index[source]
        if source == FAIL_STATE:
            continue

        rates = phase_transition_rates(phase, source, k, lambda_rates, mu_rates)
        for target, rate in rates.items():
            if target == source:
                continue
            j = index[target]
            q[i, j] += rate

        q[i, i] = -np.sum(q[i, :])

    return q, states


def build_all_phase_q_matrices(
    k: int = 3,
    lambda_rates: RateSpec = DEFAULT_LAMBDA,
    mu_rates: RateSpec = DEFAULT_MU,
    phases: Sequence[PhaseStructure] | None = None,
) -> Dict[str, Tuple[np.ndarray, Tuple[AggState, ...]]]:
    """
    Build Q-matrices for all phases.
    """
    if phases is None:
        phases = paper_phase_structures()

    return {
        phase.name: build_phase_q_matrix(phase, k, lambda_rates, mu_rates)
        for phase in phases
    }


def state_label(state: AggState) -> str:
    """
    Human-readable label.
    """
    if state == FAIL_STATE:
        return FAIL_STATE
    if not state:
        return "{}"
    return "{" + ",".join(str(x) for x in sorted(state)) + "}"


def print_phase_q_matrices() -> None:
    """
    Convenience demo.
    """
    for phase_name, (q, states) in build_all_phase_q_matrices().items():
        print(f"\n{phase_name}")
        print("states:", [state_label(s) for s in states])
        print(q)



def matrix_exponential_apply(q: np.ndarray, t: float, h: np.ndarray) -> np.ndarray:
    """
    Compute exp(t Q) h for a CTMC backward equation.

    Uses scipy.linalg.expm when SciPy is available. Falls back to an
    eigen-decomposition if SciPy is not installed.
    """
    q = np.asarray(q, dtype=float)
    h = np.asarray(h, dtype=float)

    try:
        from scipy.linalg import expm
        return expm(float(t) * q) @ h
    except Exception:
        values, vectors = np.linalg.eig(float(t) * q)
        exp_diag = np.diag(np.exp(values))
        result = vectors @ exp_diag @ np.linalg.inv(vectors) @ h
        return np.real_if_close(result).astype(float)


def fail_indicator(states: Sequence[AggState]) -> np.ndarray:
    """
    Indicator vector of the aggregated absorbing fail state.
    """
    return np.array([1.0 if state == FAIL_STATE else 0.0 for state in states], dtype=float)


def expand_value_vector_to_previous_phase(
    values_next: np.ndarray,
    states_next: Sequence[AggState],
    phase_next: PhaseStructure,
    states_previous: Sequence[AggState],
) -> np.ndarray:
    """
    Expand a value vector from the next phase state space to the previous
    phase state space.

    Interpretation:
    - If a previous-phase state is already FAIL_STATE, its value is 1.
    - If a previous-phase non-fail raw state is a fail state in the next phase,
      it maps to next phase FAIL_STATE.
    - Otherwise it maps to the same raw component state in the next phase.

    This is the phase-boundary operation needed for backward induction.
    """
    values_next = np.asarray(values_next, dtype=float)
    if values_next.shape != (len(states_next),):
        raise ValueError("values_next length must match states_next")

    next_index = {state: i for i, state in enumerate(states_next)}
    if FAIL_STATE not in next_index:
        raise ValueError("states_next must contain the absorbing fail state")

    expanded = np.zeros(len(states_previous), dtype=float)

    for i, state in enumerate(states_previous):
        if state == FAIL_STATE:
            expanded[i] = 1.0
            continue

        if not isinstance(state, frozenset):
            raise TypeError(f"Unexpected state type: {state!r}")

        target: AggState = state if phase_next.works(state) else FAIL_STATE
        expanded[i] = values_next[next_index[target]]

    return expanded


def backward_failure_probabilities(
    phase_durations: Sequence[float],
    k: int = 3,
    lambda_rates: RateSpec = DEFAULT_LAMBDA,
    mu_rates: RateSpec = DEFAULT_MU,
    phases: Sequence[PhaseStructure] | None = None,
) -> Tuple[np.ndarray, Tuple[AggState, ...], Dict[str, Tuple[np.ndarray, Tuple[AggState, ...]]]]:
    """
    Compute absorption/failure probabilities by backward induction.

    Algorithm for phases 1, ..., n:
      1. Start in the last phase with h = indicator(FAIL_STATE).
      2. Apply h <- exp(t_n Q_n) h.
      3. Expand h to the previous phase state space.
      4. Apply h <- exp(t_{n-1} Q_{n-1}) h.
      5. Continue back to phase 1.

    Parameters
    ----------
    phase_durations:
        Durations for phases in forward order, e.g. [t1, t2, t3].
    k:
        Number of components.
    lambda_rates:
        Failure rates lambda_i.
    mu_rates:
        Repair rates mu_i.
    phases:
        Phase structures in forward order. Defaults to the paper phases.

    Returns
    -------
    h:
        Failure probability vector at the start of phase 1.
    states:
        Aggregated state space for phase 1, matching entries of h.
    q_by_phase:
        Dictionary mapping phase name to (Q, states).
    """
    if phases is None:
        phases = paper_phase_structures()

    phases = tuple(phases)
    durations = tuple(float(x) for x in phase_durations)

    if len(durations) != len(phases):
        raise ValueError("phase_durations must have one duration per phase")

    q_by_phase = build_all_phase_q_matrices(
        k=k,
        lambda_rates=lambda_rates,
        mu_rates=mu_rates,
        phases=phases,
    )

    # Last phase: start with fail indicator and propagate backward through it.
    last_phase = phases[-1]
    q_last, states_last = q_by_phase[last_phase.name]
    h = fail_indicator(states_last)
    h = matrix_exponential_apply(q_last, durations[-1], h)
    current_states = states_last

    # Move backward through phase boundaries and phase dynamics.
    for phase_index in range(len(phases) - 2, -1, -1):
        previous_phase = phases[phase_index]
        next_phase = phases[phase_index + 1]

        q_prev, states_prev = q_by_phase[previous_phase.name]

        h = expand_value_vector_to_previous_phase(
            values_next=h,
            states_next=current_states,
            phase_next=next_phase,
            states_previous=states_prev,
        )

        h = matrix_exponential_apply(q_prev, durations[phase_index], h)
        current_states = states_prev

    return h, current_states, q_by_phase


def initial_all_working_failure_probability(
    phase_durations: Sequence[float],
    k: int = 3,
    lambda_rates: RateSpec = DEFAULT_LAMBDA,
    mu_rates: RateSpec = DEFAULT_MU,
    phases: Sequence[PhaseStructure] | None = None,
) -> float:
    """
    Convenience wrapper: return failure probability when all components work
    at the start of phase 1.
    """
    h, states, _ = backward_failure_probabilities(
        phase_durations=phase_durations,
        k=k,
        lambda_rates=lambda_rates,
        mu_rates=mu_rates,
        phases=phases,
    )
    all_working = frozenset(range(1, k + 1))
    state_index = {state: i for i, state in enumerate(states)}
    return float(h[state_index[all_working]])


def demo_backward_failure_probabilities() -> None:
    """
    Demo for phase durations [1, 1, 1].
    """
    h, states, _ = backward_failure_probabilities([1.0, 1.0])
    print("\nBackward failure probabilities at start of phase 1")
    for state, value in zip(states, h):
        print(f"{state_label(state):>8s}: {value:.8f}")

    p_fail = initial_all_working_failure_probability([1.0, 1.0])
    print(f"\nInitial all-working failure probability: {p_fail:.8f}")
    print(f"Initial all-working reliability: {1.0 - p_fail:.8f}")


def example_state_dependent_rates() -> None:
    """
    Example of state-dependent rates.

    Here component 1 fails faster in phase_1 from state {1,2,3}, and
    component 2 repairs faster in phase_2 from state {1,3}.
    All unspecified dictionary rates are 0, so this example starts from the
    default vectors and overrides selected entries through callables.
    """
    base_lambda = DEFAULT_LAMBDA
    base_mu = DEFAULT_MU

    def lambda_rule(state: State, component: Component, event: str, phase_name: str | None) -> float:
        rate = float(base_lambda[component - 1])
        if phase_name == "phase_1" and state == frozenset({1, 2, 3}) and component == 1:
            rate = 0.5
        return rate

    def mu_rule(state: State, component: Component, event: str, phase_name: str | None) -> float:
        rate = float(base_mu[component - 1])
        if phase_name == "phase_2" and state == frozenset({1, 3}) and component == 2:
            rate = 0.8
        return rate

    h, states, _ = backward_failure_probabilities(
        phase_durations=[1.0, 1.0, 1.0],
        lambda_rates=lambda_rule,
        mu_rates=mu_rule,
    )

    print("\nExample with state-dependent rates")
    for state, value in zip(states, h):
        print(f"{state_label(state):>8s}: {value:.8f}")


if __name__ == "__main__":
    print("lambda:", DEFAULT_LAMBDA)
    print("mu:", DEFAULT_MU)
    print_phase_q_matrices()
    demo_backward_failure_probabilities()
