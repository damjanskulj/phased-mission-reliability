"""Compare full and reduced imprecise propagation for both phase orders."""

from dataclasses import replace

import numpy as np

from core.pms_imprecise_ctmc import (
    FAIL_STATE,
    ImpreciseQMatrix,
    ImpreciseQRow,
    all_binary_states,
    applicable_constraints_for_state,
    apply_imprecise_transition_bounds,
    backward_imprecise_failure_probabilities,
    raw_transition_variables,
)
from demo_imprecise_ctmc_without_pinching import (
    NUMBER_OF_COMPONENTS,
    PHASE_DURATIONS,
    PHASES,
    RATE_MODEL,
    binary_state_label,
    phase_propagation_lines,
)

ERROR_TOLERANCE = 1e-8
COMPARISON_TOLERANCE = 1e-6
FULL_STATES = all_binary_states(NUMBER_OF_COMPONENTS)


def full_phase_matrix(phase):
    """Keep each physical destination distinct and make failed rows absorbing."""
    rows = {}
    for state in FULL_STATES:
        if phase.works(state):
            transitions = raw_transition_variables(state, NUMBER_OF_COMPONENTS)
            coefficients = {target: {event: 1.0} for target, event in transitions.items()}
            constraints = applicable_constraints_for_state(state, NUMBER_OF_COMPONENTS, RATE_MODEL)
        else:
            coefficients = {}
            constraints = ()
        rows[state] = ImpreciseQRow(state, tuple(coefficients), coefficients, constraints)
    return ImpreciseQMatrix(phase.name, FULL_STATES, rows)


def full_failure_bounds(phases, durations):
    """Propagate failure values backward on the common configuration space."""
    lower = upper = np.zeros(len(FULL_STATES))
    results = []
    for phase, duration in reversed(tuple(zip(phases, durations, strict=True))):
        failed = np.array([not phase.works(state) for state in FULL_STATES])
        lower, upper, _, _ = apply_imprecise_transition_bounds(
            full_phase_matrix(phase), RATE_MODEL,
            np.where(failed, 1.0, lower), np.where(failed, 1.0, upper), duration,
            error_tolerance=ERROR_TOLERANCE,
        )
        results.append(np.stack((lower, upper)))
    return tuple(reversed(results))


def compare_phase_order(phases, durations, *, show_trace=False):
    reduced = backward_imprecise_failure_probabilities(
        durations, NUMBER_OF_COMPONENTS, RATE_MODEL, phases,
        error_tolerance=ERROR_TOLERANCE,
    )
    full = full_failure_bounds(phases, durations)

    for phase_result, phase, full_bounds in zip(reduced.phase_results, phases, full, strict=True):
        reduced_indices = {state: index for index, state in enumerate(phase_result.states)}
        lifted = [
            reduced_indices[state if phase.works(state) else FAIL_STATE]
            for state in FULL_STATES
        ]
        reduced_bounds = np.stack((phase_result.lower[lifted], phase_result.upper[lifted]))
        np.testing.assert_allclose(full_bounds, reduced_bounds, atol=COMPARISON_TOLERANCE, rtol=0)
        difference = np.max(np.abs(full_bounds - reduced_bounds))
        print(f"{phase.name}: largest absolute endpoint difference = {difference:.3e}")

    if show_trace:
        print()
        print("\n".join(phase_propagation_lines(
            reduced, phases, durations, NUMBER_OF_COMPONENTS, ERROR_TOLERANCE,
        )))

    print("\nConditional mission reliability at the start of the first phase")
    print(f"{'State':>6} {'Full lower':>13} {'Full upper':>13} {'Reduced lower':>15} {'Reduced upper':>15}")
    for index, state in enumerate(reduced.states):
        if state == FAIL_STATE:
            continue
        label = binary_state_label(state, NUMBER_OF_COMPONENTS)
        full_lower, full_upper = 1.0 - full[0][::-1, FULL_STATES.index(state)]
        reduced_lower, reduced_upper = 1.0 - reduced.upper[index], 1.0 - reduced.lower[index]
        print(f"{label:>6} {full_lower:13.9f} {full_upper:13.9f} {reduced_lower:15.9f} {reduced_upper:15.9f}")


def main():
    print("Original phase order (1, 2)")
    compare_phase_order(PHASES, PHASE_DURATIONS)
    print("\nReversed phase order (2, 1)")
    reversed_phases = tuple(
        replace(phase, name=f"phase_{index}")
        for index, phase in enumerate(reversed(PHASES), start=1)
    )
    compare_phase_order(reversed_phases, PHASE_DURATIONS[::-1], show_trace=True)


if __name__ == "__main__":
    main()
