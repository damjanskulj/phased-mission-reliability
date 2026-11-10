"""Precise feasible scenarios; verify reduced propagation against full states."""

from pathlib import Path

import numpy as np
from scipy.linalg import expm

from demo_imprecise_ctmc_without_pinching import (
    NUMBER_OF_COMPONENTS, PHASES, PHASE_DURATIONS, RATE_MODEL,
)
from core.pms_group_pinching import pinch_rate_groups, feasible_rate_model
from core.pms_imprecise_ctmc import (
    FAIL_STATE, all_binary_states, build_imprecise_phase_q_matrix,
    expand_bounds_to_previous_phase, raw_transition_variables,
)


def main():
    lines = ["Precise CTMC scenarios (rates fixed in time and shared by phases)",
             "Durations: " + str(PHASE_DURATIONS),
             "Directional scenarios minimize/maximize the sum of rates subject to all constraints.",
             "These are feasible representative scenarios, not optimized reliability extrema.", ""]
    for name, failure, repair in (
        ("Midpoints", "midpoint", "midpoint"),
        ("Low repair, high failure", "upper", "lower"),
        ("High repair, low failure", "lower", "upper"),
    ):
        model = pinch_rate_groups(RATE_MODEL, NUMBER_OF_COMPONENTS,
                                  failure_strategy=failure, repair_strategy=repair)
        assert feasible_rate_model(model, NUMBER_OF_COMPONENTS)[0]
        lower = upper = states = next_phase = None
        for phase, duration in reversed(tuple(zip(PHASES, PHASE_DURATIONS))):
            iqm = build_imprecise_phase_q_matrix(phase, NUMBER_OF_COMPONENTS, model)
            if states is None:
                h = np.array([float(s == FAIL_STATE) for s in iqm.states])
            else:
                h, _ = expand_bounds_to_previous_phase(lower, upper, states, next_phase, iqm.states)
            lower = upper = expm(duration * iqm.midpoint_matrix(model)) @ h
            states, next_phase = iqm.states, phase

        # Independent full-configuration recursion, preserving prior mission failure.
        full_states = all_binary_states(NUMBER_OF_COMPONENTS)
        f = np.zeros(len(full_states))
        for phase, duration in reversed(tuple(zip(PHASES, PHASE_DURATIONS))):
            q = np.zeros((len(full_states), len(full_states)))
            failed = np.array([not phase.works(s) for s in full_states])
            for i, s in enumerate(full_states):
                if failed[i]:
                    continue
                for target, (event, component) in raw_transition_variables(s, NUMBER_OF_COMPONENTS).items():
                    q[i, full_states.index(target)] = model.interval_for(event, component).lower
                q[i, i] = -q[i].sum()
            f = expm(duration * q) @ np.maximum(failed.astype(float), f)
        for i, s in enumerate(states):
            if s != FAIL_STATE:
                np.testing.assert_allclose(lower[i], f[full_states.index(s)], atol=1e-12, rtol=0)
        lam = tuple(model.failure_intervals[i].lower for i in range(1, NUMBER_OF_COMPONENTS + 1))
        mu = tuple(model.repair_intervals[i].lower for i in range(1, NUMBER_OF_COMPONENTS + 1))
        lines.extend([name, f"lambda = {lam}", f"mu = {mu}",
                      f"lambda_1 + lambda_2 = {lam[0] + lam[1]:.8f}",
                      f"mu_1 + 2 mu_2 = {mu[0] + 2 * mu[1]:.8f}"])
        for s, failure_probability in zip(states, lower):
            if s != FAIL_STATE:
                label = ''.join('1' if i in s else '0' for i in range(1, NUMBER_OF_COMPONENTS + 1))
                lines.append(f"R({label}) = {1 - failure_probability:.8f}")
        lines.extend(["Full/reduced propagation agrees within 1e-12.", ""])
    output = '\n'.join(lines)
    Path(__file__).with_name('demo_precise_ctmc_scenarios_output.txt').write_text(output, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
