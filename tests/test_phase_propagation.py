"""Checks for the manuscript example's backward propagation and numerical trace."""

import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from core.pms_imprecise_ctmc import (
    FAIL_STATE,
    PhaseStructure,
    backward_imprecise_failure_probabilities,
    build_all_imprecise_phase_q_matrices,
    expand_bounds_to_previous_phase,
    imprecise_q_to_upper_bounded_functionals,
)
from demo_imprecise_ctmc_without_pinching import (
    NUMBER_OF_COMPONENTS,
    PHASE_DURATIONS,
    PHASES,
    RATE_MODEL,
    binary_state_label,
    phase_propagation_lines,
)


def integrate_reference(iqm, terminal, upper):
    """Independent ODE integration with direct row LPs, not normal cones."""
    functionals, bounds = imprecise_q_to_upper_bounded_functionals(
        iqm, RATE_MODEL, center=False,
    )
    n = len(iqm.states)
    row_problems = []
    for i in range(n):
        finite = np.isfinite(bounds[i])
        row_problems.append((
            functionals[finite], bounds[i, finite],
            [(None, 0.0) if j == i else (0.0, None) for j in range(n)],
        ))

    def derivative(_time, values):
        result = np.zeros(n)
        for i, (matrix, limits, variable_bounds) in enumerate(row_problems):
            if iqm.states[i] == FAIL_STATE:
                continue
            solution = linprog(
                -values if upper else values,
                A_ub=matrix, b_ub=limits,
                A_eq=np.ones((1, n)), b_eq=[0.0],
                bounds=variable_bounds, method="highs",
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            result[i] = -solution.fun if upper else solution.fun
        return result

    solution = solve_ivp(
        derivative, (0.0, 1.0), terminal, method="DOP853", rtol=1e-10, atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1]


class PhasePropagationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = backward_imprecise_failure_probabilities(
            PHASE_DURATIONS, NUMBER_OF_COMPONENTS, RATE_MODEL, PHASES,
            error_tolerance=1e-4,
        )

    def test_published_conditional_reliability_is_preserved(self):
        np.testing.assert_allclose(
            1 - self.result.upper, [0.76448421, 0.67068331, 0.54055674, 0],
            atol=5e-8, rtol=0,
        )
        np.testing.assert_allclose(
            1 - self.result.lower, [0.90656675, 0.73570876, 0.82721989, 0],
            atol=5e-8, rtol=0,
        )

    def test_boundary_preserves_failure_and_handles_new_failed_states(self):
        both = frozenset({1, 2})
        first_only, second_only = frozenset({1}), frozenset({2})
        next_phase = PhaseStructure("next", (second_only,))
        lower, upper = expand_bounds_to_previous_phase(
            np.array([0.1, 0.2, 1.0]), np.array([0.3, 0.4, 1.0]),
            (both, second_only, FAIL_STATE), next_phase,
            (both, first_only, FAIL_STATE),
        )
        np.testing.assert_allclose(lower, [0.1, 1.0, 1.0])
        np.testing.assert_allclose(upper, [0.3, 1.0, 1.0])

    def test_example_boundary_is_restriction_to_shared_states(self):
        first, second = self.result.phase_results
        lower, upper = expand_bounds_to_previous_phase(
            second.lower, second.upper, second.states, PHASES[1], first.states,
        )
        np.testing.assert_allclose(lower, second.lower[[0, 1, 2, 5]])
        np.testing.assert_allclose(upper, second.upper[[0, 1, 2, 5]])

    def test_trace_uses_binary_labels_and_backward_order(self):
        trace = "\n".join(phase_propagation_lines(
            self.result, PHASES, PHASE_DURATIONS, NUMBER_OF_COMPONENTS, 1e-4,
        ))
        self.assertLess(trace.index("phase_2:"), trace.index("phase_1:"))
        self.assertIn("h_i = indicator(F)", trace)
        self.assertIn("h_i = B_i f_(i+1)", trace)
        self.assertEqual(binary_state_label(frozenset({3}), 3), "001")
        self.assertEqual(binary_state_label(FAIL_STATE, 3), "F")

    def test_normal_cone_values_against_independent_backward_ode(self):
        models = build_all_imprecise_phase_q_matrices(
            NUMBER_OF_COMPONENTS, RATE_MODEL, PHASES,
        )
        second = self.result.phase_results[1]
        terminal = np.array([float(s == FAIL_STATE) for s in second.states])
        lo = integrate_reference(models[PHASES[1].name], terminal, upper=False)
        hi = integrate_reference(models[PHASES[1].name], terminal, upper=True)
        np.testing.assert_allclose(second.lower, lo, atol=1e-4, rtol=0)
        np.testing.assert_allclose(second.upper, hi, atol=1e-4, rtol=0)
        # Build the reference boundary transfer directly from state identities.
        indices = [second.states.index(s) for s in self.result.states]
        lo = integrate_reference(models[PHASES[0].name], lo[indices], upper=False)
        hi = integrate_reference(models[PHASES[0].name], hi[indices], upper=True)
        np.testing.assert_allclose(self.result.lower, lo, atol=2e-4, rtol=0)
        np.testing.assert_allclose(self.result.upper, hi, atol=2e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
