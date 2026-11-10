"""Run an imprecise phased-mission CTMC analysis without group pinching.

Results are written to ``demo_imprecise_ctmc_without_pinching_output.txt`` in
the project root, including the terminal and propagated failure functions
for every phase. Edit only the MODEL INPUT section to use another system.
"""

from pathlib import Path

from core.pms_imprecise_ctmc import (
    FAIL_STATE,
    BackwardImpreciseResult,
    ImpreciseRateModel,
    Interval,
    LinearRateConstraint,
    PhaseStructure,
    backward_imprecise_failure_probabilities,
    expand_bounds_to_previous_phase,
)
from core.pms_group_pinching import ReliabilityParameters, compute_reliability


# ---------------------------------------------------------------------------
# MODEL INPUT: change phases, durations, and rate bounds here.
# ---------------------------------------------------------------------------
NUMBER_OF_COMPONENTS = 3

PHASES = (
    PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
    PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
)

PHASE_DURATIONS = (1.0, 1.0)

# Intervals and joint constraints from the paper's Section 7 example.
RATE_MODEL = ImpreciseRateModel.from_vectors(
    lambda_lower=(0.05, 0.1, 0.1), lambda_upper=(0.15, 0.2, 0.3),
    mu_lower=(0.2, 0.3, 0.4), mu_upper=(0.5, 0.5, 0.5),
    linear_constraints=(
        LinearRateConstraint(
            {("failure", 1): 1.0, ("failure", 2): 1.0},
            Interval(0.23, 0.25),
        ),
        LinearRateConstraint(
            {("repair", 1): 1.0, ("repair", 2): 2.0},
            Interval(1.1, 1.5),
        ),
    ),
)

# Order: phase-1 working states followed by F: 111, 110, 101, F.
# Bounds match the initial credal set in equation (\ref{eq:example-initial-credal-set}).
INITIAL_PROBABILITY_LOWER = (0.70, 0.0, 0.0, 0.0)
INITIAL_PROBABILITY_UPPER = (1.00, 0.15, 0.15, 0.0)
OUTPUT_FILE = Path(__file__).with_name("demo_imprecise_ctmc_without_pinching_output.txt")


def binary_state_label(state, k: int) -> str:
    """Display a configuration in component order, preserving the failure flag."""
    if state == FAIL_STATE:
        return FAIL_STATE
    return "".join("1" if component in state else "0" for component in range(1, k + 1))


def phase_propagation_lines(
    result: BackwardImpreciseResult,
    phases: tuple[PhaseStructure, ...],
    durations: tuple[float, ...],
    k: int,
    error_tolerance: float,
) -> list[str]:
    """Report h_i and f_i in backward order using the solver's state ordering.

    The solver already retains f_i for each phase. Reconstruct h_i using the
    same boundary-transfer function; no additional transition solves are needed.
    """
    lines = [
        "Numerical method: normal-cone CTIMC algorithm (core.ctimc.ctimc1)",
        f"Requested tolerance per transition-operator evaluation: {error_tolerance:g}",
        "h_i: terminal failure function; f_i: failure function at phase start.",
        "Lower/upper values are numerical approximations.",
        "",
        "Backward phase propagation (last phase first):",
    ]
    for i in range(len(phases) - 1, -1, -1):
        phase_result = result.phase_results[i]
        if i == len(phases) - 1:
            h_lower = h_upper = [float(state == FAIL_STATE) for state in phase_result.states]
            boundary = "h_i = indicator(F)"
        else:
            next_result = result.phase_results[i + 1]
            h_lower, h_upper = expand_bounds_to_previous_phase(
                next_result.lower, next_result.upper, next_result.states,
                phases[i + 1], phase_result.states,
            )
            boundary = "h_i = B_i f_(i+1), with F fixed at 1"
        lines.extend((
            "",
            f"{phases[i].name}: duration = {durations[i]:g}; {boundary}",
            f"{'State':>6s} {'h lower':>14s} {'h upper':>14s} {'f lower':>14s} {'f upper':>14s}",
        ))
        lines.extend(
            f"{binary_state_label(state, k):>6s} {hl:14.8f} {hu:14.8f} {fl:14.8f} {fu:14.8f}"
            for state, hl, hu, fl, fu in zip(
                phase_result.states, h_lower, h_upper, phase_result.lower, phase_result.upper,
            )
        )
        lines.extend((
            "Solver-reported local errors (lower, upper): "
            f"{phase_result.lower_error:.8g}, {phase_result.upper_error:.8g}",
            "Normal-cone adaptive steps (lower, upper): "
            f"{phase_result.lower_adaptive_ops}, {phase_result.upper_adaptive_ops}",
            "Fallback operations (lower, upper): "
            f"{phase_result.lower_uniform_ops}, {phase_result.upper_uniform_ops}",
        ))
    return lines


def main() -> None:
    if len(PHASE_DURATIONS) != len(PHASES):
        raise ValueError("PHASE_DURATIONS must contain one value per phase")

    params = ReliabilityParameters(
        k=NUMBER_OF_COMPONENTS, phases=PHASES, phase_durations=PHASE_DURATIONS,
        rate_model=RATE_MODEL, initial_probability_lower=INITIAL_PROBABILITY_LOWER,
        initial_probability_upper=INITIAL_PROBABILITY_UPPER,
    )
    lower, upper = compute_reliability(params)
    conditional = backward_imprecise_failure_probabilities(
        phase_durations=PHASE_DURATIONS,
        k=NUMBER_OF_COMPONENTS,
        rate_model=RATE_MODEL,
        phases=PHASES,
        error_tolerance=params.error_tolerance,
    )
    lines = [
        "Imprecise CTMC reliability analysis (without group pinching)",
        "",
        *phase_propagation_lines(
            conditional, PHASES, PHASE_DURATIONS, NUMBER_OF_COMPONENTS, params.error_tolerance,
        ),
        "",
        "Conditional mission reliability at the start of phase_1:",
        f"{'Initial state':>14s}  {'Lower reliability':>19s}  {'Upper reliability':>19s}",
    ]
    lines.extend(
        f"{binary_state_label(state, NUMBER_OF_COMPONENTS):>14s}  {1.0 - failure_upper:19.8f}  {1.0 - failure_lower:19.8f}"
        for state, failure_lower, failure_upper in zip(
            conditional.states, conditional.lower, conditional.upper,
        )
    )
    lines.extend((
        "",
        "Overall mission reliability (optimized over the initial credal set):",
        f"Lower mission reliability: {lower:.8f}",
        f"Upper mission reliability: {upper:.8f}",
        f"Reliability interval width: {upper - lower:.8f}",
        f"Reliability interval midpoint: {(lower + upper) / 2:.8f}",
    ))
    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Results written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
