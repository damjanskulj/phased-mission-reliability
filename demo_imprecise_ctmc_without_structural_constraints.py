"""Run an imprecise phased-mission CTMC without joint rate constraints.

Results are written to
``demo_imprecise_ctmc_without_structural_constraints_output.txt`` in the
project root. Edit only the MODEL INPUT section to use another system.
"""

from pathlib import Path

from core.pms_imprecise_ctmc import (
    ImpreciseRateModel,
    PhaseStructure,
    backward_imprecise_failure_probabilities,
    state_label,
)
from core.pms_group_pinching import ReliabilityParameters, compute_reliability


# ---------------------------------------------------------------------------
# MODEL INPUT: same component intervals and phases as the constrained demo.
# Structural (joint linear) constraints are deliberately omitted.
# ---------------------------------------------------------------------------
NUMBER_OF_COMPONENTS = 3

PHASES = (
    PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
    PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
)

PHASE_DURATIONS = (1.0, 1.0)

RATE_MODEL = ImpreciseRateModel.from_vectors(
    lambda_lower=(0.05, 0.1, 0.1),
    lambda_upper=(0.15, 0.2, 0.3),
    mu_lower=(0.2, 0.3, 0.4),
    mu_upper=(0.5, 0.5, 0.5),
)

# Order: phase-1 working states followed by F: {1,2,3}, {1,2}, {1,3}, F.
INITIAL_PROBABILITY_LOWER = (0.70, 0.0, 0.0, 0.0)
INITIAL_PROBABILITY_UPPER = (1.00, 0.15, 0.15, 0.0)
OUTPUT_FILE = Path(__file__).with_name(
    "demo_imprecise_ctmc_without_structural_constraints_output.txt"
)


def main() -> None:
    if len(PHASE_DURATIONS) != len(PHASES):
        raise ValueError("PHASE_DURATIONS must contain one value per phase")

    params = ReliabilityParameters(
        k=NUMBER_OF_COMPONENTS,
        phases=PHASES,
        phase_durations=PHASE_DURATIONS,
        rate_model=RATE_MODEL,
        initial_probability_lower=INITIAL_PROBABILITY_LOWER,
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
        "Imprecise CTMC reliability analysis (without structural constraints)",
        "",
        "Conditional mission reliability at the start of phase_1:",
        f"{'Initial state':>14s}  {'Lower reliability':>19s}  {'Upper reliability':>19s}",
    ]
    lines.extend(
        f"{state_label(state):>14s}  {1.0 - failure_upper:19.8f}  {1.0 - failure_lower:19.8f}"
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
