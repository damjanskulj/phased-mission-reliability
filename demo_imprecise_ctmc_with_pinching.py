"""Run group-pinching analysis for an imprecise phased-mission CTMC.

Results are written to ``demo_imprecise_ctmc_with_pinching_output.txt`` in
the project root.  Edit only the MODEL INPUT section to use another system.
"""

from pathlib import Path

import numpy as np

from core.pms_imprecise_ctmc import (
    ImpreciseRateModel,
    Interval,
    LinearRateConstraint,
    PhaseStructure,
    state_label,
)
from core.pms_group_pinching import (
    ReliabilityParameters,
    initial_probability_states,
    midpoint_initial_distribution,
    run_group_pinching,
)


# ---------------------------------------------------------------------------
# MODEL INPUT: change phases, durations, and rate bounds here.
# ---------------------------------------------------------------------------
NUMBER_OF_COMPONENTS = 3

PHASES = (
    PhaseStructure("phase_1", (frozenset({1, 2}), frozenset({1, 3}))),
    PhaseStructure("phase_2", (frozenset({3}), frozenset({1, 2}))),
)

PHASE_DURATIONS = (1.0, 1.0)

# Intervals and joint constraints from the paper's Section 5 example.
RATE_MODEL = ImpreciseRateModel.from_vectors(
    lambda_lower=(0.05, 0.1, 0.1), lambda_upper=(0.15, 0.2, 0.3),
    mu_lower=(0.2, 0.3, 0.4), mu_upper=(0.5, 0.5, 0.5),
    linear_constraints=(
        LinearRateConstraint({("failure", 1): 1.0, ("failure", 2): 1.0}, Interval(0.23, 0.25)),
        LinearRateConstraint({("repair", 1): 1.0, ("repair", 2): 2.0}, Interval(1.1, 1.5)),
    ),
)

# Order: phase-1 working states followed by F: {1,2,3}, {1,2}, {1,3}, F.
# Bounds match the initial credal set in equation (\ref{eq:example-initial-credal-set}).
INITIAL_PROBABILITY_LOWER = (0.70, 0.0, 0.0, 0.0)
INITIAL_PROBABILITY_UPPER = (1.00, 0.15, 0.15, 0.0)
OUTPUT_FILE = Path(__file__).with_name("demo_imprecise_ctmc_with_pinching_output.txt")


def main() -> None:
    if len(PHASE_DURATIONS) != len(PHASES):
        raise ValueError("PHASE_DURATIONS must contain one value per phase")

    params = ReliabilityParameters(
        k=NUMBER_OF_COMPONENTS, phases=PHASES, phase_durations=PHASE_DURATIONS,
        rate_model=RATE_MODEL, initial_probability_lower=INITIAL_PROBABILITY_LOWER,
        initial_probability_upper=INITIAL_PROBABILITY_UPPER,
    )
    detailed, summary = run_group_pinching(params)
    initial_midpoint = midpoint_initial_distribution(
        np.asarray(INITIAL_PROBABILITY_LOWER), np.asarray(INITIAL_PROBABILITY_UPPER),
    )
    lines = [
        "Group-pinching reliability analysis",
        detailed.to_string(index=False),
        "", "Ranked uncertainty-group summary", summary.to_string(index=False),
        "", "Initial-distribution midpoint used for the initial pinch:",
    ]
    lines.extend(
        f"{state_label(state):>8s}: {probability:.8f}"
        for state, probability in zip(initial_probability_states(params), initial_midpoint)
    )
    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Results written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
