"""Run an imprecise phased-mission CTMC calculation.

Edit only the MODEL INPUT section to use another system. Components are
numbered 1 through ``NUMBER_OF_COMPONENTS``; each path set lists the
components that must work for the corresponding phase to work.

Run from the project root with ``python demo_imprecise_ctmc.py``.
"""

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
    PhaseStructure("phase_3", (frozenset({1, 2, 3}),)),
)

PHASE_DURATIONS = (1.0, 1.0, 1.0)

RATE_MODEL = ImpreciseRateModel.from_vectors(
    lambda_lower=(0.1, 0.1, 0.1),
    lambda_upper=(0.3, 0.2, 0.3),
    mu_lower=(0.2, 0.3, 0.2),
    mu_upper=(0.5, 0.5, 0.5),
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

# The order is phase 1 working states followed by F. For the structures above:
# {1,2,3}, {1,2}, {1,3}, F. Change these bounds together with PHASES.
INITIAL_PROBABILITY_LOWER = (0.8, 0.0, 0.0, 0.0)
INITIAL_PROBABILITY_UPPER = (1.0, 0.1, 0.1, 0)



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
    detailed, summary = run_group_pinching(params)

    print("\nGroup-pinching reliability analysis")
    print(detailed.to_string(index=False))
    print("\nRanked uncertainty-group summary")
    print(summary.to_string(index=False))

    initial_midpoint = midpoint_initial_distribution(
        np.asarray(INITIAL_PROBABILITY_LOWER),
        np.asarray(INITIAL_PROBABILITY_UPPER),
    )
    print("\nInitial-distribution midpoint used for the initial pinch:")
    for state, probability in zip(initial_probability_states(params), initial_midpoint):
        print(f"{state_label(state):>8s}: {probability:.8f}")


if __name__ == "__main__":
    main()
