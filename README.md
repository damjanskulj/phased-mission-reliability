# Reliability of phased mission systems

This project implements precise and imprecise continuous-time Markov chain (CTMC) calculations for repairable phased mission systems. A mission passes through a sequence of phases, each with its own success condition. The algorithms calculate the probability that the system completes **every** phase, allowing components to fail and be repaired while the mission is operating.

For the theory, assumptions, derivations, and numerical example, see the manuscript *Reliability Analysis of Repairable Phased Mission Systems under Epistemic Uncertainty Using Imprecise Continuous-Time Markov Chains* (`Özge-Damjan_new.tex`), by Damjan Škulj and Özge Elmastaş Gültekin. Sections 3–6 develop the models and algorithms; Section 7 presents the two-phase example; Section 8 describes group-pinching sensitivity analysis. The manuscript is maintained separately from the software repository.

## Installation

Use Python 3.10 or later. From the project root, install the dependencies into your selected Python environment:

```bash
python -m pip install -r requirements_ctimc.txt
```

The demos use NumPy, SciPy, and pandas. Run the commands below from the project root so Python can find the `core` package.

## Demos

| Script | Purpose and output |
| --- | --- |
| `demo_imprecise_ctmc_without_pinching.py` | Runs the paper's two-phase, three-component example with interval rates, joint linear constraints, and an imprecise initial distribution. Writes phase-by-phase failure functions, conditional reliability bounds, and overall reliability bounds to `demo_imprecise_ctmc_without_pinching_output.txt`. |
| `demo_imprecise_ctmc_without_structural_constraints.py` | Runs the same two-phase structures and component intervals without joint linear rate constraints. Writes conditional and overall reliability bounds to `demo_imprecise_ctmc_without_structural_constraints_output.txt`. |
| `demo_imprecise_ctmc_with_pinching.py` | Runs group-pinching sensitivity analysis for the two-phase example. Writes the baseline, pinched scenarios, relative imprecision reductions, and group ranking to `demo_imprecise_ctmc_with_pinching_output.txt`. |
| `demo_precise_ctmc_scenarios.py` | Computes three feasible, fixed-rate scenarios for the two-phase example using matrix exponentials. Prints the results and writes `demo_precise_ctmc_scenarios_output.txt`. It also checks reduced-state propagation against the full configuration space. |
| `demo_imprecise_ctmc.py` | A configurable group-pinching example that currently defines **three** phases and different rate and initial probability bounds. It prints results to the terminal. |

For example:

```bash
python demo_imprecise_ctmc_without_pinching.py
python demo_imprecise_ctmc_without_structural_constraints.py
python demo_imprecise_ctmc_with_pinching.py
python demo_precise_ctmc_scenarios.py
python demo_imprecise_ctmc.py
```

Scripts that write output files overwrite the corresponding files in the project root. In the two-phase constrained example, the supplied output reports an overall reliability interval of approximately `[0.716825, 0.906567]`; the version without joint constraints reports approximately `[0.671796, 0.922194]`. These are numerical results for the supplied inputs and solver settings.

The precise scenarios use one feasible vector of rates throughout both phases and report reliability conditional on each starting configuration. The directional choices minimize or maximize sums of rates subject to the constraints. They are representative scenarios, not necessarily the extrema of mission reliability. The imprecise calculation instead uses separately specified generator rows, so reusing a rate interval across states does not enforce one common rate value across those states or over time.

## Model inputs

Edit the `MODEL INPUT` section of a demo to define a different mission:

- `NUMBER_OF_COMPONENTS`: components are numbered from 1 to this value.
- `PHASES`: each `PhaseStructure` contains path sets. A phase works when all components in at least one path set work. For example, `({1, 2}, {1, 3})` means component 1 and either component 2 or component 3 must work.
- `PHASE_DURATIONS`: one duration per phase, in the same order. Rates and durations must use consistent time units.
- `RATE_MODEL`: lower and upper failure rates (`lambda`) and repair rates (`mu`), with optional `LinearRateConstraint` objects. The supplied constrained example uses `0.23 <= lambda_1 + lambda_2 <= 0.25` and `1.1 <= mu_1 + 2*mu_2 <= 1.5`.
- `INITIAL_PROBABILITY_LOWER` and `INITIAL_PROBABILITY_UPPER`: bounds for each phase-1 working state followed by the absorbing failure state `F`. For the two-phase example the order is `111`, `110`, `101`, `F`, where `1` means the component is working. If the phase structure changes, update both vectors to match the new state order. In code, `initial_probability_states(params)` returns that order. When both bounds are omitted from `ReliabilityParameters`, all components are assumed working initially.

Initial probability bounds must admit a distribution that sums to one. The rate intervals and linear constraints must also be jointly feasible. Use distinct phase names: phase matrices are indexed by name.

## How the calculation works

1. For each phase, enumerate component configurations, retain the working configurations, and merge phase-failed configurations into the absorbing state `F`. One-component failure and repair transitions determine the generator rows; rates leading to `F` are added together.
2. Start with the indicator of `F` at the end of the final phase and propagate failure probabilities backwards. At each phase boundary, transfer values to the preceding phase, treating configurations that fail the next phase as mission failures. Once the mission has failed, it stays failed.
3. For imprecise rates, construct row-wise constraints and use the normal-cone CTIMC solver to calculate lower and upper failure probabilities. Convert these to reliability bounds: lower reliability is `1 - upper failure probability`, and upper reliability is `1 - lower failure probability`.
4. When initial probabilities are imprecise, optimize the statewise reliability bounds over all initial distributions satisfying the supplied bounds. The `error_tolerance` in `ReliabilityParameters` defaults to `1e-4` per transition-operator evaluation; solver-reported errors and operation counts appear in the detailed no-pinching output.

The constraint conversion used by the imprecise solver includes a joint component-rate constraint in a row only when it can be expressed exactly in terms of that row's aggregated transition rates. Constraints involving inactive events or rates that cannot be distinguished after aggregation are skipped for that row. Check this representation when adapting the model: the supplied component-level constraints are not automatically an exact projection for every new phase and rate constraint.

## Group pinching

`run_group_pinching` compares the baseline reliability interval with intervals obtained by fixing one uncertainty group: all failure rates, all repair rates, or the initial distribution. The rate-group `lower` and `upper` choices minimize and maximize the sum of the selected rates under the individual bounds and joint constraints; the `midpoint` choice finds a feasible vector closest in L1 distance to the selected interval midpoints. The initial-distribution pinch uses a feasible normalized midpoint, or a feasible distribution found by linear programming if necessary.

For a baseline interval of width `W` and a pinched interval of width `W_pinched`, the reported relative imprecision reduction is `RIR = 1 - W_pinched / W`. A larger value indicates a greater reduction for that particular pinch. The report also gives the interval midpoint and its shift from the baseline, plus favourable and adverse combined rate scenarios. The group summary ranks midpoint RIR values; when `W` is zero, RIR is undefined.

## Code map

- `core/pms_imprecise_ctmc.py`: phase structures, rate models, aggregated generators, and backward propagation of imprecise failure bounds.
- `core/pms_group_pinching.py`: reliability calculation, initial-distribution optimization, and group-pinching analysis.
- `core/pms_ctmc.py`: precise phase generators and backward failure-probability propagation.
- `core/ctimc.py`: normal-cone algorithm for imprecise continuous-time Markov chains.
- `core/functionals.py` and `algorithms/upper_expectation.py`: functional representations and linear-programming upper expectation and operator utilities.
