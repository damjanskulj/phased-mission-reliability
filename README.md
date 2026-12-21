# Reliability of repairable phased-mission systems

This repository implements precise and imprecise continuous-time Markov chain (CTMC) models for repairable phased-mission systems. It accompanies *Reliability Analysis of Repairable Phased Mission Systems under Epistemic Uncertainty Using Imprecise Continuous-Time Markov Chains* by Damjan Škulj and Özge Elmastaş Gültekin. The scripts below reproduce the two-phase, three-component example in Section 7 and the group-pinching sensitivity analysis in Section 8.

## Reproduce the paper

### Get the software and install dependencies

Use Python 3.10 or later. Clone the [GitHub repository](https://github.com/damjanskulj/phased-mission-reliability) and check out the software commit cited in the paper. You can also download the [source archive for that commit](https://github.com/damjanskulj/phased-mission-reliability/archive/f8afaffcb2ae249a9d98bde0bb9996141a1a7029.zip), extract it, and run the installation command from the extracted directory.

```bash
git clone https://github.com/damjanskulj/phased-mission-reliability.git
cd phased-mission-reliability
git checkout f8afaffcb2ae249a9d98bde0bb9996141a1a7029
python -m pip install -r requirements_ctimc.txt
```

The scripts were verified with Python 3.14.9, NumPy 2.3.5, SciPy 1.18.1, and pandas 2.3.3.

### Run the numerical examples

Run the following commands independently from the repository root.

```bash
python demo_imprecise_ctmc_without_pinching.py
python demo_imprecise_ctmc_without_structural_constraints.py
python demo_precise_ctmc_scenarios.py
python demo_imprecise_ctmc_reversed_phases.py
python demo_imprecise_ctmc_with_pinching.py
```

| Paper result | Script | Expected output |
| --- | --- | --- |
| Phasewise failure bounds, conditional reliability, and overall reliability with an imprecise initial distribution (§§7.4–7.5) | `demo_imprecise_ctmc_without_pinching.py` | Overall interval `[0.71682495, 0.90656675]` |
| Comparison with the joint rate constraints removed (§7.5) | `demo_imprecise_ctmc_without_structural_constraints.py` | Overall interval `[0.67179643, 0.92219363]` |
| Three feasible fixed-rate scenarios (§7.6) | `demo_precise_ctmc_scenarios.py` | Selected rate vectors and conditional reliability for starting states `111`, `110`, and `101` |
| Full versus reduced state spaces for both phase orders (§7.7) | `demo_imprecise_ctmc_reversed_phases.py` | Phasewise maximum absolute discrepancies and conditional reliability bounds. The largest discrepancy in the verification run was about `2.1e-14`. |
| Group-pinching sensitivity analysis (§8.2) | `demo_imprecise_ctmc_with_pinching.py` | Baseline and pinched intervals, relative imprecision reductions, and ranking of the uncertainty groups |

The reversed-phase comparison prints its results to the terminal. The other four scripts write or overwrite the corresponding `*_output.txt` files in the repository root.

### Inspect the constraints used for each source row

The baseline script specifies both phase structures, the component-rate intervals, and the joint bounds on `lambda_1 + lambda_2` and `mu_1 + 2*mu_2`. The phase generator construction in `core/pms_imprecise_ctmc.py` maps each single-component event to a destination and sums the rates of events that enter the absorbing failure state `F`. Absent transitions have zero rate, all outgoing rates from `F` are zero, and each generator diagonal is the negative sum of its row's off-diagonal entries.

The conversion retains a joint constraint in a source row when its terms are all active and each affected destination aggregates only terms with the same coefficient. For example, when `lambda_1` and `lambda_2` are the only rates entering `F`, their sum is exactly `q(source, F)`. The joint bound `0.23 <= lambda_1 + lambda_2 <= 0.25` then applies directly to that entry. This conversion uses only joint constraints that can be represented exactly in the aggregated rates. A different mission or constraint set may require additional projection calculations.

Save the following code as `print_row_constraints.py` in the repository root and run `python print_row_constraints.py` to print the complete list for both phases. Each line prints the coefficients of a functional in the displayed state order and the corresponding upper bound on its product with the generator row. Lower bounds appear with the functional and bound negated. `center=False` displays the uncentred functionals, which impose the same inequalities because generator rows sum to zero.

```python
from math import isfinite

from core.pms_imprecise_ctmc import (
    build_imprecise_phase_q_matrix,
    imprecise_q_to_upper_bounded_functionals,
)
from demo_imprecise_ctmc_without_pinching import (
    NUMBER_OF_COMPONENTS, PHASES, RATE_MODEL, binary_state_label,
)

for phase in PHASES:
    matrix = build_imprecise_phase_q_matrix(phase, NUMBER_OF_COMPONENTS, RATE_MODEL)
    functionals, bounds = imprecise_q_to_upper_bounded_functionals(
        matrix, RATE_MODEL, center=False,
    )
    labels = [binary_state_label(state, NUMBER_OF_COMPONENTS) for state in matrix.states]
    print(f"\n{phase.name} (state order {', '.join(labels)})")
    for label, row_bounds in zip(labels, bounds, strict=True):
        print(f"Source {label}")
        for functional, bound in zip(functionals, row_bounds, strict=True):
            if isfinite(bound):
                print(f"  q @ {functional.tolist()} <= {bound:g}")
```

### Solver settings and additional checks

- Both phases have duration `1.0`. The imprecise calculations propagate the terminal failure function backwards with the normal-cone algorithm in `core/ctimc.py`. They use a requested absolute tolerance of `1e-4` per transition-operator evaluation. The reversed-phase comparison uses `1e-8`. The baseline output records solver-reported local errors and step counts.
- The implementation uses SciPy's `linprog` with HiGHS for linear optimization, including the initial credal-set calculation and the selection of feasible rate vectors. The precise CTMC scenarios propagate with matrix exponentials.
- To repeat the tolerance check in §7.5, add `error_tolerance=1e-6` to the `ReliabilityParameters(...)` call in `demo_imprecise_ctmc_without_pinching.py` and rerun it. Repeat with `error_tolerance=1e-8`. The endpoints agree to seven decimal places across the three settings. Each rerun overwrites the baseline report.
- The failure and repair pinches minimize or maximize the sum of rates in the selected group, or minimize the sum of absolute deviations from the componentwise midpoints. HiGHS supplies the representative when optima are tied. The paper lists the representatives used for the reported intervals. For the two alternative failure-rate pinches in §8.2, set both `lambda_lower` and `lambda_upper` in the baseline script to `(0.13, 0.10, 0.10)` for one run and to `(0.15, 0.10, 0.30)` for another. Use the original baseline inputs for each experiment other than the two edited vectors. If `W` is the original interval width and `W_pinched` is the new width, compute `1 - W_pinched / W`. The results are approximately `0.809` and `0.718`, respectively.

## Adapt the model

The demo inputs specify `NUMBER_OF_COMPONENTS`, `PHASES`, `PHASE_DURATIONS`, `RATE_MODEL`, and the lower and upper initial-probability vectors. Each phase works when all components in at least one of its path sets work. Use distinct phase names and consistent time units for rates and durations. For the paper's example, the initial-state bounds follow the order `111`, `110`, `101`, `F`. If you change the mission structure, use `initial_probability_states(params)` to obtain the new order. The bounds must admit a distribution that sums to one. Omitting both vectors starts the system with all components working.

## Code map

| File | Role |
| --- | --- |
| `core/pms_imprecise_ctmc.py` | Phase models, aggregated generators, row constraints, and backward propagation of imprecise failure bounds |
| `core/pms_group_pinching.py` | Mission reliability, initial-distribution optimization, and group-pinching analysis |
| `core/ctimc.py` | Normal-cone algorithm for imprecise continuous-time Markov chains |
| `core/functionals.py` and `algorithms/upper_expectation.py` | Functional representations and linear optimization utilities |
