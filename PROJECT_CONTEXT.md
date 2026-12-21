# Ozge project handover

**Project.** *Reliability Analysis of Repairable Phased Mission Systems under Epistemic Uncertainty Using Imprecise Continuous-Time Markov Chains*, by Damjan Škulj and Özge Elmastaş Gültekin. The aim is to bound the probability of completing every phase of a repairable phased mission system (PMS) and to identify which additional information could most narrow those bounds. The chats and code use both ICTMC and CTIMC for an imprecise continuous-time Markov chain. The inspected manuscript uses CTIMC.

**Status on 1 December 2026.** The manuscript revision and Python code are in a separate working tree. This Codex folder is a handover location. The project chats document the modelling and editorial decisions. Local inspection established that the core group-pinching workflow is implemented, and the checks below reproduced the supplied example. The current Overleaf main-document setting, submission status, and a fresh LaTeX build remain unverified.

## Where to resume

| Location | Role |
|---|---|
| `C:\local_work\python\pms` | Python repository, inspected at commit `6427e11`. Start with `README.md` and the two-phase demos. `requirements_ctimc.txt` lists NumPy, SciPy and pandas. The README specifies Python 3.10 or later. |
| `C:\local_work\python\pms\paper\overleaf\Ozge-Damjan\Ozge-Damjan_review1.tex` | Substantive review revision inspected for this handover, with the related-work discussion, numerical example and sensitivity tables. The repository README points to the earlier `Özge-Damjan_new.tex`. The local `main.tex` contains placeholder text. |
| `C:\local_work\python\pms\paper\overleaf\Ozge-Damjan` | Local Overleaf replica. The revision uses `reliability1.bib` and `references_all.bib`. An existing review PDF is under `build`. |

The Overleaf chat records two Windows build symptoms, a garbled `Ö` in an auxiliary filename and an auxiliary-file write error that persisted with an ASCII name. The ASCII replica path and existing build artifacts were confirmed. If compilation fails again, check the selected root file, working directory and writable output directory. Confirm the replica's sync settings before renaming files or adding Python outputs to it.

## Manuscript decisions from the chats

- Lead the abstract and introduction with **whole-mission backward propagation across phase boundaries**, including changing success criteria, an explicit phase-boundary map, and preservation of prior mission failure. Present the precise CTMC formulation first and then extend it to lower and upper operators.
- Emphasize polyhedral information on rates and the incorporation of an imprecise initial distribution into the same calculation. Position the paper as a reliability-engineering contribution that combines and applies existing ICTMC theory and numerical methods. The example and group pinching show the practical implications of the reliability bounds.
- The inspected revision proceeds from PMS and related work to the precise model, ICTMC theory and computation, the imprecise PMS recursion, rate representation, the two-phase example, sensitivity, and discussion. Keep the general rate-construction section free of example-specific values. The general computational subsection can explain the operators and numerical methods once. For the two-column mission diagram, the earlier edit proposed `figure*` with the label after the caption.
- Compare models by the quantity they estimate and the assumptions they impose on rates. Troffaes et al. allow admissible rates to vary and study power-network failure metrics. Akrouche et al. study steady-state availability with fixed but unknown rates. Krpelík et al. emphasize robust Bayesian rate inference and lumping. A comparison of numerical bounds requires aligned events, horizons, feasible sets and time-coupling assumptions.
- Call pinching **sensitivity to epistemic imprecision** or **uncertainty-contribution analysis**. The baseline interval comes from uncertainty propagation. The pinched intervals answer how much that interval would contract if a specified source were resolved. Keep claims about the numerical ranking tied to the tested scenarios.

## Mathematical model

Let phase $i$ have duration $\tau_i=t_i-t_{i-1}$, a phase-specific success criterion and a generator $Q_i$ or admissible set $\mathcal Q_i$. In the binary model each allowed component failure or repair contributes an off-diagonal rate. Off-diagonal rates are nonnegative and each diagonal entry is the negative sum of its row's off-diagonal entries. Components can fail and recover while the phase still meets its success criterion. The first loss of a phase's required function ends the mission, so mission-failed configurations are absorbing. The implementation merges them into $F$ and adds the rates of all transitions to that state.

Rate information consists of intervals and linear inequalities, with equalities expressible as paired inequalities. Write a generic outgoing-rate polytope as $\{x\ge0:Ax\le b,\ Cx=d\}$. Separately specified rows permit any admissible row from each state to be combined into a generator. For a state function $f$,

$$
[\underline Q_i f](s)=\min_{q_s\in\mathcal Q_{i,s}}q_s f,
\qquad \frac{d f_t}{dt}=\underline Q_i f_t,\qquad f_0=f.
$$

The solution gives $\underline T_{i,t}f$, with $\overline T_{i,t}f=-\underline T_{i,t}(-f)$. For a precise $Q_i$, use $T_{i,t}f=e^{tQ_i}f$. The ICTMC allows admissible instantaneous rates to vary within a phase. A single physical rate shared across states, phases or times would impose additional coupling. Reusing the same interval across those settings does not impose that coupling.

For the backward recursion, write $T^\pm$ and $h^\pm$ for the lower and upper versions, and let $\Phi_i$ pull the downstream function back through the phase boundary. In a full-state formulation one can write

$$
h_p^\pm=T^\pm_{p,\tau_p}\mathbb I_{F_p},
\qquad h_i^\pm=T^\pm_{i,\tau_i}
  \big(\mathbb I_{F_i}\vee\Phi_i h_{i+1}^\pm\big).
$$

In the reduced implementation the boundary function takes value 1 for an already-failed configuration and for any configuration failing the next phase. Otherwise it takes the downstream value for the same configuration. This preserves first failure even when a configuration that failed an earlier phase would meet a later phase's success criterion. State labels must be mapped explicitly when reduced spaces differ. Justify the nested bounds using the phasewise compatibility and concatenation assumptions of the model. Single-time operator bounds alone do not specify arbitrary multi-time joint laws. Here the absorbing state records the relevant history.

The initial credal set $\mathcal P_0$ contains nonnegative probability vectors summing to one and satisfying the initial bounds. Obtain $\underline P(F)=\min_{p\in\mathcal P_0}p^\top\underline h_1$ and $\overline P(F)=\max_{p\in\mathcal P_0}p^\top\overline h_1$. Complement in reverse order, $\underline R=1-\overline P(F)$ and $\overline R=1-\underline P(F)$. State the independence of initial and dynamics specifications where this separate optimization is used.

## Python architecture and verified behavior

| File | Role |
|---|---|
| `core/pms_ctmc.py` | Precise generators, matrix exponentials, phase-boundary transfer and backward mission-failure propagation. |
| `core/pms_imprecise_ctmc.py` | `PhaseStructure`, `Interval`, `LinearRateConstraint` and `ImpreciseRateModel`, aggregated row construction, operator conversion and backward failure bounds. The pinching entry point passes one rate model across the phases, while phase structures and durations can differ. The manuscript's fully phase-indexed rate specification is broader than this interface. |
| `core/ctimc.py`, `core/functionals.py`, `algorithms/upper_expectation.py` | Normal-cone solver, functional representations and linear optimization utilities. Škulj's method uses a matrix exponential while an optimizing generator stays valid and controls the error when propagating farther. Erreygers–De Bock provide uniform and adaptive time-discretization methods with error guarantees. A proposed relation between degradation ordering and longer time in one normal cone remains a heuristic. |
| `core/pms_group_pinching.py` | `ReliabilityParameters`, `compute_reliability`, `initial_probability_states`, scenario construction and `run_group_pinching`. The reliability routine optimizes over the initial credal set with linear programming. Omitted initial bounds mean all working initially. The sensitivity runner returns detailed and grouped pandas tables. |

Run demos from the Python repository root. The following four demos were rerun with their output redirected to memory, and each reproduced its saved text exactly. A normal run overwrites the corresponding text report.

- `demo_imprecise_ctmc_without_pinching.py` and `demo_imprecise_ctmc_without_structural_constraints.py` reproduce the constrained and interval-only models.
- `demo_imprecise_ctmc_with_pinching.py` reproduces the baseline, group pinches, and combined scenarios.
- `demo_precise_ctmc_scenarios.py` reproduces fixed-rate examples and checks full versus reduced state spaces.

All five tests in `python -B -m unittest tests.test_phase_propagation` passed, including the comparison to an independent backward ODE and boundary checks. These checks cover the supplied example and targeted phase-propagation tests. The three-phase exploratory `demo_imprecise_ctmc.py`, other test scripts and a fresh manuscript build are still unverified.

## Sensitivity and group pinching

Classical variance-based indices require a probability law for the uncertain inputs. Hall and Schöbi–Sudret show how to extend such indices when the model supplies a set of input laws. Here the uncertainty model instead supplies admissible dynamics without a probability law over the rates or their trajectories. Group pinching adapts Ferson and Tucker's probability-bounding idea to this setting without assigning such a law.

1. Compute the baseline interval with width $W_0=\overline R_0-\underline R_0$ and midpoint $M_0=(\underline R_0+\overline R_0)/2$.
2. Fix one group at a time: all failure rates, all repair rates, or the phase-1 initial distribution. Retain the other input bounds and applicable constraints. A precise rate is represented by a degenerate interval. The implemented lower and upper representatives minimize and maximize the sum of the selected rates subject to feasibility. The midpoint representative minimizes the L1 distance to their interval midpoints. These rules can choose one of several equally good representatives.
3. For the initial distribution, use a normalized componentwise midpoint if it is feasible, with a linear-programming fallback that finds a feasible vector. Check the original bounds, normalization and state order. The example uses $(0.85,0.075,0.075,0)$ in the order $(111,110,101,F)$.
4. Recompute the interval for each pinch and report $\mathrm{RIR}_g(z)=1-W_g(z)/W_0$ when $W_0>0$. The exact zero-width case is undefined and the code stores `NaN`. A value of zero means no contraction for that pinch, and one means the interval contracts to a point. RIRs are nonadditive. Report $M_g(z)-M_0$ as a descriptive shift in interval location. The midpoint is a summary of two bounds.
5. The group summary gives midpoint RIR and the minimum and maximum across the successful sampled pinches. For rates these are three representatives. For the initial group only one representative is used. A full admissible range would require the infimum and supremum over all feasible pinch vectors. The current summaries support claims about the reported samples.
6. Combined favourable and adverse choices use low failure with high repair, and high failure with low repair, respectively, via a joint directional objective. In the pinching report both retain the imprecise initial distribution and leave RIR blank. The precise CTMC scenarios are a separate comparison using a fixed feasible vector of rates. Neither directional objective directly optimizes mission reliability.

The verified two-phase example has three components and phase durations $(1,1)$. Phase 1 requires $\{1,2\}$ or $\{1,3\}$, and phase 2 requires $\{3\}$ or $\{1,2\}$. The joint rate constraints are $0.23\le\lambda_1+\lambda_2\le0.25$ and $1.1\le\mu_1+2\mu_2\le1.5$. The constrained baseline was $[0.716825,0.906567]$ (width $0.189742$), compared with $[0.671796,0.922194]$ for the interval-only run. The review draft's group results match the reproduced output.

| Group | Midpoint RIR | Observed RIR range |
|---|---:|---:|
| Failure rates | 0.733139 | 0.668983–0.763847 |
| Initial distribution | 0.224489 | One representative |
| Repair rates | 0.039413 | 0.037249–0.059361 |

## Implementation cautions and next steps

1. **Check the row projection.** The current builder keeps joint component-rate constraints it can express directly in aggregated row coordinates. It can skip constraints involving inactive events or events merged into the same target. Some skipped constraints still induce restrictions on an active rate or on the sum flowing to $F$. For new constraints, compare the emitted row bounds with an LP in the original component-rate variables, or retain those variables within the row optimization. Audit how the manuscript describes the represented set.
2. **Check nesting and numerical precision.** A genuine feasible subset gives a nested exact reliability interval and an RIR in $[0,1]$ for positive baseline width. Check endpoints with a tolerance commensurate with the propagation error before interpreting small width changes or negative RIR. The default `1e-4` is passed to the transition-operator calculations. The total mission error and the precision warranted in an RIR table need a separate check, particularly near zero baseline width.
3. **Cover scenario failure paths and ties.** Feasibility is checked and the runner can record status and warnings, but scenarios are constructed before the per-scenario error handler. An exception there can abort the table. For extensions, log the actual selected vectors, make tie handling reproducible if it affects the results, and exercise infeasible and degenerate inputs. Preserve the baseline inputs for each individual scenario.
4. **Finish the revision check.** Confirm the active manuscript root with the coauthors, build the revision from source, verify references and the two-column figure, and synchronize the manuscript's tables and method descriptions with the reproduced demo. Where the draft discusses the initial-state effect, identify the precise initial distribution used in the comparison.
5. **Open research.** Earlier chats discussed broader feasible pinch sampling, group interactions, phase-duration perturbations, and partial rather than complete pinching. Follow-up directions include shared-rate coupling, common-cause shocks linked to imprecise Marshall copulas, multistate degradation and robust maintenance decisions. These were research proposals outside the verified workflow.

## References and discussion trail

- Krak, De Bock and Siebes (2017), *Imprecise continuous-time Markov chains*. Process classes, separately specified rows and transition operators. [Journal article](https://doi.org/10.1016/j.ijar.2017.06.012)
- Škulj (2023), *Application of normal cones to the computation of solutions of the nonlinear Kolmogorov backward equation*. [Journal article](https://doi.org/10.1016/j.ijar.2023.03.005)
- Erreygers and De Bock (2017), *Imprecise Continuous-Time Markov Chains: Efficient Computational Methods with Guaranteed Error Bounds*. [Proceedings paper](https://proceedings.mlr.press/v62/erreygers17a.html)
- Troffaes, Gledhill, Škulj and Blake (2015), imprecise CTMC reliability in power networks. Akrouche et al. (2022), imprecise multi-state system availability. Yılmaz and Elmastaş Gültekin (2023), repairable multistate PMS using a state-based Markov approach. [Troffaes et al.](https://isipta15.sipta.org/data/paper/18.pdf) · [Akrouche et al.](https://doi.org/10.3390/math10010150) · [Yılmaz and Elmastaş Gültekin](https://doi.org/10.1108/EC-09-2022-0583)
- Sobol’ (2001) and Saltelli et al., *Global Sensitivity Analysis: The Primer*, give the classical variance-based context. Hall (2006) and Schöbi and Sudret (2019) develop sensitivity indices with imprecise input distributions. [Sobol’](https://doi.org/10.1016/S0378-4754(00)00270-6) · [Saltelli et al.](https://doi.org/10.1002/9780470725184) · [Hall](https://www.sciencedirect.com/science/article/pii/S0951832005002541) · [Schöbi and Sudret](https://doi.org/10.1016/j.ress.2018.11.021)
- Ferson and Tucker (2006), *Sensitivity analysis using probability bounding*, is the source of the pinching principle. The review draft also cites Feng (2018), Liang et al. (2020) and Lye et al. (2022) as related applications. [Ferson and Tucker](https://doi.org/10.1016/j.ress.2005.11.052) · [Feng](https://doi.org/10.5120/ijca2018915892) · [Liang et al.](https://doi.org/10.17531/ein.2020.3.14) · [Lye et al.](https://doi.org/10.1016/j.ymssp.2021.108522)
- Earlier discussions cover manuscript organization, numerical methods, sensitivity wording and novelty positioning. [Paper Structure Review](chatgpt-conversation://6a3fe52f-8854-83ed-8a4b-674d8e6169f2) · [Computational Approaches ICTMC](chatgpt-conversation://6a427f05-2994-83eb-9582-078c7a46b4e6) · [Branch · Branch · Branch · Paper Structure Review](chatgpt-conversation://6a7c3c9b-a950-83eb-a95e-a882f78dcff9) · [Evaluate Paper Novelty](chatgpt-conversation://6a97217b-1720-83eb-98d0-36782068262b)