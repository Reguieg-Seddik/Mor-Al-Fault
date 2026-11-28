# User guide

## 1. What the workflow answers

The workflow answers one question: which candidate injection scenarios, across a set of discrete geological interpretations, lead to quasi-static reactivation of a known fault? Reactivation means that the Coulomb margin reaches zero or less.

The answer is a screen: a list of flagged scenarios to pass to detailed analysis.

Outside its scope:
- failure probabilities;
- post-slip behaviour or seismic magnitude;
- site certification.

## 2. Inputs

| Input | Meaning |
|---|---|
| Configurations | One `Configuration(architecture, well_fault_relation, continuity, regime)` per discrete alternative. `enumerate_configurations()` gives the 54 alternatives of the paper; `configs/gmb.yaml` can be edited, or `fixed_states=` can restrict it. **Rule:** keep a factor level only if it changes a mechanism entering the margin (pressure transfer, geometry, stress path, parameter ranges). |
| Continuous ranges | `scenario_generator.conditional_ranges`: dip, friction, cohesion, reservoir and fault permeability, initial pressure, stress ratio, well–fault distance and injection overpressure *q* (MPa). The ranges depend on the configuration. |
| Simulator | `simulator(scenario) -> float`. Returns the minimum Coulomb margin (MPa) over the fault and the time horizon. It is expensive and is called only for the selected scenarios. |
| Reduced models (optional) | Cheap `scenario -> margin` functions. They are candidate prior means; the workflow keeps one only if its LOO error on the initial design is lower than that of a zero-mean GP. |

**Injection variable.** *q* is the overpressure imposed at the injector (pressure-controlled injection, *p*₀ + *q* reached after a one-year ramp). For rate-controlled operations, convert the rate to an equivalent wellbore overpressure, for example with the Theis solution for the reservoir transmissivity and storage, or let `q` be the rate and adapt your simulator.

## 3. Options of `run_screening`

| Option | Default | Advice |
|---|---|---|
| `budget` | – | Total number of simulator calls |
| `initial_size` | 2 per configuration | Configuration-balanced Halton design; it is also used for the LOO choice of the prior |
| `batch` | 6 | Runs added per iteration (parallel simulator calls) |
| `likelihood_evaluations` | 50 | GP hyperparameter search allowance; below 25 the GP is under-fitted |
| `ScreeningProblem.candidates_per_configuration` | 60 | Size of the finite candidate pool |

## 4. Outputs

- `result.selected`: indices of the simulated scenarios, in order.
- `result.margins`: the simulated margins.
- `result.prior_choice` and `result.loo_rmse`: the prior mean that was kept, and why.
- `result.predicted_margin` and `result.predicted_std`: the GP prediction for every candidate.
- `result.flagged(t)`: candidates with predicted margin ≤ *t*. On the OpenGeoSys data of the paper, *t* = 0.5 MPa raised the recall of the recalibrated model from 0.89 to 0.98, at the cost of flagging 6.6 % instead of 3.8 % of the scenarios.

## 5. When to use which stage

| Situation | Recommendation |
|---|---|
| A reduced model exists and a few coupled runs are affordable | Run sentinels per factor level, diagnose, recalibrate, then use it as prior |
| The reduced model is uncertain | Pass it in `prior_models`; the LOO rule rejects it if it does not help |
| No trustworthy reduced model | Zero mean with Active-*U* (the largest gains over QMC/random) |
| Cheap simulator | Evaluate all candidates; no active learning needed |

## 6. Limitations

- **Coupled tests.** These cover single-planar faults in 2D plane strain, open reservoirs and closed compartments, at a two-year horizon.
- **Failure metric.** The metric (minimum of the 100 m patch-averaged margin) is a modelling choice. Element-level minima give more reactivations.
- **Kernel choice.** The per-factor GP and LVGP perform alike once both are tuned; LVGP (`latent_gp.py`) can be swapped in.
