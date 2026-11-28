"""High-level Mor-AL-Fault workflow for users (not used by the locked campaigns).

Typical use with any expensive simulator::

    from paper1.workflow import ScreeningProblem, run_screening
    problem = ScreeningProblem(configurations, candidates_per_configuration=60)
    result = run_screening(problem, simulator=my_simulator, budget=72, batch=6,
                           initial_size=24, prior_models={"M0-R": m0r.evaluate_margin})

``simulator(scenario) -> float`` returns the Coulomb margin (MPa) of one
scenario; it is called only for the selected scenarios.  ``prior_models`` maps
names to cheap functions ``scenario -> margin``; the prior mean is chosen on the
initial design by leave-one-out cross-validation among the zero mean and these
candidates (Sect. 3.4 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

import numpy as np

from .acquisition import u_score
from .gmb import Configuration
from .mixed_gp import MixedGaussianProcess
from .reduced_model import Scenario
from .scenario_generator import encode_scenarios, generate_scenarios

Simulator = Callable[[Scenario], float]


@dataclass
class ScreeningProblem:
    """Candidate scenarios: a balanced conditional Halton design restricted to g0 > 0."""

    configurations: list[Configuration]
    candidates_per_configuration: int = 60
    skip: int = 0
    scenarios: list[Scenario] = field(init=False)

    def __post_init__(self) -> None:
        self.scenarios = generate_scenarios(self.configurations, self.candidates_per_configuration,
                                            skip=self.skip, minimum_initial_margin_mpa=1e-12)

    def balanced_order(self) -> list[int]:
        """Round-robin over configurations: the order used for the initial design."""
        by_cfg: dict[str, list[int]] = {c.identifier: [] for c in self.configurations}
        for i, s in enumerate(self.scenarios):
            by_cfg[s.configuration.identifier].append(i)
        width = max(len(v) for v in by_cfg.values())
        return [by_cfg[c.identifier][w] for w in range(width) for c in self.configurations
                if w < len(by_cfg[c.identifier])]


@dataclass
class ScreeningResult:
    selected: list[int]
    margins: dict[int, float]
    prior_choice: str
    loo_rmse: dict[str, float]
    predicted_margin: np.ndarray
    predicted_std: np.ndarray

    def flagged(self, threshold_mpa: float = 0.0) -> np.ndarray:
        """Indices of candidates predicted to reactivate (margin <= threshold)."""
        return np.flatnonzero(self.predicted_margin <= threshold_mpa)


def _fit(xc, xk, r, evaluations):
    return MixedGaussianProcess.fit_factor_budgeted(xc, xk, r, evaluation_budget=evaluations)


def _loo_rmse(xc, xk, y, mean, idx, evaluations):
    idx = np.asarray(idx)
    r = y - mean[idx]
    err = []
    for i in range(len(idx)):
        keep = np.delete(np.arange(len(idx)), i)
        gp = _fit(xc[idx[keep]], xk[idx[keep]], r[keep], evaluations)
        err.append(float(gp.predict(xc[idx[[i]]], xk[idx[[i]]])[0]) + mean[idx[i]] - y[i])
    return float(np.sqrt(np.mean(np.square(err))))


def run_screening(problem: ScreeningProblem, simulator: Simulator, *, budget: int, batch: int = 6,
                  initial_size: int | None = None, prior_models: Mapping[str, Callable[[Scenario], float]] | None = None,
                  likelihood_evaluations: int = 50) -> ScreeningResult:
    """Run the three-stage screening loop on a finite candidate set.

    1. simulate a configuration-balanced initial design;
    2. choose the prior mean by leave-one-out on that design;
    3. add batches chosen by Active-U on the residual until the budget is spent.
    """
    scen = problem.scenarios
    xc, xk, _ = encode_scenarios(scen, problem.configurations)
    order = problem.balanced_order()
    init = initial_size or 2 * len(problem.configurations)
    if init > budget:
        raise ValueError("initial design larger than the budget")
    means = {"zero": np.zeros(len(scen))}
    for name, f in (prior_models or {}).items():
        means[name] = np.asarray([f(s) for s in scen], dtype=float)
    selected = order[:init]
    margins = {i: float(simulator(scen[i])) for i in selected}
    y0 = np.asarray([margins[i] for i in selected])
    loo = {n: _loo_rmse(xc, xk, y0, m, selected, likelihood_evaluations) for n, m in means.items()}
    choice = min(loo, key=loo.get)
    mean = means[choice]
    available = np.ones(len(scen), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        idx = np.asarray(selected)
        y = np.asarray([margins[i] for i in selected])
        gp = _fit(xc[idx], xk[idx], y - mean[idx], likelihood_evaluations)
        cand = np.flatnonzero(available)
        mu, sd = gp.predict(xc[cand], xk[cand], return_std=True)
        score = u_score(mean[cand] + mu, sd)
        take = min(batch, budget - len(selected), len(cand))
        chosen = cand[np.lexsort((cand, score))[:take]].tolist()
        for i in chosen:
            margins[i] = float(simulator(scen[i]))
        selected.extend(chosen)
        available[chosen] = False
    idx = np.asarray(selected)
    y = np.asarray([margins[i] for i in selected])
    gp = _fit(xc[idx], xk[idx], y - mean[idx], likelihood_evaluations)
    mu, sd = gp.predict(xc, xk, return_std=True)
    return ScreeningResult(selected=selected, margins=margins, prior_choice=choice, loo_rmse=loo,
                           predicted_margin=mean + mu, predicted_std=sd)
