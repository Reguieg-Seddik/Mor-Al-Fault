import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.gmb import enumerate_configurations
from paper1.reduced_model import ReducedFaultModel
from paper1.workflow import ScreeningProblem, run_screening


def test_workflow_uses_budget_and_picks_exact_prior():
    configs = enumerate_configurations(fixed_states={"structural_continuity": "single_planar",
                                                     "stress_regime": "reverse"})
    problem = ScreeningProblem(configs, candidates_per_configuration=8)
    model = ReducedFaultModel()
    calls = []

    def sim(s):
        calls.append(s)
        return model.evaluate(s).margin_mpa

    res = run_screening(problem, sim, budget=24, batch=4, initial_size=12,
                        prior_models={"exact": lambda s: model.evaluate(s).margin_mpa}, likelihood_evaluations=10)
    assert len(calls) == 24 == len(set(res.selected))
    assert res.prior_choice == "exact"
    assert np.all(np.isfinite(res.predicted_margin))
