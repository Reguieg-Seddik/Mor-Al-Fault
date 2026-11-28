"""Tutorial 2: connect your own simulator and reduced model.

The workflow only needs two callables:
  simulator(scenario) -> Coulomb margin in MPa (expensive; called for selected runs)
  prior(scenario)     -> Coulomb margin in MPa (cheap; optional, checked by LOO)

Here the "simulator" is the poroelastic literature benchmark L2 and the cheap
model is the recalibrated model M0-R; replace both by your own functions.
A conservative flag (margin <= 0.5 MPa) is reported alongside the default flag.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.gmb import enumerate_configurations
from paper1.literature_models import PoroelasticFaultModel
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.workflow import ScreeningProblem, run_screening

configs = enumerate_configurations(fixed_states={"structural_continuity": "single_planar"})  # 18 alternatives
problem = ScreeningProblem(configs, candidates_per_configuration=30, skip=1000)
expensive = PoroelasticFaultModel()
cheap = RecalibratedFaultModel(stress_path_coefficient=0.659, time_factor=0.424)

def simulator(scenario):
    return expensive.evaluate(scenario).margin_mpa   # <- replace by your coupled model

result = run_screening(problem, simulator, budget=72, batch=6, initial_size=36,
                       prior_models={"M0-R": lambda s: cheap.evaluate(s).margin_mpa})
truth = np.asarray([expensive.evaluate(s).margin_mpa for s in problem.scenarios])
for thr in (0.0, 0.5):
    flag = result.predicted_margin <= thr
    print(f"threshold {thr} MPa: flagged {flag.sum()} of {len(flag)}, "
          f"recall {np.mean(flag[truth <= 0]) if (truth <= 0).any() else float('nan'):.2f}")
print("prior chosen:", result.prior_choice, result.loo_rmse)
