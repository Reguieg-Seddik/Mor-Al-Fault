"""Tutorial 1: screen the 54-configuration GMB on the synthetic benchmark M1.

Run from the repository root:  python tutorials/tutorial_1_synthetic_benchmark.py
Takes about one minute on a laptop.  The benchmark plays the role of the
expensive simulator; in a real study replace `simulator` by a call to your
coupled model.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.gmb import enumerate_configurations
from paper1.reduced_model import PressureReliefFaultModel, ReducedFaultModel
from paper1.workflow import ScreeningProblem, run_screening

configs = enumerate_configurations()                     # 54 geological alternatives
problem = ScreeningProblem(configs, candidates_per_configuration=20)
truth_model = PressureReliefFaultModel()                 # "expensive" oracle (M1)
cheap_model = ReducedFaultModel()                        # candidate prior mean (M0)

result = run_screening(problem, simulator=lambda s: truth_model.evaluate(s).margin_mpa,
                       budget=150, batch=20, initial_size=90,
                       prior_models={"M0": lambda s: cheap_model.evaluate(s).margin_mpa})

truth = np.asarray([truth_model.evaluate(s).margin_mpa for s in problem.scenarios])
flag = result.predicted_margin <= 0
print(f"candidates {len(truth)}, reactivating {int((truth <= 0).sum())}")
print(f"prior mean chosen by LOO: {result.prior_choice}  (LOO RMSE {result.loo_rmse})")
print(f"simulations used {len(result.selected)}; recall {np.mean(flag[truth <= 0]):.2f}; "
      f"precision {np.mean(truth[flag] <= 0):.2f}")
