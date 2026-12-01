# Mor-AL-Fault

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24632795.svg)](https://doi.org/10.5281/zenodo.24632795)

Code, data and reproduction material for

> S. Reguieg and Y. Omari. *Diagnose, recalibrate, then learn: physics-corrected active screening of fault reactivation over factorised geological alternatives.* Submitted to *Computers & Geosciences*.

Mor-AL-Fault screens injection scenarios for quasi-static reactivation of a known fault when the geology is uncertain both in discrete interpretations (fault architecture, well–fault relation, structural continuity, stress regime) and in continuous parameters. It has three stages:

1. **Factorised alternatives.** The discrete interpretations form a Geological Morphological Box (GMB). Candidate scenarios are restricted to states that are stable *before* injection, without using the outcome.
2. **Diagnose and recalibrate the reduced physics.** A few coupled runs (sentinels), chosen factor by factor, reveal where a cheap reduced model is wrong. The model is then recalibrated with physically interpretable coefficients (M0-R).
3. **Learn what remains.** A Gaussian process shared across the alternatives learns the residual between coupled results and the reduced physics. The Active-*U* criterion selects the next coupled runs, and the prior mean is chosen by leave-one-out cross-validation on the initial design.

## Installation

Requires Python ≥ 3.11.

```bash
git clone https://github.com/Reguieg-Seddik/Mor-Al-Fault.git
cd Mor-Al-Fault
python -m pip install -r requirements.txt
python -m pytest -q tests          # 4 tests, a few seconds
```

The method itself needs only NumPy. The other dependencies are needed only for some tasks:

| Dependency | Needed for |
|---|---|
| SciPy, scikit-learn | some analyses |
| Matplotlib | figures |
| OpenGeoSys 6.5.9 Python wheel (`pip install ogs==6.5.9`), Gmsh, meshio | the coupled campaigns |

## Quick start

```bash
python tutorials/tutorial_1_synthetic_benchmark.py   # 54 alternatives, benchmark M1 as the "simulator", ~1 min
python tutorials/tutorial_2_own_simulator.py         # how to plug in your own simulator and reduced model
```

To use your own simulator, give the workflow two callables:

- `simulator(scenario) -> margin`, which is expensive;
- optionally, `prior(scenario) -> margin`, which is cheap.

```python
from paper1.gmb import enumerate_configurations
from paper1.workflow import ScreeningProblem, run_screening

problem = ScreeningProblem(enumerate_configurations(), candidates_per_configuration=60)
result = run_screening(problem, simulator=my_coupled_model, budget=72, batch=6,
                       prior_models={"reduced": my_reduced_model})
flagged = result.flagged(threshold_mpa=0.5)   # conservative screen
```

See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for the inputs, outputs, options and limitations.

## Site-based case: Smeaheia (Vette fault)

Version 1.1.0 adds a site-based application to the Alpha structure of the Smeaheia CO2 storage prospect (northern North Sea), built from published data (Rahman et al., 2021, 2022; Michie et al., 2021). The site GMB has 16 configurations: four fault-rock scenarios, two cross-fault juxtapositions (self-juxtaposed or bounding fault against shale) and two dip interpretations. The campaign is frozen in `experiments/smeaheia_site_campaign_v1.yaml`. The site has not been injected, so OpenGeoSys is the reference; this is not a history match.

```bash
bash site/rerun_site_queue.sh                     # OpenGeoSys runs (resumable), sentinel gate and site recalibration (portable copy of the frozen run_site_queue.sh)
python site/run_site_al.py --output site/outputs/my_rerun.json
python site/analyze_site_campaign.py --input site/outputs/my_rerun.json --output site/outputs/my_rerun_analysis.json
```

## Repository layout

| Path | Content |
|---|---|
| `src/paper1/` | The method: GMB (`gmb.py`), scenario generation (`scenario_generator.py`, `qmc.py`), reduced benchmarks M0–M2 (`reduced_model.py`), recalibrated model M0-R (`recalibrated_model.py`), published-formulation benchmarks L1–L3 (`literature_models.py`), standard test functions (`standard_benchmarks.py`), per-factor GP (`mixed_gp.py`), LVGP (`latent_gp.py`), acquisition (`acquisition.py`), metrics (`metrics.py`) and the user-level workflow (`workflow.py`) |
| `configs/` | GMB definition |
| `experiments/` | One frozen registry per campaign (`*.yaml`, with the SHA-256 lock `*.lock.json`), the runners, and the analysis and figure scripts |
| `outputs/` | Raw campaign outputs (never overwritten) |
| `numerical_gate/` | OpenGeoSys campaigns: per-run `result.json` (pressure and margin histories; volumetric fields are not kept), manifests and analyses |
| `site/` | Smeaheia (Vette fault) site case: site model, site GMB, runners, manifests, per-run `result.json` of the 4,832 campaign runs and of the development probes, site recalibration and analysis (`site/outputs/`) |
| `tutorials/`, `docs/` | Tutorials and user guide |
| `REPRODUCE.md` | Which script and file produce each table and figure of the paper |

## Reproducibility

Every campaign was frozen before execution in a registry whose content hash is recorded, together with the hashes of the implementation files, in a `.lock.json` file. Runners verify the lock and refuse to overwrite an existing output. Post-hoc analyses first reproduce the registered aggregates exactly.

The OpenGeoSys runs take 10 to 25 s each at screening fidelity on one core. The full coupled set (about 12,500 runs, including the production-mesh sentinels and the 4,832 runs of the Smeaheia site case) takes about 45 to 50 core-hours.

## Licence

MIT (see `LICENSE`). Please cite the paper and the archived release (`CITATION.cff`).

## Contact

Seddik Reguieg, University of Oran 2 Mohamed Ben Ahmed, Algeria. Use the e-mail given in the paper, or open an issue.

## Citation

If you use this code or data, please cite the paper above and the archived release: S. Reguieg and Y. Omari (2026). *Mor-AL-Fault* (version 1.1.0). Zenodo. https://doi.org/10.5281/zenodo.24721610. All versions: https://doi.org/10.5281/zenodo.24632795
