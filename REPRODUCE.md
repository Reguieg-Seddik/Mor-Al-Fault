# Reproducing the paper

All commands run from the repository root. Every runner:
- checks that its registry lock (`experiments/<name>.lock.json`) matches the current files;
- refuses to overwrite an existing output.

To re-run a campaign, delete or rename its output first, or pass a new `--output`.

Typical run times on two cores:

| Task | Time |
|---|---|
| Each synthetic campaign | minutes to hours |
| Each OpenGeoSys campaign | hours |
| All analysis scripts (on the stored outputs) | seconds to minutes |

## Article

| Item | Campaign registry | Runner → output | Analysis / figure script |
|---|---|---|---|
| Fig. 1 (workflow) | – | – | TikZ in `manuscript.tex` |
| Table (GMB) | `configs/gmb.yaml` | – | – |
| Fig. (OpenGeoSys set-up) | `ogs_sentinel_baseline_v0.json` | – | `generate_corrv1_figures.py` |
| Table (synthetic comparison) | `minimal_method_campaign_v2_tuning50.yaml` | `run_minimal_method_campaign.py` → `outputs/minimal_method_campaign_v2_tuning50_results.json` | `generate_harmonized_tuning_figure.py` |
| Fig. (budget curve) | `budget_curve_tuning50.yaml` | `run_minimal_method_campaign.py` | `analyze_budget_curve.py`, `generate_budget_curve_figure.py` |
| Table (external benchmarks) | `literature_benchmark_campaign_v1.yaml`, `standard_benchmark_campaign_v1.yaml` | `run_minimal_method_campaign_literature.py`, `run_standard_benchmark_campaign.py` | `analyze_external_benchmark_campaigns.py` |
| Table (OGS sentinels) | `ogs_sentinel_campaign_v1.yaml` | `run_ogs_sentinel_campaign.py` | `analyze_ogs_sentinel_campaign.py`, `fit_recalibrated_model.py` |
| Table (screens), Fig. (physical space) | `ogs_oracle_campaign_v1.yaml`, `ogs_physics_ablation_v1.yaml` (runs) | `run_ogs_batch.py` | `analyze_corrv1_existing.py`, `generate_corrv1_figures.py` |
| Table and Fig. (open-reservoir ablation) | `ogs_physics_ablation_v1.yaml` | `run_ogs_physics_ablation.py` → `outputs/ogs_physics_ablation_v1_results.json` | `analyze_ogs_physics_ablation.py`, `generate_ogs_ablation_figure.py`, `reexecute_ogs_ablation_per_block.py`, `analyze_ogs_ablation_sensitivity.py` |
| Closed-compartment campaign | `ogs_compartment_campaign_v1.yaml` | `run_compartment_queue.sh` (runs), `run_ogs_compartment_al.py` → `outputs/ogs_compartment_campaign_v1_results.json` | `analyze_ogs_compartment_sentinels.py`, `analyze_ogs_compartment_campaign.py`, `generate_compartment_figure.py` |
| Failure-metric sensitivity | `ogs_compartment_campaign_v1.yaml` (200 m rerun) | `run_compartment_queue.sh` | `analyze_failure_metric.py` |
| Smeaheia site case (main Sect. 5.4, Table 4; Supplement S2.7, Tables S8–S12) | `smeaheia_site_campaign_v1.yaml` | `site/run_site_queue.sh` as frozen; `site/rerun_site_queue.sh` portable copy (runs, gate, recalibration), `site/run_site_al.py` → `site/outputs/smeaheia_site_campaign_v1_results.json` | `site/analyze_site_sentinels.py` → `site/outputs/site_m0r_calibration.json`, `site/analyze_site_campaign.py` → `site/outputs/smeaheia_site_campaign_v1_analysis.json` |
| Post hoc (v1.2.0): recall against runs (main Fig. 7), per-factor GP vs LVGP (main Table 5, Supplement), minimum detectable effects (main Table 2, Supplement), fit times | none (post hoc, not registered) | `experiments/posthoc_selection_curves.py --campaign {ablation,compartment,site}`, `posthoc_lvgp_equivalence.py`, `posthoc_power.py`, `posthoc_fit_time.py`, `generate_selection_curves_figure.py` → `outputs/posthoc/` | — |
| Other learners and acquisition criteria (supplement) | `alt_learners_campaign_v1.yaml` and `v1b`–`v1e` (settings from `tune_alt_learners.py`) | `run_alt_learners_queue.sh` (with `RUNNER=experiments/run_alt_d_campaign.py` for `v1d`, `v1e`) → `outputs/alt_learners_campaign_v1/` | `analyze_alt_learners.py` |

## Supplement

| Item | Script |
|---|---|
| S1 (benchmark specification) | `src/paper1/reduced_model.py`, `literature_models.py`, `standard_benchmarks.py`, `experiments/*_hyperprior.yaml` |
| S2 (OpenGeoSys details) | `analyze_ogs_oracle_v1.py`, `analyze_ogs_oracle_interpretation.py`, `analyze_m0r_validation_extended.py` |
| S3 (review analyses) | `analyze_corrv1_existing.py`, `analyze_negative_transfer.py`, `analyze_failure_metric.py` |
| S4 (synthetic analyses) | `run_gmb_necessity_campaign.py`, `run_matched_surrogate_campaign.py`, `run_threshold_independent_campaign.py`, `run_initial_design_sensitivity.py`, `run_censored_auxiliary_campaign.py`, `run_ard_campaign.py`, `analyze_tuning_convergence.py`, `analyze_factorial_ablation.py`, with their registries |

## Example

```bash
python experiments/run_ogs_compartment_al.py --output outputs/my_rerun.json   # verifies the lock, about 40 min
python experiments/analyze_ogs_compartment_campaign.py --input outputs/my_rerun.json --output numerical_gate/my_rerun_analysis.json
```
