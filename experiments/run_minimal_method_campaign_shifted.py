"""Harmonized campaign with a stricter failure definition g <= -delta.

Thin wrapper around run_minimal_method_campaign.py. The locked source files
are not modified: reference-model margins returned by evaluate_scenarios are
shifted by +delta (registry key ``failure_margin_shift_mpa``), so that every
label, the Active-U boundary and every metric refer to the event g <= -delta.
The strict pre-operational filter g0 > 0 is unchanged because it is applied
inside generate_scenarios from the unshifted initial margin.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import run_minimal_method_campaign as base
from paper1.scenario_generator import evaluate_scenarios as _locked_evaluate


def _registry_shift() -> float:
    argv = sys.argv
    path = Path(argv[argv.index("--registry") + 1])
    return float(json.loads(path.read_text(encoding="utf-8"))["failure_margin_shift_mpa"])


SHIFT = _registry_shift()


def shifted_evaluate(model, scenarios):
    return np.asarray(_locked_evaluate(model, scenarios), dtype=float) + SHIFT


base.evaluate_scenarios = shifted_evaluate

if __name__ == "__main__":
    base.main()
