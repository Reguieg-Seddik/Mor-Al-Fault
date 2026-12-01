"""Manifests for the Smeaheia site campaign (sentinels, test set, pools)."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "site"), str(ROOT / "experiments")]
from registry_lock import verify_lock
from site_gmb import configurations, generate, as_row, DIP_INTERPRETATION, JUXTAPOSITION
from paper1.gmb import Configuration

REG = ROOT / "experiments" / "smeaheia_site_campaign_v1.yaml"
LOCK = ROOT / "experiments" / "smeaheia_site_campaign_v1.lock.json"
OUT = ROOT / "site" / "manifests"


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    verify_lock(REG, LOCK)
    reg = json.loads(REG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    sent = []
    for d in DIP_INTERPRETATION:
        for j in JUXTAPOSITION:
            for rock in ("cohesionless", "rodby_smear"):
                s = generate([Configuration(d, j, rock, "normal")], 1, skip=8_000_000)[0]
                sent.append(as_row(f"SS-{len(sent):02d}", s))
    write(OUT / "sentinel_manifest.csv", sent)
    cfgs = configurations()
    test = generate(cfgs, int(reg["test_per_configuration"]), skip=int(reg["test_skip"]))
    write(OUT / "test_manifest.csv", [as_row(f"ST-{i:04d}", s) for i, s in enumerate(test)])
    for r in range(int(reg["replicates"])):
        pool = generate(cfgs, int(reg["pool_per_configuration"]),
                        skip=int(reg["pool_skip_base"]) + r * int(reg["pool_stride"]))
        write(OUT / f"pool_{r:02d}_manifest.csv", [as_row(f"SP{r:02d}-{i:04d}", s) for i, s in enumerate(pool)])
    print("site manifests written:", len(sent), len(test))


if __name__ == "__main__":
    main()
