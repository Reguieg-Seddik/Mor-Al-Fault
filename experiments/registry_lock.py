"""Create or verify a content lock for a confirmatory registry."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper1.config_io import dump_json, load_yaml_compatible


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_hashes(registry_path: Path) -> dict[str, str]:
    registry = load_yaml_compatible(registry_path)
    return {
        relative: file_hash(ROOT / relative)
        for relative in registry["implementation_files"]
    }


def verify_lock(registry_path: Path, lock_path: Path) -> None:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current = current_hashes(registry_path)
    if current != lock["sha256"]:
        changed = sorted(
            key
            for key in set(current) | set(lock["sha256"])
            if current.get(key) != lock["sha256"].get(key)
        )
        raise RuntimeError(f"Confirmatory implementation lock mismatch: {changed}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "experiments" / "confirmatory_registry_v1.yaml",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=ROOT / "experiments" / "confirmatory_registry_v1.lock.json",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        dump_json(
            args.lock,
            {
                "schema_version": "1.0.0",
                "registry": str(args.registry.relative_to(ROOT)).replace("\\", "/"),
                "sha256": current_hashes(args.registry),
            },
        )
        print(f"wrote {args.lock}")
    else:
        verify_lock(args.registry, args.lock)
        print("confirmatory registry lock verified")


if __name__ == "__main__":
    main()
