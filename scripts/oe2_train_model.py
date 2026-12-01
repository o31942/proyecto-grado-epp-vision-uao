"""Script OE2: Entrenamiento reproducible y comparativo de arquitecturas YOLO en GPU/CPU.

Uso:
    python scripts/oe2_train_model.py --dataset-yaml data/processed/v1.0.0/dataset.yaml --profile baseline_yolo11n --device 0
    python scripts/oe2_train_model.py --dataset-yaml data/processed/v1.0.0/dataset.yaml --benchmark-all --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from epp_vision.config import load_train_config
from epp_vision.modeling.trainer import train_yolo_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="OE2: Entrenamiento reproducible de detector EPP.")
    parser.add_argument("--dataset-yaml", type=Path, required=True)
    parser.add_argument("--dataset-version", type=str, default="v1.0.0")
    parser.add_argument("--profile", type=str, default="baseline_yolo11n")
    parser.add_argument("--benchmark-all", action="store_true", help="Ejecuta los 4 perfiles de train_config.yaml")
    parser.add_argument("--device", type=str, default="0", help="'0' para GPU CUDA o 'cpu'")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()

    cfg = load_train_config()
    profiles = (
        [m["name"] for m in cfg["candidate_models"]]
        if args.benchmark_all
        else [args.profile]
    )

    records = []
    for prof in profiles:
        print(f"\n=== Iniciando experimento OE2: {prof} ===")
        rec = train_yolo_experiment(
            dataset_yaml=args.dataset_yaml,
            model_profile_name=prof,
            dataset_version=args.dataset_version,
            device=args.device,
            epochs_override=args.epochs,
            imgsz_override=args.imgsz,
            batch_override=args.batch,
        )
        records.append(rec)
        print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
