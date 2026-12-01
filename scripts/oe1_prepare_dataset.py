"""Script OE1: Preparación reproducible del dataset híbrido (público + propio) y versionamiento.

Ejemplos de uso:
  1) Extraer fotogramas anonimizados desde un video autorizado de planta:
     python scripts/oe1_prepare_dataset.py extract-video --video ruta/video.mp4 --output-dir data/interim/propio --camera-id CAM01 --access-point acceso_produccion_general

  2) Armonizar un dataset público YOLO al esquema canónico Anexo C:
     python scripts/oe1_prepare_dataset.py harmonize-yolo --images-dir data/external/pub/images --labels-dir data/external/pub/labels --class-map-json ruta/classes.json --output-dir data/interim/publico --source-tag roboflow_ppe

  3) Unir, auditar sin fugas, particionar (train/val/test) y versionar con SHA-256:
     python scripts/oe1_prepare_dataset.py build-splits --source-dir data/interim/combinado --output-dir data/processed/v1.0.0 --metadata-csv data/interim/combinado/metadata.csv --version v1.0.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.audit import audit_dataset
from epp_vision.data.extract_frames import extract_frames_from_video
from epp_vision.data.harmonize import harmonize_coco_dataset, harmonize_yolo_dataset
from epp_vision.data.splitter import split_dataset_group_aware
from epp_vision.data.versioning import create_dataset_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="OE1: Pipeline reproducible de construcción de dataset EPP.")
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcomando 1: extract-video
    p_vid = sub.add_parser("extract-video", help="Extrae fotogramas anonimizados desde video de planta.")
    p_vid.add_argument("--video", type=Path, required=True)
    p_vid.add_argument("--output-dir", type=Path, required=True)
    p_vid.add_argument("--camera-id", type=str, required=True)
    p_vid.add_argument("--access-point", type=str, default="acceso_produccion_general")
    p_vid.add_argument("--sample-seconds", type=float, default=1.0)
    p_vid.add_argument("--no-anonymize", action="store_true")
    p_vid.add_argument("--iluminacion", type=str, default="normal")
    p_vid.add_argument("--distancia", type=str, default="media")
    p_vid.add_argument("--oclusion", type=str, default="ninguna")
    p_vid.add_argument("--densidad", type=str, default="baja_1_2")

    # Subcomando 2: harmonize-yolo
    p_hy = sub.add_parser("harmonize-yolo", help="Armoniza dataset público YOLO al esquema Anexo C.")
    p_hy.add_argument("--images-dir", type=Path, required=True)
    p_hy.add_argument("--labels-dir", type=Path, required=True)
    p_hy.add_argument("--class-map-json", type=Path, required=True, help='JSON {"0":"helmet","1":"vest",...}')
    p_hy.add_argument("--output-dir", type=Path, required=True)
    p_hy.add_argument("--source-tag", type=str, required=True)

    # Subcomando 3: harmonize-coco
    p_hc = sub.add_parser("harmonize-coco", help="Armoniza dataset público COCO JSON al esquema Anexo C.")
    p_hc.add_argument("--coco-json", type=Path, required=True)
    p_hc.add_argument("--images-dir", type=Path, required=True)
    p_hc.add_argument("--output-dir", type=Path, required=True)
    p_hc.add_argument("--source-tag", type=str, required=True)

    # Subcomando 4: build-splits
    p_sp = sub.add_parser("build-splits", help="Particiona sin fuga de datos, audita y genera manifiesto.")
    p_sp.add_argument("--source-dir", type=Path, required=True)
    p_sp.add_argument("--output-dir", type=Path, required=True)
    p_sp.add_argument("--metadata-csv", type=Path, default=None)
    p_sp.add_argument("--version", type=str, default="v1.0.0")
    p_sp.add_argument("--train-ratio", type=float, default=0.70)
    p_sp.add_argument("--val-ratio", type=float, default=0.15)
    p_sp.add_argument("--test-ratio", type=float, default=0.15)
    p_sp.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "extract-video":
        df = extract_frames_from_video(
            video_path=args.video,
            output_dir=args.output_dir,
            camera_id=args.camera_id,
            access_point=args.access_point,
            sample_every_seconds=args.sample_seconds,
            anonymize_faces=not args.no_anonymize,
            scenario_tags={
                "iluminacion": args.iluminacion,
                "distancia": args.distancia,
                "oclusion": args.oclusion,
                "densidad": args.densidad,
            },
        )
        print(f"Fotogramas extraídos: {len(df)} en {args.output_dir}")

    elif args.command == "harmonize-yolo":
        raw_map = json.loads(args.class_map_json.read_text(encoding="utf-8"))
        src_names = {int(k): str(v) for k, v in raw_map.items()}
        stats, _ = harmonize_yolo_dataset(
            source_images_dir=args.images_dir,
            source_labels_dir=args.labels_dir,
            source_class_names=src_names,
            output_dir=args.output_dir,
            source_tag=args.source_tag,
        )
        print(stats)

    elif args.command == "harmonize-coco":
        stats, _ = harmonize_coco_dataset(
            coco_json_path=args.coco_json,
            source_images_dir=args.images_dir,
            output_dir=args.output_dir,
            source_tag=args.source_tag,
        )
        print(stats)

    elif args.command == "build-splits":
        split_df, yaml_path = split_dataset_group_aware(
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            metadata_csv=args.metadata_csv,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        audit = audit_dataset(args.output_dir, metadata_csv=args.output_dir / "splits_metadata.csv")
        audit.to_json(args.output_dir / "audit_report.json")
        manifest_path = PROJECT_ROOT / "data" / "manifests" / f"dataset_{args.version}.json"
        manifest = create_dataset_manifest(
            dataset_root=args.output_dir,
            version=args.version,
            manifest_output_path=manifest_path,
            sources_description=[str(args.source_dir)],
            metadata_csv=args.output_dir / "splits_metadata.csv",
        )
        print(f"Dataset versionado '{args.version}' listo ({len(split_df)} imágenes).")
        print(f"YAML YOLO: {yaml_path}")
        print(f"Manifiesto: {manifest_path} | Quality Gate: {manifest['quality_gate_passed']}")


if __name__ == "__main__":
    main()
