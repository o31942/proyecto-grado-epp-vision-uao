"""Interfaz de línea de comandos (CLI) para ejecutar OE1, OE2 y OE3 de forma reproducible."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.audit import audit_dataset
from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema, parse_yolo_label_file
from epp_vision.data.splitter import split_dataset_group_aware
from epp_vision.data.versioning import create_dataset_manifest
from epp_vision.evaluation.error_analysis import evaluate_compliance_and_critical_errors
from epp_vision.evaluation.metrics import compute_detection_metrics, compute_latency_summary
from epp_vision.evaluation.operational_eval import analyze_operational_viability
from epp_vision.evaluation.report_generator import (
    generate_operational_report,
    generate_technical_report,
)
from epp_vision.evaluation.scenario_eval import evaluate_robustness_by_scenario
from epp_vision.modeling.detector import SimulatedDemoDetector, UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore
from epp_vision.types import BoundingBox, Detection


def cmd_audit() -> None:
    parser = argparse.ArgumentParser(description="OE1: Audita calidad, balance y fuga de datos.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = audit_dataset(args.dataset_dir, metadata_csv=args.metadata_csv)
    if args.output_json:
        report.to_json(args.output_json)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


def cmd_split() -> None:
    parser = argparse.ArgumentParser(
        description="OE1: Particiona el dataset en train/val/test libre de fuga y genera manifiesto."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--version", type=str, default="v1.0.0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_df, yaml_path = split_dataset_group_aware(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        seed=args.seed,
    )
    manifest_path = PROJECT_ROOT / "data" / "manifests" / f"dataset_{args.version}.json"
    manifest = create_dataset_manifest(
        dataset_root=args.output_dir,
        version=args.version,
        manifest_output_path=manifest_path,
        sources_description=[str(args.source_dir)],
        metadata_csv=args.output_dir / "splits_metadata.csv",
    )
    print(f"Partición completada ({len(split_df)} imágenes). YAML: {yaml_path}")
    print(f"Manifiesto generado: {manifest_path} | SHA-256: {manifest['sha256_fingerprint'][:16]}...")


def cmd_infer() -> None:
    parser = argparse.ArgumentParser(description="OE2: Ejecuta inferencia y motor de reglas sobre una imagen.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--access-point", type=str, default="acceso_produccion_general")
    parser.add_argument("--camera-id", type=str, default="CAM_CLI_01")
    parser.add_argument("--db-path", type=Path, default=PROJECT_ROOT / "data" / "events" / "epp_events.db")
    parser.add_argument("--save-annotated", type=Path, default=None)
    args = parser.parse_args()

    detector = (
        UltralyticsYOLODetector(args.weights)
        if args.weights
        else SimulatedDemoDetector(model_version="cli-demo-v0.1")
    )
    pipe = EPPMonitoringPipeline(
        detector=detector,
        rule_engine=ComplianceRuleEngine(),
        event_store=TraceabilityEventStore(args.db_path),
        evidence_dir=args.db_path.parent / "evidence",
    )
    img_rgb = np.array(Image.open(args.image).convert("RGB"))
    out = pipe.process_frame(
        image_rgb=img_rgb,
        access_point=args.access_point,
        camera_id=args.camera_id,
        image_id=args.image.stem,
    )
    if args.save_annotated:
        args.save_annotated.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.annotated_rgb).save(args.save_annotated)

    print(
        json.dumps(
            {
                "latency_ms": out.latency.to_dict(),
                "compliance_results": [r.to_dict() for r in out.compliance_results],
                "alerts_triggered": out.alerts_triggered,
                "logged_event_ids": out.logged_event_ids,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _load_ground_truth_split(dataset_dir: Path, split: str, schema: ClassSchema) -> dict[str, list[Detection]]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    gts: dict[str, list[Detection]] = {}
    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        with Image.open(img_path) as im:
            w, h = im.size
        anns, _ = parse_yolo_label_file(lbl_dir / f"{img_path.stem}.txt", set(schema.id_to_name))
        gts[img_path.stem] = [
            Detection(
                class_id=a.class_id,
                class_name=schema.id_to_name[a.class_id],
                confidence=1.0,
                bbox=BoundingBox.from_yolo(a.x_center, a.y_center, a.width, a.height, w, h),
            )
            for a in anns
        ]
    return gts


def cmd_eval() -> None:
    parser = argparse.ArgumentParser(description="OE3: Evaluación técnica, por escenarios y operativa.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--access-point", type=str, default="acceso_produccion_general")
    parser.add_argument("--surveys-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "generated")
    parser.add_argument("--dataset-version", type=str, default="v1.0.0")
    args = parser.parse_args()

    schema = ClassSchema()
    img_dir = args.dataset_dir / "images" / args.split
    lbl_dir = args.dataset_dir / "labels" / args.split

    detector = (
        UltralyticsYOLODetector(args.weights)
        if args.weights
        else SimulatedDemoDetector(labels_dir=lbl_dir, model_version="demo-sim-v0.1")
    )
    store = TraceabilityEventStore(args.output_dir / "eval_events.db")
    pipe = EPPMonitoringPipeline(
        detector=detector,
        rule_engine=ComplianceRuleEngine(),
        event_store=store,
        evidence_dir=args.output_dir / "evidence",
        dataset_version=args.dataset_version,
    )

    gts_by_img = _load_ground_truth_split(args.dataset_dir, args.split, schema)
    preds_by_img: dict[str, list[Detection]] = {}
    latencies: list[float] = []

    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        out = pipe.process_frame(
            image_rgb=img_rgb,
            access_point=args.access_point,
            camera_id="CAM_EVAL_01",
            scenario_tag=args.split,
            image_id=img_path.stem,
            anonymize_output=True,
            save_evidence=False,
            log_events=True,
        )
        preds_by_img[img_path.stem] = out.detections
        latencies.append(out.latency.preprocess_ms + out.latency.inference_ms + out.latency.rules_ms)

    det_metrics = compute_detection_metrics(preds_by_img, gts_by_img, schema.ordered_names)
    comp_metrics = evaluate_compliance_and_critical_errors(
        preds_by_img, gts_by_img, rule_engine=pipe.rule_engine, access_point=args.access_point
    )
    lat_summary = compute_latency_summary(latencies)
    trace_summary = store.compute_traceability_completeness()

    meta_path = args.dataset_dir / "splits_metadata.csv"
    scenario_df = pd.DataFrame()
    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
        if "split" in meta_df.columns:
            meta_df = meta_df[meta_df["split"] == args.split]
        scenario_df = evaluate_robustness_by_scenario(
            preds_by_img,
            gts_by_img,
            meta_df,
            class_names=schema.ordered_names,
            rule_engine=pipe.rule_engine,
            access_point=args.access_point,
        )

    tech_md = generate_technical_report(
        detection_metrics=det_metrics,
        compliance_metrics=comp_metrics,
        latency_summary=lat_summary,
        traceability_summary=trace_summary,
        scenario_df=scenario_df,
        output_dir=args.output_dir,
        model_version=detector.model_version,
        dataset_version=args.dataset_version,
    )
    print(f"Informe técnico generado: {tech_md}")

    if args.surveys_csv and args.surveys_csv.exists():
        surveys_df = pd.read_csv(args.surveys_csv)
        op_rep = analyze_operational_viability(
            surveys_df,
            technical_summary={
                "detection": det_metrics,
                "compliance": comp_metrics,
                "latency": lat_summary,
                "traceability": trace_summary,
            },
        )
        op_md = generate_operational_report(op_rep, args.output_dir)
        print(f"Informe operativo generado: {op_md}")
