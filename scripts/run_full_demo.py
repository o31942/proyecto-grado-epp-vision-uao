"""Ejecución integral de demostración (OE1 -> OE2 -> OE3) para verificación del proyecto.

Uso:
    python scripts/run_full_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.audit import audit_dataset
from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema, parse_yolo_label_file
from epp_vision.data.splitter import split_dataset_group_aware
from epp_vision.data.synthetic_demo import generate_synthetic_demo_dataset
from epp_vision.data.versioning import create_dataset_manifest
from epp_vision.evaluation.error_analysis import evaluate_compliance_and_critical_errors
from epp_vision.evaluation.metrics import compute_detection_metrics, compute_latency_summary
from epp_vision.evaluation.operational_eval import analyze_operational_viability
from epp_vision.evaluation.report_generator import (
    generate_operational_report,
    generate_technical_report,
)
from epp_vision.evaluation.scenario_eval import evaluate_robustness_by_scenario
from epp_vision.modeling.calibrator import calibrate_confidence_thresholds
from epp_vision.modeling.detector import SimulatedDemoDetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore
from epp_vision.types import BoundingBox, Detection


def _load_gts(dataset_dir: Path, split: str, schema: ClassSchema) -> dict[str, list[Detection]]:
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


def main() -> None:
    schema = ClassSchema()
    raw_demo_dir = PROJECT_ROOT / "data" / "demo" / "raw_synth"
    split_demo_dir = PROJECT_ROOT / "data" / "demo" / "processed_v0_1_demo"
    out_reports = PROJECT_ROOT / "reports" / "generated" / "demo_run"
    out_reports.mkdir(parents=True, exist_ok=True)

    print("=== [OE1] 1. Generando dataset sintético de verificación y ejecutando auditoría ===")
    _, raw_meta_csv = generate_synthetic_demo_dataset(
        raw_demo_dir, num_sessions=18, frames_per_session=3, seed=42
    )
    split_df, dataset_yaml = split_dataset_group_aware(
        source_dir=raw_demo_dir,
        output_dir=split_demo_dir,
        metadata_csv=raw_meta_csv,
        train_ratio=0.65,
        val_ratio=0.17,
        test_ratio=0.18,
        seed=42,
    )
    audit = audit_dataset(split_demo_dir, metadata_csv=split_demo_dir / "splits_metadata.csv")
    audit.to_json(out_reports / "oe1_audit_report.json")
    manifest = create_dataset_manifest(
        dataset_root=split_demo_dir,
        version="v0.1.0-demo",
        manifest_output_path=PROJECT_ROOT / "data" / "manifests" / "dataset_v0.1.0-demo.json",
        sources_description=["synthetic_demo_plant_entry_uao"],
        metadata_csv=split_demo_dir / "splits_metadata.csv",
        notes="Corrida de verificación integral de la arquitectura OE1 -> OE2 -> OE3.",
    )
    print(
        f"OE1 OK | Imágenes: {len(split_df)} | Splits: {manifest['split_image_counts']} | "
        f"Leakage: hash={manifest['split_hash_leakage_count']}, group={manifest['split_group_leakage_count']} | "
        f"YAML: {dataset_yaml.name}"
    )

    print("\n=== [OE2] 2. Calibrando umbrales en VALIDACIÓN y ejecutando prototipo ===")
    val_gts = _load_gts(split_demo_dir, "val", schema)
    val_detector = SimulatedDemoDetector(
        labels_dir=split_demo_dir / "labels" / "val", model_version="demo-sim-v0.1", seed=42
    )
    val_preds: dict[str, list[Detection]] = {}
    for img_path in sorted((split_demo_dir / "images" / "val").iterdir()):
        if img_path.suffix.lower() in IMAGE_EXTENSIONS:
            rgb = np.array(Image.open(img_path).convert("RGB"))
            val_preds[img_path.stem] = val_detector.predict(rgb, image_id=img_path.stem)

    cal = calibrate_confidence_thresholds(val_preds, val_gts, schema.ordered_names)
    calibrated_conf = {
        k: v.optimal_threshold for k, v in cal.items() if k != "persona"
    }
    print("Umbrales calibrados (val):", json.dumps(calibrated_conf, ensure_ascii=False))

    print("\n=== [OE3] 3. Evaluando en partición TEST (no vista), escenarios y encuesta Anexo A ===")
    test_gts = _load_gts(split_demo_dir, "test", schema)
    test_detector = SimulatedDemoDetector(
        labels_dir=split_demo_dir / "labels" / "test", model_version="demo-sim-v0.1", seed=99
    )
    db_path = out_reports / "demo_events.db"
    if db_path.exists():
        db_path.unlink()
    store = TraceabilityEventStore(db_path)
    rule_engine = ComplianceRuleEngine()
    pipe = EPPMonitoringPipeline(
        detector=test_detector,
        rule_engine=rule_engine,
        event_store=store,
        evidence_dir=out_reports / "evidence",
        dataset_version="v0.1.0-demo",
    )

    test_preds: dict[str, list[Detection]] = {}
    latencies: list[float] = []
    for img_path in sorted((split_demo_dir / "images" / "test").iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rgb = np.array(Image.open(img_path).convert("RGB"))
        out = pipe.process_frame(
            image_rgb=rgb,
            access_point="acceso_produccion_general",
            camera_id="CAM_DEMO_01",
            scenario_tag="test_controlado",
            image_id=img_path.stem,
            anonymize_output=True,
            save_evidence=True,
            log_events=True,
            conf_overrides=calibrated_conf,
        )
        test_preds[img_path.stem] = out.detections
        latencies.append(out.latency.preprocess_ms + out.latency.inference_ms + out.latency.rules_ms)

    det_metrics = compute_detection_metrics(
        test_preds, test_gts, schema.ordered_names, bootstrap_iterations=300
    )
    comp_metrics = evaluate_compliance_and_critical_errors(
        test_preds, test_gts, rule_engine=rule_engine, access_point="acceso_produccion_general"
    )
    lat_summary = compute_latency_summary(latencies)
    trace_summary = store.compute_traceability_completeness()

    test_meta = split_df[split_df["split"] == "test"]
    scenario_df = evaluate_robustness_by_scenario(
        test_preds,
        test_gts,
        test_meta,
        class_names=schema.ordered_names,
        rule_engine=rule_engine,
        access_point="acceso_produccion_general",
    )

    tech_md = generate_technical_report(
        detection_metrics=det_metrics,
        compliance_metrics=comp_metrics,
        latency_summary=lat_summary,
        traceability_summary=trace_summary,
        scenario_df=scenario_df,
        output_dir=out_reports,
        model_version="demo-sim-v0.1",
        dataset_version="v0.1.0-demo",
    )

    surveys_csv = PROJECT_ROOT / "data" / "encuestas_validacion_operativa_plantilla.csv"
    surveys_df = pd.read_csv(surveys_csv)
    op_report = analyze_operational_viability(
        surveys_df,
        technical_summary={
            "detection": det_metrics,
            "compliance": comp_metrics,
            "latency": lat_summary,
            "traceability": trace_summary,
        },
    )
    op_md = generate_operational_report(op_report, out_reports)

    print(
        f"OE3 OK | mAP@0.50={det_metrics['global']['map50']:.4f} | "
        f"Factualidad={det_metrics['global']['visual_factuality']:.4f} | "
        f"Cobertura={comp_metrics['compliance_coverage']:.4f} | "
        f"Tasa FN Crítico={comp_metrics['rates']['critical_fn_rate']:.4f} | "
        f"Trazabilidad={trace_summary['completeness_rate'] * 100:.1f}%"
    )
    print(f"Informe Técnico: {tech_md}")
    print(f"Informe Operativo: {op_md}")


if __name__ == "__main__":
    main()
