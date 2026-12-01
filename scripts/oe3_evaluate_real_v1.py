"""Script OE2/OE3: Promoción de pesos reales, calibración en VAL y evaluación única en TEST.

Flujo estricto libre de fuga de datos (Sección 5.2):
1. Ubica el entrenamiento más reciente en `models/runs/` y copia `best.pt` y `best.onnx`
   a `models/weights/`.
2. Calibra umbrales de confianza por clase EXCLUSIVAMENTE sobre `val` (148 imágenes).
3. Evalúa UNA SOLA VEZ sobre `test` (147 imágenes no vistas) generando:
   - Métricas globales y por clase con IC 95% bootstrap.
   - Análisis diferenciado de Falsos Negativos Críticos y Cobertura de Cumplimiento.
   - Robustez por escenario contextual real (iluminación, distancia, oclusión, densidad).
   - Comparativa real de latencia PyTorch CPU vs. ONNX Runtime CPU.
   - Verificación 100% de trazabilidad SQLite.
   - Informe técnico Markdown + 4 figuras PNG + muestras visuales anonimizadas.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema, parse_yolo_label_file
from epp_vision.evaluation.error_analysis import evaluate_compliance_and_critical_errors
from epp_vision.evaluation.metrics import compute_detection_metrics, compute_latency_summary
from epp_vision.evaluation.report_generator import generate_technical_report
from epp_vision.evaluation.scenario_eval import evaluate_robustness_by_scenario
from epp_vision.modeling.calibrator import calibrate_confidence_thresholds
from epp_vision.modeling.detector import UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore
from epp_vision.types import BoundingBox, Detection


def _find_latest_run_dir() -> Path:
    runs_root = PROJECT_ROOT / "models" / "runs"
    candidates = sorted(
        (p for p in runs_root.iterdir() if p.is_dir() and (p / "weights" / "best.pt").exists()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No se encontró ningún entrenamiento completado con weights/best.pt en models/runs/")
    return candidates[0]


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
    dataset_dir = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public"
    out_dir = PROJECT_ROOT / "reports" / "generated" / "v1_0_0_public_real"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dir = _find_latest_run_dir()
    meta_json = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    exp_id = meta_json["experiment_id"]
    imgsz = int(meta_json["imgsz"])

    weights_dir = PROJECT_ROOT / "models" / "weights"
    best_pt = weights_dir / "best.pt"
    best_onnx = weights_dir / "best.onnx"
    shutil.copy2(run_dir / "weights" / "best.pt", best_pt)
    src_onnx = run_dir / "weights" / "best.onnx"
    if src_onnx.exists():
        shutil.copy2(src_onnx, best_onnx)
    print(f"Pesos promovidos desde {exp_id}: best.pt={best_pt.exists()}, best.onnx={best_onnx.exists()}")

    # 1. Calibración de umbrales sobre VALIDACIÓN (nunca sobre test)
    print("\n=== [OE2] Calibrando umbrales en partición VAL (148 imágenes) ===")
    val_gts = _load_gts(dataset_dir, "val", schema)
    val_detector = UltralyticsYOLODetector(
        weights_path=best_pt, model_version=exp_id, conf=0.10, imgsz=imgsz, device="cpu", schema=schema
    )
    val_preds: dict[str, list[Detection]] = {}
    for img_path in sorted((dataset_dir / "images" / "val").iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rgb = np.array(Image.open(img_path).convert("RGB"))
        val_preds[img_path.stem] = val_detector.predict(rgb, image_id=img_path.stem)

    active_classes = ["persona", "casco", "chaleco", "gafas", "guantes"]
    cal_results = calibrate_confidence_thresholds(val_preds, val_gts, active_classes)
    cal_summary = {k: vars(v) for k, v in cal_results.items()}
    (out_dir / "val_threshold_calibration.json").write_text(
        json.dumps(cal_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    calibrated_conf = {
        k: max(0.25, min(0.70, float(v.optimal_threshold)))
        for k, v in cal_results.items()
        if k != "persona"
    }
    print("Umbrales calibrados (val):", json.dumps(calibrated_conf, ensure_ascii=False))

    # 2. Evaluación única en TEST (147 imágenes no vistas)
    print("\n=== [OE3] Evaluando UNA VEZ en partición TEST (147 imágenes no vistas) ===")
    test_gts = _load_gts(dataset_dir, "test", schema)
    db_path = out_dir / "oe3_test_events.db"
    if db_path.exists():
        db_path.unlink()
    store = TraceabilityEventStore(db_path)
    rule_engine = ComplianceRuleEngine()
    test_detector = UltralyticsYOLODetector(
        weights_path=best_pt, model_version=exp_id, conf=0.20, imgsz=imgsz, device="cpu", schema=schema
    )
    pipe = EPPMonitoringPipeline(
        detector=test_detector,
        rule_engine=rule_engine,
        event_store=store,
        evidence_dir=out_dir / "evidence_samples",
        dataset_version="v1.0.0-public",
    )

    test_preds: dict[str, list[Detection]] = {}
    latencies_pt: list[float] = []
    samples_saved = 0
    samples_dir = out_dir / "visual_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    test_img_paths = sorted(
        p for p in (dataset_dir / "images" / "test").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for img_path in test_img_paths:
        rgb = np.array(Image.open(img_path).convert("RGB"))
        out = pipe.process_frame(
            image_rgb=rgb,
            access_point="acceso_produccion_general",
            camera_id="CAM_TEST_EVAL",
            scenario_tag="test_v1_public",
            image_id=img_path.stem,
            anonymize_output=True,
            save_evidence=False,
            log_events=True,
            conf_overrides=calibrated_conf,
        )
        test_preds[img_path.stem] = out.detections
        latencies_pt.append(out.latency.preprocess_ms + out.latency.inference_ms + out.latency.rules_ms)

        if samples_saved < 6 and out.compliance_results:
            Image.fromarray(out.annotated_rgb).save(
                samples_dir / f"sample_{samples_saved + 1}_{img_path.stem}.jpg", quality=90
            )
            samples_saved += 1

    # 3. Benchmark comparativo de latencia ONNX Runtime CPU (sobre 30 imágenes reales de test)
    lat_onnx_summary: dict[str, float] | None = None
    if best_onnx.exists():
        print("Ejecutando benchmark de latencia ONNX Runtime CPU...")
        onnx_det = UltralyticsYOLODetector(
            weights_path=best_onnx, model_version=f"{exp_id}-onnx", conf=0.20, imgsz=imgsz, device="cpu", schema=schema
        )
        lat_onnx: list[float] = []
        for img_path in test_img_paths[:30]:
            rgb = np.array(Image.open(img_path).convert("RGB"))
            t0 = time.perf_counter()
            _ = onnx_det.predict(rgb, image_id=img_path.stem)
            lat_onnx.append((time.perf_counter() - t0) * 1000.0)
        lat_onnx_summary = compute_latency_summary(lat_onnx)
        (out_dir / "onnx_latency_benchmark.json").write_text(
            json.dumps(lat_onnx_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 4. Métricas globales, por clase, errores críticos y robustez por escenario
    det_metrics = compute_detection_metrics(
        test_preds, test_gts, active_classes, bootstrap_iterations=500, seed=42
    )
    comp_prod = evaluate_compliance_and_critical_errors(
        test_preds, test_gts, rule_engine=rule_engine, access_point="acceso_produccion_general"
    )
    comp_port = evaluate_compliance_and_critical_errors(
        test_preds, test_gts, rule_engine=rule_engine, access_point="porteria_contratistas_visitantes"
    )
    lat_summary = compute_latency_summary(latencies_pt)
    trace_summary = store.compute_traceability_completeness()

    meta_df = pd.read_csv(dataset_dir / "splits_metadata.csv")
    test_meta = meta_df[meta_df["split"] == "test"]
    scenario_df = evaluate_robustness_by_scenario(
        test_preds,
        test_gts,
        test_meta,
        class_names=active_classes,
        rule_engine=rule_engine,
        access_point="acceso_produccion_general",
    )

    tech_md = generate_technical_report(
        detection_metrics=det_metrics,
        compliance_metrics=comp_prod,
        latency_summary=lat_summary,
        traceability_summary=trace_summary,
        scenario_df=scenario_df,
        output_dir=out_dir,
        model_version=exp_id,
        dataset_version="v1.0.0-public",
    )

    # Guardar comparativa adicional de acceso portería y benchmark ONNX
    extra = {
        "experiment_id": exp_id,
        "calibrated_conf_val": calibrated_conf,
        "porteria_compliance_metrics": {
            "compliance_coverage": comp_port["compliance_coverage"],
            "error_tiers": comp_port["error_tiers"],
            "rates": comp_port["rates"],
        },
        "pytorch_cpu_latency": lat_summary,
        "onnx_cpu_latency": lat_onnx_summary,
    }
    (out_dir / "oe3_extended_summary.json").write_text(
        json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== RESUMEN FINAL OE3 REAL (TEST NO VISTO — 147 IMÁGENES) ===")
    print(json.dumps({
        "experiment_id": exp_id,
        "global_detection": det_metrics["global"],
        "bootstrap_95_ci": det_metrics["bootstrap_95_ci"],
        "per_class_f1": {k: v["f1"] for k, v in det_metrics["per_class"].items()},
        "per_class_ap50": {k: v["ap50"] for k, v in det_metrics["per_class"].items()},
        "compliance_produccion": {
            "coverage": comp_prod["compliance_coverage"],
            **comp_prod["rates"],
            **comp_prod["error_tiers"],
        },
        "compliance_porteria": {
            "coverage": comp_port["compliance_coverage"],
            **comp_port["rates"],
        },
        "latency_pytorch_cpu": lat_summary,
        "latency_onnx_cpu": lat_onnx_summary,
        "traceability_completeness": trace_summary["completeness_rate"],
        "report_md": str(tech_md),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
