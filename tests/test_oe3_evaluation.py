"""Pruebas unitarias y de integración para OE3 (Métricas técnicas, FN críticos, escenarios y Anexo A)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from epp_vision.evaluation.error_analysis import evaluate_compliance_and_critical_errors
from epp_vision.evaluation.metrics import compute_detection_metrics, compute_latency_summary
from epp_vision.evaluation.operational_eval import (
    analyze_operational_viability,
    compute_cronbach_alpha,
)
from epp_vision.evaluation.report_generator import (
    generate_operational_report,
    generate_technical_report,
)
from epp_vision.evaluation.scenario_eval import evaluate_robustness_by_scenario
from epp_vision.types import BoundingBox, Detection


def test_detection_metrics_and_bootstrap() -> None:
    gts = {
        "img1": [
            Detection(0, "persona", 1.0, BoundingBox(10, 10, 110, 250)),
            Detection(1, "casco", 1.0, BoundingBox(30, 10, 90, 50)),
        ],
        "img2": [
            Detection(0, "persona", 1.0, BoundingBox(20, 10, 120, 250)),
            Detection(1, "casco", 1.0, BoundingBox(40, 10, 100, 50)),
        ],
    }
    preds = {
        "img1": [
            Detection(0, "persona", 0.95, BoundingBox(12, 12, 108, 248)),
            Detection(1, "casco", 0.88, BoundingBox(31, 11, 89, 49)),
        ],
        "img2": [
            Detection(0, "persona", 0.91, BoundingBox(20, 12, 118, 248)),
            # Falta casco en img2 -> 1 FN
        ],
    }
    res = compute_detection_metrics(
        preds, gts, class_names=["persona", "casco"], bootstrap_iterations=100
    )
    assert res["global"]["tp"] == 3
    assert res["global"]["fp"] == 0
    assert res["global"]["fn"] == 1
    assert res["global"]["visual_factuality"] == 1.0
    assert "global_f1" in res["bootstrap_95_ci"]


def test_critical_false_negative_detection() -> None:
    # Persona SIN casco en GT, pero detector alucina casco -> FALSO NEGATIVO CRÍTICO
    gts = {
        "img1": [
            Detection(0, "persona", 1.0, BoundingBox(50, 50, 170, 350)),
            Detection(2, "chaleco", 1.0, BoundingBox(65, 140, 155, 255)),
            Detection(3, "gafas", 1.0, BoundingBox(85, 95, 135, 118)),
        ]
    }
    preds = {
        "img1": [
            Detection(0, "persona", 0.95, BoundingBox(50, 50, 170, 350)),
            Detection(1, "casco", 0.80, BoundingBox(75, 45, 145, 100)),  # Falso casco!
            Detection(2, "chaleco", 0.90, BoundingBox(65, 140, 155, 255)),
            Detection(3, "gafas", 0.85, BoundingBox(85, 95, 135, 118)),
        ]
    }
    comp = evaluate_compliance_and_critical_errors(preds, gts, access_point="acceso_produccion_general")
    assert comp["error_tiers"]["critical_fn_count"] == 1
    assert comp["rates"]["critical_fn_rate"] == 1.0
    assert comp["compliance_coverage"] == 1.0


def test_scenario_eval_operational_eval_and_report_generation(tmp_path: Path) -> None:
    gts = {
        "img_a": [
            Detection(0, "persona", 1.0, BoundingBox(50, 50, 170, 350)),
            Detection(1, "casco", 1.0, BoundingBox(75, 45, 145, 100)),
            Detection(2, "chaleco", 1.0, BoundingBox(65, 140, 155, 255)),
            Detection(3, "gafas", 1.0, BoundingBox(85, 95, 135, 118)),
        ],
        "img_b": [
            Detection(0, "persona", 1.0, BoundingBox(50, 50, 170, 350)),
            Detection(2, "chaleco", 1.0, BoundingBox(65, 140, 155, 255)),
        ],
    }
    preds = gts
    meta_df = pd.DataFrame(
        [
            {"image_id": "img_a", "scenario_iluminacion": "normal"},
            {"image_id": "img_b", "scenario_iluminacion": "baja"},
        ]
    )

    det_m = compute_detection_metrics(preds, gts, ["persona", "casco", "chaleco", "gafas"], bootstrap_iterations=50)
    comp_m = evaluate_compliance_and_critical_errors(preds, gts)
    scen_df = evaluate_robustness_by_scenario(preds, gts, meta_df, ["persona", "casco", "chaleco", "gafas"])
    lat = compute_latency_summary([18.5, 22.1, 19.4, 25.0])
    assert len(scen_df) == 2
    assert lat["estimated_fps"] > 30

    surveys = pd.DataFrame(
        [
            {
                "respondent_role": "SST",
                "claridad_alertas": 5,
                "utilidad_operativa": 5,
                "trazabilidad": 5,
                "facilidad_uso": 4,
                "confianza": 4,
                "adopcion_potencial": 5,
            },
            {
                "respondent_role": "Vigilancia",
                "claridad_alertas": 4,
                "utilidad_operativa": 4,
                "trazabilidad": 4,
                "facilidad_uso": 4,
                "confianza": 4,
                "adopcion_potencial": 4,
            },
            {
                "respondent_role": "Tecnologia",
                "claridad_alertas": 5,
                "utilidad_operativa": 5,
                "trazabilidad": 5,
                "facilidad_uso": 5,
                "confianza": 5,
                "adopcion_potencial": 5,
            },
        ]
    )
    alpha = compute_cronbach_alpha(
        surveys[
            [
                "claridad_alertas",
                "utilidad_operativa",
                "trazabilidad",
                "facilidad_uso",
                "confianza",
                "adopcion_potencial",
            ]
        ]
    )
    assert alpha is not None and alpha > 0.7

    op_rep = analyze_operational_viability(
        surveys,
        technical_summary={
            "detection": det_m,
            "compliance": comp_m,
            "latency": lat,
            "traceability": {"completeness_rate": 1.0},
        },
    )
    assert op_rep["meets_operational_target"] is True
    assert len(op_rep["triangulation"]) == 4

    tech_md = generate_technical_report(det_m, comp_m, lat, {"completeness_rate": 1.0}, scen_df, tmp_path)
    op_md = generate_operational_report(op_rep, tmp_path)
    assert tech_md.exists()
    assert op_md.exists()
    assert (tmp_path / "figures" / "confusion_matrix.png").exists()
    assert (tmp_path / "figures" / "operational_likert.png").exists()
