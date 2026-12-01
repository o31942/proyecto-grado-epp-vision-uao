"""Evaluación de robustez por escenario contextual (OE3 — Sección 5.1 y 5.2)."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from epp_vision.evaluation.error_analysis import evaluate_compliance_and_critical_errors
from epp_vision.evaluation.metrics import compute_detection_metrics
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.types import Detection


def evaluate_robustness_by_scenario(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    metadata_df: pd.DataFrame,
    class_names: Sequence[str],
    scenario_columns: Sequence[str] | None = None,
    rule_engine: ComplianceRuleEngine | None = None,
    access_point: str = "acceso_produccion_general",
) -> pd.DataFrame:
    """Calcula métricas técnicas y errores críticos desagregados por variable contextual.

    Permite detectar degradación de desempeño por iluminación, distancia, oclusión,
    densidad de personas o tipo de uniforme (mitigación de sesgo visual del Anexo B).
    """
    rule_engine = rule_engine or ComplianceRuleEngine()
    if scenario_columns is None:
        scenario_columns = [c for c in metadata_df.columns if c.startswith("scenario_")]

    rows: list[dict[str, Any]] = []
    valid_ids = set(preds_by_img) | set(gts_by_img)

    for col in scenario_columns:
        if col not in metadata_df.columns:
            continue
        dim_label = col.replace("scenario_", "")
        slice_metrics: list[dict[str, Any]] = []

        for val, grp in metadata_df.groupby(col):
            ids = [str(iid) for iid in grp["image_id"].tolist() if str(iid) in valid_ids]
            if not ids:
                continue
            sub_preds = {iid: preds_by_img.get(iid, []) for iid in ids}
            sub_gts = {iid: gts_by_img.get(iid, []) for iid in ids}

            det_m = compute_detection_metrics(
                sub_preds,
                sub_gts,
                class_names=class_names,
                bootstrap_iterations=0,
            )
            comp_m = evaluate_compliance_and_critical_errors(
                sub_preds, sub_gts, rule_engine=rule_engine, access_point=access_point
            )
            slice_metrics.append(
                {
                    "dimension": dim_label,
                    "scenario_value": str(val),
                    "num_images": len(ids),
                    "map50": det_m["global"]["map50"],
                    "precision": det_m["global"]["precision"],
                    "recall": det_m["global"]["recall"],
                    "f1": det_m["global"]["f1"],
                    "visual_factuality": det_m["global"]["visual_factuality"],
                    "compliance_coverage": comp_m["compliance_coverage"],
                    "critical_fn_rate": comp_m["rates"]["critical_fn_rate"],
                    "operational_fp_rate": comp_m["rates"]["operational_fp_rate"],
                }
            )

        if slice_metrics:
            best_f1 = max(r["f1"] for r in slice_metrics)
            for r in slice_metrics:
                r["f1_drop_vs_best"] = round(best_f1 - r["f1"], 4)
            rows.extend(slice_metrics)

    return pd.DataFrame(rows)
