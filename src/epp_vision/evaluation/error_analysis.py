"""Análisis diferenciado de errores críticos de cumplimiento y cobertura (OE3 — Sección 5.2)."""

from __future__ import annotations

from typing import Any

from epp_vision.config import load_eval_config
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.types import Detection, PersonComplianceResult


def evaluate_compliance_and_critical_errors(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    rule_engine: ComplianceRuleEngine | None = None,
    access_point: str = "acceso_produccion_general",
    person_match_iou: float = 0.40,
) -> dict[str, Any]:
    """Evalúa cumplimiento a nivel de persona y clasifica errores en 3 niveles de criticidad.

    Taxonomía exigida por el anteproyecto (Sección 5.2, p. 21):
    1. **Error Crítico (Falso Negativo Crítico)**: Persona SIN EPP requerido clasificada como
       `CUMPLE` o completamente omitida (no detectada).
    2. **Error Operativamente Costoso (Falso Positivo de Incumplimiento)**: Persona que SÍ cumple,
       clasificada como `INCUMPLIMIENTO` (fatiga de alertas, recuperable con revisión humana).
    3. **Error de Baja Criticidad**: Persona que cumple derivada a `REVISION_HUMANA`, o persona
       incumplida marcada como `INCUMPLIMIENTO` pero con discrepancia parcial en cuál EPP faltó.
    """
    rule_engine = rule_engine or ComplianceRuleEngine()
    eval_cfg = load_eval_config()
    weights = eval_cfg["error_criticality_weights"]

    total_gt_persons = 0
    matched_gt_persons = 0
    gt_noncompliant_total = 0
    gt_compliant_total = 0

    # Contadores de matriz de cumplimiento (positivo = INCUMPLIMIENTO)
    tp_noncomp = 0
    tn_comp = 0
    critical_fn_count = 0
    operational_fp_count = 0
    low_criticality_count = 0
    missed_person_critical_fn = 0

    detailed_errors: list[dict[str, Any]] = []

    for img_id in sorted(set(preds_by_img) | set(gts_by_img)):
        # Ground truth evaluado con el mismo motor de reglas sobre cajas reales (conf=1.0)
        gt_results: list[PersonComplianceResult] = rule_engine.evaluate(
            gts_by_img.get(img_id, []), access_point=access_point
        )
        pred_results: list[PersonComplianceResult] = rule_engine.evaluate(
            preds_by_img.get(img_id, []), access_point=access_point
        )

        used_preds: set[int] = set()
        for gt_res in gt_results:
            total_gt_persons += 1
            gt_is_noncomp = gt_res.compliance_status == "INCUMPLIMIENTO"
            if gt_is_noncomp:
                gt_noncompliant_total += 1
            else:
                gt_compliant_total += 1

            # Emparejar persona GT con persona predicha por IoU
            best_iou = 0.0
            best_p_idx = -1
            for p_idx, p_res in enumerate(pred_results):
                if p_idx in used_preds:
                    continue
                iou = gt_res.person_bbox.iou(p_res.person_bbox)
                if iou >= person_match_iou and iou > best_iou:
                    best_iou = iou
                    best_p_idx = p_idx

            if best_p_idx < 0:
                # Persona omitida por el detector -> afecta Cobertura de cumplimiento
                if gt_is_noncomp:
                    critical_fn_count += 1
                    missed_person_critical_fn += 1
                    detailed_errors.append(
                        {
                            "image_id": img_id,
                            "error_tier": "ERROR_CRITICO",
                            "reason": "Persona incumplida no detectada (omisión de persona)",
                            "gt_status": gt_res.compliance_status,
                            "pred_status": "NO_DETECTADA",
                            "gt_missing_ppe": gt_res.missing_ppe,
                            "pred_missing_ppe": [],
                        }
                    )
                else:
                    low_criticality_count += 1
                continue

            used_preds.add(best_p_idx)
            matched_gt_persons += 1
            pred_res = pred_results[best_p_idx]

            if gt_is_noncomp:
                if pred_res.compliance_status == "CUMPLE":
                    critical_fn_count += 1
                    detailed_errors.append(
                        {
                            "image_id": img_id,
                            "error_tier": "ERROR_CRITICO",
                            "reason": "Falso Negativo Crítico: falta EPP obligatorio pero el sistema marcó CUMPLE",
                            "gt_status": gt_res.compliance_status,
                            "pred_status": pred_res.compliance_status,
                            "gt_missing_ppe": gt_res.missing_ppe,
                            "pred_missing_ppe": pred_res.missing_ppe,
                        }
                    )
                else:
                    tp_noncomp += 1
                    if set(gt_res.missing_ppe) != set(pred_res.missing_ppe):
                        low_criticality_count += 1
                        detailed_errors.append(
                            {
                                "image_id": img_id,
                                "error_tier": "BAJA_CRITICIDAD",
                                "reason": "Alerta emitida correctamente, pero con diferencia parcial en el detalle de EPP faltante",
                                "gt_status": gt_res.compliance_status,
                                "pred_status": pred_res.compliance_status,
                                "gt_missing_ppe": gt_res.missing_ppe,
                                "pred_missing_ppe": pred_res.missing_ppe,
                            }
                        )
            else:
                if pred_res.compliance_status == "INCUMPLIMIENTO":
                    operational_fp_count += 1
                    detailed_errors.append(
                        {
                            "image_id": img_id,
                            "error_tier": "OPERATIVAMENTE_COSTOSO",
                            "reason": "Falso Positivo de incumplimiento (recuperable mediante revisión humana)",
                            "gt_status": gt_res.compliance_status,
                            "pred_status": pred_res.compliance_status,
                            "gt_missing_ppe": [],
                            "pred_missing_ppe": pred_res.missing_ppe,
                        }
                    )
                elif pred_res.compliance_status == "REVISION_HUMANA":
                    low_criticality_count += 1
                    tn_comp += 1
                else:
                    tn_comp += 1

    coverage = matched_gt_persons / total_gt_persons if total_gt_persons > 0 else 0.0
    critical_fn_rate = critical_fn_count / gt_noncompliant_total if gt_noncompliant_total > 0 else 0.0
    operational_fp_rate = operational_fp_count / gt_compliant_total if gt_compliant_total > 0 else 0.0

    noncomp_prec = tp_noncomp / (tp_noncomp + operational_fp_count) if (tp_noncomp + operational_fp_count) > 0 else 0.0
    noncomp_rec = tp_noncomp / gt_noncompliant_total if gt_noncompliant_total > 0 else 0.0
    noncomp_f1 = (
        (2 * noncomp_prec * noncomp_rec / (noncomp_prec + noncomp_rec))
        if (noncomp_prec + noncomp_rec) > 0
        else 0.0
    )

    weighted_risk = (
        critical_fn_count * float(weights["critical_fn"])
        + operational_fp_count * float(weights["operational_fp"])
        + low_criticality_count * float(weights["low_criticality"])
    ) / max(total_gt_persons, 1)

    return {
        "access_point": access_point,
        "total_gt_persons": total_gt_persons,
        "matched_gt_persons": matched_gt_persons,
        "compliance_coverage": round(coverage, 4),
        "gt_noncompliant_persons": gt_noncompliant_total,
        "gt_compliant_persons": gt_compliant_total,
        "noncompliance_tp": tp_noncomp,
        "compliant_tn": tn_comp,
        "error_tiers": {
            "critical_fn_count": critical_fn_count,
            "missed_person_critical_fn": missed_person_critical_fn,
            "operational_fp_count": operational_fp_count,
            "low_criticality_count": low_criticality_count,
        },
        "rates": {
            "critical_fn_rate": round(critical_fn_rate, 4),
            "operational_fp_rate": round(operational_fp_rate, 4),
            "noncompliance_precision": round(noncomp_prec, 4),
            "noncompliance_recall": round(noncomp_rec, 4),
            "noncompliance_f1": round(noncomp_f1, 4),
            "weighted_risk_score_per_person": round(weighted_risk, 4),
        },
        "detailed_errors": detailed_errors,
    }
