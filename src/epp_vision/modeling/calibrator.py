"""Calibración de umbrales de confianza en validación para reducir Falsos Negativos críticos (OE2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from epp_vision.types import Detection


@dataclass(frozen=True)
class ThresholdCalibrationResult:
    class_name: str
    optimal_threshold: float
    precision: float
    recall: float
    f_beta: float
    tp: int
    fp: int
    fn: int


def _match_detections_for_class(
    preds: Sequence[Detection],
    gts: Sequence[Detection],
    iou_threshold: float = 0.50,
) -> tuple[int, int, int]:
    """Empareja predicciones vs ground truth de una misma imagen y clase (greedy por confianza)."""
    sorted_preds = sorted(preds, key=lambda d: d.confidence, reverse=True)
    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    for pred in sorted_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gts):
            if idx in matched_gt:
                continue
            iou = pred.bbox.iou(gt.bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1

    fn = len(gts) - len(matched_gt)
    return tp, fp, fn


def calibrate_confidence_thresholds(
    val_predictions_by_image: dict[str, list[Detection]],
    val_ground_truths_by_image: dict[str, list[Detection]],
    class_names: Sequence[str],
    beta_by_class: dict[str, float] | None = None,
    iou_threshold: float = 0.50,
    threshold_grid: Sequence[float] | None = None,
) -> dict[str, ThresholdCalibrationResult]:
    """Encuentra el umbral de confianza óptimo por clase en la partición de VALIDACIÓN.

    Nota de seguridad industrial (Anexo B y Sección 5.2):
    - En la detección de EPP, un Falso Positivo de un EPP (decir que alguien LLEVA casco
      cuando NO lo lleva) provoca un **Falso Negativo Crítico de Incumplimiento** (marcar CUMPLE
      cuando falta el EPP). Por tanto, para EPP críticos, priorizar alta Precisión del objeto
      EPP (`beta < 1.0`, ej. `0.7`) evita acreditar un EPP inexistente, mientras que para
      `persona` priorizar alto Recall (`beta = 1.5`) asegura que ningún trabajador pase sin ser
      evaluado por el motor de reglas.
    """
    grid = list(threshold_grid) if threshold_grid is not None else [
        round(float(x), 2) for x in np.arange(0.15, 0.86, 0.05)
    ]
    default_betas = {
        "persona": 1.5,   # Prioriza recall: detectar a todas las personas que ingresan
        "casco": 0.75,    # Prioriza precisión: evitar acreditar casco falso -> menos FN críticos
        "chaleco": 0.80,
        "gafas": 0.85,
        "guantes": 0.85,
        "proteccion_auditiva": 0.85,
    }
    betas = {**default_betas, **(beta_by_class or {})}

    image_ids = sorted(set(val_predictions_by_image) | set(val_ground_truths_by_image))
    results: dict[str, ThresholdCalibrationResult] = {}

    for cname in class_names:
        beta = betas.get(cname, 1.0)
        beta_sq = beta * beta
        best_res: ThresholdCalibrationResult | None = None

        for thr in grid:
            total_tp = total_fp = total_fn = 0
            for img_id in image_ids:
                preds = [
                    d
                    for d in val_predictions_by_image.get(img_id, [])
                    if d.class_name == cname and d.confidence >= thr
                ]
                gts = [d for d in val_ground_truths_by_image.get(img_id, []) if d.class_name == cname]
                tp, fp, fn = _match_detections_for_class(preds, gts, iou_threshold=iou_threshold)
                total_tp += tp
                total_fp += fp
                total_fn += fn

            prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            denom = beta_sq * prec + rec
            f_beta = ((1.0 + beta_sq) * prec * rec / denom) if denom > 0 else 0.0

            candidate = ThresholdCalibrationResult(
                class_name=cname,
                optimal_threshold=thr,
                precision=round(prec, 4),
                recall=round(rec, 4),
                f_beta=round(f_beta, 4),
                tp=total_tp,
                fp=total_fp,
                fn=total_fn,
            )
            if best_res is None or candidate.f_beta > best_res.f_beta:
                best_res = candidate

        assert best_res is not None
        results[cname] = best_res

    return results
