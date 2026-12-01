"""Métricas técnicas de detección de objetos, factualidad visual, latencia y bootstrap 95% CI (OE3)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from epp_vision.types import Detection


def _compute_ap_all_points(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Calcula Average Precision usando interpolación continua estándar (COCO/VOC2010+)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _evaluate_class_at_iou(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    class_name: str,
    iou_threshold: float,
) -> dict[str, Any]:
    """Calcula TP, FP, FN, Precision, Recall, F1 y AP para una clase a un umbral IoU dado."""
    all_preds: list[tuple[str, Detection]] = []
    gt_boxes_by_img: dict[str, list[Detection]] = {}
    total_gts = 0

    for img_id in set(preds_by_img) | set(gts_by_img):
        cls_gts = [g for g in gts_by_img.get(img_id, []) if g.class_name == class_name]
        gt_boxes_by_img[img_id] = cls_gts
        total_gts += len(cls_gts)
        for p in preds_by_img.get(img_id, []):
            if p.class_name == class_name:
                all_preds.append((img_id, p))

    all_preds.sort(key=lambda item: item[1].confidence, reverse=True)
    matched: dict[str, set[int]] = {img_id: set() for img_id in gt_boxes_by_img}

    tps = np.zeros(len(all_preds), dtype=np.float64)
    fps = np.zeros(len(all_preds), dtype=np.float64)

    for idx, (img_id, pred) in enumerate(all_preds):
        gts = gt_boxes_by_img.get(img_id, [])
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, gt in enumerate(gts):
            if g_idx in matched[img_id]:
                continue
            iou = pred.bbox.iou(gt.bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_gt_idx >= 0:
            matched[img_id].add(best_gt_idx)
            tps[idx] = 1.0
        else:
            fps[idx] = 1.0

    tp_total = int(np.sum(tps))
    fp_total = int(np.sum(fps))
    fn_total = total_gts - tp_total

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / total_gts if total_gts > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if total_gts > 0 and len(all_preds) > 0:
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        rec_curve = cum_tp / total_gts
        prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap = _compute_ap_all_points(rec_curve, prec_curve)
    else:
        ap = 0.0

    return {
        "class_name": class_name,
        "support": total_gts,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap": round(ap, 4),
    }


def compute_confusion_matrix(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    class_names: Sequence[str],
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, list[str]]:
    """Construye matriz de confusión de detección (filas=GT, columnas=Predicción + background)."""
    labels = list(class_names) + ["background"]
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    bg_idx = len(class_names)
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    for img_id in set(preds_by_img) | set(gts_by_img):
        gts = list(gts_by_img.get(img_id, []))
        preds = sorted(preds_by_img.get(img_id, []), key=lambda d: d.confidence, reverse=True)
        matched_gt: set[int] = set()

        for pred in preds:
            if pred.class_name not in name_to_idx:
                continue
            p_idx = name_to_idx[pred.class_name]
            best_iou = 0.0
            best_g = -1
            for g_i, gt in enumerate(gts):
                if g_i in matched_gt or gt.class_name not in name_to_idx:
                    continue
                iou = pred.bbox.iou(gt.bbox)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_g = g_i
            if best_g >= 0:
                matched_gt.add(best_g)
                g_idx = name_to_idx[gts[best_g].class_name]
                matrix[g_idx, p_idx] += 1
            else:
                matrix[bg_idx, p_idx] += 1

        for g_i, gt in enumerate(gts):
            if g_i not in matched_gt and gt.class_name in name_to_idx:
                matrix[name_to_idx[gt.class_name], bg_idx] += 1

    return matrix, labels


def _bootstrap_image_metrics(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    class_names: Sequence[str],
    iou_threshold: float = 0.50,
    n_bootstraps: int = 500,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Calcula intervalos de confianza bootstrap al 95% a nivel de imagen (ml-best-practices)."""
    image_ids = sorted(set(preds_by_img) | set(gts_by_img))
    if len(image_ids) < 2 or n_bootstraps <= 0:
        return {}

    # Precalcular (tp, fp, fn) por imagen para acelerar el remuestreo bootstrap
    per_img_counts = np.zeros((len(image_ids), 3), dtype=np.int64)
    for idx, img_id in enumerate(image_ids):
        img_tp = img_fp = img_fn = 0
        for cname in class_names:
            sub_p = {img_id: preds_by_img.get(img_id, [])}
            sub_g = {img_id: gts_by_img.get(img_id, [])}
            res = _evaluate_class_at_iou(sub_p, sub_g, cname, iou_threshold)
            img_tp += res["tp"]
            img_fp += res["fp"]
            img_fn += res["fn"]
        per_img_counts[idx] = (img_tp, img_fp, img_fn)

    rng = np.random.default_rng(seed)
    n = len(image_ids)
    precs = np.empty(n_bootstraps)
    recs = np.empty(n_bootstraps)
    f1s = np.empty(n_bootstraps)

    for b in range(n_bootstraps):
        sample_idx = rng.integers(0, n, size=n)
        sums = per_img_counts[sample_idx].sum(axis=0)
        tp, fp, fn = float(sums[0]), float(sums[1]), float(sums[2])
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs[b] = p
        recs[b] = r
        f1s[b] = f

    alpha = (1.0 - confidence_level) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0
    return {
        "visual_factuality_precision": {
            "ci_low": round(float(np.percentile(precs, lo_q)), 4),
            "ci_high": round(float(np.percentile(precs, hi_q)), 4),
        },
        "global_recall": {
            "ci_low": round(float(np.percentile(recs, lo_q)), 4),
            "ci_high": round(float(np.percentile(recs, hi_q)), 4),
        },
        "global_f1": {
            "ci_low": round(float(np.percentile(f1s, lo_q)), 4),
            "ci_high": round(float(np.percentile(f1s, hi_q)), 4),
        },
    }


def compute_detection_metrics(
    preds_by_img: dict[str, list[Detection]],
    gts_by_img: dict[str, list[Detection]],
    class_names: Sequence[str],
    iou_threshold: float = 0.50,
    coco_iou_thresholds: Sequence[float] | None = None,
    bootstrap_iterations: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula el conjunto completo de métricas técnicas de detección exigidas en OE3."""
    coco_thrs = list(coco_iou_thresholds) if coco_iou_thresholds else [
        round(0.50 + 0.05 * i, 2) for i in range(10)
    ]

    per_class: dict[str, dict[str, Any]] = {}
    ap50_values: list[float] = []
    ap50_95_values: list[float] = []

    total_tp = total_fp = total_fn = 0

    for cname in class_names:
        res50 = _evaluate_class_at_iou(preds_by_img, gts_by_img, cname, iou_threshold)
        coco_aps = [
            _evaluate_class_at_iou(preds_by_img, gts_by_img, cname, thr)["ap"]
            for thr in coco_thrs
        ]
        ap50_95 = float(np.mean(coco_aps)) if coco_aps else 0.0
        res50["ap50"] = res50.pop("ap")
        res50["ap50_95"] = round(ap50_95, 4)
        per_class[cname] = res50

        if res50["support"] > 0:
            ap50_values.append(res50["ap50"])
            ap50_95_values.append(ap50_95)

        total_tp += res50["tp"]
        total_fp += res50["fp"]
        total_fn += res50["fn"]

    global_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    global_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    global_f1 = (
        (2 * global_prec * global_rec / (global_prec + global_rec))
        if (global_prec + global_rec) > 0
        else 0.0
    )

    cm, cm_labels = compute_confusion_matrix(preds_by_img, gts_by_img, class_names, iou_threshold)
    cis = _bootstrap_image_metrics(
        preds_by_img,
        gts_by_img,
        class_names,
        iou_threshold=iou_threshold,
        n_bootstraps=bootstrap_iterations,
        seed=seed,
    )

    return {
        "num_images": len(set(preds_by_img) | set(gts_by_img)),
        "global": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(global_prec, 4),
            "recall": round(global_rec, 4),
            "f1": round(global_f1, 4),
            "map50": round(float(np.mean(ap50_values)) if ap50_values else 0.0, 4),
            "map50_95": round(float(np.mean(ap50_95_values)) if ap50_95_values else 0.0, 4),
            # Métrica específica del anteproyecto (p. 17): Factualidad visual
            "visual_factuality": round(global_prec, 4),
        },
        "bootstrap_95_ci": cis,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": cm_labels,
    }


def compute_latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Calcula estadísticas de latencia (ms) y throughput estimado (FPS)."""
    if not latencies_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
            "estimated_fps": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "count": int(len(arr)),
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "estimated_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }
