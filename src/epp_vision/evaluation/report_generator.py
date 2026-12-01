"""Generador automático de gráficos (PNG) e informes técnicos y operativos en Markdown (OE3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray, labels: list[str], output_path: Path
) -> Path:
    arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Referencia (Ground Truth)")
    ax.set_title("Matriz de Confusión de Detección de EPP (IoU >= 0.50)")

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_per_class_metrics(per_class: dict[str, dict[str, Any]], output_path: Path) -> Path:
    classes = list(per_class.keys())
    prec = [per_class[c]["precision"] for c in classes]
    rec = [per_class[c]["recall"] for c in classes]
    f1 = [per_class[c]["f1"] for c in classes]
    ap50 = [per_class[c]["ap50"] for c in classes]

    x = np.arange(len(classes))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - 1.5 * w, prec, w, label="Precisión", color="#2563eb")
    ax.bar(x - 0.5 * w, rec, w, label="Recall", color="#16a34a")
    ax.bar(x + 0.5 * w, f1, w, label="F1-Score", color="#f59e0b")
    ax.bar(x + 1.5 * w, ap50, w, label="AP@0.50", color="#7c3aed")

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("Puntaje [0 - 1]")
    ax.set_title("Desempeño Técnico por Clase Visual (Anexo C)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="upper right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_scenario_robustness(scenario_df: pd.DataFrame, output_path: Path) -> Path | None:
    if scenario_df.empty:
        return None
    labels = [f"{r['dimension']}:{r['scenario_value']}" for _, r in scenario_df.iterrows()]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - 0.2, scenario_df["f1"], 0.4, label="F1 Global", color="#0ea5e9")
    ax.bar(x + 0.2, scenario_df["critical_fn_rate"], 0.4, label="Tasa FN Crítico", color="#dc2626")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Proporción [0 - 1]")
    ax.set_title("Robustez por Escenario Contextual (F1 vs. Tasa de Falsos Negativos Críticos)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_error_criticality(error_tiers: dict[str, int], output_path: Path) -> Path:
    names = ["FN Críticos\n(Sin EPP -> CUMPLE)", "FP Operativos\n(Fatiga alertas)", "Baja Criticidad"]
    vals = [
        error_tiers.get("critical_fn_count", 0),
        error_tiers.get("operational_fp_count", 0),
        error_tiers.get("low_criticality_count", 0),
    ]
    colors = ["#dc2626", "#f59e0b", "#64748b"]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars = ax.bar(names, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Número de casos")
    ax.set_title("Clasificación Diferenciada de Errores por Criticidad (Sección 5.2)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_operational_likert(operational_report: dict[str, Any], output_path: Path) -> Path | None:
    dims = operational_report.get("by_dimension", [])
    if not dims:
        return None
    labels = [d["label"] for d in dims]
    means = [d["mean"] for d in dims]
    stds = [d["std"] for d in dims]
    target = operational_report.get("target_likert_mean", 3.8)

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.barh(y, means, xerr=stds, color="#0d9488", alpha=0.88, capsize=4)
    ax.axvline(target, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Meta aceptación ({target})")
    ax.set_xlim(0, 5.3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Puntaje promedio (Escala Likert 1 a 5)")
    ax.set_title(
        f"Validación Operativa — Anexo A (n={operational_report['num_respondents']} participantes)"
    )
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def generate_technical_report(
    detection_metrics: dict[str, Any],
    compliance_metrics: dict[str, Any],
    latency_summary: dict[str, Any],
    traceability_summary: dict[str, Any],
    scenario_df: pd.DataFrame,
    output_dir: Path,
    model_version: str = "model-v1.0",
    dataset_version: str = "dataset-v1.0",
) -> Path:
    """Genera el Informe de Desempeño Técnico en Markdown + JSON + figuras PNG (OE3)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        detection_metrics["confusion_matrix"],
        detection_metrics["confusion_matrix_labels"],
        fig_dir / "confusion_matrix.png",
    )
    plot_per_class_metrics(detection_metrics["per_class"], fig_dir / "metrics_by_class.png")
    plot_error_criticality(compliance_metrics["error_tiers"], fig_dir / "error_criticality.png")
    scen_fig = plot_scenario_robustness(scenario_df, fig_dir / "scenario_robustness.png")

    g = detection_metrics["global"]
    ci = detection_metrics.get("bootstrap_95_ci", {})
    rates = compliance_metrics["rates"]
    tiers = compliance_metrics["error_tiers"]

    def _ci_str(key: str) -> str:
        if key in ci:
            return f"[{ci[key]['ci_low']:.4f}, {ci[key]['ci_high']:.4f}]"
        return "N/A"

    lines = [
        "# Informe de Desempeño Técnico — Sistema de Detección de EPP (OE3)",
        "",
        f"- **Fecha de generación (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Versión del modelo evaluado:** `{model_version}`",
        f"- **Versión del dataset evaluado:** `{dataset_version}`",
        f"- **Imágenes evaluadas:** {detection_metrics['num_images']}",
        f"- **Personas evaluadas (Ground Truth):** {compliance_metrics['total_gt_persons']}",
        "",
        "## 1. Resumen Ejecutivo de Métricas Globales",
        "",
        "| Métrica | Valor | IC 95% (Bootstrap) | Descripción |",
        "|---|---:|---|---|",
        f"| **mAP@0.50** | {g['map50']:.4f} | — | Exactitud media de detección (IoU ≥ 0.50) |",
        f"| **mAP@0.50:0.95** | {g['map50_95']:.4f} | — | Exactitud media estándar COCO |",
        f"| **Precisión / Factualidad visual** | {g['visual_factuality']:.4f} | {_ci_str('visual_factuality_precision')} | Proporción de detecciones correspondientes a objetos reales |",
        f"| **Recall global** | {g['recall']:.4f} | {_ci_str('global_recall')} | Cobertura sobre objetos reales presentes |",
        f"| **F1-score global** | {g['f1']:.4f} | {_ci_str('global_f1')} | Media armónica Precisión-Recall |",
        f"| **Cobertura de cumplimiento** | {compliance_metrics['compliance_coverage']:.4f} | — | Personas GT evaluadas completamente por el motor de reglas |",
        f"| **Trazabilidad de eventos** | {traceability_summary.get('completeness_rate', 0.0) * 100:.1f}% | — | Registros con 100% de campos obligatorios completos |",
        f"| **Latencia media / p95** | {latency_summary['mean_ms']:.2f} ms / {latency_summary['p95_ms']:.2f} ms | — | Throughput estimado: {latency_summary['estimated_fps']:.1f} FPS |",
        "",
        "## 2. Desempeño por Clase Visual (Anexo C)",
        "",
        "| Clase | Soporte (GT) | TP | FP | FN | Precisión | Recall | F1-score | AP@0.50 | AP@0.50:0.95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, m in detection_metrics["per_class"].items():
        lines.append(
            f"| `{cname}` | {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['ap50']:.4f} | {m['ap50_95']:.4f} |"
        )

    lines.extend(
        [
            "",
            "![Desempeño por clase](figures/metrics_by_class.png)",
            "",
            "![Matriz de confusión](figures/confusion_matrix.png)",
            "",
            "## 3. Análisis Diferenciado de Errores Críticos de Seguridad (Sección 5.2)",
            "",
            "| Nivel de Criticidad | Cantidad | Tasa / Indicador | Interpretación Operativa |",
            "|---|---:|---:|---|",
            f"| **Errores Críticos (FN Crítico)** | {tiers['critical_fn_count']} | {rates['critical_fn_rate']:.4f} | Persona SIN EPP requerido marcada como CUMPLE o no detectada |",
            f"| **Errores Operativamente Costosos (FP)** | {tiers['operational_fp_count']} | {rates['operational_fp_rate']:.4f} | Alerta sobre persona que SÍ cumple (recuperable con revisión humana) |",
            f"| **Errores de Baja Criticidad** | {tiers['low_criticality_count']} | — | Revisión humana preventiva o diferencia parcial de detalle |",
            f"| **Puntaje de Riesgo Ponderado / Persona** | — | {rates['weighted_risk_score_per_person']:.4f} | Ponderación 5.0×FN Crítico + 1.5×FP + 0.5×Bajo |",
            "",
            "![Criticidad de errores](figures/error_criticality.png)",
            "",
            "## 4. Robustez por Escenario Contextual",
            "",
        ]
    )

    if not scenario_df.empty:
        lines.append(
            "| Dimensión | Escenario | Imágenes | mAP@0.50 | F1 | Factualidad | Cobertura | Tasa FN Crítico | Caída F1 vs. Mejor |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in scenario_df.iterrows():
            lines.append(
                f"| {row['dimension']} | `{row['scenario_value']}` | {int(row['num_images'])} | "
                f"{row['map50']:.4f} | {row['f1']:.4f} | {row['visual_factuality']:.4f} | "
                f"{row['compliance_coverage']:.4f} | {row['critical_fn_rate']:.4f} | {row['f1_drop_vs_best']:.4f} |"
            )
        if scen_fig is not None:
            lines.extend(["", "![Robustez por escenario](figures/scenario_robustness.png)"])
    else:
        lines.append("_Sin metadatos de escenarios contextuales registrados para esta corrida._")

    md_path = output_dir / "informe_desempeno_tecnico.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Guardar respaldo estructurado JSON reproducible
    payload = {
        "model_version": model_version,
        "dataset_version": dataset_version,
        "detection": detection_metrics,
        "compliance": compliance_metrics,
        "latency": latency_summary,
        "traceability": traceability_summary,
        "scenarios": scenario_df.to_dict(orient="records") if not scenario_df.empty else [],
    }
    (output_dir / "technical_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return md_path


def generate_operational_report(
    operational_report: dict[str, Any], output_dir: Path
) -> Path:
    """Genera el Informe de Viabilidad Operativa (Anexo A) y Triangulación en Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    op_fig = plot_operational_likert(operational_report, fig_dir / "operational_likert.png")

    lines = [
        "# Informe de Viabilidad Operativa — Instrumento Anexo A (OE3)",
        "",
        f"- **Fecha de generación (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Participantes evaluados (n):** {operational_report['num_respondents']}",
        f"- **Promedio general (Escala 1–5):** {operational_report['overall_mean']:.2f}",
        f"- **Consistencia interna (Alfa de Cronbach):** {operational_report['cronbach_alpha']}",
        f"- **Cumple meta operativa (≥ {operational_report.get('target_likert_mean', 3.8)}):** "
        f"{'SÍ' if operational_report['meets_operational_target'] else 'NO'}",
        "",
        "## 1. Estadística Descriptiva por Criterio (Anexo A)",
        "",
        "| Criterio de Evaluación | n | Media | Mediana | Desv. Est. | IQR | % Favorable (≥4) | Meta |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for d in operational_report["by_dimension"]:
        lines.append(
            f"| {d['label']} | {d['n']} | {d['mean']:.2f} | {d['median']:.2f} | "
            f"{d['std']:.2f} | {d['iqr']:.2f} | {d['favorable_pct']:.1f}% | "
            f"{'Cumple' if d['meets_target'] else 'Mejorar'} |"
        )

    if op_fig is not None:
        lines.extend(["", "![Validación operativa Likert](figures/operational_likert.png)"])

    if operational_report["by_role"]:
        lines.extend(
            [
                "",
                "## 2. Desagregación por Área / Rol Participante",
                "",
                "| Rol | n | Media Global | Claridad | Utilidad | Trazabilidad | Facilidad | Confianza | Adopción |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in operational_report["by_role"]:
            lines.append(
                f"| {r['role']} | {r['n']} | {r['overall_mean']:.2f} | "
                f"{r.get('claridad_alertas', 0):.2f} | {r.get('utilidad_operativa', 0):.2f} | "
                f"{r.get('trazabilidad', 0):.2f} | {r.get('facilidad_uso', 0):.2f} | "
                f"{r.get('confianza', 0):.2f} | {r.get('adopcion_potencial', 0):.2f} |"
            )

    if operational_report["triangulation"]:
        lines.extend(
            [
                "",
                "## 3. Triangulación Técnico-Operativa",
                "",
                "| Eje de Análisis | Evidencia Técnica | Evidencia Operativa (Anexo A) | Diagnóstico |",
                "|---|---|---|---|",
            ]
        )
        for t in operational_report["triangulation"]:
            lines.append(
                f"| {t['eje']} | {t['metrica_tecnica']} | {t['metrica_operativa']} | **{t['estado']}** |"
            )

    md_path = output_dir / "informe_viabilidad_operativa.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "operational_metrics.json").write_text(
        json.dumps(operational_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return md_path
