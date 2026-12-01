"""Evaluación de viabilidad operativa (Anexo A — Escala Likert 1-5) y triangulación (OE3)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from epp_vision.config import load_eval_config


def compute_cronbach_alpha(items_df: pd.DataFrame) -> float | None:
    """Calcula el coeficiente Alfa de Cronbach para evaluar consistencia interna del Anexo A."""
    numeric = items_df.dropna().astype(float)
    n_obs, k = numeric.shape
    if n_obs < 2 or k < 2:
        return None
    item_vars = numeric.var(axis=0, ddof=1)
    total_var = numeric.sum(axis=1).var(ddof=1)
    if total_var <= 0.0:
        return 1.0
    alpha = (k / (k - 1.0)) * (1.0 - (item_vars.sum() / total_var))
    return round(float(alpha), 4)


def analyze_operational_viability(
    surveys_df: pd.DataFrame,
    technical_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analiza resultados del instrumento Likert (Anexo A) y los triangula con métricas técnicas."""
    eval_cfg = load_eval_config()
    dims = eval_cfg["operational_survey_dimensions"]
    dim_keys = [d["key"] for d in dims]
    target_likert = float(eval_cfg["acceptance_targets"]["min_operational_likert_mean"])

    if surveys_df.empty:
        return {
            "num_respondents": 0,
            "cronbach_alpha": None,
            "overall_mean": 0.0,
            "meets_operational_target": False,
            "by_dimension": [],
            "by_role": [],
            "triangulation": [],
        }

    by_dimension: list[dict[str, Any]] = []
    for d in dims:
        key = d["key"]
        if key not in surveys_df.columns:
            continue
        series = surveys_df[key].dropna().astype(float)
        if series.empty:
            continue
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        by_dimension.append(
            {
                "key": key,
                "label": d["label"],
                "question": d["question"],
                "n": int(len(series)),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 2),
                "iqr": round(q3 - q1, 2),
                "min": int(series.min()),
                "max": int(series.max()),
                "favorable_pct": round(float((series >= 4).mean() * 100.0), 1),
                "meets_target": bool(series.mean() >= target_likert),
            }
        )

    present_keys = [k for k in dim_keys if k in surveys_df.columns]
    overall_mean = round(float(surveys_df[present_keys].mean().mean()), 2) if present_keys else 0.0
    alpha = compute_cronbach_alpha(surveys_df[present_keys]) if present_keys else None

    by_role: list[dict[str, Any]] = []
    if "respondent_role" in surveys_df.columns and present_keys:
        for role, grp in surveys_df.groupby("respondent_role"):
            by_role.append(
                {
                    "role": str(role),
                    "n": int(len(grp)),
                    "overall_mean": round(float(grp[present_keys].mean().mean()), 2),
                    **{k: round(float(grp[k].mean()), 2) for k in present_keys},
                }
            )

    # Triangulación técnico-operativa (Sección 5.1 p. 20)
    triangulation: list[dict[str, Any]] = []
    if technical_summary:
        targets = eval_cfg["acceptance_targets"]
        det_g = technical_summary.get("detection", {}).get("global", {})
        comp = technical_summary.get("compliance", {})
        lat = technical_summary.get("latency", {})
        trace = technical_summary.get("traceability", {})

        dim_lookup = {d["key"]: d["mean"] for d in by_dimension}
        triangulation = [
            {
                "eje": "Detección visual vs. Confianza operativa",
                "metrica_tecnica": f"mAP@0.5={det_g.get('map50', 0):.3f}, Factualidad={det_g.get('visual_factuality', 0):.3f}",
                "metrica_operativa": f"Confianza Likert={dim_lookup.get('confianza', 0):.2f}/5",
                "estado": "ALINEADO"
                if det_g.get("map50", 0) >= targets["min_map50_global"]
                and dim_lookup.get("confianza", 0) >= target_likert
                else "REQUIERE_MEJORA",
            },
            {
                "eje": "Control de errores críticos vs. Claridad de alertas",
                "metrica_tecnica": f"Tasa FN Crítico={comp.get('rates', {}).get('critical_fn_rate', 0):.3f}, Cobertura={comp.get('compliance_coverage', 0):.3f}",
                "metrica_operativa": f"Claridad alertas={dim_lookup.get('claridad_alertas', 0):.2f}/5",
                "estado": "ALINEADO"
                if comp.get("rates", {}).get("critical_fn_rate", 1.0) <= targets["max_critical_fn_rate"]
                and dim_lookup.get("claridad_alertas", 0) >= target_likert
                else "REQUIERE_MEJORA",
            },
            {
                "eje": "Registro auditable vs. Trazabilidad percibida",
                "metrica_tecnica": f"Completitud registro={trace.get('completeness_rate', 0) * 100:.1f}%",
                "metrica_operativa": f"Trazabilidad Likert={dim_lookup.get('trazabilidad', 0):.2f}/5",
                "estado": "ALINEADO"
                if trace.get("completeness_rate", 0) >= targets["min_traceability_completeness"]
                and dim_lookup.get("trazabilidad", 0) >= target_likert
                else "REQUIERE_MEJORA",
            },
            {
                "eje": "Eficiencia en ingreso vs. Utilidad y adopción",
                "metrica_tecnica": f"Latencia p95={lat.get('p95_ms', 0):.1f} ms ({lat.get('estimated_fps', 0):.1f} FPS)",
                "metrica_operativa": f"Utilidad={dim_lookup.get('utilidad_operativa', 0):.2f}/5, Adopción={dim_lookup.get('adopcion_potencial', 0):.2f}/5",
                "estado": "ALINEADO"
                if lat.get("p95_ms", 9999) <= targets["max_latency_p95_ms"]
                and dim_lookup.get("adopcion_potencial", 0) >= target_likert
                else "REQUIERE_MEJORA",
            },
        ]

    return {
        "num_respondents": int(len(surveys_df)),
        "cronbach_alpha": alpha,
        "overall_mean": overall_mean,
        "target_likert_mean": target_likert,
        "meets_operational_target": bool(overall_mean >= target_likert),
        "by_dimension": by_dimension,
        "by_role": by_role,
        "triangulation": triangulation,
    }
