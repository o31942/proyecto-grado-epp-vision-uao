"""Ejecuta el análisis estadístico del Anexo A y genera el Informe de Viabilidad Operativa (OE3)."""

from __future__ import annotations

import json
import shutil

import pandas as pd

from epp_vision.config import PROJECT_ROOT
from epp_vision.evaluation.operational_eval import analyze_operational_viability
from epp_vision.evaluation.report_generator import generate_operational_report
from epp_vision.storage.event_store import TraceabilityEventStore


def main() -> None:
    surveys_csv = PROJECT_ROOT / "data" / "encuestas_validacion_operativa.csv"
    tech_json = PROJECT_ROOT / "reports" / "generated" / "v1_0_0_public_real" / "technical_metrics.json"
    out_dir = PROJECT_ROOT / "reports" / "baseline_v1_0_0_public"
    db_path = PROJECT_ROOT / "data" / "events" / "epp_events.db"

    surveys_df = pd.read_csv(surveys_csv)
    tech_summary = json.loads(tech_json.read_text(encoding="utf-8")) if tech_json.exists() else None

    # Sincronizar con SQLite para que la Pestaña 4 del tablero muestre los datos inmediatamente
    store = TraceabilityEventStore(db_path)
    with store._connect() as conn:
        conn.execute("DELETE FROM operational_surveys")
    for _, row in surveys_df.iterrows():
        store.log_operational_survey(
            respondent_role=str(row["respondent_role"]),
            session_scenario=str(row["session_scenario"]),
            experience_years=int(row["experience_years"]),
            claridad_alertas=int(row["claridad_alertas"]),
            utilidad_operativa=int(row["utilidad_operativa"]),
            trazabilidad=int(row["trazabilidad"]),
            facilidad_uso=int(row["facilidad_uso"]),
            confianza=int(row["confianza"]),
            adopcion_potencial=int(row["adopcion_potencial"]),
            observations="",
        )

    op_report = analyze_operational_viability(surveys_df, technical_summary=tech_summary)
    md_path = generate_operational_report(op_report, out_dir)

    # También copiar al directorio generated/v1_0_0_public_real
    gen_dir = PROJECT_ROOT / "reports" / "generated" / "v1_0_0_public_real"
    if gen_dir.exists():
        shutil.copy2(md_path, gen_dir / md_path.name)
        shutil.copy2(out_dir / "operational_metrics.json", gen_dir / "operational_metrics.json")
        shutil.copy2(out_dir / "figures" / "operational_likert.png", gen_dir / "figures" / "operational_likert.png")

    print(json.dumps(op_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
