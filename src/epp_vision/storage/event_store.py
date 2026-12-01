"""Registro estructurado de eventos de cumplimiento, trazabilidad y validación humana (SQLite).

Cumple exactamente con los atributos de trazabilidad definidos en Sección 4.3 (pp. 16-17):
- Fecha/hora UTC
- Punto de acceso y cámara
- Clases detectadas y niveles de confianza
- Regla aplicada y versiones (modelo, dataset, reglas)
- Estado de cumplimiento y nivel de alerta
- Evidencia asociada (anonimizada)
- Estado de validación humana (Human-in-the-Loop)

También almacena respuestas del Instrumento de Validación Operativa (Anexo A).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from epp_vision.types import PersonComplianceResult

MANDATORY_TRACEABILITY_FIELDS = (
    "event_id",
    "timestamp_utc",
    "access_point",
    "camera_id",
    "model_version",
    "dataset_version",
    "rules_version",
    "rule_applied",
    "detected_classes_json",
    "confidences_json",
    "required_ppe_json",
    "compliance_status",
    "alert_level",
)

VALID_HUMAN_STATUSES = {"PENDIENTE", "CONFIRMADO", "FALSO_POSITIVO", "FALSO_NEGATIVO", "NO_APLICA"}


class TraceabilityEventStore:
    """Base de datos SQLite para trazabilidad auditable de eventos EPP y encuestas Anexo A."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS compliance_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    access_point TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    scenario_tag TEXT NOT NULL DEFAULT 'general',
                    model_version TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    rules_version TEXT NOT NULL,
                    rule_applied TEXT NOT NULL,
                    person_track_id INTEGER,
                    detected_classes_json TEXT NOT NULL,
                    confidences_json TEXT NOT NULL,
                    required_ppe_json TEXT NOT NULL,
                    missing_ppe_json TEXT NOT NULL,
                    compliance_status TEXT NOT NULL,
                    alert_level TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    evidence_path TEXT,
                    anonymized INTEGER NOT NULL DEFAULT 1,
                    human_validation_status TEXT NOT NULL DEFAULT 'PENDIENTE',
                    validator_role TEXT,
                    validator_notes TEXT,
                    validated_at_utc TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_events_ts ON compliance_events(timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_events_status ON compliance_events(compliance_status);
                CREATE INDEX IF NOT EXISTS idx_events_access ON compliance_events(access_point);

                CREATE TABLE IF NOT EXISTS operational_surveys (
                    response_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    respondent_role TEXT NOT NULL,
                    experience_years INTEGER,
                    session_scenario TEXT NOT NULL,
                    claridad_alertas INTEGER NOT NULL CHECK(claridad_alertas BETWEEN 1 AND 5),
                    utilidad_operativa INTEGER NOT NULL CHECK(utilidad_operativa BETWEEN 1 AND 5),
                    trazabilidad INTEGER NOT NULL CHECK(trazabilidad BETWEEN 1 AND 5),
                    facilidad_uso INTEGER NOT NULL CHECK(facilidad_uso BETWEEN 1 AND 5),
                    confianza INTEGER NOT NULL CHECK(confianza BETWEEN 1 AND 5),
                    adopcion_potencial INTEGER NOT NULL CHECK(adopcion_potencial BETWEEN 1 AND 5),
                    observations TEXT
                );
                """
            )

    def log_compliance_event(
        self,
        result: PersonComplianceResult,
        camera_id: str,
        model_version: str,
        dataset_version: str,
        rules_version: str,
        latency_ms: float,
        scenario_tag: str = "general",
        evidence_path: str | None = None,
        anonymized: bool = True,
    ) -> str:
        """Inserta un evento de cumplimiento con todos los campos de trazabilidad."""
        event_id = f"EVT-{uuid.uuid4().hex[:12].upper()}"
        now_utc = datetime.now(timezone.utc).isoformat()

        detected_classes = ["persona"] + sorted(result.detected_ppe.keys())
        confidences = {"persona": round(result.person_confidence, 4)}
        for k, v in result.detected_ppe.items():
            confidences[k] = round(v, 4)
        for k, v in result.review_ppe.items():
            confidences[f"{k}_review"] = round(v, 4)

        default_hitl = (
            "PENDIENTE"
            if result.compliance_status in {"INCUMPLIMIENTO", "REVISION_HUMANA"}
            else "NO_APLICA"
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO compliance_events (
                    event_id, timestamp_utc, access_point, camera_id, scenario_tag,
                    model_version, dataset_version, rules_version, rule_applied,
                    person_track_id, detected_classes_json, confidences_json,
                    required_ppe_json, missing_ppe_json, compliance_status, alert_level,
                    latency_ms, evidence_path, anonymized, human_validation_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    now_utc,
                    result.access_point,
                    camera_id,
                    scenario_tag,
                    model_version,
                    dataset_version,
                    rules_version,
                    result.rule_applied,
                    result.person_id,
                    json.dumps(detected_classes, ensure_ascii=False),
                    json.dumps(confidences, ensure_ascii=False),
                    json.dumps(result.required_ppe, ensure_ascii=False),
                    json.dumps(result.missing_ppe, ensure_ascii=False),
                    result.compliance_status,
                    result.alert_level,
                    round(float(latency_ms), 3),
                    evidence_path,
                    1 if anonymized else 0,
                    default_hitl,
                ),
            )
        return event_id

    def record_human_validation(
        self,
        event_id: str,
        validation_status: str,
        validator_role: str,
        notes: str = "",
    ) -> bool:
        """Registra la revisión humana (SST/vigilancia) sobre una alerta generada."""
        if validation_status not in VALID_HUMAN_STATUSES:
            raise ValueError(
                f"Estado de validación inválido: '{validation_status}'. Válidos: {VALID_HUMAN_STATUSES}"
            )
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE compliance_events
                SET human_validation_status = ?,
                    validator_role = ?,
                    validator_notes = ?,
                    validated_at_utc = ?
                WHERE event_id = ?
                """,
                (validation_status, validator_role, notes, now_utc, event_id),
            )
            return cur.rowcount > 0

    def list_events(
        self,
        limit: int = 200,
        access_point: str | None = None,
        compliance_status: str | None = None,
        human_validation_status: str | None = None,
    ) -> pd.DataFrame:
        """Consulta eventos registrados con filtros opcionales."""
        clauses: list[str] = []
        params: list[Any] = []
        if access_point:
            clauses.append("access_point = ?")
            params.append(access_point)
        if compliance_status:
            clauses.append("compliance_status = ?")
            params.append(compliance_status)
        if human_validation_status:
            clauses.append("human_validation_status = ?")
            params.append(human_validation_status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT * FROM compliance_events
            {where_sql}
            ORDER BY timestamp_utc DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def compute_traceability_completeness(self) -> dict[str, Any]:
        """Calcula la métrica de Trazabilidad del anteproyecto (p. 17):
        porcentaje de eventos con registro completo de campos obligatorios.
        """
        df = self.list_events(limit=100_000)
        total = len(df)
        if total == 0:
            return {
                "total_events": 0,
                "complete_events": 0,
                "completeness_rate": 1.0,
                "missing_by_field": {},
            }

        missing_by_field: dict[str, int] = {}
        row_complete = pd.Series(True, index=df.index)
        for col in MANDATORY_TRACEABILITY_FIELDS:
            is_valid = df[col].notna() & (df[col].astype(str).str.strip() != "")
            missing_cnt = int((~is_valid).sum())
            if missing_cnt > 0:
                missing_by_field[col] = missing_cnt
            row_complete &= is_valid

        complete_events = int(row_complete.sum())
        return {
            "total_events": total,
            "complete_events": complete_events,
            "completeness_rate": round(complete_events / total, 4),
            "missing_by_field": missing_by_field,
        }

    def export_events_csv(self, output_path: Path) -> Path:
        df = self.list_events(limit=100_000)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path

    # ------------------------------------------------------------------
    # Instrumento de Validación Operativa — Anexo A (Escala Likert 1-5)
    # ------------------------------------------------------------------
    def log_operational_survey(
        self,
        respondent_role: str,
        session_scenario: str,
        claridad_alertas: int,
        utilidad_operativa: int,
        trazabilidad: int,
        facilidad_uso: int,
        confianza: int,
        adopcion_potencial: int,
        experience_years: int | None = None,
        observations: str = "",
    ) -> str:
        """Almacena una respuesta del instrumento Likert (Anexo A)."""
        scores = [
            claridad_alertas,
            utilidad_operativa,
            trazabilidad,
            facilidad_uso,
            confianza,
            adopcion_potencial,
        ]
        if any(not (1 <= int(s) <= 5) for s in scores):
            raise ValueError("Todas las calificaciones Likert deben estar en el rango 1 a 5.")

        resp_id = f"SURV-{uuid.uuid4().hex[:8].upper()}"
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO operational_surveys (
                    response_id, timestamp_utc, respondent_role, experience_years,
                    session_scenario, claridad_alertas, utilidad_operativa, trazabilidad,
                    facilidad_uso, confianza, adopcion_potencial, observations
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp_id,
                    now_utc,
                    respondent_role,
                    experience_years,
                    session_scenario,
                    int(claridad_alertas),
                    int(utilidad_operativa),
                    int(trazabilidad),
                    int(facilidad_uso),
                    int(confianza),
                    int(adopcion_potencial),
                    observations,
                ),
            )
        return resp_id

    def list_operational_surveys(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM operational_surveys ORDER BY timestamp_utc DESC", conn
            )
