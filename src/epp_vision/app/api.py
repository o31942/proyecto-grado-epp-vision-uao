"""API REST modular del prototipo de detección de EPP (FastAPI — OE2).

Ejecución local:
    uvicorn epp_vision.app.api:app --reload --port 8000
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from epp_vision.config import PROJECT_ROOT
from epp_vision.modeling.detector import SimulatedDemoDetector, UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore

app = FastAPI(
    title="EPP Vision UAO — API de Prototipo Preventivo",
    description=(
        "Servicio modular de detección de EPP, motor de reglas de cumplimiento y "
        "trazabilidad auditable. Apoyo preventivo con validación humana obligatoria."
    ),
    version="0.1.0",
)

DB_PATH = PROJECT_ROOT / "data" / "events" / "epp_events.db"
EVIDENCE_DIR = PROJECT_ROOT / "data" / "events" / "evidence"
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "weights" / "best.pt"


def _get_pipeline() -> EPPMonitoringPipeline:
    if DEFAULT_WEIGHTS.exists():
        detector = UltralyticsYOLODetector(DEFAULT_WEIGHTS)
    else:
        detector = SimulatedDemoDetector(model_version="api-demo-v0.1")
    return EPPMonitoringPipeline(
        detector=detector,
        rule_engine=ComplianceRuleEngine(),
        event_store=TraceabilityEventStore(DB_PATH),
        evidence_dir=EVIDENCE_DIR,
    )


class HumanValidationPayload(BaseModel):
    validation_status: str = Field(..., description="CONFIRMADO | FALSO_POSITIVO | FALSO_NEGATIVO")
    validator_role: str = Field(..., description="SST | Vigilancia | Operaciones | Tecnologia")
    notes: str = ""


class OperationalSurveyPayload(BaseModel):
    respondent_role: str
    session_scenario: str
    experience_years: int | None = None
    claridad_alertas: int = Field(..., ge=1, le=5)
    utilidad_operativa: int = Field(..., ge=1, le=5)
    trazabilidad: int = Field(..., ge=1, le=5)
    facilidad_uso: int = Field(..., ge=1, le=5)
    confianza: int = Field(..., ge=1, le=5)
    adopcion_potencial: int = Field(..., ge=1, le=5)
    observations: str = ""


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "epp-vision-uao",
        "weights_loaded": DEFAULT_WEIGHTS.exists(),
        "human_validation_required": True,
        "auto_access_blocking": False,
    }


@app.get("/rules")
def list_rules() -> dict[str, Any]:
    engine = ComplianceRuleEngine()
    return {"rules_version": engine.rules_version, "access_points": engine.access_points}


@app.post("/predict/image")
def predict_image(
    file: UploadFile = File(...),
    access_point: str = Form("acceso_produccion_general"),
    camera_id: str = Form("CAM_API_01"),
    scenario_tag: str = Form("general"),
    anonymize: bool = Form(True),
) -> dict[str, Any]:
    raw = file.file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Imagen inválida: {exc}") from exc

    pipe = _get_pipeline()
    try:
        out = pipe.process_frame(
            image_rgb=np.array(img),
            access_point=access_point,
            camera_id=camera_id,
            scenario_tag=scenario_tag,
            image_id=Path(file.filename or "upload").stem,
            anonymize_output=anonymize,
            save_evidence=True,
            log_events=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "access_point": access_point,
        "camera_id": camera_id,
        "model_version": pipe.detector.model_version,
        "rules_version": pipe.rule_engine.rules_version,
        "latency_ms": out.latency.to_dict(),
        "detections": [d.to_dict() for d in out.detections],
        "compliance_results": [r.to_dict() for r in out.compliance_results],
        "alerts_triggered": out.alerts_triggered,
        "logged_event_ids": out.logged_event_ids,
    }


@app.get("/events")
def get_events(
    limit: int = 100,
    access_point: str | None = None,
    compliance_status: str | None = None,
) -> list[dict[str, Any]]:
    store = TraceabilityEventStore(DB_PATH)
    df = store.list_events(
        limit=limit, access_point=access_point, compliance_status=compliance_status
    )
    return df.to_dict(orient="records")


@app.post("/events/{event_id}/validate")
def validate_event(event_id: str, payload: HumanValidationPayload) -> dict[str, Any]:
    store = TraceabilityEventStore(DB_PATH)
    try:
        updated = store.record_human_validation(
            event_id=event_id,
            validation_status=payload.validation_status,
            validator_role=payload.validator_role,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail=f"Evento no encontrado: {event_id}")
    return {"event_id": event_id, "human_validation_status": payload.validation_status}


@app.get("/metrics/traceability")
def traceability_metrics() -> dict[str, Any]:
    store = TraceabilityEventStore(DB_PATH)
    return store.compute_traceability_completeness()


@app.post("/surveys")
def submit_survey(payload: OperationalSurveyPayload) -> dict[str, str]:
    store = TraceabilityEventStore(DB_PATH)
    resp_id = store.log_operational_survey(**payload.model_dump())
    return {"response_id": resp_id}
