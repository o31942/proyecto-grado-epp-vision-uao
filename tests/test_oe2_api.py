"""Pruebas de integración de la API REST FastAPI del prototipo (OE2)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from starlette.datastructures import UploadFile  # noqa: E402

import epp_vision.app.api as api_module  # noqa: E402


def test_api_routes_and_handlers_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_module, "DB_PATH", tmp_path / "api_test.db")
    monkeypatch.setattr(api_module, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(api_module, "DEFAULT_WEIGHTS", tmp_path / "nonexistent.pt")

    # Verificar que las rutas FastAPI están correctamente registradas
    paths = {route.path for route in api_module.app.routes}
    assert {
        "/health",
        "/rules",
        "/predict/image",
        "/events",
        "/events/{event_id}/validate",
        "/metrics/traceability",
        "/surveys",
    }.issubset(paths)

    body = api_module.health()
    assert body["status"] == "ok"
    assert body["human_validation_required"] is True
    assert body["auto_access_blocking"] is False

    rules = api_module.list_rules()
    assert "acceso_produccion_general" in rules["access_points"]

    # Subir imagen válida al endpoint /predict/image
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (180, 185, 190)).save(buf, format="JPEG")
    buf.seek(0)
    upload = UploadFile(filename="demo.jpg", file=buf)

    pred_json = api_module.predict_image(
        file=upload,
        access_point="acceso_produccion_general",
        camera_id="CAM_API_T1",
        scenario_tag="normal",
        anonymize=True,
    )

    assert "latency_ms" in pred_json
    assert pred_json["access_point"] == "acceso_produccion_general"

    # Registrar encuesta Anexo A vía modelo Pydantic del endpoint /surveys
    survey_payload = api_module.OperationalSurveyPayload(
        respondent_role="SST",
        session_scenario="acceso_produccion_general",
        experience_years=4,
        claridad_alertas=5,
        utilidad_operativa=5,
        trazabilidad=5,
        facilidad_uso=4,
        confianza=4,
        adopcion_potencial=5,
        observations="Prueba API exitosa",
    )
    surv_resp = api_module.submit_survey(survey_payload)
    assert surv_resp["response_id"].startswith("SURV-")

    trace = api_module.traceability_metrics()
    assert trace["completeness_rate"] == 1.0
