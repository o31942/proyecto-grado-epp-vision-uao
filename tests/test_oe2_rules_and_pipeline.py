"""Pruebas unitarias y de integración para OE2 (Motor de reglas, tracker, SQLite y pipeline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from epp_vision.modeling.calibrator import calibrate_confidence_thresholds
from epp_vision.modeling.detector import BaseDetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.rules.tracker import SimpleIoUTracker, TemporalAlertDebouncer
from epp_vision.storage.event_store import TraceabilityEventStore
from epp_vision.types import BoundingBox, Detection


class _FixedDetector(BaseDetector):
    model_version = "fixed-test-v1"

    def __init__(self, dets: list[Detection]) -> None:
        self._dets = dets

    def predict(self, image_rgb: np.ndarray, image_id: str | None = None) -> list[Detection]:
        return list(self._dets)


def _sample_compliant_and_noncompliant_scene() -> list[Detection]:
    return [
        # Persona 1 (izquierda): CUMPLE con casco, chaleco y gafas
        Detection(0, "persona", 0.95, BoundingBox(50, 60, 170, 360)),
        Detection(1, "casco", 0.90, BoundingBox(75, 55, 145, 110)),
        Detection(2, "chaleco", 0.88, BoundingBox(68, 150, 152, 265)),
        Detection(3, "gafas", 0.80, BoundingBox(85, 105, 135, 128)),
        # Persona 2 (derecha): INCUMPLIMIENTO (tiene chaleco, le faltan casco y gafas)
        Detection(0, "persona", 0.92, BoundingBox(320, 60, 440, 360)),
        Detection(2, "chaleco", 0.86, BoundingBox(335, 150, 425, 265)),
    ]


def test_compliance_engine_associates_epp_per_person_anatomically() -> None:
    engine = ComplianceRuleEngine()
    results = engine.evaluate(
        _sample_compliant_and_noncompliant_scene(),
        access_point="acceso_produccion_general",
    )
    assert len(results) == 2

    p1, p2 = results
    assert p1.compliance_status == "CUMPLE"
    assert p1.alert_level == "INFO"
    assert p1.missing_ppe == []

    assert p2.compliance_status == "INCUMPLIMIENTO"
    assert p2.alert_level == "CRITICO"
    assert set(p2.missing_ppe) == {"casco", "gafas"}


def test_compliance_engine_human_review_band() -> None:
    engine = ComplianceRuleEngine()
    dets = [
        Detection(0, "persona", 0.95, BoundingBox(50, 60, 170, 360)),
        Detection(1, "casco", 0.90, BoundingBox(75, 55, 145, 110)),
        Detection(2, "chaleco", 0.88, BoundingBox(68, 150, 152, 265)),
        # Gafas en banda incierta [0.20, 0.35) -> REVISION_HUMANA
        Detection(3, "gafas", 0.27, BoundingBox(85, 105, 135, 128)),
    ]
    res = engine.evaluate(dets, access_point="acceso_produccion_general")[0]
    assert res.compliance_status == "REVISION_HUMANA"
    assert res.alert_level == "ADVERTENCIA"
    assert "gafas" in res.review_ppe


def test_temporal_tracker_and_debouncer() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.30)
    debouncer = TemporalAlertDebouncer(min_consecutive_frames=3)
    engine = ComplianceRuleEngine()

    noncomp_dets = [
        Detection(0, "persona", 0.90, BoundingBox(100, 50, 220, 350)),
        Detection(2, "chaleco", 0.85, BoundingBox(115, 140, 205, 255)),
    ]
    alerts_history = []
    for _ in range(3):
        tracked = tracker.update(noncomp_dets)
        res = engine.evaluate(tracked, access_point="acceso_produccion_general")
        filtered = debouncer.filter_results(res)
        alerts_history.append(filtered[0][1])

    assert alerts_history == [False, False, True]


def test_end_to_end_pipeline_and_traceability_store(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    ev_dir = tmp_path / "evidence"
    store = TraceabilityEventStore(db_path)
    pipe = EPPMonitoringPipeline(
        detector=_FixedDetector(_sample_compliant_and_noncompliant_scene()),
        rule_engine=ComplianceRuleEngine(),
        event_store=store,
        evidence_dir=ev_dir,
        dataset_version="v1.0-test",
    )

    frame = np.full((420, 520, 3), 160, dtype=np.uint8)
    out = pipe.process_frame(
        image_rgb=frame,
        access_point="acceso_produccion_general",
        camera_id="CAM_TEST_01",
        scenario_tag="normal",
        anonymize_output=True,
        save_evidence=True,
        log_events=True,
    )

    assert len(out.logged_event_ids) == 2
    assert len(out.alerts_triggered) == 1
    assert len(out.evidence_paths) == 1
    assert Path(out.evidence_paths[0]).exists()

    trace = store.compute_traceability_completeness()
    assert trace["total_events"] == 2
    assert trace["completeness_rate"] == 1.0

    # Probar flujo HITL de validación humana
    pending = store.list_events(human_validation_status="PENDIENTE")
    assert len(pending) == 1
    evt_id = pending.iloc[0]["event_id"]
    assert store.record_human_validation(evt_id, "CONFIRMADO", "SST", "Validado en prueba")
    assert store.list_events(human_validation_status="CONFIRMADO").shape[0] == 1


def test_threshold_calibrator() -> None:
    gts = {
        "img1": [
            Detection(0, "persona", 1.0, BoundingBox(0, 0, 100, 200)),
            Detection(1, "casco", 1.0, BoundingBox(20, 0, 80, 40)),
        ]
    }
    preds = {
        "img1": [
            Detection(0, "persona", 0.90, BoundingBox(2, 2, 98, 198)),
            Detection(1, "casco", 0.82, BoundingBox(22, 2, 78, 38)),
            Detection(1, "casco", 0.25, BoundingBox(150, 150, 190, 190)),  # FP de baja confianza
        ]
    }
    cal = calibrate_confidence_thresholds(preds, gts, ["persona", "casco"])
    assert cal["casco"].optimal_threshold >= 0.30
    assert cal["casco"].precision == 1.0
