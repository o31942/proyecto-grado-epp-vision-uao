"""Orquestador modular de extremo a extremo del prototipo (Figura 1 del Anteproyecto)."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from epp_vision.modeling.detector import BaseDetector
from epp_vision.privacy.anonymizer import FaceAnonymizer
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.rules.tracker import SimpleIoUTracker, TemporalAlertDebouncer
from epp_vision.storage.event_store import TraceabilityEventStore
from epp_vision.types import Detection, PersonComplianceResult, StageLatency

STATUS_COLORS = {
    "CUMPLE": (34, 160, 74),
    "INCUMPLIMIENTO": (215, 40, 40),
    "REVISION_HUMANA": (230, 145, 20),
}

EPP_COLORS = {
    "casco": (240, 195, 20),
    "chaleco": (150, 220, 30),
    "gafas": (40, 175, 230),
    "guantes": (230, 100, 30),
    "proteccion_auditiva": (180, 60, 210),
}


@dataclass
class FramePipelineOutput:
    detections: list[Detection]
    compliance_results: list[PersonComplianceResult]
    logged_event_ids: list[str]
    latency: StageLatency
    annotated_rgb: np.ndarray
    evidence_paths: list[str] = field(default_factory=list)
    alerts_triggered: list[dict[str, Any]] = field(default_factory=list)


def render_annotated_frame(
    image_rgb: np.ndarray,
    detections: Sequence[Detection],
    compliance_results: Sequence[PersonComplianceResult],
) -> np.ndarray:
    """Dibuja cajas de EPP, estado de cumplimiento por persona y resumen de alertas."""
    pil_img = Image.fromarray(image_rgb.astype(np.uint8)).copy()
    draw = ImageDraw.Draw(pil_img)

    w, h = pil_img.size
    box_w = max(2, min(6, w // 320))
    font_size = max(13, min(32, w // 60))
    small_font_size = max(11, min(24, w // 80))
    try:
        font = ImageFont.load_default(size=font_size)
        small_font = ImageFont.load_default(size=small_font_size)
    except TypeError:
        font = ImageFont.load_default()
        small_font = font

    # 1. Cajas de EPP detectados
    for det in detections:
        if det.class_name == "persona":
            continue
        col = EPP_COLORS.get(det.class_name, (80, 180, 240))
        b = det.bbox
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=col, width=max(2, box_w - 1))
        lbl = f"{det.class_name} {det.confidence:.2f}"
        tb = draw.textbbox((0, 0), lbl, font=small_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, b.y1 - th - 4)
        draw.rectangle([b.x1, ty, min(w, b.x1 + tw + 6), ty + th + 4], fill=(20, 20, 25))
        draw.text((b.x1 + 3, ty + 1), lbl, fill=col, font=small_font)

    # 2. Cajas de Persona con estado del Motor de Reglas
    for res in compliance_results:
        col = STATUS_COLORS.get(res.compliance_status, (200, 200, 200))
        b = res.person_bbox
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=col, width=box_w + 1)
        missing_txt = f" | Falta: {', '.join(res.missing_ppe)}" if res.missing_ppe else ""
        banner = f"ID {res.person_id}: {res.compliance_status}{missing_txt}"
        tb = draw.textbbox((0, 0), banner, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        text_y = max(2, b.y1 - th - 8)
        draw.rectangle([b.x1, text_y, min(w, b.x1 + tw + 12), text_y + th + 6], fill=col)
        draw.text((b.x1 + 6, text_y + 2), banner, fill=(255, 255, 255), font=font)

    return np.array(pil_img)


class EPPMonitoringPipeline:
    """Pipeline modular que integra captura/preprocesamiento, inferencia, reglas,
    privacidad/anonimización, registro trazable de eventos y generación de alertas.
    """

    def __init__(
        self,
        detector: BaseDetector,
        rule_engine: ComplianceRuleEngine | None = None,
        event_store: TraceabilityEventStore | None = None,
        anonymizer: FaceAnonymizer | None = None,
        evidence_dir: Path | None = None,
        dataset_version: str = "v1.0.0",
        enable_tracking: bool = False,
        min_consecutive_noncompliant: int = 3,
    ) -> None:
        self.detector = detector
        self.rule_engine = rule_engine or ComplianceRuleEngine()
        self.event_store = event_store
        self.anonymizer = anonymizer or FaceAnonymizer()
        self.evidence_dir = evidence_dir
        self.dataset_version = dataset_version
        self.enable_tracking = enable_tracking
        self.tracker = SimpleIoUTracker() if enable_tracking else None
        self.debouncer = (
            TemporalAlertDebouncer(min_consecutive_frames=min_consecutive_noncompliant)
            if enable_tracking
            else None
        )

    def reset_video_state(self) -> None:
        if self.tracker is not None:
            self.tracker.reset()
        if self.debouncer is not None:
            self.debouncer.reset()

    def process_frame(
        self,
        image_rgb: np.ndarray,
        access_point: str = "acceso_produccion_general",
        camera_id: str = "CAM_INGRESO_01",
        scenario_tag: str = "general",
        image_id: str | None = None,
        anonymize_output: bool = True,
        save_evidence: bool = True,
        log_events: bool = True,
        custom_required_ppe: Sequence[str] | None = None,
        conf_overrides: dict[str, float] | None = None,
    ) -> FramePipelineOutput:
        """Ejecuta todas las etapas de la Figura 1 y mide latencia por etapa."""
        latency = StageLatency()

        # Etapa 1: Preprocesamiento
        t0 = time.perf_counter()
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb debe ser un arreglo RGB con forma (H, W, 3)")
        frame = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        latency.preprocess_ms = (time.perf_counter() - t0) * 1000.0

        # Etapa 2: Inferencia del modelo de aprendizaje profundo
        t1 = time.perf_counter()
        detections = self.detector.predict(frame, image_id=image_id)
        if self.tracker is not None:
            detections = self.tracker.update(detections)
        latency.inference_ms = (time.perf_counter() - t1) * 1000.0

        # Etapa 3: Motor de reglas de cumplimiento
        t2 = time.perf_counter()
        compliance_results = self.rule_engine.evaluate(
            detections=detections,
            access_point=access_point,
            custom_required_ppe=custom_required_ppe,
            conf_overrides=conf_overrides,
        )
        latency.rules_ms = (time.perf_counter() - t2) * 1000.0

        # Etapa 4: Privacidad (anonimización facial sobre la imagen visualizada/guardada)
        t3 = time.perf_counter()
        person_boxes = [r.person_bbox for r in compliance_results]
        display_frame = frame
        if anonymize_output:
            display_frame, _ = self.anonymizer.anonymize_array(frame, person_boxes=person_boxes)
        annotated = render_annotated_frame(display_frame, detections, compliance_results)
        latency.privacy_ms = (time.perf_counter() - t3) * 1000.0

        # Etapa 5: Registro de eventos, evidencia anonimizada y alertas
        t4 = time.perf_counter()
        logged_ids: list[str] = []
        evidence_paths: list[str] = []
        alerts_triggered: list[dict[str, Any]] = []

        if self.debouncer is not None:
            evaluated_stream = self.debouncer.filter_results(compliance_results)
        else:
            evaluated_stream = [
                (r, r.compliance_status in {"INCUMPLIMIENTO", "REVISION_HUMANA"})
                for r in compliance_results
            ]

        evidence_file_str: str | None = None
        any_alert = any(should_alert for _, should_alert in evaluated_stream)
        if save_evidence and any_alert and self.evidence_dir is not None:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            ev_name = f"ev_{access_point}_{uuid.uuid4().hex[:8]}.jpg"
            ev_path = self.evidence_dir / ev_name
            Image.fromarray(annotated).save(ev_path, quality=90)
            evidence_file_str = str(ev_path)
            evidence_paths.append(evidence_file_str)

        for res, should_alert in evaluated_stream:
            if should_alert:
                alerts_triggered.append(
                    {
                        "person_id": res.person_id,
                        "access_point": res.access_point,
                        "compliance_status": res.compliance_status,
                        "alert_level": res.alert_level,
                        "missing_ppe": res.missing_ppe,
                        "critical_missing_ppe": res.critical_missing_ppe,
                        "message": (
                            f"[{res.alert_level}] Persona #{res.person_id} en {res.access_point}: "
                            f"{res.compliance_status} — Falta: {', '.join(res.missing_ppe) or 'Revisar confianza'}"
                        ),
                    }
                )
            if log_events and self.event_store is not None:
                ev_for_row = evidence_file_str if should_alert else None
                evt_id = self.event_store.log_compliance_event(
                    result=res,
                    camera_id=camera_id,
                    model_version=self.detector.model_version,
                    dataset_version=self.dataset_version,
                    rules_version=self.rule_engine.rules_version,
                    latency_ms=latency.preprocess_ms + latency.inference_ms + latency.rules_ms,
                    scenario_tag=scenario_tag,
                    evidence_path=ev_for_row,
                    anonymized=anonymize_output,
                )
                logged_ids.append(evt_id)

        latency.storage_ms = (time.perf_counter() - t4) * 1000.0

        return FramePipelineOutput(
            detections=detections,
            compliance_results=compliance_results,
            logged_event_ids=logged_ids,
            latency=latency,
            annotated_rgb=annotated,
            evidence_paths=evidence_paths,
            alerts_triggered=alerts_triggered,
        )
