"""Tipos de datos y estructuras compartidas entre módulos (arquitectura desacoplada)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BoundingBox:
    """Caja delimitadora en coordenadas absolutas de píxel [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def intersection_area(self, other: BoundingBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    def iou(self, other: BoundingBox) -> float:
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def ioa(self, container: BoundingBox) -> float:
        """Intersection over self area (útil para asociar EPP pequeño con zona de persona)."""
        if self.area <= 0.0:
            return 0.0
        return self.intersection_area(container) / self.area

    def to_yolo(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        cx = ((self.x1 + self.x2) / 2.0) / img_w
        cy = ((self.y1 + self.y2) / 2.0) / img_h
        bw = self.width / img_w
        bh = self.height / img_h
        return (cx, cy, bw, bh)

    @classmethod
    def from_yolo(
        cls, xc: float, yc: float, bw: float, bh: float, img_w: int, img_h: int
    ) -> BoundingBox:
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        return cls(
            x1=max(0.0, x1),
            y1=max(0.0, y1),
            x2=min(float(img_w), x2),
            y2=min(float(img_h), y2),
        )

    def to_list(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]


@dataclass(frozen=True)
class Detection:
    """Detección individual emitida por un modelo o anotación de referencia (ground truth)."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    track_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_list(),
            "track_id": self.track_id,
        }


@dataclass
class PersonComplianceResult:
    """Resultado de evaluación de reglas de cumplimiento para una persona detectada."""

    person_id: int
    person_bbox: BoundingBox
    person_confidence: float
    access_point: str
    rule_applied: str
    required_ppe: list[str]
    detected_ppe: dict[str, float]
    review_ppe: dict[str, float]
    missing_ppe: list[str]
    critical_missing_ppe: list[str]
    compliance_status: str  # CUMPLE | INCUMPLIMIENTO | REVISION_HUMANA
    alert_level: str  # INFO | ADVERTENCIA | CRITICO
    associated_detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "person_bbox": self.person_bbox.to_list(),
            "person_confidence": round(self.person_confidence, 4),
            "access_point": self.access_point,
            "rule_applied": self.rule_applied,
            "required_ppe": self.required_ppe,
            "detected_ppe": {k: round(v, 4) for k, v in self.detected_ppe.items()},
            "review_ppe": {k: round(v, 4) for k, v in self.review_ppe.items()},
            "missing_ppe": self.missing_ppe,
            "critical_missing_ppe": self.critical_missing_ppe,
            "compliance_status": self.compliance_status,
            "alert_level": self.alert_level,
        }


@dataclass
class StageLatency:
    """Desglose de latencia por etapa del prototipo (en milisegundos)."""

    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    rules_ms: float = 0.0
    privacy_ms: float = 0.0
    storage_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.preprocess_ms
            + self.inference_ms
            + self.rules_ms
            + self.privacy_ms
            + self.storage_ms
        )

    def to_dict(self) -> dict[str, float]:
        data = asdict(self)
        data["total_ms"] = round(self.total_ms, 3)
        return {k: round(v, 3) for k, v in data.items()}
