"""Motor de reglas de cumplimiento de EPP por persona y zona anatómica (OE2 — Anexo C).

Desacoplado del detector de objetos (Sección 4.1 p. 14): permite evaluar, versionar y
ajustar criterios de cumplimiento por punto de acceso sin reentrenar la red neuronal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from epp_vision.config import load_access_rules_config, load_classes_config
from epp_vision.types import BoundingBox, Detection, PersonComplianceResult


class ComplianceRuleEngine:
    """Asocia detecciones de EPP a cada `persona` y evalúa reglas de cumplimiento."""

    def __init__(
        self,
        rules_config_path: str | Path | None = None,
        classes_config_path: str | Path | None = None,
    ) -> None:
        self.rules_cfg = load_access_rules_config(rules_config_path)
        self.classes_cfg = load_classes_config(classes_config_path)
        self.rules_version: str = self.rules_cfg.get("rules_version", "1.0.0")

        self.spatial_cfg: dict[str, Any] = self.rules_cfg["spatial_association"]
        self.conf_policy: dict[str, Any] = self.rules_cfg["confidence_policy"]
        self.access_points: dict[str, dict[str, Any]] = self.rules_cfg["access_points"]

        self.class_to_zone: dict[str, str] = {
            info["name"]: info["anatomical_zone"]
            for info in self.classes_cfg["classes"].values()
        }

    def list_access_points(self) -> list[str]:
        return list(self.access_points.keys())

    def get_access_point_rule(self, access_point: str) -> dict[str, Any]:
        if access_point not in self.access_points:
            raise ValueError(
                f"Punto de acceso desconocido: '{access_point}'. "
                f"Disponibles: {list(self.access_points.keys())}"
            )
        return self.access_points[access_point]

    def _compute_anatomical_zone_box(self, person_box: BoundingBox, zone_name: str) -> BoundingBox:
        zone_cfg = self.spatial_cfg["anatomical_zones"].get(
            zone_name, {"y_min": 0.0, "y_max": 1.0, "x_margin": 0.10}
        )
        pw = person_box.width
        ph = person_box.height
        x_margin = float(zone_cfg.get("x_margin", 0.10)) * pw
        y_min = person_box.y1 + float(zone_cfg["y_min"]) * ph
        y_max = person_box.y1 + float(zone_cfg["y_max"]) * ph
        return BoundingBox(
            x1=person_box.x1 - x_margin,
            y1=y_min,
            x2=person_box.x2 + x_margin,
            y2=y_max,
        )

    def _association_score(self, epp_det: Detection, person_box: BoundingBox) -> float:
        """Calcula compatibilidad espacial entre un EPP y la zona anatómica de una persona."""
        zone_name = self.class_to_zone.get(epp_det.class_name, "full_body")
        zone_box = self._compute_anatomical_zone_box(person_box, zone_name)
        ioa_zone = epp_det.bbox.ioa(zone_box)
        min_ioa = float(self.spatial_cfg.get("min_ioa_threshold", 0.25))
        if ioa_zone < min_ioa:
            return 0.0

        # Proximidad al centro de la zona anatómica para desempatar personas adyacentes/ocluidas
        zcx, zcy = zone_box.center
        ecx, ecy = epp_det.bbox.center
        norm_dist = (
            ((ecx - zcx) / max(zone_box.width, 1.0)) ** 2
            + ((ecy - zcy) / max(zone_box.height, 1.0)) ** 2
        ) ** 0.5
        proximity_bonus = max(0.0, 1.0 - 0.5 * norm_dist)
        return ioa_zone * 0.7 + proximity_bonus * 0.3

    def evaluate(
        self,
        detections: Sequence[Detection],
        access_point: str = "acceso_produccion_general",
        custom_required_ppe: Sequence[str] | None = None,
        conf_overrides: dict[str, float] | None = None,
    ) -> list[PersonComplianceResult]:
        """Evalúa el cumplimiento de EPP para todas las personas detectadas en un fotograma."""
        rule = self.get_access_point_rule(access_point)
        required_ppe = list(custom_required_ppe) if custom_required_ppe is not None else list(rule["required_ppe"])
        critical_set = set(rule.get("critical_ppe", required_ppe))

        person_min_conf = float(self.conf_policy.get("person_min_conf", 0.40))
        confirm_map = {**self.conf_policy.get("epp_confirm_conf", {}), **(conf_overrides or {})}
        review_map = self.conf_policy.get("epp_review_min_conf", {})

        persons = [
            d for d in detections if d.class_name == "persona" and d.confidence >= person_min_conf
        ]
        epp_items = [d for d in detections if d.class_name != "persona"]

        # Asignación única de cada EPP a la persona con mayor puntaje anatómico-espacial
        # (evita que un solo casco sea acreditado a dos trabajadores contiguos).
        person_to_epps: dict[int, list[Detection]] = {idx: [] for idx in range(len(persons))}
        if persons and epp_items:
            scored_pairs: list[tuple[float, int, int]] = []
            for e_idx, epp in enumerate(epp_items):
                min_review = float(review_map.get(epp.class_name, 0.20))
                if epp.confidence < min_review:
                    continue
                for p_idx, person in enumerate(persons):
                    score = self._association_score(epp, person.bbox)
                    if score > 0.0:
                        scored_pairs.append((score, e_idx, p_idx))

            scored_pairs.sort(key=lambda item: item[0], reverse=True)
            assigned_epps: set[int] = set()
            for _, e_idx, p_idx in scored_pairs:
                if e_idx in assigned_epps:
                    continue
                assigned_epps.add(e_idx)
                person_to_epps[p_idx].append(epp_items[e_idx])

        results: list[PersonComplianceResult] = []
        rule_name = f"{access_point}@{self.rules_version}"

        for p_idx, person in enumerate(persons):
            assoc = person_to_epps[p_idx]
            best_conf_by_class: dict[str, float] = {}
            for det in assoc:
                prev = best_conf_by_class.get(det.class_name, 0.0)
                if det.confidence > prev:
                    best_conf_by_class[det.class_name] = det.confidence

            detected_confirmed: dict[str, float] = {}
            review_band: dict[str, float] = {}
            for cname, conf in best_conf_by_class.items():
                thr_confirm = float(confirm_map.get(cname, 0.40))
                thr_review = float(review_map.get(cname, 0.20))
                if conf >= thr_confirm:
                    detected_confirmed[cname] = conf
                elif conf >= thr_review:
                    review_band[cname] = conf

            missing = [
                ppe
                for ppe in required_ppe
                if ppe not in detected_confirmed and ppe not in review_band
            ]
            uncertain_required = [
                ppe
                for ppe in required_ppe
                if ppe not in detected_confirmed and ppe in review_band
            ]
            critical_missing = [ppe for ppe in missing if ppe in critical_set]

            if missing:
                status = "INCUMPLIMIENTO"
                alert_level = "CRITICO" if critical_missing else "ADVERTENCIA"
            elif uncertain_required:
                status = "REVISION_HUMANA"
                alert_level = "ADVERTENCIA"
            else:
                status = "CUMPLE"
                alert_level = "INFO"

            person_uid = person.track_id if person.track_id is not None else (p_idx + 1)
            results.append(
                PersonComplianceResult(
                    person_id=person_uid,
                    person_bbox=person.bbox,
                    person_confidence=person.confidence,
                    access_point=access_point,
                    rule_applied=rule_name,
                    required_ppe=required_ppe,
                    detected_ppe=detected_confirmed,
                    review_ppe=review_band,
                    missing_ppe=missing,
                    critical_missing_ppe=critical_missing,
                    compliance_status=status,
                    alert_level=alert_level,
                    associated_detections=assoc,
                )
            )

        return results
