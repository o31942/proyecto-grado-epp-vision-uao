"""Rastreo ligero por IoU y estabilización temporal de alertas para video (OE2)."""

from __future__ import annotations

from dataclasses import dataclass

from epp_vision.types import BoundingBox, Detection, PersonComplianceResult


@dataclass
class _TrackState:
    track_id: int
    bbox: BoundingBox
    missed_frames: int = 0
    consecutive_noncompliant: int = 0


class SimpleIoUTracker:
    """Asigna `track_id` persistentes a detecciones de `persona` en secuencias de video."""

    def __init__(self, iou_threshold: float = 0.30, max_age_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Devuelve detecciones con `track_id` asignado a las detecciones de clase `persona`."""
        persons = [(i, d) for i, d in enumerate(detections) if d.class_name == "persona"]
        updated = list(detections)

        active_ids = list(self._tracks.keys())
        matched_tracks: set[int] = set()
        matched_persons: set[int] = set()

        pairs: list[tuple[float, int, int]] = []
        for tid in active_ids:
            tbox = self._tracks[tid].bbox
            for p_list_idx, (_, det) in enumerate(persons):
                iou = tbox.iou(det.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, p_list_idx))
        pairs.sort(key=lambda x: x[0], reverse=True)

        for _, tid, p_list_idx in pairs:
            if tid in matched_tracks or p_list_idx in matched_persons:
                continue
            matched_tracks.add(tid)
            matched_persons.add(p_list_idx)
            orig_idx, det = persons[p_list_idx]
            self._tracks[tid].bbox = det.bbox
            self._tracks[tid].missed_frames = 0
            updated[orig_idx] = Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                track_id=tid,
            )

        # Crear nuevos tracks para personas sin emparejar
        for p_list_idx, (orig_idx, det) in enumerate(persons):
            if p_list_idx in matched_persons:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _TrackState(track_id=tid, bbox=det.bbox)
            updated[orig_idx] = Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                track_id=tid,
            )

        # Envejecer tracks no vistos
        expired = []
        for tid, st in self._tracks.items():
            if tid not in matched_tracks:
                st.missed_frames += 1
                if st.missed_frames > self.max_age_frames:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        return updated


class TemporalAlertDebouncer:
    """Evita alertas espurias exigiendo N fotogramas consecutivos de incumplimiento en video."""

    def __init__(self, min_consecutive_frames: int = 3) -> None:
        self.min_consecutive_frames = max(1, min_consecutive_frames)
        self._streaks: dict[int, int] = {}

    def reset(self) -> None:
        self._streaks.clear()

    def filter_results(
        self, results: list[PersonComplianceResult]
    ) -> list[tuple[PersonComplianceResult, bool]]:
        """Retorna lista de `(resultado, should_emit_alert)` según racha temporal."""
        output: list[tuple[PersonComplianceResult, bool]] = []
        for res in results:
            pid = res.person_id
            if res.compliance_status == "INCUMPLIMIENTO":
                self._streaks[pid] = self._streaks.get(pid, 0) + 1
                should_alert = self._streaks[pid] >= self.min_consecutive_frames
            else:
                self._streaks[pid] = 0
                should_alert = False
            output.append((res, should_alert))
        return output
