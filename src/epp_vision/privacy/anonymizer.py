"""Anonimización facial y política de retención mínima de datos visuales (Privacidad por Diseño).

Alineado con Sección 3.2 (Exclusiones), Sección 4.3 (Buenas prácticas éticas) y Anexo B
(Matriz de riesgos éticos y operativos: privacidad de datos visuales).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter

from epp_vision.types import BoundingBox


class FaceAnonymizer:
    """Anonimiza rostros en imágenes preservando la visibilidad de EPP (casco/chaleco).

    Estrategia de respaldo en capas:
    1. Si OpenCV está disponible, usa detector frontal Haar Cascade para detectar rostros.
    2. Si se suministran bounding boxes de `persona` y no se detectó rostro frontal
       (ej. ángulo superior de cámara de planta o baja resolución), difumina la subregión
       facial inferior/media de la cabeza sin destruir el casco superior.
    """

    def __init__(self, method: str = "blur", blur_radius: int = 12, pixel_blocks: int = 8) -> None:
        if method not in {"blur", "pixelate"}:
            raise ValueError("method debe ser 'blur' o 'pixelate'")
        self.method = method
        self.blur_radius = blur_radius
        self.pixel_blocks = pixel_blocks
        self._cascade = self._load_haar_cascade()

    @staticmethod
    def _load_haar_cascade():
        try:
            import cv2

            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                cascade = cv2.CascadeClassifier(str(cascade_path))
                if not cascade.empty():
                    return cascade
        except Exception:
            return None
        return None

    def _detect_faces_opencv(self, img_rgb: np.ndarray) -> list[BoundingBox]:
        if self._cascade is None:
            return []
        try:
            import cv2

            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            faces = self._cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20)
            )
            return [
                BoundingBox(float(x), float(y), float(x + w), float(y + h))
                for (x, y, w, h) in faces
            ]
        except Exception:
            return []

    @staticmethod
    def _estimate_face_from_person(
        person_box: BoundingBox, preserve_helmet_top: bool = True
    ) -> BoundingBox:
        """Estima la zona facial dentro de una caja `persona` preservando el casco."""
        pw = person_box.width
        ph = person_box.height
        # La zona facial suele ubicarse entre 12% y 28% de la altura total; el casco está arriba (<12%)
        y1 = person_box.y1 + (0.12 if preserve_helmet_top else 0.04) * ph
        y2 = person_box.y1 + 0.28 * ph
        x1 = person_box.x1 + 0.25 * pw
        x2 = person_box.x2 - 0.25 * pw
        return BoundingBox(x1, y1, x2, y2)

    def _apply_mask_to_region(self, pil_img: Image.Image, box: BoundingBox) -> None:
        w, h = pil_img.size
        x1 = max(0, int(round(box.x1)))
        y1 = max(0, int(round(box.y1)))
        x2 = min(w, int(round(box.x2)))
        y2 = min(h, int(round(box.y2)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return

        roi = pil_img.crop((x1, y1, x2, y2))
        if self.method == "blur":
            masked = roi.filter(ImageFilter.GaussianBlur(radius=self.blur_radius))
        else:
            small_w = max(2, min(self.pixel_blocks, (x2 - x1) // 2))
            small_h = max(2, min(self.pixel_blocks, (y2 - y1) // 2))
            masked = roi.resize((small_w, small_h), Image.Resampling.BILINEAR).resize(
                roi.size, Image.Resampling.NEAREST
            )
        pil_img.paste(masked, (x1, y1, x2, y2))

    def anonymize_array(
        self,
        img_rgb: np.ndarray,
        person_boxes: Sequence[BoundingBox] | None = None,
        preserve_helmet_top: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Anonimiza rostros en un arreglo RGB y devuelve (imagen_anonimizada, regiones_cubiertas)."""
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        regions = self._detect_faces_opencv(img_rgb)

        if person_boxes:
            for pbox in person_boxes:
                already_covered = any(pbox.intersection_area(f) > 0 for f in regions)
                if not already_covered:
                    regions.append(self._estimate_face_from_person(pbox, preserve_helmet_top))

        for reg in regions:
            self._apply_mask_to_region(pil_img, reg)

        return np.array(pil_img), len(regions)

    def anonymize_file(
        self,
        input_path: Path,
        output_path: Path,
        person_boxes: Sequence[BoundingBox] | None = None,
        strip_exif: bool = True,
    ) -> int:
        """Anonimiza una imagen en disco y elimina metadatos EXIF."""
        with Image.open(input_path) as im:
            rgb = np.array(im.convert("RGB"))
        anon_rgb, count = self.anonymize_array(rgb, person_boxes=person_boxes)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_img = Image.fromarray(anon_rgb)
        if strip_exif:
            # Al guardar una nueva Image.fromarray no se copian bloques EXIF/GPS originales
            out_img.save(output_path, quality=92)
        else:
            out_img.save(output_path)
        return count


def purge_expired_evidence(evidence_dir: Path, retention_days: int = 15) -> list[Path]:
    """Elimina evidencias visuales que superen el periodo máximo de retención permitido.

    Mitiga el riesgo de almacenamiento indefinido de imágenes personales (Sección 3.2 y Anexo B).
    """
    if retention_days < 0:
        raise ValueError("retention_days debe ser >= 0")
    if not evidence_dir.exists():
        return []

    cutoff_ts = time.time() - (retention_days * 86400)
    removed: list[Path] = []
    for file_path in evidence_dir.rglob("*"):
        if file_path.is_file() and file_path.name != ".gitkeep":
            if file_path.stat().st_mtime < cutoff_ts:
                file_path.unlink()
                removed.append(file_path)
    return removed
