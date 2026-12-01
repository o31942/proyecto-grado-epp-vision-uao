"""Esquema canónico de clases y validación de etiquetas YOLO (OE1 — Anexo C)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from epp_vision.config import load_classes_config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class YoloAnnotation:
    """Una línea válida en un archivo de etiqueta YOLO."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )


class ClassSchema:
    """Gestiona el mapeo canónico de clases visuales definido en Anexo C."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg = load_classes_config(config_path)
        self.version: str = cfg.get("version", "1.0.0")
        raw_classes = cfg["classes"]
        self.id_to_name: dict[int, str] = {
            int(cid): info["name"] for cid, info in raw_classes.items()
        }
        self.name_to_id: dict[str, int] = {v: k for k, v in self.id_to_name.items()}
        self.class_meta: dict[int, dict] = {int(cid): info for cid, info in raw_classes.items()}
        self.public_mappings: dict[str, str | None] = {
            k.strip().lower(): v for k, v in cfg.get("public_source_mappings", {}).items()
        }

    @property
    def num_classes(self) -> int:
        return len(self.id_to_name)

    @property
    def ordered_names(self) -> list[str]:
        return [self.id_to_name[i] for i in sorted(self.id_to_name)]

    def map_external_label(self, raw_label: str) -> int | None:
        """Mapea un nombre de clase proveniente de un dataset público al ID canónico."""
        normalized = raw_label.strip().lower().replace(" ", "_")
        if normalized in self.name_to_id:
            return self.name_to_id[normalized]
        mapped = self.public_mappings.get(normalized)
        if mapped is None:
            return None
        return self.name_to_id.get(mapped)


def parse_yolo_label_file(
    label_path: Path, valid_class_ids: set[int] | None = None
) -> tuple[list[YoloAnnotation], list[str]]:
    """Parsea y valida un archivo de etiquetas YOLO devolviendo anotaciones y errores."""
    annotations: list[YoloAnnotation] = []
    errors: list[str] = []

    if not label_path.exists():
        return annotations, [f"Archivo de etiqueta inexistente: {label_path}"]

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return annotations, errors

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(
                f"{label_path.name}:{line_no} formato inválido (se esperaban 5 columnas, hay {len(parts)})"
            )
            continue
        try:
            cid = int(parts[0])
            xc, yc, bw, bh = (float(x) for x in parts[1:])
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} valores numéricos inválidos")
            continue

        if valid_class_ids is not None and cid not in valid_class_ids:
            errors.append(f"{label_path.name}:{line_no} class_id={cid} fuera del esquema canónico")
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(
                f"{label_path.name}:{line_no} coordenadas fuera de rango [0,1]: ({xc}, {yc}, {bw}, {bh})"
            )
            continue

        annotations.append(YoloAnnotation(cid, xc, yc, bw, bh))

    return annotations, errors


def write_yolo_label_file(label_path: Path, annotations: list[YoloAnnotation]) -> None:
    """Escribe anotaciones YOLO ordenadas y reproducibles."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [ann.to_yolo_line() for ann in annotations]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
