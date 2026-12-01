"""Armonización de datasets públicos (YOLO / COCO) al esquema canónico de EPP (OE1)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from epp_vision.data.schema import (
    IMAGE_EXTENSIONS,
    ClassSchema,
    YoloAnnotation,
    parse_yolo_label_file,
    write_yolo_label_file,
)


@dataclass
class HarmonizeStats:
    source_name: str
    images_processed: int = 0
    images_kept: int = 0
    annotations_kept: int = 0
    annotations_dropped: int = 0
    unmapped_labels: dict[str, int] | None = None


def harmonize_yolo_dataset(
    source_images_dir: Path,
    source_labels_dir: Path,
    source_class_names: dict[int, str],
    output_dir: Path,
    source_tag: str,
    schema: ClassSchema | None = None,
    keep_empty_images: bool = False,
) -> tuple[HarmonizeStats, pd.DataFrame]:
    """Convierte un dataset público en formato YOLO al esquema canónico Anexo C.

    Args:
        source_images_dir: Carpeta de imágenes origen.
        source_labels_dir: Carpeta de etiquetas YOLO (.txt) origen.
        source_class_names: Diccionario {source_class_id: source_class_name}.
        output_dir: Carpeta destino (crea images/ y labels/).
        source_tag: Identificador trazable de la fuente (ej. 'roboflow_ppe_v1').
        schema: Esquema canónico. Si es None, carga configs/classes.yaml.
        keep_empty_images: Si True conserva imágenes sin objetos mapeados (hard negatives).
    """
    schema = schema or ClassSchema()
    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    id_map: dict[int, int | None] = {}
    unmapped_counts: dict[str, int] = {}
    for src_id, src_name in source_class_names.items():
        id_map[int(src_id)] = schema.map_external_label(src_name)

    stats = HarmonizeStats(source_name=source_tag, unmapped_labels={})
    metadata_rows: list[dict[str, Any]] = []

    image_files = sorted(
        p for p in source_images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for idx, img_path in enumerate(image_files):
        stats.images_processed += 1
        rel_stem = img_path.stem
        label_path = source_labels_dir / f"{rel_stem}.txt"
        raw_anns, _ = parse_yolo_label_file(label_path, valid_class_ids=None)

        mapped_anns: list[YoloAnnotation] = []
        for ann in raw_anns:
            src_name = source_class_names.get(ann.class_id, f"unknown_{ann.class_id}")
            canonical_id = id_map.get(ann.class_id)
            if canonical_id is None:
                stats.annotations_dropped += 1
                unmapped_counts[src_name] = unmapped_counts.get(src_name, 0) + 1
                continue
            mapped_anns.append(
                YoloAnnotation(
                    class_id=canonical_id,
                    x_center=ann.x_center,
                    y_center=ann.y_center,
                    width=ann.width,
                    height=ann.height,
                )
            )
            stats.annotations_kept += 1

        if not mapped_anns and not keep_empty_images:
            continue

        new_stem = f"{source_tag}_{idx:06d}_{rel_stem}"
        dst_img = out_images / f"{new_stem}{img_path.suffix.lower()}"
        dst_lbl = out_labels / f"{new_stem}.txt"
        shutil.copy2(img_path, dst_img)
        write_yolo_label_file(dst_lbl, mapped_anns)
        stats.images_kept += 1

        class_names_present = sorted({schema.id_to_name[a.class_id] for a in mapped_anns})
        metadata_rows.append(
            {
                "image_id": new_stem,
                "image_path": str(dst_img),
                "label_path": str(dst_lbl),
                "source_type": "public",
                "source_tag": source_tag,
                "group_id": f"{source_tag}_{rel_stem}",
                "scenario_iluminacion": "normal",
                "scenario_distancia": "media",
                "scenario_oclusion": "ninguna",
                "scenario_densidad": "baja_1_2",
                "classes_present": ";".join(class_names_present),
                "num_objects": len(mapped_anns),
            }
        )

    stats.unmapped_labels = unmapped_counts
    df_meta = pd.DataFrame(metadata_rows)
    if not df_meta.empty:
        df_meta.to_csv(output_dir / f"metadata_{source_tag}.csv", index=False)
    return stats, df_meta


def harmonize_coco_dataset(
    coco_json_path: Path,
    source_images_dir: Path,
    output_dir: Path,
    source_tag: str,
    schema: ClassSchema | None = None,
    keep_empty_images: bool = False,
) -> tuple[HarmonizeStats, pd.DataFrame]:
    """Convierte anotaciones en formato COCO JSON a formato YOLO canónico (Anexo C)."""
    schema = schema or ClassSchema()
    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    payload = json.loads(coco_json_path.read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in payload.get("categories", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in payload.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    stats = HarmonizeStats(source_name=source_tag, unmapped_labels={})
    unmapped_counts: dict[str, int] = {}
    metadata_rows: list[dict[str, Any]] = []

    for idx, img_info in enumerate(payload.get("images", [])):
        stats.images_processed += 1
        file_name = img_info["file_name"]
        src_img = source_images_dir / file_name
        if not src_img.exists():
            continue

        img_w = int(img_info.get("width", 0))
        img_h = int(img_info.get("height", 0))
        if img_w <= 0 or img_h <= 0:
            with Image.open(src_img) as im:
                img_w, img_h = im.size

        mapped_anns: list[YoloAnnotation] = []
        for ann in anns_by_image.get(img_info["id"], []):
            src_name = cat_id_to_name.get(ann["category_id"], "unknown")
            canonical_id = schema.map_external_label(src_name)
            if canonical_id is None:
                stats.annotations_dropped += 1
                unmapped_counts[src_name] = unmapped_counts.get(src_name, 0) + 1
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            xc = min(max((x + w / 2.0) / img_w, 0.0), 1.0)
            yc = min(max((y + h / 2.0) / img_h, 0.0), 1.0)
            bw = min(max(w / img_w, 1e-6), 1.0)
            bh = min(max(h / img_h, 1e-6), 1.0)
            mapped_anns.append(YoloAnnotation(canonical_id, xc, yc, bw, bh))
            stats.annotations_kept += 1

        if not mapped_anns and not keep_empty_images:
            continue

        new_stem = f"{source_tag}_{idx:06d}_{Path(file_name).stem}"
        dst_img = out_images / f"{new_stem}{src_img.suffix.lower()}"
        dst_lbl = out_labels / f"{new_stem}.txt"
        shutil.copy2(src_img, dst_img)
        write_yolo_label_file(dst_lbl, mapped_anns)
        stats.images_kept += 1

        metadata_rows.append(
            {
                "image_id": new_stem,
                "image_path": str(dst_img),
                "label_path": str(dst_lbl),
                "source_type": "public",
                "source_tag": source_tag,
                "group_id": f"{source_tag}_{Path(file_name).stem}",
                "scenario_iluminacion": "normal",
                "scenario_distancia": "media",
                "scenario_oclusion": "ninguna",
                "scenario_densidad": "baja_1_2",
                "classes_present": ";".join(
                    sorted({schema.id_to_name[a.class_id] for a in mapped_anns})
                ),
                "num_objects": len(mapped_anns),
            }
        )

    stats.unmapped_labels = unmapped_counts
    df_meta = pd.DataFrame(metadata_rows)
    if not df_meta.empty:
        df_meta.to_csv(output_dir / f"metadata_{source_tag}.csv", index=False)
    return stats, df_meta
