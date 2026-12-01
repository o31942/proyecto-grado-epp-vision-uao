"""Auditoría integral de calidad, balance y prevención de fuga de datos del dataset (OE1)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema, parse_yolo_label_file


@dataclass
class DatasetAuditReport:
    dataset_root: str
    total_images: int = 0
    total_labels: int = 0
    total_annotations: int = 0
    missing_label_files: list[str] = field(default_factory=list)
    orphan_label_files: list[str] = field(default_factory=list)
    empty_label_files: list[str] = field(default_factory=list)
    corrupt_images: list[str] = field(default_factory=list)
    label_format_errors: list[str] = field(default_factory=list)
    small_bbox_warnings: dict[str, int] = field(default_factory=dict)
    duplicate_image_hashes: dict[str, list[str]] = field(default_factory=dict)
    class_instance_counts: dict[str, int] = field(default_factory=dict)
    class_image_counts: dict[str, int] = field(default_factory=dict)
    imbalance_ratio: float | None = None
    split_hash_leakage: list[dict[str, Any]] = field(default_factory=list)
    split_group_leakage: list[dict[str, Any]] = field(default_factory=list)
    passed_quality_gate: bool = True
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_dataset(
    dataset_root: Path,
    schema: ClassSchema | None = None,
    metadata_csv: Path | None = None,
) -> DatasetAuditReport:
    """Audita un dataset YOLO (plano o particionado en train/val/test).

    Controles verificados (Sección 5.1 Fase 1):
    - Consistencia de etiquetas y rangos de cajas delimitadoras.
    - Integridad de imágenes (corruptas, huérfanas, duplicadas por hash MD5).
    - Detección de objetos pequeños (crítico para gafas y guantes).
    - Análisis de desbalance de clases.
    - Prevención de fuga de datos (data leakage) por hash y por `group_id` entre particiones.
    """
    schema = schema or ClassSchema()
    valid_ids = set(schema.id_to_name.keys())
    report = DatasetAuditReport(dataset_root=str(dataset_root))

    # Detectar si está particionado (images/train, images/val, images/test) o plano (images/)
    split_dirs: dict[str, tuple[Path, Path]] = {}
    if (dataset_root / "images" / "train").exists():
        for sp in ("train", "val", "test"):
            img_d = dataset_root / "images" / sp
            lbl_d = dataset_root / "labels" / sp
            if img_d.exists():
                split_dirs[sp] = (img_d, lbl_d)
    else:
        split_dirs["all"] = (dataset_root / "images", dataset_root / "labels")

    instance_counter: Counter[str] = Counter({name: 0 for name in schema.ordered_names})
    image_class_counter: Counter[str] = Counter({name: 0 for name in schema.ordered_names})
    small_bbox_counter: Counter[str] = Counter()
    hash_to_files: dict[str, list[tuple[str, str]]] = {}

    for split_name, (img_dir, lbl_dir) in split_dirs.items():
        if not img_dir.exists():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        report.total_images += len(imgs)
        report.total_labels += len(lbls)

        for orphan in sorted(lbl_stems - img_stems):
            report.orphan_label_files.append(f"{split_name}/{orphan}.txt")

        for img_path in imgs:
            # 1. Integridad y dimensiones de imagen
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except Exception:
                report.corrupt_images.append(f"{split_name}/{img_path.name}")
                continue

            # 2. Hash para duplicados y leakage entre splits
            md5 = _file_md5(img_path)
            hash_to_files.setdefault(md5, []).append((split_name, img_path.name))

            # 3. Validación de etiqueta asociada
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                report.missing_label_files.append(f"{split_name}/{img_path.name}")
                continue

            anns, errs = parse_yolo_label_file(lbl_path, valid_class_ids=valid_ids)
            report.label_format_errors.extend(errs)
            if not anns:
                report.empty_label_files.append(f"{split_name}/{lbl_path.name}")
                continue

            seen_in_img: set[str] = set()
            for ann in anns:
                cname = schema.id_to_name[ann.class_id]
                instance_counter[cname] += 1
                seen_in_img.add(cname)
                report.total_annotations += 1

                min_px = schema.class_meta[ann.class_id].get("min_recommended_bbox_px", 10)
                if ann.width * img_w < min_px or ann.height * img_h < min_px:
                    small_bbox_counter[cname] += 1

            for cname in seen_in_img:
                image_class_counter[cname] += 1

    # Duplicados y fuga de datos por hash entre particiones
    for digest, occurrences in hash_to_files.items():
        if len(occurrences) > 1:
            report.duplicate_image_hashes[digest] = [f"{sp}/{fn}" for sp, fn in occurrences]
            splits_involved = {sp for sp, _ in occurrences}
            if len(splits_involved) > 1:
                report.split_hash_leakage.append(
                    {"md5": digest, "splits": sorted(splits_involved), "files": [f"{sp}/{fn}" for sp, fn in occurrences]}
                )

    # Fuga de datos por group_id (ej. fotogramas del mismo video en train y test)
    if metadata_csv is not None and metadata_csv.exists():
        meta_df = pd.read_csv(metadata_csv)
        if {"group_id", "split"}.issubset(meta_df.columns):
            grouped = meta_df.groupby("group_id")["split"].nunique()
            leaking_groups = grouped[grouped > 1].index.tolist()
            for grp in leaking_groups:
                splits = sorted(meta_df.loc[meta_df["group_id"] == grp, "split"].unique().tolist())
                report.split_group_leakage.append({"group_id": str(grp), "splits": splits})

    report.class_instance_counts = dict(instance_counter)
    report.class_image_counts = dict(image_class_counter)
    report.small_bbox_warnings = dict(small_bbox_counter)

    non_zero_counts = [
        cnt
        for cid, name in schema.id_to_name.items()
        if not schema.class_meta[cid].get("optional_class", False)
        and (cnt := instance_counter[name]) > 0
    ]
    if len(non_zero_counts) >= 2:
        report.imbalance_ratio = round(max(non_zero_counts) / min(non_zero_counts), 2)

    # Reglas del Quality Gate y recomendaciones automáticas
    if report.corrupt_images or report.label_format_errors:
        report.passed_quality_gate = False
        report.recommendations.append("Corregir imágenes corruptas y errores de formato de etiquetas antes de entrenar.")
    if report.split_hash_leakage or report.split_group_leakage:
        report.passed_quality_gate = False
        report.recommendations.append(
            "ALERTA CRÍTICA DE FUGA DE DATOS: Existen imágenes o grupos (videos/sesiones) repetidos entre particiones. Re-ejecutar splitter agrupado."
        )
    if report.imbalance_ratio is not None and report.imbalance_ratio > 5.0:
        report.recommendations.append(
            f"Desbalance elevado detectado (ratio {report.imbalance_ratio}:1). Aplicar muestreo balanceado, copy-paste/mosaic o recolectar más muestras de clases minoritarias."
        )
    if report.small_bbox_warnings:
        report.recommendations.append(
            f"Objetos pequeños detectados ({report.small_bbox_warnings}). Considerar entrenamiento a mayor resolución (imgsz=800) para gafas y guantes."
        )
    if not report.recommendations:
        report.recommendations.append("Dataset cumple controles de consistencia, integridad y ausencia de fuga de datos.")

    return report
