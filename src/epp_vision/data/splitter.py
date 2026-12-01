"""Partición agrupada y estratificada (train/val/test) libre de fuga de datos (OE1)."""

from __future__ import annotations

import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema, parse_yolo_label_file


def _group_rarity_key(
    group_classes: Counter[int], global_counts: Counter[int]
) -> tuple[float, int]:
    """Ordena grupos priorizando aquellos que contienen las clases más minoritarias."""
    if not group_classes:
        return (float("inf"), 0)
    rarest = min(global_counts[cid] for cid in group_classes)
    return (float(rarest), -sum(group_classes.values()))


def split_dataset_group_aware(
    source_dir: Path,
    output_dir: Path,
    metadata_csv: Path | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    schema: ClassSchema | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Particiona un dataset YOLO en train/val/test garantizando cero fuga por `group_id`.

    Todos los fotogramas con el mismo `group_id` (ej. mismo video de ingreso o sesión)
    se asignan de forma atómica a una única partición, balanceando la presencia de clases
    minoritarias (como `gafas`, `guantes` o `proteccion_auditiva`) entre splits.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio debe sumar 1.0")

    schema = schema or ClassSchema()
    src_images_dir = source_dir / "images"
    src_labels_dir = source_dir / "labels"
    if not src_images_dir.exists():
        raise FileNotFoundError(f"No se encontró la carpeta de imágenes: {src_images_dir}")

    meta_lookup: dict[str, dict[str, Any]] = {}
    if metadata_csv is not None and metadata_csv.exists():
        meta_df = pd.read_csv(metadata_csv)
        if "image_id" in meta_df.columns:
            meta_lookup = meta_df.set_index("image_id").to_dict(orient="index")

    images = sorted(
        p for p in src_images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No hay imágenes en {src_images_dir}")

    # Agrupar imágenes por group_id (si no existe metadata, cada imagen es su propio grupo)
    groups: dict[str, list[Path]] = defaultdict(list)
    group_class_counts: dict[str, Counter[int]] = defaultdict(Counter)
    global_class_counts: Counter[int] = Counter()

    for img_path in images:
        info = meta_lookup.get(img_path.stem, {})
        gid = str(info.get("group_id") or img_path.stem)
        groups[gid].append(img_path)

        lbl_path = src_labels_dir / f"{img_path.stem}.txt"
        anns, _ = parse_yolo_label_file(lbl_path, valid_class_ids=set(schema.id_to_name))
        for ann in anns:
            group_class_counts[gid][ann.class_id] += 1
            global_class_counts[ann.class_id] += 1

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    total_imgs = len(images)
    target_img_counts = {sp: total_imgs * r for sp, r in ratios.items()}
    target_class_counts = {
        sp: {cid: cnt * r for cid, cnt in global_class_counts.items()}
        for sp, r in ratios.items()
    }

    # Barajar determinísticamente y ordenar grupos por rareza de clase
    rng = random.Random(seed)
    group_ids = list(groups.keys())
    rng.shuffle(group_ids)
    group_ids.sort(key=lambda g: _group_rarity_key(group_class_counts[g], global_class_counts))

    split_img_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_class_counts: dict[str, Counter[int]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    group_assignment: dict[str, str] = {}

    for gid in group_ids:
        g_size = len(groups[gid])
        g_classes = group_class_counts[gid]

        def split_score(sp: str) -> float:
            # Déficit normalizado de imágenes + déficit de clases presentes en el grupo
            img_deficit = (target_img_counts[sp] - split_img_counts[sp]) / max(target_img_counts[sp], 1.0)
            cls_deficit = 0.0
            for cid, cnt in g_classes.items():
                tgt = max(target_class_counts[sp].get(cid, 0.0), 1e-6)
                cls_deficit += ((tgt - split_class_counts[sp][cid]) / tgt) * (1.0 if cnt > 0 else 0.0)
            # Penalizar exceder demasiado el tamaño objetivo
            overshoot = max(0.0, (split_img_counts[sp] + g_size - target_img_counts[sp]) / max(total_imgs, 1))
            return img_deficit + 0.5 * cls_deficit - 1.5 * overshoot

        chosen = max(("train", "val", "test"), key=split_score)
        group_assignment[gid] = chosen
        split_img_counts[chosen] += g_size
        split_class_counts[chosen].update(g_classes)

    # Copiar archivos a estructura estándar YOLO: images/{train,val,test} y labels/{train,val,test}
    for sp in ("train", "val", "test"):
        (output_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for gid, img_list in groups.items():
        sp = group_assignment[gid]
        for img_path in img_list:
            dst_img = output_dir / "images" / sp / img_path.name
            shutil.copy2(img_path, dst_img)

            src_lbl = src_labels_dir / f"{img_path.stem}.txt"
            dst_lbl = output_dir / "labels" / sp / f"{img_path.stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

            base_meta = dict(meta_lookup.get(img_path.stem, {}))
            base_meta.update(
                {
                    "image_id": img_path.stem,
                    "group_id": gid,
                    "split": sp,
                    "image_path": str(dst_img),
                    "label_path": str(dst_lbl),
                }
            )
            rows.append(base_meta)

    split_df = pd.DataFrame(rows).sort_values(["split", "image_id"]).reset_index(drop=True)
    split_df.to_csv(output_dir / "splits_metadata.csv", index=False)

    # Generar dataset.yaml compatible con Ultralytics YOLOv8 / YOLO11
    dataset_yaml = {
        "path": str(output_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": schema.num_classes,
        "names": {int(cid): name for cid, name in sorted(schema.id_to_name.items())},
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return split_df, yaml_path
