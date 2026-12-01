"""Pipeline reproducible OE1 con dataset público real (Ultralytics Construction-PPE, CC BY 4.0).

Descomprime data/external/construction-ppe.zip, armoniza todas las imágenes y etiquetas
al esquema canónico Anexo C, calcula variables contextuales objetivas por escena
(iluminación, densidad, distancia y oclusión), particiona en train/val/test sin fuga de
datos (70/15/15), ejecuta la auditoría Quality Gate y genera el manifiesto SHA-256.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.audit import audit_dataset
from epp_vision.data.harmonize import harmonize_yolo_dataset
from epp_vision.data.schema import ClassSchema, parse_yolo_label_file
from epp_vision.data.splitter import split_dataset_group_aware
from epp_vision.data.versioning import create_dataset_manifest
from epp_vision.types import BoundingBox

CONSTRUCTION_PPE_CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}


def _enrich_contextual_scenarios(interim_dir: Path, meta_df: pd.DataFrame, schema: ClassSchema) -> pd.DataFrame:
    """Etiqueta variables contextuales objetivas a partir de píxeles y cajas GT reales."""
    person_id = schema.name_to_id["persona"]
    enriched_rows = []
    for _, row in meta_df.iterrows():
        img_path = Path(row["image_path"])
        lbl_path = Path(row["label_path"])
        with Image.open(img_path) as im:
            rgb = np.array(im.convert("RGB"))
            img_w, img_h = im.size

        # Iluminación basada en luminancia media (Rec. 709)
        luma = float(np.mean(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]))
        if luma < 85.0:
            iluminacion = "baja"
        elif luma > 185.0:
            iluminacion = "contraluz"
        else:
            iluminacion = "normal"

        anns, _ = parse_yolo_label_file(lbl_path, valid_class_ids=set(schema.id_to_name))
        person_boxes = [
            BoundingBox.from_yolo(a.x_center, a.y_center, a.width, a.height, img_w, img_h)
            for a in anns
            if a.class_id == person_id
        ]
        n_persons = len(person_boxes)
        if n_persons <= 2:
            densidad = "baja_1_2"
        elif n_persons <= 5:
            densidad = "media_3_5"
        else:
            densidad = "alta_6_mas"

        if person_boxes:
            med_h = float(np.median([b.height / img_h for b in person_boxes]))
            distancia = "corta" if med_h >= 0.55 else ("media" if med_h >= 0.25 else "larga")
        else:
            distancia = "media"

        max_iou = 0.0
        for i in range(len(person_boxes)):
            for j in range(i + 1, len(person_boxes)):
                max_iou = max(max_iou, person_boxes[i].iou(person_boxes[j]))
        oclusion = "alta" if max_iou >= 0.35 else ("parcial" if max_iou >= 0.10 else "ninguna")

        updated = dict(row)
        updated["scenario_iluminacion"] = iluminacion
        updated["scenario_distancia"] = distancia
        updated["scenario_oclusion"] = oclusion
        updated["scenario_densidad"] = densidad
        updated["num_persons"] = n_persons
        enriched_rows.append(updated)

    out_df = pd.DataFrame(enriched_rows)
    out_df.to_csv(interim_dir / "metadata_enriched.csv", index=False)
    return out_df


def main() -> None:
    schema = ClassSchema()
    zip_path = PROJECT_ROOT / "data" / "external" / "construction-ppe.zip"
    extract_dir = PROJECT_ROOT / "data" / "external" / "construction-ppe"
    interim_dir = PROJECT_ROOT / "data" / "interim" / "construction_ppe_harmonized"
    processed_dir = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public"
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "dataset_v1.0.0-public.json"

    if not zip_path.exists():
        raise FileNotFoundError(f"No existe {zip_path}")

    if not (extract_dir / "images").exists():
        print(f"Descomprimiendo {zip_path.name}...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        # Normalizar si el zip extrajo una subcarpeta interna `construction-ppe/`
        nested = extract_dir / "construction-ppe"
        if nested.exists() and (nested / "images").exists():
            for child in nested.iterdir():
                target = extract_dir / child.name
                if not target.exists():
                    shutil.move(str(child), str(target))
            shutil.rmtree(nested, ignore_errors=True)

    # Limpiar directorios previos para ejecución 100% determinista
    if interim_dir.exists():
        shutil.rmtree(interim_dir)
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    dfs = []
    img_root = extract_dir / "images"
    lbl_root = extract_dir / "labels"

    candidate_splits = [d.name for d in sorted(img_root.iterdir()) if d.is_dir()]
    if not candidate_splits:
        candidate_splits = ["."]

    for sp in candidate_splits:
        src_img = img_root / sp if sp != "." else img_root
        src_lbl = lbl_root / sp if sp != "." else lbl_root
        if not src_lbl.exists():
            continue
        tag = f"cppe_{sp}" if sp != "." else "cppe"
        stats, df = harmonize_yolo_dataset(
            source_images_dir=src_img,
            source_labels_dir=src_lbl,
            source_class_names=CONSTRUCTION_PPE_CLASSES,
            output_dir=interim_dir,
            source_tag=tag,
            schema=schema,
            keep_empty_images=False,
        )
        print(f"Armonizado [{sp}]: {stats}")
        if not df.empty:
            dfs.append(df)

    combined_meta = pd.concat(dfs, ignore_index=True)

    # Deduplicar por contenido (MD5) antes de particionar para garantizar cero fuga entre splits
    import hashlib

    seen_hashes: set[str] = set()
    keep_mask = []
    removed_dups = 0
    for _, row in combined_meta.iterrows():
        p = Path(row["image_path"])
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if md5 in seen_hashes:
            keep_mask.append(False)
            p.unlink(missing_ok=True)
            Path(row["label_path"]).unlink(missing_ok=True)
            removed_dups += 1
        else:
            seen_hashes.add(md5)
            keep_mask.append(True)
    combined_meta = combined_meta[keep_mask].reset_index(drop=True)
    print(f"Duplicados exactos eliminados antes de split: {removed_dups} | Imágenes únicas: {len(combined_meta)}")

    _enrich_contextual_scenarios(interim_dir, combined_meta, schema)

    split_df, yaml_path = split_dataset_group_aware(
        source_dir=interim_dir,
        output_dir=processed_dir,
        metadata_csv=interim_dir / "metadata_enriched.csv",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        schema=schema,
    )

    audit = audit_dataset(processed_dir, schema=schema, metadata_csv=processed_dir / "splits_metadata.csv")
    audit.to_json(processed_dir / "audit_report.json")
    manifest = create_dataset_manifest(
        dataset_root=processed_dir,
        version="v1.0.0-public",
        manifest_output_path=manifest_path,
        sources_description=[
            "Ultralytics Construction-PPE (CC BY 4.0) — https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
        ],
        metadata_csv=processed_dir / "splits_metadata.csv",
        schema=schema,
        notes=(
            "Dataset público real armonizado al Anexo C (persona, casco, chaleco, gafas, guantes), "
            "deduplicado por MD5 y particionado sin fuga (70/15/15). Listo para incorporar datos propios de planta (v2.0.0-hybrid)."
        ),
    )

    print("\n=== RESUMEN OE1 REAL (v1.0.0-public) ===")
    print(json.dumps({
        "total_images": len(split_df),
        "split_counts": manifest["split_image_counts"],
        "class_instance_counts": manifest["class_instance_counts"],
        "imbalance_ratio": manifest["imbalance_ratio"],
        "quality_gate_passed": manifest["quality_gate_passed"],
        "hash_leakage": manifest["split_hash_leakage_count"],
        "group_leakage": manifest["split_group_leakage_count"],
        "sha256": manifest["sha256_fingerprint"][:24] + "...",
        "dataset_yaml": str(yaml_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
