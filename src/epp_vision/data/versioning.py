"""Versionamiento reproducible del dataset y generación de manifiesto con SHA-256 (OE1)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from epp_vision.data.audit import DatasetAuditReport, audit_dataset
from epp_vision.data.schema import IMAGE_EXTENSIONS, ClassSchema


def compute_dataset_fingerprint(dataset_root: Path) -> tuple[str, int]:
    """Calcula un hash SHA-256 determinístico del conjunto de imágenes y etiquetas."""
    hasher = hashlib.sha256()
    file_count = 0
    tracked_files = sorted(
        p
        for p in dataset_root.rglob("*")
        if p.is_file() and (p.suffix.lower() in IMAGE_EXTENSIONS or p.suffix.lower() == ".txt")
    )
    for fp in tracked_files:
        rel = fp.relative_to(dataset_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        file_count += 1
    return hasher.hexdigest(), file_count


def create_dataset_manifest(
    dataset_root: Path,
    version: str,
    manifest_output_path: Path,
    sources_description: list[str],
    metadata_csv: Path | None = None,
    schema: ClassSchema | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Genera un manifiesto versionado del dataset con auditoría y huella criptográfica."""
    schema = schema or ClassSchema()
    audit: DatasetAuditReport = audit_dataset(dataset_root, schema=schema, metadata_csv=metadata_csv)
    fingerprint, tracked_files = compute_dataset_fingerprint(dataset_root)

    split_counts: dict[str, int] = {}
    if (dataset_root / "images" / "train").exists():
        for sp in ("train", "val", "test"):
            sp_dir = dataset_root / "images" / sp
            split_counts[sp] = (
                sum(1 for p in sp_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
                if sp_dir.exists()
                else 0
            )
    else:
        split_counts["all"] = audit.total_images

    manifest = {
        "dataset_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": schema.version,
        "classes": schema.id_to_name,
        "dataset_root": str(dataset_root),
        "sources": sources_description,
        "sha256_fingerprint": fingerprint,
        "tracked_files": tracked_files,
        "split_image_counts": split_counts,
        "quality_gate_passed": audit.passed_quality_gate,
        "class_instance_counts": audit.class_instance_counts,
        "class_image_counts": audit.class_image_counts,
        "imbalance_ratio": audit.imbalance_ratio,
        "split_hash_leakage_count": len(audit.split_hash_leakage),
        "split_group_leakage_count": len(audit.split_group_leakage),
        "recommendations": audit.recommendations,
        "notes": notes,
    }

    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
