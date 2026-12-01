"""Pruebas unitarias y de integración para OE1 (Dataset, privacidad, auditoría y partición)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from epp_vision.data.audit import audit_dataset
from epp_vision.data.harmonize import harmonize_yolo_dataset
from epp_vision.data.schema import (
    ClassSchema,
    YoloAnnotation,
    parse_yolo_label_file,
    write_yolo_label_file,
)
from epp_vision.data.splitter import split_dataset_group_aware
from epp_vision.data.synthetic_demo import generate_synthetic_demo_dataset
from epp_vision.data.versioning import create_dataset_manifest
from epp_vision.privacy.anonymizer import FaceAnonymizer, purge_expired_evidence
from epp_vision.types import BoundingBox


def test_class_schema_and_public_mapping() -> None:
    schema = ClassSchema()
    assert schema.num_classes == 6
    assert schema.name_to_id["persona"] == 0
    assert schema.map_external_label("Hard-Hat") == schema.name_to_id["casco"]
    assert schema.map_external_label("safety_vest") == schema.name_to_id["chaleco"]
    assert schema.map_external_label("goggles") == schema.name_to_id["gafas"]
    assert schema.map_external_label("no_helmet") is None


def test_harmonize_yolo_dataset(tmp_path: Path) -> None:
    src_img = tmp_path / "src" / "images"
    src_lbl = tmp_path / "src" / "labels"
    src_img.mkdir(parents=True)
    src_lbl.mkdir(parents=True)

    Image.new("RGB", (200, 200), (120, 120, 120)).save(src_img / "sample1.jpg")
    write_yolo_label_file(
        src_lbl / "sample1.txt",
        [
            YoloAnnotation(0, 0.5, 0.5, 0.4, 0.8),  # worker -> persona
            YoloAnnotation(1, 0.5, 0.15, 0.2, 0.12),  # hardhat -> casco
            YoloAnnotation(2, 0.5, 0.15, 0.2, 0.12),  # no_helmet -> descartada
        ],
    )

    out_dir = tmp_path / "harmonized"
    stats, df = harmonize_yolo_dataset(
        source_images_dir=src_img,
        source_labels_dir=src_lbl,
        source_class_names={0: "worker", 1: "hardhat", 2: "no_helmet"},
        output_dir=out_dir,
        source_tag="pub_test",
    )
    assert stats.images_kept == 1
    assert stats.annotations_kept == 2
    assert stats.annotations_dropped == 1
    assert len(df) == 1

    lbl_file = next((out_dir / "labels").glob("*.txt"))
    anns, errs = parse_yolo_label_file(lbl_file, valid_class_ids={0, 1, 2, 3, 4, 5})
    assert not errs
    assert [a.class_id for a in anns] == [0, 1]


def test_group_aware_split_prevents_data_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    _, meta_csv = generate_synthetic_demo_dataset(
        raw_dir, num_sessions=10, frames_per_session=3, seed=7
    )
    split_df, yaml_path = split_dataset_group_aware(
        source_dir=raw_dir,
        output_dir=proc_dir,
        metadata_csv=meta_csv,
        seed=7,
    )
    assert yaml_path.exists()
    assert len(split_df) == 30
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    # Ningún group_id puede estar en más de una partición
    assert (split_df.groupby("group_id")["split"].nunique() == 1).all()

    report = audit_dataset(proc_dir, metadata_csv=proc_dir / "splits_metadata.csv")
    assert report.passed_quality_gate is True
    assert len(report.split_hash_leakage) == 0
    assert len(report.split_group_leakage) == 0

    manifest_path = tmp_path / "manifest.json"
    manifest = create_dataset_manifest(
        dataset_root=proc_dir,
        version="v0.1-test",
        manifest_output_path=manifest_path,
        sources_description=["unit_test"],
        metadata_csv=proc_dir / "splits_metadata.csv",
    )
    assert manifest["quality_gate_passed"] is True
    assert len(manifest["sha256_fingerprint"]) == 64


def test_face_anonymizer_and_retention_purge(tmp_path: Path) -> None:
    img = np.full((240, 200, 3), 180, dtype=np.uint8)
    # Dibujar zona facial con alto contraste para verificar que blur modifica píxeles
    img[35:70, 75:125, :] = 30
    img[45:55, 85:115, :] = 240

    anon = FaceAnonymizer(method="blur", blur_radius=8)
    pbox = BoundingBox(40.0, 10.0, 160.0, 220.0)
    out, count = anon.anonymize_array(img, person_boxes=[pbox])
    assert count >= 1
    assert not np.array_equal(img, out)

    # Probar purga por política de retención
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    old_file = ev_dir / "old_event.jpg"
    fresh_file = ev_dir / "fresh_event.jpg"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")

    old_ts = time.time() - (20 * 86400)
    os.utime(old_file, (old_ts, old_ts))

    removed = purge_expired_evidence(ev_dir, retention_days=15)
    assert old_file in removed
    assert not old_file.exists()
    assert fresh_file.exists()
