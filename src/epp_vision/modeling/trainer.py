"""Pipeline reproducible de entrenamiento, bitácora experimental y exportación ONNX (OE2)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from epp_vision.config import PROJECT_ROOT, load_train_config

EXPERIMENT_LOG_FIELDS = [
    "experiment_id",
    "timestamp_utc",
    "model_arch",
    "base_weights",
    "dataset_version",
    "imgsz",
    "epochs",
    "batch_size",
    "lr0",
    "seed",
    "augment_profile",
    "val_map50",
    "val_map50_95",
    "val_precision",
    "val_recall",
    "val_f1",
    "critical_fn_rate",
    "latency_p95_ms",
    "onnx_exported",
    "weights_sha256",
    "status",
    "notes",
]


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_experiment_log(row: dict[str, Any], log_csv_path: Path | None = None) -> Path:
    """Registra una ejecución experimental en models/bitacora_experimentos.csv."""
    log_path = log_csv_path or (PROJECT_ROOT / "models" / "bitacora_experimentos.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0

    sanitized = {k: row.get(k, "") for k in EXPERIMENT_LOG_FIELDS}
    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(sanitized)
    return log_path


def train_yolo_experiment(
    dataset_yaml: Path,
    model_profile_name: str = "baseline_yolo11n",
    dataset_version: str = "v1.0.0",
    output_project_dir: Path | None = None,
    device: str = "0",
    train_config_path: Path | None = None,
    epochs_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | None = None,
    log_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Entrena un modelo YOLO reproducible usando configs/train_config.yaml y registra auditoría."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "models" / ".ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "1")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Para entrenar modelos YOLO instala `ultralytics` (o ejecuta el notebook en Google Colab GPU)."
        ) from exc

    cfg = load_train_config(train_config_path)
    candidates = {m["name"]: m for m in cfg["candidate_models"]}
    if model_profile_name not in candidates:
        raise ValueError(
            f"Perfil '{model_profile_name}' no existe en train_config.yaml. "
            f"Disponibles: {list(candidates.keys())}"
        )

    profile = candidates[model_profile_name]
    defaults = cfg["training_defaults"]
    aug = cfg["augmentations"]

    exp_id = f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{model_profile_name}"
    runs_dir = output_project_dir or (PROJECT_ROOT / "models" / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    epochs = epochs_override if epochs_override is not None else int(profile["epochs"])
    imgsz = imgsz_override if imgsz_override is not None else int(profile["imgsz"])
    batch = batch_override if batch_override is not None else int(profile["batch"])
    lr0 = float(profile["lr0"])
    seed = int(cfg.get("seed", 42))

    local_weights = PROJECT_ROOT / "models" / "weights" / profile["weights"]
    weights_source = str(local_weights) if local_weights.exists() else profile["weights"]
    model = YOLO(weights_source)
    results = model.train(
        data=str(dataset_yaml),
        project=str(runs_dir),
        name=exp_id,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        seed=seed,
        deterministic=bool(cfg.get("deterministic", True)),
        device=device,
        optimizer=defaults.get("optimizer", "AdamW"),
        patience=int(defaults.get("patience", 20)),
        weight_decay=float(defaults.get("weight_decay", 0.0005)),
        warmup_epochs=float(defaults.get("warmup_epochs", 3.0)),
        cos_lr=bool(defaults.get("cos_lr", True)),
        workers=0 if (os.name == "nt" and str(device).lower() == "cpu") else int(defaults.get("workers", 4)),
        hsv_h=float(aug.get("hsv_h", 0.015)),
        hsv_s=float(aug.get("hsv_s", 0.5)),
        hsv_v=float(aug.get("hsv_v", 0.45)),
        degrees=float(aug.get("degrees", 5.0)),
        translate=float(aug.get("translate", 0.1)),
        scale=float(aug.get("scale", 0.5)),
        fliplr=float(aug.get("fliplr", 0.5)),
        mosaic=float(aug.get("mosaic", 0.8)),
        mixup=float(aug.get("mixup", 0.1)),
        close_mosaic=min(int(aug.get("close_mosaic", 15)), max(3, epochs // 3)),
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    metrics_dict = getattr(results, "results_dict", {}) or {}

    val_p = float(metrics_dict.get("metrics/precision(B)", 0.0))
    val_r = float(metrics_dict.get("metrics/recall(B)", 0.0))
    val_map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
    val_map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
    val_f1 = (2 * val_p * val_r / (val_p + val_r)) if (val_p + val_r) > 0 else 0.0

    onnx_exported = False
    onnx_path = ""
    if defaults.get("export_onnx", True) and best_weights.exists():
        best_model = YOLO(str(best_weights))
        exported = best_model.export(format="onnx", imgsz=imgsz, opset=int(defaults.get("onnx_opset", 12)))
        onnx_exported = True
        onnx_path = str(exported)

    weights_hash = _sha256_file(best_weights)
    record = {
        "experiment_id": exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_arch": model_profile_name,
        "base_weights": profile["weights"],
        "dataset_version": dataset_version,
        "imgsz": imgsz,
        "epochs": epochs,
        "batch_size": batch,
        "lr0": lr0,
        "seed": seed,
        "augment_profile": "industrial_default",
        "val_map50": round(val_map50, 4),
        "val_map50_95": round(val_map50_95, 4),
        "val_precision": round(val_p, 4),
        "val_recall": round(val_r, 4),
        "val_f1": round(val_f1, 4),
        "critical_fn_rate": "",
        "latency_p95_ms": "",
        "onnx_exported": str(onnx_exported).lower(),
        "weights_sha256": weights_hash,
        "status": "completed",
        "notes": profile.get("notes", ""),
    }
    append_experiment_log(record, log_csv_path=log_csv_path)

    metadata_out = save_dir / "run_metadata.json"
    metadata_out.write_text(
        json.dumps(
            {
                **record,
                "best_weights_path": str(best_weights),
                "onnx_path": onnx_path,
                "dataset_yaml": str(dataset_yaml),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return record
