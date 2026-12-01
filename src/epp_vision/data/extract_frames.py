"""Extracción controlada de fotogramas desde videos autorizados del ingreso a planta (OE1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epp_vision.privacy.anonymizer import FaceAnonymizer


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    camera_id: str,
    access_point: str,
    sample_every_seconds: float = 1.0,
    min_frame_diff: float = 4.0,
    anonymize_faces: bool = True,
    scenario_tags: dict[str, str] | None = None,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Extrae fotogramas de un video de ingreso asignando group_id para prevenir fuga de datos.

    Requiere `opencv-python` o `opencv-python-headless`.
    Aplica filtro de cambio mínimo entre fotogramas para reducir redundancia y,
    cuando está habilitado, anonimiza rostros antes de guardar el archivo.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "La extracción de video requiere opencv-python-headless. "
            "Instala con: pip install opencv-python-headless"
        ) from exc

    if not video_path.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    out_images = output_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No fue posible abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step = max(1, int(round(fps * sample_every_seconds)))
    group_id = f"{camera_id}_{video_path.stem}"
    anonymizer = FaceAnonymizer() if anonymize_faces else None
    tags = scenario_tags or {}

    rows: list[dict[str, Any]] = []
    frame_idx = 0
    saved = 0
    prev_gray: np.ndarray | None = None

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and min_frame_diff > 0:
                    diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                    if diff < min_frame_diff:
                        frame_idx += 1
                        continue
                prev_gray = gray

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces_blurred = 0
                if anonymizer is not None:
                    frame_rgb, faces_blurred = anonymizer.anonymize_array(frame_rgb)

                image_id = f"{group_id}_f{frame_idx:06d}"
                out_path = out_images / f"{image_id}.jpg"
                out_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path), out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                rows.append(
                    {
                        "image_id": image_id,
                        "image_path": str(out_path),
                        "label_path": str(output_dir / "labels" / f"{image_id}.txt"),
                        "source_type": "propio",
                        "source_tag": video_path.stem,
                        "group_id": group_id,
                        "camera_id": camera_id,
                        "access_point": access_point,
                        "frame_index": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 2),
                        "anonymized": anonymize_faces,
                        "faces_blurred": faces_blurred,
                        "scenario_iluminacion": tags.get("iluminacion", "normal"),
                        "scenario_distancia": tags.get("distancia", "media"),
                        "scenario_oclusion": tags.get("oclusion", "ninguna"),
                        "scenario_densidad": tags.get("densidad", "baja_1_2"),
                    }
                )
                saved += 1
                if max_frames is not None and saved >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(output_dir / f"frames_metadata_{group_id}.csv", index=False)
    return df
