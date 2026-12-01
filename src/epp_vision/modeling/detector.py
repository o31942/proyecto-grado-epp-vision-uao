"""Interfaz modular de detectores de objetos para EPP (Ultralytics YOLO / ONNX y modo demo)."""

from __future__ import annotations

import os
import random
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from epp_vision.config import PROJECT_ROOT
from epp_vision.data.schema import ClassSchema, parse_yolo_label_file
from epp_vision.types import BoundingBox, Detection


class BaseDetector(ABC):
    """Contrato desacoplado para cualquier detector de personas y EPP."""

    model_version: str = "base-0.0.0"

    @abstractmethod
    def predict(self, image_rgb: np.ndarray, image_id: str | None = None) -> list[Detection]:
        """Ejecuta inferencia sobre una imagen RGB (H, W, 3) y retorna detecciones."""


class UltralyticsYOLODetector(BaseDetector):
    """Wrapper reproducible para modelos YOLOv8 / YOLO11 (.pt o exportados a .onnx)."""

    def __init__(
        self,
        weights_path: str | Path,
        model_version: str | None = None,
        conf: float = 0.20,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        schema: ClassSchema | None = None,
    ) -> None:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "models" / ".ultralytics"))
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Para inferencia con pesos YOLO instala `ultralytics`: pip install ultralytics"
            ) from exc

        self.weights_path = Path(weights_path)
        self.model = YOLO(str(self.weights_path))
        self.model_version = model_version or f"yolo:{self.weights_path.stem}"
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.schema = schema or ClassSchema()

    def predict(self, image_rgb: np.ndarray, image_id: str | None = None) -> list[Detection]:
        results = self.model.predict(
            source=image_rgb,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections

        res = results[0]
        boxes = res.boxes
        if boxes is None:
            return detections

        model_names = getattr(res, "names", {}) or {}
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for coords, score, raw_cid in zip(xyxy, confs, clss):
            raw_name = str(model_names.get(int(raw_cid), ""))
            if int(raw_cid) in self.schema.id_to_name and (
                not raw_name or raw_name.lower() == self.schema.id_to_name[int(raw_cid)]
            ):
                canonical_id = int(raw_cid)
            else:
                mapped = self.schema.map_external_label(raw_name)
                if mapped is None:
                    continue
                canonical_id = mapped

            detections.append(
                Detection(
                    class_id=canonical_id,
                    class_name=self.schema.id_to_name[canonical_id],
                    confidence=float(score),
                    bbox=BoundingBox(
                        float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                    ),
                )
            )
        return detections


class SimulatedDemoDetector(BaseDetector):
    """Detector determinístico para pruebas automatizadas, CI y demostración sin GPU.

    Si se proporciona `labels_dir`, lee las anotaciones de referencia para `image_id` y
    simula comportamiento realista de un detector (ruido leve de localización, puntajes de
    confianza realistas y probabilidad controlada de falsos negativos en clases pequeñas
    como `gafas`/`guantes` o baja iluminación).
    """

    def __init__(
        self,
        labels_dir: Path | None = None,
        model_version: str = "demo-sim-v0.1",
        seed: int = 42,
        recall_by_class: dict[str, float] | None = None,
        fp_rate: float = 0.04,
        schema: ClassSchema | None = None,
    ) -> None:
        self.labels_dir = labels_dir
        self.model_version = model_version
        self.seed = seed
        self.fp_rate = fp_rate
        self.schema = schema or ClassSchema()
        self.recall_by_class = recall_by_class or {
            "persona": 0.97,
            "casco": 0.92,
            "chaleco": 0.90,
            "gafas": 0.80,
            "guantes": 0.76,
            "proteccion_auditiva": 0.74,
        }

    def predict(self, image_rgb: np.ndarray, image_id: str | None = None) -> list[Detection]:
        img_h, img_w = image_rgb.shape[:2]
        rng = random.Random(f"{self.seed}:{image_id or image_rgb.shape}")

        if self.labels_dir is not None and image_id is not None:
            lbl_path = self.labels_dir / f"{image_id}.txt"
            if lbl_path.exists():
                anns, _ = parse_yolo_label_file(lbl_path, set(self.schema.id_to_name))
                dets: list[Detection] = []
                # Penalización realista por baja luminosidad media en escena
                mean_luma = float(np.mean(image_rgb))
                luma_penalty = 0.08 if mean_luma < 90.0 else 0.0

                for ann in anns:
                    cname = self.schema.id_to_name[ann.class_id]
                    keep_prob = max(0.3, self.recall_by_class.get(cname, 0.85) - luma_penalty)
                    if rng.random() > keep_prob:
                        continue
                    box = BoundingBox.from_yolo(
                        ann.x_center, ann.y_center, ann.width, ann.height, img_w, img_h
                    )
                    jx = rng.uniform(-3.0, 3.0)
                    jy = rng.uniform(-3.0, 3.0)
                    noisy_box = BoundingBox(
                        max(0.0, box.x1 + jx),
                        max(0.0, box.y1 + jy),
                        min(float(img_w), box.x2 + jx),
                        min(float(img_h), box.y2 + jy),
                    )
                    base_conf = 0.86 if cname in {"persona", "casco", "chaleco"} else 0.72
                    conf = min(0.99, max(0.22, base_conf - luma_penalty + rng.uniform(-0.18, 0.10)))
                    dets.append(
                        Detection(
                            class_id=ann.class_id,
                            class_name=cname,
                            confidence=conf,
                            bbox=noisy_box,
                        )
                    )

                # Simular ocasionalmente un falso positivo leve
                if dets and rng.random() < self.fp_rate:
                    dets.append(
                        Detection(
                            class_id=self.schema.name_to_id["casco"],
                            class_name="casco",
                            confidence=round(rng.uniform(0.32, 0.52), 3),
                            bbox=BoundingBox(15.0, 15.0, 55.0, 50.0),
                        )
                    )
                return dets

        # Fallback por heurística de color para imágenes sintéticas subidas sin etiqueta en el tablero
        return self._detect_synthetic_by_color(image_rgb)

    def _detect_synthetic_by_color(self, image_rgb: np.ndarray) -> list[Detection]:
        """Detecta personas y EPP sintéticos por rangos RGB en modo demostración interactiva."""
        dets: list[Detection] = []
        r = image_rgb[:, :, 0].astype(np.int16)
        g = image_rgb[:, :, 1].astype(np.int16)
        b = image_rgb[:, :, 2].astype(np.int16)

        color_masks = {
            "persona": (b - r > 22) & (b > 50) & (r < 85),
            "casco": (r > 210) & (g > 170) & (b < 65),
            "chaleco": (r > 180) & (g > 210) & (b < 75),
            "gafas": (b > 180) & (g > 140) & (r < 80),
            "guantes": (r > 190) & (g > 60) & (g < 130) & (b < 60),
        }

        h, w = image_rgb.shape[:2]
        for cname, mask in color_masks.items():
            ys, xs = np.where(mask)
            if len(xs) < 25:
                continue
            # Segmentar horizontalmente si hay múltiples personas separadas
            x_sorted = np.unique(xs)
            gaps = np.where(np.diff(x_sorted) > 25)[0]
            splits = np.split(x_sorted, gaps + 1)
            for seg in splits:
                if len(seg) < 8:
                    continue
                seg_mask = mask.copy()
                seg_mask[:, : int(seg[0])] = False
                seg_mask[:, int(seg[-1]) + 1 :] = False
                sy, sx = np.where(seg_mask)
                if len(sx) < 20:
                    continue
                x1, x2 = float(sx.min()), float(sx.max())
                y1, y2 = float(sy.min()), float(sy.max())
                if cname == "persona":
                    # Expandir hacia arriba para incluir cabeza/casco en el bounding box de persona
                    y1 = max(0.0, y1 - (y2 - y1) * 0.40)
                    x1 = max(0.0, x1 - (x2 - x1) * 0.15)
                    x2 = min(float(w), x2 + (x2 - x1) * 0.15)
                dets.append(
                    Detection(
                        class_id=self.schema.name_to_id[cname],
                        class_name=cname,
                        confidence=0.88 if cname != "gafas" else 0.78,
                        bbox=BoundingBox(x1, y1, x2, y2),
                    )
                )
        return dets
