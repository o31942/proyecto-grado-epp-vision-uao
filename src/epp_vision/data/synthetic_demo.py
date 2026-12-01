"""Generador de dataset sintético de demostración para verificación integral (OE1 -> OE3).

Permite ejecutar, probar y demostrar todo el pipeline del proyecto de grado (auditoría,
partición sin fugas, motor de reglas, anonimización, trazabilidad SQLite, tablero y
evaluación por escenarios) de forma 100% reproducible antes y después de incorporar los
datos reales de planta industrial.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

from epp_vision.data.schema import ClassSchema, YoloAnnotation, write_yolo_label_file
from epp_vision.types import BoundingBox

LIGHTING_BG = {
    "normal": (185, 192, 200),
    "baja": (55, 60, 68),
    "contraluz": (230, 234, 240),
}


def generate_synthetic_demo_dataset(
    output_dir: Path,
    num_sessions: int = 12,
    frames_per_session: int = 3,
    img_size: tuple[int, int] = (640, 480),
    seed: int = 42,
) -> tuple[Path, Path]:
    """Genera escenas sintéticas controladas de ingreso a planta con etiquetas YOLO exactas.

    Incluye variaciones controladas de:
    - iluminación (`normal`, `baja`, `contraluz`)
    - densidad de personas (`baja_1_2`, `media_3_5`)
    - cumplimiento e incumplimiento (personas con y sin casco/chaleco/gafas/guantes)
    - `group_id` por sesión para validar la prevención de fuga de datos.
    """
    rng = random.Random(seed)
    schema = ClassSchema()
    img_w, img_h = img_size

    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    lighting_opts = ["normal", "baja", "contraluz"]
    distance_opts = ["corta", "media", "larga"]
    occlusion_opts = ["ninguna", "parcial"]

    rows: list[dict[str, Any]] = []

    for s_idx in range(num_sessions):
        lighting = lighting_opts[s_idx % len(lighting_opts)]
        distance = distance_opts[s_idx % len(distance_opts)]
        occlusion = occlusion_opts[s_idx % len(occlusion_opts)]
        group_id = f"CAM01_SESION_{s_idx:03d}"

        for f_idx in range(frames_per_session):
            img_id = f"{group_id}_f{f_idx:03d}"
            bg = LIGHTING_BG[lighting]
            img = Image.new("RGB", (img_w, img_h), color=bg)
            draw = ImageDraw.Draw(img)

            # Fondo industrial esquemático (piso, línea amarilla de seguridad, torniquete)
            floor_col = tuple(max(0, c - 35) for c in bg)
            draw.rectangle([0, int(img_h * 0.72), img_w, img_h], fill=floor_col)
            draw.line([(0, int(img_h * 0.74)), (img_w, int(img_h * 0.74))], fill=(220, 190, 30), width=4)

            num_persons = rng.choice([1, 2, 3])
            densidad = "baja_1_2" if num_persons <= 2 else "media_3_5"
            scale = {"corta": 1.0, "media": 0.82, "larga": 0.65}[distance]
            annotations: list[YoloAnnotation] = []
            gt_missing_any = False

            slot_width = img_w / (num_persons + 1)
            for p_i in range(num_persons):
                cx = slot_width * (p_i + 1) + rng.uniform(-18, 18)
                ph = int(280 * scale)
                pw = int(115 * scale)
                x1 = max(10, int(cx - pw / 2))
                y2 = min(img_h - 15, int(img_h * 0.90 + rng.uniform(-10, 10)))
                y1 = max(15, y2 - ph)
                x2 = min(img_w - 10, x1 + pw)

                pbox = BoundingBox(x1, y1, x2, y2)
                # Cuerpo base (uniforme azul industrial)
                body_color = (50, 75, 115) if lighting != "baja" else (30, 42, 65)
                draw.rectangle([x1 + pw * 0.15, y1 + ph * 0.28, x2 - pw * 0.15, y2], fill=body_color)
                # Cabeza
                head_x1, head_y1 = int(x1 + pw * 0.27), int(y1 + ph * 0.06)
                head_x2, head_y2 = int(x2 - pw * 0.27), int(y1 + ph * 0.27)
                draw.ellipse([head_x1, head_y1, head_x2, head_y2], fill=(215, 175, 145))

                annotations.append(
                    YoloAnnotation(schema.name_to_id["persona"], *pbox.to_yolo(img_w, img_h))
                )

                # Casco (presente ~75% de las veces)
                has_helmet = rng.random() < 0.75
                if has_helmet:
                    hb = BoundingBox(
                        x1 + pw * 0.22, y1, x2 - pw * 0.22, y1 + ph * 0.16
                    )
                    draw.pieslice([hb.x1, hb.y1, hb.x2, hb.y2 + 8], 180, 360, fill=(245, 200, 20))
                    annotations.append(
                        YoloAnnotation(schema.name_to_id["casco"], *hb.to_yolo(img_w, img_h))
                    )
                else:
                    gt_missing_any = True

                # Chaleco alta visibilidad (presente ~75%)
                has_vest = rng.random() < 0.75
                if has_vest:
                    vb = BoundingBox(
                        x1 + pw * 0.16, y1 + ph * 0.30, x2 - pw * 0.16, y1 + ph * 0.65
                    )
                    draw.rectangle([vb.x1, vb.y1, vb.x2, vb.y2], fill=(210, 240, 35))
                    # Bandas reflectivas
                    draw.rectangle(
                        [vb.x1, vb.y1 + vb.height * 0.35, vb.x2, vb.y1 + vb.height * 0.48],
                        fill=(230, 235, 240),
                    )
                    annotations.append(
                        YoloAnnotation(schema.name_to_id["chaleco"], *vb.to_yolo(img_w, img_h))
                    )
                else:
                    gt_missing_any = True

                # Gafas de seguridad (presente ~65%)
                has_gafas = rng.random() < 0.65
                if has_gafas:
                    gb = BoundingBox(
                        x1 + pw * 0.30, y1 + ph * 0.14, x2 - pw * 0.30, y1 + ph * 0.21
                    )
                    draw.rectangle([gb.x1, gb.y1, gb.x2, gb.y2], fill=(40, 170, 220), outline=(20, 20, 20))
                    annotations.append(
                        YoloAnnotation(schema.name_to_id["gafas"], *gb.to_yolo(img_w, img_h))
                    )
                else:
                    gt_missing_any = True

                # Guantes (presente ~50%)
                if rng.random() < 0.50:
                    gl_b = BoundingBox(
                        x1 + pw * 0.04, y1 + ph * 0.58, x1 + pw * 0.22, y1 + ph * 0.72
                    )
                    draw.rectangle([gl_b.x1, gl_b.y1, gl_b.x2, gl_b.y2], fill=(220, 90, 30))
                    annotations.append(
                        YoloAnnotation(schema.name_to_id["guantes"], *gl_b.to_yolo(img_w, img_h))
                    )

                # Protección auditiva (opcional, ~35%)
                if rng.random() < 0.35:
                    ab = BoundingBox(
                        x1 + pw * 0.20, y1 + ph * 0.13, x1 + pw * 0.32, y1 + ph * 0.24
                    )
                    draw.ellipse([ab.x1, ab.y1, ab.x2, ab.y2], fill=(200, 35, 35))
                    annotations.append(
                        YoloAnnotation(
                            schema.name_to_id["proteccion_auditiva"], *ab.to_yolo(img_w, img_h)
                        )
                    )

            img_path = images_dir / f"{img_id}.jpg"
            lbl_path = labels_dir / f"{img_id}.txt"
            img.save(img_path, quality=92)
            write_yolo_label_file(lbl_path, annotations)

            rows.append(
                {
                    "image_id": img_id,
                    "image_path": str(img_path),
                    "label_path": str(lbl_path),
                    "source_type": "sintetico_demo",
                    "source_tag": "demo_planta_uao",
                    "group_id": group_id,
                    "access_point": "acceso_produccion_general",
                    "scenario_iluminacion": lighting,
                    "scenario_distancia": distance,
                    "scenario_oclusion": occlusion,
                    "scenario_densidad": densidad,
                    "num_persons": num_persons,
                    "has_noncompliance": gt_missing_any,
                }
            )

    meta_path = output_dir / "metadata_raw.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    return output_dir, meta_path
