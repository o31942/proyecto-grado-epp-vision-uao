# Arquitectura Técnica, Model Card y Data Card (Transparencia y Auditoría)

**Alineación:** Figura 1 (pág. 18), Sección 4.1 (Arquitectura Modular), Sección 4.3 (Transparencia y Auditoría).

---

## 1. Principios de Arquitectura Modular

El anteproyecto exige evaluar de forma separada el **modelo de detección**, el **motor de reglas**, el **registro de eventos** y el **tablero de seguimiento** (pág. 14). La arquitectura implementada en `src/epp_vision/` cumple esta separación mediante contratos explícitos:

1. **Capa de Captura y Preprocesamiento (`pipeline.py`, `data/extract_frames.py`):** Recibe fotogramas RGB desde archivo, video o cámara IP, normaliza formato y registra latencia `preprocess_ms`.
2. **Capa de Inferencia Desacoplada (`modeling/detector.py`):** Contrato abstracto `BaseDetector` que permite intercambiar `UltralyticsYOLODetector` (`.pt` o `.onnx`) y `SimulatedDemoDetector` sin alterar el motor de reglas ni la interfaz.
3. **Motor de Reglas de Cumplimiento (`rules/compliance_engine.py`, `rules/tracker.py`):**
   - Asocia cada EPP a una única `persona` evaluando intersección sobre área del EPP (`IoA`) respecto a 5 zonas anatómicas normalizadas (`head`, `face`, `ears_neck`, `torso`, `hands`) + proximidad al centroide.
   - Aplica una **banda de incertidumbre** `[review_min_conf, confirm_conf)` que deriva casos dudosos a `REVISION_HUMANA` en vez de emitir decisiones temerarias.
   - Incorpora rastreo IoU y ventana de estabilización temporal (`min_consecutive_noncompliant_frames: 3`) para video.
4. **Capa de Privacidad (`privacy/anonymizer.py`):** Aplica anonimización facial y purga programada de evidencias según `evidence_retention_days`.
5. **Capa de Trazabilidad (`storage/event_store.py`):** Base SQLite con trazabilidad 100% completa, bandeja de validación humana (HITL) y captura de encuestas del Anexo A.
6. **Capa de Presentación e Integración (`app/dashboard.py`, `app/api.py`):** Tablero Streamlit y API FastAPI desacoplados.

---

## 2. Model Card — Modelo Baseline Real (`EXP-20261201-171003-baseline_yolo11n`)

| Campo | Valor / Evidencia Verificada |
|---|---|
| **ID y versión del modelo** | `EXP-20261201-171003-baseline_yolo11n` (`models/weights/best.pt` y `best.onnx`) |
| **Huella SHA-256 (`best.pt`)** | `f6ab2f953098b94914149736da0d9c34e51eb3c595256d813b183e34b9ad695a` |
| **Arquitectura y entrenamiento** | `YOLO11n` (2.59M parámetros, 6.4 GFLOPs), 12 épocas, `imgsz=416`, `batch=16`, `AdamW (lr0=0.0012)`, CPU |
| **Dataset de entrenamiento** | `v1.0.0-public` (SHA-256: `00597d29e6c923454b3b750b...`) |
| **Clases activas** | `persona`, `casco`, `chaleco`, `gafas`, `guantes` (`proteccion_auditiva` reservada como opcional) |
| **Uso previsto** | Apoyo preventivo a verificación visual de EPP en ingreso a planta industrial en prueba de concepto con revisión humana |
| **Usos fuera de alcance** | Identificación biométrica, bloqueo automático de torniquetes sin supervisión, acciones disciplinarias automáticas |
| **Umbrales calibrados (`val`)** | `casco: 0.35`, `chaleco: 0.40`, `gafas: 0.25`, `guantes: 0.35` (`person_min_conf: 0.30`) |
| **Desempeño en `val` (148 imgs)** | `mAP@0.50 = 0.7851`, `mAP@0.50:0.95 = 0.5007`, `P = 0.8907`, `R = 0.7133`, `F1 = 0.7922` |
| **Desempeño en `test` (147 imgs no vistas)** | `Factualidad/P = 0.8090` (IC 95% `[0.7825, 0.8340]`), `R = 0.7214` (IC `[0.6665, 0.7768]`), `F1 = 0.7627` (IC `[0.7238, 0.7982]`), `mAP@0.50 = 0.6839` |
| **Desempeño en escenario representativo de torniquete (distancia `corta`, 102 imgs)** | **`mAP@0.50 = 0.8673`**, **`F1 = 0.8590`**, **`Cobertura = 94.52%`**, **`Factualidad = 0.8305`** |
| **Trazabilidad y Latencia CPU (sin GPU)** | Trazabilidad: **`100.0%`**. Latencia PyTorch CPU: media `95.7 ms`, **p95 `123.5 ms` (`10.5 FPS`)**. ONNX CPU: mín `53.5 ms`, p50 `94.5 ms`. |
| **Modos de fallo documentados** | En escenas de larga distancia (`mAP@50 = 0.298`) y alta densidad (`≥6 personas`, cobertura `42.2%`), el 89.6% de los FN críticos provienen de personas pequeñas omitidas a `416px`. Mitigación planeada: entrenamiento `yolo11s/m` a `imgsz=640/800` en Colab GPU + cámara frontal a 2–5 m + fine-tuning con datos propios de planta (`v2.0.0-hybrid`). |

---

## 3. Data Card / Datasheet (`v1.0.0-public`)

- **Versión y huella SHA-256:** `v1.0.0-public` — ver `data/manifests/dataset_v1.0.0-public.json`.
- **Fuente y licencia:** Ultralytics Construction-PPE (**CC BY 4.0**), armonizado al esquema canónico Anexo C y deduplicado por MD5.
- **Volumen y balance:** **992 imágenes únicas** y **8.515 instancias** (`persona`: 2.443, `guantes`: 1.929, `chaleco`: 1.816, `casco`: 1.576, `gafas`: 751; ratio de desbalance `3.25:1`).
- **Partición libre de fugas (`Quality Gate = PASSED`):** `train = 697` (70%), `val = 148` (15%), `test = 147` (15%); **0 fugas por hash MD5**, **0 fugas por `group_id`**, 0 imágenes corruptas.
- **Siguiente iteración (`v2.0.0-hybrid`):** Incorporar los fotogramas propios anonimizados del ingreso a planta Fanalca una vez aprobada la carta en `docs/07_carta_autorizacion_fanalca_lista.md`.
