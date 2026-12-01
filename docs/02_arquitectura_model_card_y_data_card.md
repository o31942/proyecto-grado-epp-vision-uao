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

## 2. Plantilla de Model Card (Completar tras entrenamiento OE2)

| Campo | Valor / Evidencia |
|---|---|
| **Nombre y versión del modelo** | `epp-yolo11s-v1.0.0` (actualizar con experimento ganador de `models/bitacora_experimentos.csv`) |
| **Arquitectura base** | Detector de una etapa familia YOLO (Ultralytics YOLO11 / YOLOv8) exportado a ONNX |
| **Dataset de entrenamiento** | `dataset_v1.0.0` (SHA-256 registrado en `data/manifests/dataset_v1.0.0.json`) |
| **Clases detectadas** | `persona`, `casco`, `chaleco`, `gafas`, `guantes`, `proteccion_auditiva` (opcional) |
| **Uso previsto** | Apoyo preventivo a verificación visual de EPP en ingreso a planta industrial en prueba de concepto con revisión humana |
| **Usos fuera de alcance** | Identificación biométrica, bloqueo automático de torniquetes sin supervisión, acciones disciplinarias automáticas |
| **Umbrales calibrados (val)** | Registrar tabla resultante de `calibrate_confidence_thresholds` y `configs/access_rules.yaml` |
| **Desempeño en `test` (OE3)** | Insertar tabla global, por clase y IC 95% de `reports/generated/.../informe_desempeno_tecnico.md` |
| **Modos de fallo conocidos** | Objetos pequeños a larga distancia (`gafas`, `guantes`), oclusión severa en cambios de turno densos, contraluz extremo, prendas de color similar al chaleco |
| **Latencia medida** | Insertar media, p95 y FPS en CPU/ONNX y GPU |

---

## 3. Plantilla de Data Card / Datasheet (Completar al congelar OE1)

- **Versión y huella SHA-256:** Ver `data/manifests/dataset_vX.Y.Z.json`.
- **Composición por origen:** % fuentes públicas armonizadas vs. % fotogramas propios de ingreso a planta.
- **Partición libre de fugas:** `train` (70%), `val` (15%), `test` (15%) agrupadas por `group_id` (video/sesión).
- **Cobertura de escenarios contextuales:** Distribución por iluminación, distancia, oclusión y densidad.
- **Tratamiento ético y privacidad:** Anonimización facial aplicada, autorización documentada en `data/bitacora_datos.csv`, sin identificadores personales ni almacenamiento en repositorios públicos.
