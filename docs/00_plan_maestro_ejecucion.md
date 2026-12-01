# Plan Maestro de Ejecución y Auditoría del Anteproyecto Aprobado

**Proyecto:** Desarrollo de un sistema basado en visión por computador mediante técnicas de aprendizaje profundo para la detección de elementos de protección personal en el ingreso a una planta industrial  
**Autor:** Omar David Sánchez Jiménez — Maestría en IA y Ciencia de Datos (UAO)  
**Director:** Jesús Alfonso López Sotelo (`jalopez@uao.edu.co`)  

---

## 1. Diagnóstico del Anteproyecto Aprobado (Fortalezas y Ajustes Menores)

### Fortalezas técnicas del anteproyecto
1. **Alineación metodológica sólida:** Los 3 objetivos específicos se traducen directamente en 3 fases verificables (Dataset -> Modelo y Prototipo -> Evaluación Técnica y Operativa).
2. **Enfoque más allá de una métrica global:** Incluye métricas por clase, **análisis diferenciado de Falsos Negativos Críticos**, evaluación de robustez por escenario y validación operativa mixta (escala Likert Anexo A).
3. **Gobernanza y ética explícitas:** Delimita correctamente exclusiones críticas (no biometría, no bloqueo automático sin validación humana, no uso disciplinario automatizado, no almacenamiento indefinido).

### Detalles administrativos a corregir en la versión final del documento Word/PDF
- **Portada interna (pág. 3):** Aún dice `Director: Pendiente de confirmación` y `Código estudiantil: Pendiente de diligenciamiento`, mientras que en la ficha de la pág. 1 ya figura `Jesús Alfonso López Sotelo`. Actualizar portada interna y agregar código estudiantil oficial de la UAO.
- **Tabla de contenido (pág. 4–8):** La paginación en el índice está desfasada entre 1 y 3 páginas respecto al cuerpo real (ej. *Introducción* figura en p. 10 pero inicia en p. 9; *Anexos* figura en p. 30 pero inicia en p. 27). Regenerar campos automáticos de índice en Word/LaTeX antes de entregar el documento final.
- **Hardware local:** Tu equipo local no cuenta con GPU NVIDIA dedicada (`nvidia-smi` no presente), lo cual ya está contemplado en la Tabla 1 del presupuesto (*Ítem 5. Servicios tecnológicos: Cómputo en nube/GPU — \$320.000 COP*). Por eso este repositorio incluye un **cuaderno listo para Google Colab GPU** (`notebooks/02_oe2_entrenamiento_colab_gpu.ipynb`) y exportación a **ONNX** para que el prototipo corra ágilmente en CPU local durante las demostraciones operativas.

---

## 2. Matriz Completa de Materialización (Anteproyecto -> Repositorio)

| Requisito del Anteproyecto | Ubicación Implementada | Estado | Acción del Estudiante para Datos/Ejecución Real |
|---|---|---|---|
| Matriz canónica de 6 clases visuales (Anexo C) | `configs/classes.yaml`, `src/epp_vision/data/schema.py` | Implementado | Confirmar con SST Fanalca si `proteccion_auditiva` entra en v1.0 |
| Integración de fuentes públicas (SHWD, Pictor-v3, Roboflow PPE) | `src/epp_vision/data/harmonize.py`, `scripts/oe1_prepare_dataset.py` | Implementado | Descargar 2–3 datasets públicos y ejecutar `harmonize-yolo` / `harmonize-coco` |
| Captura, depuración y anonimización de videos propios | `src/epp_vision/data/extract_frames.py`, `src/epp_vision/privacy/anonymizer.py` | Implementado | Gestionar autorización en Fanalca (`docs/01_*`) y ejecutar `extract-video` |
| Anotación CVAT/LabelImg y control de calidad | `src/epp_vision/data/audit.py`, `docs/01_protocolo_datos_privacidad_anotacion.md` | Implementado | Anotar fotogramas propios en CVAT y pasar Quality Gate (`epp-audit`) |
| Partición train/val/test sin fuga de datos + versionamiento | `src/epp_vision/data/splitter.py`, `src/epp_vision/data/versioning.py` | Implementado | Ejecutar `build-splits` para generar `data/processed/v1.0.0` y manifiesto SHA-256 |
| Modelo profundo YOLO + comparación + bitácora | `src/epp_vision/modeling/trainer.py`, `configs/train_config.yaml`, `notebooks/02_*` | Implementado | Ejecutar entrenamiento en Google Colab GPU (T4/L4) y guardar `best.pt`/`best.onnx` |
| Calibración de umbrales anti-FN críticos | `src/epp_vision/modeling/calibrator.py` | Implementado | Ejecutar sobre `val` y actualizar `configs/access_rules.yaml` |
| Motor de reglas anatómico + estabilización temporal | `src/epp_vision/rules/compliance_engine.py`, `tracker.py` | Implementado | Ajustar reglas por punto de acceso real con SST |
| Registro de eventos trazable (SQLite) + retención | `src/epp_vision/storage/event_store.py`, `privacy/anonymizer.py` | Implementado | Operativo 100% desde el primer día |
| Interfaz básica, alertas y validación humana (HITL) | `src/epp_vision/app/dashboard.py`, `api.py` | Implementado | Usar en sesiones de demostración controlada con usuarios de Fanalca/UAO |
| Evaluación técnica (mAP, F1, bootstrap, latencia, FN crítico) | `src/epp_vision/evaluation/metrics.py`, `error_analysis.py` | Implementado | Ejecutar UNA sola vez sobre `test` con modelo congelado |
| Evaluación de robustez por escenario contextual | `src/epp_vision/evaluation/scenario_eval.py` | Implementado | Etiquetar escenarios en `metadata.csv` y generar informe automático |
| Validación operativa Likert (Anexo A) y triangulación | `src/epp_vision/evaluation/operational_eval.py`, `dashboard.py` (Tab 4) | Implementado | Aplicar encuesta a 5–10 evaluadores técnicos (SST, TI, Vigilancia, Operaciones) |
| Lineamientos de piloto responsable y documento final UAO | `docs/05_*`, `docs/06_*`, `reports/generated/` | Implementado | Consolidar resultados finales y sustentar |

---

## 3. Hoja de Ruta Detallada por Semanas (24 Semanas — Figura 2)

### Fase 1 — Construcción del Dataset de EPP (Semanas 1 a 12)
- **S1–S4 (Requisitos, permisos y fuentes públicas):**
  - Revisar con director (UAO) y SST (Fanalca) la carta de autorización (`docs/01_protocolo_datos_privacidad_anotacion.md`).
  - Caracterizar puntos de acceso (cámaras, horarios/turnos, iluminación, EPP obligatorios) y ajustar `configs/access_rules.yaml`.
  - Descargar datasets públicos de EPP recomendados:
    1. **Construction-PPE / Roboflow Universe PPE** (con clases `person`, `helmet`, `vest`, `glasses`, `gloves`).
    2. **SHWD (Safety Helmet Wearing Dataset)** o **Pictor-v3** (para robustez en casco/chaleco/persona).
  - Armonizar fuentes públicas con `python scripts/oe1_prepare_dataset.py harmonize-yolo ...` y registrar en `data/bitacora_datos.csv`.
- **S5–S8 (Recolección de datos propios autorizados):**
  - Capturar videos representativos (turnos mañana/tarde/noche, baja/alta densidad, distintas distancias, con y sin EPP en pruebas controladas).
  - Extraer fotogramas anonimizados con `python scripts/oe1_prepare_dataset.py extract-video ...` (asigna `group_id` por video automáticamente).
- **S9–S12 (Anotación, depuración, partición y versionamiento):**
  - Anotar los fotogramas propios en **CVAT** (formato YOLO 1.1) siguiendo la guía del Anexo C en `docs/01_*`.
  - Combinar fuentes públicas + propias en `data/interim/combinado/`.
  - Ejecutar `python scripts/oe1_prepare_dataset.py build-splits ... --version v1.0.0`.
  - Verificar en `notebooks/01_oe1_eda_y_calidad_dataset.ipynb` que `Quality Gate == True` y `leakage == 0`.

### Fase 2 — Modelo de Aprendizaje Profundo y Prototipo (Semanas 9 a 20)
- **S9–S12 (Selección de arquitectura y baseline):**
  - Subir `data/processed/v1.0.0/` a Google Drive privado y entrenar `baseline_yolo11n` en `notebooks/02_oe2_entrenamiento_colab_gpu.ipynb`.
- **S13–S16 (Entrenamiento comparativo y ajuste):**
  - Entrenar `candidate_yolo11s`, `candidate_yolo11m_hires` (`imgsz=800`) y `benchmark_yolov8s` sobre los mismos splits.
  - Revisar `models/bitacora_experimentos.csv`, elegir el modelo ganador según mAP, F1 en clases pequeñas y latencia ONNX.
  - Calibrar umbrales de confianza en la partición `val` usando `calibrate_confidence_thresholds` y guardar los umbrales en `configs/access_rules.yaml`.
- **S13–S20 (Integración y pruebas del prototipo):**
  - Colocar `best.pt` y `best.onnx` en `models/weights/`.
  - Probar el flujo completo en `streamlit run src/epp_vision/app/dashboard.py` con videos de validación (sin tocar `test`).
  - Completar `docs/02_arquitectura_model_card_y_data_card.md` con métricas reales de validación.

### Fase 3 — Evaluación Técnica, Validación Operativa y Sustentación (Semanas 17 a 24)
- **S17–S20 (Evaluación técnica sobre `test` no visto):**
  - Congelar modelo y reglas. Ejecutar **una sola vez** sobre `test`:
    `epp-eval --dataset-dir data/processed/v1.0.0 --split test --weights models/weights/best.pt --output-dir reports/generated/final_v1`
  - Inspeccionar errores críticos (FN críticos) y degradación por escenario en `notebooks/03_oe3_evaluacion_y_triangulacion.ipynb`.
- **S17–S24 (Validación operativa Anexo A):**
  - Realizar demostración controlada con usuarios de SST, Tecnología, Vigilancia y Operaciones usando el tablero Streamlit (Tab 1, 2 y 4).
  - Exportar encuestas Likert y generar el informe operativo + triangulación técnico-operativa.
- **S21–S24 (Análisis, lineamientos de piloto y documento final):**
  - Actualizar `docs/05_lineamientos_prueba_piloto_responsable.md` con evidencia real.
  - Redactar el documento final siguiendo `docs/06_estructura_documento_final_tesis_uao.md` e incorporar las figuras y tablas de `reports/generated/final_v1/`.
  - Preparar presentación y demostración en vivo para la sustentación de Maestría en la UAO.
