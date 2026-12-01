# Estructura del Documento Final de Trabajo de Grado (Maestría IA y Ciencia de Datos — UAO)

Esta plantilla mapea cada capítulo del documento final de grado con los insumos, tablas, figuras y evidencias generadas automáticamente por este repositorio.

---

## Portada y Preliminares
- **Portada y contraportada UAO:** Actualizar nombre del Director (`Jesús Alfonso López Sotelo`), título académico del Director y `Código Estudiantil` (corregir los campos pendientes de pág. 3 del anteproyecto).
- **Resumen / Abstract** y **Palabras clave / Key words**.
- **Tablas de contenido, cuadros, figuras, tablas y anexos** (regenerar índices automáticos para evitar desfase de paginación).

## Capítulo 1. Introducción, Planteamiento del Problema, Objetivos y Alcance
- Derivado y refinado a partir de las secciones 1–3 del anteproyecto aprobado.
- Incluir **Cuadro 1** (Matriz de coherencia entre problema, objetivos y productos verificables).

## Capítulo 2. Marco Referencial
- **2.1 Marco Institucional:** Contexto industrial del Valle del Cauca y necesidad de control preventivo de ingreso a planta (referencia Fanalca).
- **2.2 Estado del Arte:** Revisión actualizada (Fang 2018, Nath 2020, Wang 2021, Vukićević 2022/2024, Isailović 2022, Lo 2023, Nazli 2024, Tong 2025) + soluciones comerciales (Hikvision/Dahua) y brecha de validación contextual/gobernanza.
- **2.3 Marco Teórico:** SST, EPP, visión por computador, CNN/YOLO, inferencia cuasi tiempo real, métricas específicas (factualidad visual, cobertura de cumplimiento, trazabilidad, latencia, robustez) y gobernanza ética.

## Capítulo 3. Diseño Metodológico
- Enfoque aplicado, metodología mixta, alcance experimental y evaluativo.
- **Figura 1:** Arquitectura funcional modular del sistema propuesto (alineada con `src/epp_vision/`).
- Descripción de las 3 fases (OE1, OE2, OE3) y Diseño Experimental (variables independientes, dependientes y contextuales; taxonomía de criticidad de errores en 3 niveles).

## Capítulo 4. Construcción y Gobierno del Dataset de EPP (Resultados OE1)
- **Insumos directos del repo:**
  - `docs/01_protocolo_datos_privacidad_anotacion.md` (protocolo de captura, privacidad y guía CVAT).
  - `data/bitacora_datos.csv` (tabla de fuentes públicas + propias).
  - `data/manifests/dataset_v1.0.0.json` (versión, SHA-256, conteos por partición, verificación de cero fuga de datos).
  - Gráficas de `notebooks/01_oe1_eda_y_calidad_dataset.ipynb` (balance de clases y distribución de tamaños de cajas).

## Capítulo 5. Implementación del Modelo Profundo y Prototipo Funcional (Resultados OE2)
- **Insumos directos del repo:**
  - `configs/train_config.yaml` y `models/bitacora_experimentos.csv` (tabla comparativa `yolo11n` vs `yolo11s` vs `yolo11m@800` vs `yolov8s`).
  - Curvas de entrenamiento y tabla de calibración de umbrales en validación (`modeling/calibrator.py`).
  - Descripción del Motor de Reglas Anatómico (`rules/compliance_engine.py`), estabilización temporal (`tracker.py`), anonimización facial (`privacy/anonymizer.py`) y modelo de datos SQLite (`storage/event_store.py`).
  - Capturas de pantalla del tablero Streamlit (`dashboard.py`) y endpoints FastAPI (`api.py`).
  - **Model Card** y **Data Card** (`docs/02_arquitectura_model_card_y_data_card.md`).

## Capítulo 6. Evaluación Técnica y Viabilidad Operativa (Resultados OE3)
- **6.1 Desempeño Técnico Global y por Clase:** Insertar tablas e IC 95% bootstrap de `reports/generated/final_v1/informe_desempeno_tecnico.md` + `metrics_by_class.png` + `confusion_matrix.png`.
- **6.2 Análisis Diferenciado de Errores Críticos:** Tabla de FN Críticos vs FP Operativos vs Baja Criticidad + `error_criticality.png` + ejemplos visuales anonimizados de fallos.
- **6.3 Robustez por Escenario Contextual y Latencia:** Tabla por iluminación/distancia/oclusión/densidad + `scenario_robustness.png` + análisis p50/p95/FPS.
- **6.4 Validación Operativa (Anexo A) y Triangulación:** Insertar resultados de `informe_viabilidad_operativa.md`, Alfa de Cronbach, desagregación por rol (`SST`, `TI`, `Vigilancia`, `Operaciones`), gráfica `operational_likert.png` y tabla de triangulación técnico-operativa.

## Capítulo 7. Gobernanza, Riesgos y Lineamientos para Prueba Piloto Responsable
- Matriz de riesgos éticos y operativos verificada (`docs/03_matriz_riesgos_eticos_operativos.md`).
- Lineamientos para evolución hacia piloto controlado (`docs/05_lineamientos_prueba_piloto_responsable.md`).

## Capítulo 8. Conclusiones, Limitaciones y Trabajo Futuro
- Respuesta directa a la pregunta de investigación y verificación de cumplimiento del Objetivo General y los 3 Objetivos Específicos.
- Limitaciones técnicas/contextuales y hoja de ruta futura (despliegue edge TensorRT, reentrenamiento continuo, ampliación de EPP específicos).

## Referencias y Anexos
- Referencias en formato IEEE / APA según guía UAO.
- Anexo A (Instrumento y evidencia de encuestas), Anexo B (Matriz de riesgos), Anexo C (Matriz de clases y reglas YAML), Anexo D (Enlace al repositorio Git y manual de reproducibilidad).
