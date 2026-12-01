# 🦺 EPP Vision — Detección Automática de EPP en Ingreso a Planta Industrial

**Proyecto de Grado — Maestría en Inteligencia Artificial y Ciencia de Datos**  
**Universidad Autónoma de Occidente (UAO) — Facultad de Ingeniería y Ciencias Básicas, Santiago de Cali (2026)**

- **Estudiante:** Omar David Sánchez Jiménez (`omar_dav.sanchez@uao.edu.co`)
- **Director:** Jesús Alfonso López Sotelo (`jalopez@uao.edu.co`)
- **Contexto de referencia:** Control preventivo de ingreso a planta industrial (Valle del Cauca / caso de referencia Fanalca)

---

## 1. Objetivo General y Alineación con Objetivos Específicos

> **Objetivo General:** Desarrollar un sistema de visión por computador mediante técnicas de aprendizaje profundo para la detección automática de elementos de protección personal (EPP) en personas que ingresan a una planta industrial para el apoyo a la toma de decisiones en la gestión preventiva de seguridad laboral.

| Objetivo Específico | Fase | Módulos y Scripts en este Repositorio | Productos Verificables |
|---|---|---|---|
| **OE1.** Construir un dataset de EPP con fuentes públicas y datos propios del ingreso a planta | Fase 1 (S1–S12) | `src/epp_vision/data/`, `src/epp_vision/privacy/`, `scripts/oe1_prepare_dataset.py`, `notebooks/01_oe1_eda_y_calidad_dataset.ipynb` | Dataset versionado con SHA-256 (`data/manifests/`), bitácora (`data/bitacora_datos.csv`), protocolo de datos y privacidad (`docs/01_*`) |
| **OE2.** Implementar un modelo de aprendizaje profundo para la detección automática de EPP | Fase 2 (S9–S20) | `src/epp_vision/modeling/`, `src/epp_vision/rules/`, `src/epp_vision/storage/`, `src/epp_vision/app/`, `scripts/oe2_train_model.py`, `notebooks/02_oe2_entrenamiento_colab_gpu.ipynb` | Modelo entrenado y calibrado (`models/`), bitácora experimental, prototipo funcional (Tablero Streamlit + API FastAPI + SQLite) |
| **OE3.** Evaluar desempeño técnico y viabilidad operativa del prototipo en condiciones representativas | Fase 3 (S17–S24) | `src/epp_vision/evaluation/`, `scripts/run_full_demo.py`, `notebooks/03_oe3_evaluacion_y_triangulacion.ipynb` | Informes automáticos técnico y operativo (`reports/generated/`), gráficas PNG, análisis de errores críticos y triangulación Anexo A |

---

## 2. Arquitectura Funcional Modular (Figura 1 del Anteproyecto)

```mermaid
flowchart LR
    A["Cámaras / Video / Imágenes<br/>(Ingreso a planta)"] --> B["Captura y Preprocesamiento<br/>(pipeline.py)"]
    B --> C["Modelo de Detección EPP<br/>(YOLO11 / YOLOv8 / ONNX)"]
    C --> D["Motor de Reglas de Cumplimiento<br/>(Asociación Anatómica + Tracker)"]
    D --> E["Anonimización Facial y<br/>Registro Trazable (SQLite)"]
    E --> F["Alertas, Tablero Streamlit,<br/>API y Validación Humana (HITL)"]
    E --> G["Validación Técnica (OE3)<br/>mAP, F1, FN Crítico, Latencia, Escenarios"]
    F --> H["Validación Operativa (OE3)<br/>Instrumento Likert Anexo A y Triangulación"]
```

---

## 3. Estructura del Repositorio

```text
proyecto-de-grado/
├── configs/                        # Configuraciones declarativas (versionadas)
│   ├── classes.yaml                # Taxonomía canónica Anexo C + mapeo datasets públicos
│   ├── access_rules.yaml           # Reglas por punto de acceso, zonas anatómicas y privacidad
│   ├── train_config.yaml           # Hiperparámetros experimentales y perfiles YOLO
│   └── eval_config.yaml            # Metas PoC, pesos de criticidad, escenarios y Anexo A
├── src/epp_vision/                 # Paquete Python modular
│   ├── data/                       # OE1: schema, harmonize, extract_frames, audit, splitter, versioning, synthetic_demo
│   ├── privacy/                    # Privacidad por diseño: anonimización facial y purga por retención
│   ├── modeling/                   # OE2: detector (YOLO/ONNX/Demo), trainer reproducible, calibrator
│   ├── rules/                      # OE2: motor de reglas anatómico + tracker IoU + debouncer temporal
│   ├── storage/                    # OE2/OE3: SQLite trazabilidad 100%, validación humana y encuestas Anexo A
│   ├── evaluation/                 # OE3: métricas + bootstrap 95%, errores críticos, escenarios, Likert/Cronbach, reportes
│   ├── app/                        # OE2: dashboard.py (Streamlit) y api.py (FastAPI)
│   ├── pipeline.py                 # Orquestador extremo a extremo con medición de latencia por etapa
│   └── cli.py                      # Comandos CLI: epp-audit, epp-split, epp-infer, epp-eval
├── scripts/                        # Scripts ejecutables por fase y demo integral
├── notebooks/                      # Cuadernos Jupyter (EDA OE1, Colab GPU OE2, Evaluación OE3)
├── docs/                           # Plan maestro, protocolo datos/privacidad, Model Card, riesgos Anexo B, piloto, tesis UAO
├── tests/                          # Pruebas unitarias y de integración (pytest)
├── data/                           # Datos locales (raw/processed/events ignorados en Git por privacidad!)
│   ├── bitacora_datos.csv          # Bitácora trazable de fuentes públicas y propias
│   ├── manifests/                  # Manifiestos JSON versionados con SHA-256
│   └── encuestas_validacion_operativa_plantilla.csv
├── models/                         # Bitácora experimental (pesos .pt/.onnx ignorados en Git)
└── reports/                        # Reportes y gráficas generadas (OE3)
```

---

## 4. Inicio Rápido (Windows / PowerShell)

### 4.1 Configurar entorno virtual
```powershell
# Instalación base + pruebas (rápida, sin descarga pesada de PyTorch)
.\scripts\setup_env.ps1

# Instalación completa (incluye OpenCV, Ultralytics YOLO, ONNX Runtime, Streamlit y FastAPI)
.\scripts\setup_env.ps1 -Full
```

### 4.2 Ejecutar verificación integral OE1 -> OE2 -> OE3 (sin GPU)
```powershell
.\.venv\Scripts\python.exe scripts\run_full_demo.py
```
Esto genera un dataset sintético controlado, audita la ausencia de fuga de datos, versiona con SHA-256, calibra umbrales en validación, registra eventos en SQLite y produce los informes técnico y operativo completos en `reports/generated/demo_run/`.

### 4.3 Ejecutar el Prototipo Interactivo (Tablero Streamlit y API FastAPI)
```powershell
# Tablero web interactivo (Monitoreo, Validación Humana HITL, Trazabilidad, Encuesta Anexo A)
.\.venv\Scripts\streamlit.exe run src\epp_vision\app\dashboard.py

# API REST modular (documentación interactiva en http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe epp_vision.app.api:app --reload --port 8000
```

### 4.4 Ejecutar pruebas automatizadas
```powershell
.\.venv\Scripts\pytest.exe
```

---

## 5. Flujo de Trabajo Real del Proyecto de Grado

1. **OE1 — Datos:** Seguir [docs/01_protocolo_datos_privacidad_anotacion.md](docs/01_protocolo_datos_privacidad_anotacion.md), armonizar fuentes públicas y videos autorizados con `scripts/oe1_prepare_dataset.py` y revisar el EDA en `notebooks/01_oe1_eda_y_calidad_dataset.ipynb`.
2. **OE2 — Entrenamiento GPU:** Subir el paquete de `data/processed/v1.0.0/` a Google Drive cifrado/privado y ejecutar `notebooks/02_oe2_entrenamiento_colab_gpu.ipynb` en Google Colab GPU (o `scripts/oe2_train_model.py` en máquina con CUDA). Descargar `best.pt` y `best.onnx` en `models/weights/`.
3. **OE3 — Evaluación y Validación Operativa:** Congelar el modelo y ejecutar `epp-eval --dataset-dir data/processed/v1.0.0 --split test --weights models/weights/best.pt --surveys-csv data/encuestas_reales.csv` o el cuaderno `notebooks/03_oe3_evaluacion_y_triangulacion.ipynb`.
4. **Publicación en GitHub (repositorio privado recomendado):**
   ```powershell
   git remote add origin https://github.com/<tu-usuario>/proyecto-grado-epp-vision-uao.git
   git push -u origin main
   ```

---

## 6. Uso Responsable y Límites de Alcance (Anexo B)

- **Apoyo preventivo con validación humana:** El sistema asiste al personal de SST y vigilancia; nunca reemplaza el criterio humano ni autoriza sanciones disciplinarias automáticas.
- **Privacidad por diseño:** El archivo `.gitignore` bloquea cualquier imagen, video o base de datos operativa; el código aplica anonimización facial y purga por retención (`evidence_retention_days: 15`).
- **Exclusiones explícitas:** Sin identificación biométrica, sin bloqueo automático de torniquetes y sin almacenamiento indefinido de imágenes personales.
