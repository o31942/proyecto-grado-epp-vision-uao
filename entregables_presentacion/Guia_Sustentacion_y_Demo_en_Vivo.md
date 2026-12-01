# Guion de Sustentación y Demostración en Vivo (15 Minutos — 100% Visual, Sin PowerShell)

**Antes de entrar a la presentación (2 minutos previos):**
1. Abre **`Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx`** en PowerPoint (pantalla completa).
2. Haz doble clic en **`iniciar_tablero.bat`** (o usa el botón ▶ `🦺 Abrir Tablero Streamlit` en Visual `Ctrl+Shift+D`) y deja abierta la pestaña del navegador en `http://localhost:8501` (o `http://localhost:8505`).

---

## Estructura de Exposición (15 minutos)

### Minutos 0–3 · Problema, Objetivos y Arquitectura (Diapositivas 1–4)
- Presenta el contexto industrial del Valle del Cauca / Fanalca: las limitaciones de la inspección visual manual en horas pico de ingreso.
- Enfatiza el **enfoque ético y de alcance**: sistema de **apoyo preventivo con validación humana**, sin biometría ni bloqueo automático de torniquetes.
- Muestra la **Figura 1 (Diapositiva 4)** destacando por qué el **Motor de Reglas desacoplado** es clave: las reglas por punto de acceso cambian en YAML sin reentrenar la red neuronal.

### Minutos 3–6 · OE1 y OE2: Datos Reales, Modelo y Trazabilidad (Diapositivas 5–8)
- **OE1 (Diap. 5):** Explica el dataset real `v1.0.0-public` (992 imágenes, 8.515 cajas, licencia CC BY 4.0, ratio 3.25:1, **0 fugas** MD5/grupo, huella SHA-256) y la estrategia híbrida para sumar capturas propias de planta (`v2.0.0-hybrid`).
- **OE2 (Diap. 6–7):** Resalta el ajuste fino `YOLO11n + ONNX` (`mAP@0.50 = 0.7851` en validación), la calibración asimétrica anti-FN críticos y la asociación anatómica EPP ↔ Persona (evitando acreditar un mismo casco a dos trabajadores).
- **Evidencias (Diap. 8):** Señala cómo las cajas diferencian `CUMPLE` (verde) vs. `INCUMPLIMIENTO` (rojo) **manteniendo los rostros anonimizados** por Ley 1581 de 2012.

### Minutos 6–9 · Demostración en Vivo en el Navegador (Sin PowerShell)
Cambia a la ventana del navegador donde corre el **Tablero Streamlit**:
1. **Pestaña 1 (`Monitoreo e Inferencia`):**
   - Muestra en la barra lateral que está cargado el modelo real **`best.pt`**, el punto de acceso **`Producción General`** y los umbrales calibrados + **`Anonimizar rostros`** activado.
   - Elige una imagen real de `v1.0.0-public` y haz clic en **`🚀 Ejecutar Detección y Evaluar Cumplimiento`**.
   - Señala al jurado: cajas anotadas, rostro anonimizado, alerta clara con EPP faltante y latencia (~95 ms en CPU sin GPU).
2. **Pestaña 2 (`Alertas y Validación Humana`):**
   - Selecciona el evento recién registrado, marca **`CONFIRMADO`** como rol **`SST`** y guarda — demostrando el flujo *Human-in-the-Loop*.
3. **Pestaña 3 (`Trazabilidad y Analítica`):**
   - Muestra el indicador **`Completitud de trazabilidad: 100.0%`** y el botón de exportación CSV.
4. **Pestaña 4 (`Validación Operativa — Anexo A`):**
   - Muestra cómo los usuarios técnicos de SST, TI, Vigilancia y Operaciones diligencian la escala Likert 1–5 directamente en la aplicación.

### Minutos 9–13 · OE3: Resultados Reales, Errores Críticos y Robustez (Diapositivas 9–13)
- **Diap. 9–10:** Muestra el desempeño en `test` no visto (147 imgs, 377 personas): Factualidad visual `0.809` (IC 95% `[0.783, 0.834]`), `chaleco` F1=`0.835`, `gafas` F1=`0.717`.
- **Diap. 11 (Hallazgo fuerte):** Explica que el **89.6%** de los Falsos Negativos Críticos fueron personas pequeñas/lejanas a `416 px`, mientras que entre personas detectadas la precisión de alerta es del **95.1%**.
- **Diap. 12 (El dato ganador):** Destaca el escenario de **distancia corta (102 imgs)** y **densidad baja 1–2 personas (102 imgs)** —equivalente a un torniquete real—: **`mAP@0.50 = 0.867`**, **`F1 = 0.859`**, **cobertura `94.5%–95.6%`** y **`10.5 FPS` en CPU**.

### Minutos 13–15 · Gobernanza, Piloto Responsable y Cierre (Diapositivas 14–15)
- Cierra con los controles de privacidad (Ley 1581/2012, purga a 15 días), las compuertas Go/No-Go para una prueba piloto (cámara 1080p a 2–5 m, ≥300 lux, modo sombra) y los pasos inmediatos con la carta de autorización de Fanalca y el entrenamiento GPU en Google Colab.

---

## Respuestas Rápidas a Preguntas Típicas del Jurado
- **¿Por qué no entrenaron clases negativas como `no_helmet`?** Porque un detector con clases negativas acopla las reglas de negocio al entrenamiento. Nuestro enfoque separa **detección positiva de objetos** + **Motor de Reglas anatómico en YAML**, permitiendo cambiar qué EPP exige cada área o turno sin reentrenar.
- **¿Cómo evitan fuga de datos si usan videos?** El extractor asigna un `group_id` único por video/sesión y el splitter agrupa atómicamente por `group_id`, verificado por auditoría automática (MD5 + `group_id` = 0 fugas).
- **¿Qué pasa si un trabajador entra sin EPP y el modelo falla?** Por eso el análisis diferencia **Falsos Negativos Críticos** con peso `5.0x`, introduce banda `REVISION_HUMANA` y exige **validación humana** sin reemplazo del procedimiento manual.
