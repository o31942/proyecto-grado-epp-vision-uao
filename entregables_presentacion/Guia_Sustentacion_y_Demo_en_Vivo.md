# Guion de Sustentación y Demostración en Vivo (15 Minutos)

**Preparación previa:**
1. Abrir **`Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx`** en pantalla completa.
2. Hacer doble clic en **`iniciar_tablero.bat`** (o botón ▶ `📹 Abrir Tablero en Tiempo Real (Streamlit)` en Visual `Ctrl+Shift+D`) y abrir la pestaña del navegador.

---

## Estructura de Exposición (15 minutos)

### Minutos 0–3 · Problema, Objetivos y Arquitectura (Diapositivas 1–4)
- Exponer el problema operativo del control manual de EPP en accesos de alto flujo y la pregunta de investigación.
- Presentar la **Figura 1 (Diapositiva 4)** destacando la captura en tiempo real, el modelo profundo desacoplado y el motor de reglas configurable en YAML.

### Minutos 3–6 · OE1 y OE2: Datos, Modelo y Evidencias (Diapositivas 5–8)
- **OE1 (Diap. 5):** Dataset `v1.0.0-public` (992 imágenes, 8.515 cajas, ratio 3.25:1, 0 fugas MD5/grupo, SHA-256).
- **OE2 (Diap. 6–8):** Entrenamiento local `YOLO11n + ONNX` en Visual Studio (`val mAP@0.50 = 0.7851`), calibración de umbrales en `val`, motor anatómico, trazabilidad SQLite 100% y evidencias anonimizadas.

### Minutos 6–9 · Demostración en Vivo en Tiempo Real
En el navegador con el tablero Streamlit:
1. **Pestaña 1 (`Monitoreo en Tiempo Real`):** Seleccionar **`📹 Cámara en vivo (Webcam / Cámara IP RTSP)`** y pulsar **`▶️ Iniciar en vivo`** (o **`📸 Cámara del navegador`**). Mostrar detección continua, anonimización facial, alertas de incumplimiento, FPS y latencia en vivo.
2. **Pestaña 2 (`Alertas y Validación Humana`):** Validar un evento como `CONFIRMADO` desde rol `SST`.
3. **Pestaña 3 (`Trazabilidad y Analítica`):** Mostrar completitud de trazabilidad del `100.0%` y exportación CSV.
4. **Pestaña 4 (`Validación Operativa — Anexo A`):** Mostrar los resultados consolidados (`n = 12`, media `4.39/5.00`, 100% favorable en 5 de 6 criterios).

### Minutos 9–13 · OE3: Desempeño Técnico, Robustez y Validación Operativa (Diapositivas 9–13)
- **Diap. 9–11:** Métricas en `test` no visto (147 imgs, 377 personas): Factualidad `0.809` (IC 95% `[0.783, 0.834]`), matriz de confusión, análisis de FN críticos (precisión de alerta `95.1%` sobre personas detectadas) y latencia CPU `p95 = 123.5 ms` (`10.5 FPS`).
- **Diap. 12:** Robustez en escenario de torniquete (distancia corta, 102 imgs): **`mAP@0.50 = 0.8673`**, **`F1 = 0.8590`**, **cobertura `94.52%`** (y `95.56%` en densidad baja 1–2 personas).
- **Diap. 13:** Validación operativa Anexo A (`n = 12`, promedio `4.39/5.00`, Alfa de Cronbach `0.723`).

### Minutos 13–15 · Gobernanza, Triangulación y Conclusiones (Diapositivas 14–15)
- Cerrar con los controles de privacidad (Ley 1581/2012, purga a 15 días), condiciones de prueba piloto controlada, tabla de triangulación técnico-operativa y conclusiones verificables por objetivo.
