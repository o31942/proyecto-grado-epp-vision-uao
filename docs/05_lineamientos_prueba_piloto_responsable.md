# Lineamientos para una Prueba Piloto Responsable en Planta Industrial

**Entregable Sección 7 (Resultados Esperados):** *"Lineamientos para una prueba piloto responsable, incluyendo privacidad, validación humana, mantenimiento del modelo y condiciones mínimas de operación."*

---

## 1. Criterios de Compuerta (Go / No-Go) para Pasar de PoC a Piloto Controlado

Antes de aprobar una prueba piloto en un acceso real (por ejemplo, un solo torniquete o portería en modo sombra / *shadow mode* durante 4 semanas), deben verificarse todas las condiciones siguientes:

1. **Desempeño técnico mínimo verificado en `test` propio de planta:**
   - `mAP@0.50 ≥ 0.75`, `F1 (casco/chaleco) ≥ 0.80`, `F1 (gafas/guantes) ≥ 0.65`.
   - **Tasa de Falsos Negativos Críticos ≤ 10%** (con calibración de umbrales documentada).
   - **Trazabilidad ≥ 99%** de eventos completos y **latencia p95 ≤ 250 ms** por fotograma en el hardware objetivo.
2. **Viabilidad operativa (Anexo A):** Promedio Likert ≥ 3.8/5 en las dimensiones de utilidad operativa, claridad de alertas, trazabilidad y adopción potencial.
3. **Aprobación institucional formal:** Visto bueno conjunto de SST, TI/Ciberseguridad, Operaciones y Jurídico/Protección de Datos.

---

## 2. Gobierno de Datos, Privacidad y Marco Ético

- **Transparencia con trabajadores y contratistas:** Señalización visible en los puntos de ingreso indicando uso de videoanalítica preventiva de EPP (cumplimiento Ley 1581 de 2012).
- **Prohibición de biometría:** El sistema procesa únicamente presencia de EPP sobre siluetas anonimizadas; no realiza reconocimiento facial ni cruce con nómina/carné para sanciones automáticas.
- **Minimización y retención:** Procesamiento en memoria (*edge*) sin grabar video continuo; almacenamiento exclusivo de metadatos agregados y, en caso de alerta, evidencia facialmente anonimizada con purga automática a los 15 días.
- **Seguridad informática:** Ejecución en red local segmentada (VLAN de video/TI), acceso al tablero con autenticación por rol y cifrado en reposo.

---

## 3. Protocolo de Validación Humana (Human-in-the-Loop) y Contingencia

- **Modo Sombra Inicial (Semanas 1–2 del piloto):** El sistema registra eventos y alertas en el tablero de SST sin intervenir el flujo físico de ingreso.
- **Modo Asistido (Semanas 3–4 del piloto):** El guardia o inspector de SST recibe alertas visuales/sonoras y realiza la verificación física inmediata antes de solicitar el uso del EPP faltante.
- **Cero bloqueo autónomo:** Prohibido acoplar el modelo a torniquetes o cerraduras sin validación humana.
- **Contingencia ante fallo técnico:** Si hay caída de red, cámara obstruida o latencia degradada, el proceso continúa sin interrupciones bajo inspección visual manual estándar.

---

## 4. Condiciones Mínimas de Operación (Cámara, Iluminación y Cómputo)

- **Cámara IP fija:** Resolución mínima 1080p (Full HD) a ≥15 FPS, ubicada frontal/semifrontal a altura 2.2–2.8 m, ángulo de inclinación ≤25° y distancia efectiva de 2 a 5 metros del punto de paso (evita distorsión extrema y permite resolver `gafas` y `guantes`).
- **Iluminación:** Mínimo 300 lux uniformes en la zona de control; evitar contraluz directo instalando marquesina o ajustando WDR (Wide Dynamic Range) en cámara.
- **Cómputo en borde (*Edge*):** Mini-PC con GPU dedicada de entrada (ej. NVIDIA Jetson Orin Nano / RTX 3060+) o CPU moderna ejecutando el modelo exportado a **ONNX / TensorRT** para sostener ≥10–15 FPS continuos.

---

## 5. Plan de Mantenimiento y Monitoreo de Deriva (*Data/Concept Drift*)

- **Auditoría quincenal con retroalimentación HITL:** Revisar las etiquetas `FALSO_POSITIVO` y `FALSO_NEGATIVO` marcadas por SST en el tablero para detectar degradación por cambios de clima, nuevos uniformes o nuevos proveedores de EPP.
- **Ciclo de reentrenamiento controlado:** Cuando la tasa de error humano confirmado supere un umbral (ej. >12% FP o >5% FN en auditoría muestral), incorporar los casos difíciles anonimizados a una nueva versión del dataset (`v1.1.0`), reentrenar, validar sin fugas y registrar en `models/bitacora_experimentos.csv` antes de promover la versión.
