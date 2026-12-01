# Protocolo e Instrumento de Validación Operativa (Anexo A — OE3)

**Propósito:** Evaluar la viabilidad operativa del prototipo con personal técnico de Seguridad y Salud en el Trabajo (SST), Tecnología (TI), Vigilancia y Operaciones en sesiones controladas.

---

## 1. Diseño de la Sesión Controlada de Demostración (30–40 minutos)

1. **Encuadre (5 min):** Explicar el alcance académico (prueba de concepto de apoyo preventivo con validación humana; sin bloqueo automático ni fines disciplinarios).
2. **Demostración en vivo del prototipo (15 min):**
   - Abrir el tablero (`streamlit run src/epp_vision/app/dashboard.py`).
   - Mostrar 4 a 6 casos representativos (cumplimiento completo, falta de casco, falta de gafas/chaleco, baja iluminación/oclusión) evidenciando la anonimización facial y la latencia.
   - Demostrar el flujo de **Validación Humana (Tab 2)** y el registro de trazabilidad exportable (**Tab 3**).
3. **Diligenciamiento individual del Instrumento Likert (5–10 min):**
   - Cada participante diligencia directamente la **Pestaña 4 (`Validación Operativa - Anexo A`)** del tablero (o la hoja impresa/CSV `data/encuestas_validacion_operativa_plantilla.csv`).
4. **Cierre cualitativo (5–10 min):** Recoger observaciones sobre barreras de adopción, ubicación de cámaras, tiempos de respuesta y necesidades para un piloto futuro.

---

## 2. Formulario Oficial — Escala Likert (1 a 5)

**Escala:** `1 = Muy bajo` | `2 = Bajo` | `3 = Moderado` | `4 = Alto` | `5 = Muy alto`

| Criterio de Evaluación | Pregunta Orientadora (Anexo A) | 1 | 2 | 3 | 4 | 5 |
|---|---|:-:|:-:|:-:|:-:|:-:|
| **1. Claridad de alertas** | ¿El resultado del sistema permite comprender el tipo de incumplimiento detectado? | ○ | ○ | ○ | ○ | ○ |
| **2. Utilidad operativa** | ¿La información generada apoyaría el proceso de verificación de ingreso? | ○ | ○ | ○ | ○ | ○ |
| **3. Trazabilidad** | ¿El registro del evento contiene información suficiente para seguimiento posterior? | ○ | ○ | ○ | ○ | ○ |
| **4. Facilidad de uso** | ¿La interfaz o tablero resulta claro para un usuario técnico? | ○ | ○ | ○ | ○ | ○ |
| **5. Confianza** | ¿El usuario considera confiables las salidas del sistema bajo los escenarios revisados? | ○ | ○ | ○ | ○ | ○ |
| **6. Adopción potencial** | ¿El sistema podría ser considerado para una prueba piloto controlada? | ○ | ○ | ○ | ○ | ○ |

**Preguntas abiertas complementarias:**
1. ¿Qué escenario de ingreso a planta considera más crítico o difícil para el sistema?
2. ¿Qué ajuste en las alertas, reglas o tablero mejoraría su utilidad diaria para SST o vigilancia?
3. ¿Qué condición ética, de privacidad o procedimental considera indispensable antes de un piloto?

---

## 3. Procesamiento Estadístico y Triangulación

Ejecutar automáticamente sobre el CSV consolidado (mínimo recomendado: $n \ge 6$ participantes cubriendo los 4 roles):
```powershell
epp-eval --dataset-dir data/processed/v1.0.0 --split test --weights models/weights/best.pt --surveys-csv data/encuestas_validacion_operativa_reales.csv --output-dir reports/generated/final_v1
```
El módulo `operational_eval.py` calcula media, mediana, desviación estándar, IQR, % favorable ($\ge 4$), consistencia interna (**Alfa de Cronbach**), desagregación por rol y la **tabla de triangulación técnico-operativa**.
