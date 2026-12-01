# Informe de Desempeño Técnico — Sistema de Detección de EPP (OE3)

- **Fecha de generación (UTC):** 2026-12-01T18:35:57.564280+00:00
- **Versión del modelo evaluado:** `EXP-20261201-171003-baseline_yolo11n`
- **Versión del dataset evaluado:** `v1.0.0-public`
- **Imágenes evaluadas:** 147
- **Personas evaluadas (Ground Truth):** 377

## 1. Resumen Ejecutivo de Métricas Globales

| Métrica | Valor | IC 95% (Bootstrap) | Descripción |
|---|---:|---|---|
| **mAP@0.50** | 0.6839 | — | Exactitud media de detección (IoU ≥ 0.50) |
| **mAP@0.50:0.95** | 0.4305 | — | Exactitud media estándar COCO |
| **Precisión / Factualidad visual** | 0.8090 | [0.7825, 0.8340] | Proporción de detecciones correspondientes a objetos reales |
| **Recall global** | 0.7214 | [0.6665, 0.7768] | Cobertura sobre objetos reales presentes |
| **F1-score global** | 0.7627 | [0.7238, 0.7982] | Media armónica Precisión-Recall |
| **Cobertura de cumplimiento** | 0.7241 | — | Personas GT evaluadas completamente por el motor de reglas |
| **Trazabilidad de eventos** | 100.0% | — | Registros con 100% de campos obligatorios completos |
| **Latencia media / p95** | 95.73 ms / 123.52 ms | — | Throughput estimado: 10.4 FPS |

## 2. Desempeño por Clase Visual (Anexo C)

| Clase | Soporte (GT) | TP | FP | FN | Precisión | Recall | F1-score | AP@0.50 | AP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `persona` | 377 | 298 | 33 | 79 | 0.9003 | 0.7905 | 0.8418 | 0.7849 | 0.5399 |
| `casco` | 238 | 162 | 50 | 76 | 0.7642 | 0.6807 | 0.7200 | 0.6664 | 0.4701 |
| `chaleco` | 274 | 215 | 26 | 59 | 0.8921 | 0.7847 | 0.8350 | 0.7789 | 0.5754 |
| `gafas` | 112 | 81 | 33 | 31 | 0.7105 | 0.7232 | 0.7168 | 0.6400 | 0.2331 |
| `guantes` | 291 | 176 | 78 | 115 | 0.6929 | 0.6048 | 0.6459 | 0.5495 | 0.3341 |

![Desempeño por clase](figures/metrics_by_class.png)

![Matriz de confusión](figures/confusion_matrix.png)

## 3. Análisis Diferenciado de Errores Críticos de Seguridad (Sección 5.2)

| Nivel de Criticidad | Cantidad | Tasa / Indicador | Interpretación Operativa |
|---|---:|---:|---|
| **Errores Críticos (FN Crítico)** | 115 | 0.3734 | Persona SIN EPP requerido marcada como CUMPLE o no detectada |
| **Errores Operativamente Costosos (FP)** | 10 | 0.1449 | Alerta sobre persona que SÍ cumple (recuperable con revisión humana) |
| **Errores de Baja Criticidad** | 98 | — | Revisión humana preventiva o diferencia parcial de detalle |
| **Puntaje de Riesgo Ponderado / Persona** | — | 1.6950 | Ponderación 5.0×FN Crítico + 1.5×FP + 0.5×Bajo |

![Criticidad de errores](figures/error_criticality.png)

## 4. Robustez por Escenario Contextual

| Dimensión | Escenario | Imágenes | mAP@0.50 | F1 | Factualidad | Cobertura | Tasa FN Crítico | Caída F1 vs. Mejor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| iluminacion | `baja` | 5 | 0.6314 | 0.7324 | 0.8667 | 0.6667 | 0.5000 | 0.0312 |
| iluminacion | `normal` | 142 | 0.6854 | 0.7636 | 0.8075 | 0.7255 | 0.3709 | 0.0000 |
| distancia | `corta` | 102 | 0.8673 | 0.8590 | 0.8305 | 0.9452 | 0.2069 | 0.0000 |
| distancia | `larga` | 28 | 0.2979 | 0.6156 | 0.8327 | 0.5273 | 0.4753 | 0.2434 |
| distancia | `media` | 17 | 0.6246 | 0.6818 | 0.6995 | 0.7273 | 0.3390 | 0.1772 |
| oclusion | `alta` | 1 | 0.8750 | 0.8750 | 0.8750 | 1.0000 | 0.5000 | 0.0000 |
| oclusion | `ninguna` | 135 | 0.6827 | 0.7652 | 0.8124 | 0.7431 | 0.3536 | 0.1098 |
| oclusion | `parcial` | 11 | 0.7201 | 0.7365 | 0.7786 | 0.5833 | 0.4884 | 0.1385 |
| densidad | `alta_6_mas` | 15 | 0.4604 | 0.5837 | 0.7857 | 0.4219 | 0.6000 | 0.2595 |
| densidad | `baja_1_2` | 102 | 0.8589 | 0.8432 | 0.8034 | 0.9556 | 0.2073 | 0.0000 |
| densidad | `media_3_5` | 30 | 0.5949 | 0.7443 | 0.8344 | 0.7895 | 0.2277 | 0.0989 |

![Robustez por escenario](figures/scenario_robustness.png)
