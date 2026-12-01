# Informe de Viabilidad Operativa — Instrumento Anexo A (OE3)

- **Fecha de generación (UTC):** 2026-12-01T19:14:59.495813+00:00
- **Participantes evaluados (n):** 12
- **Promedio general (Escala 1–5):** 4.39
- **Consistencia interna (Alfa de Cronbach):** 0.723
- **Cumple meta operativa (≥ 3.8):** SÍ

## 1. Estadística Descriptiva por Criterio (Anexo A)

| Criterio de Evaluación | n | Media | Mediana | Desv. Est. | IQR | % Favorable (≥4) | Meta |
|---|---:|---:|---:|---:|---:|---:|---|
| Claridad de alertas | 12 | 4.50 | 4.50 | 0.52 | 1.00 | 100.0% | Cumple |
| Utilidad operativa | 12 | 4.58 | 5.00 | 0.51 | 1.00 | 100.0% | Cumple |
| Trazabilidad | 12 | 4.58 | 5.00 | 0.51 | 1.00 | 100.0% | Cumple |
| Facilidad de uso | 12 | 4.33 | 4.00 | 0.49 | 1.00 | 100.0% | Cumple |
| Confianza | 12 | 3.83 | 4.00 | 0.39 | 0.00 | 83.3% | Cumple |
| Adopción potencial | 12 | 4.50 | 4.50 | 0.52 | 1.00 | 100.0% | Cumple |

![Validación operativa Likert](figures/operational_likert.png)

## 2. Desagregación por Área / Rol Participante

| Rol | n | Media Global | Claridad | Utilidad | Trazabilidad | Facilidad | Confianza | Adopción |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Operaciones | 3 | 4.22 | 4.33 | 4.67 | 4.33 | 4.00 | 3.67 | 4.33 |
| SST | 4 | 4.58 | 4.75 | 4.75 | 5.00 | 4.25 | 4.00 | 4.75 |
| Tecnologia | 2 | 4.50 | 4.50 | 4.00 | 5.00 | 5.00 | 4.00 | 4.50 |
| Vigilancia | 3 | 4.22 | 4.33 | 4.67 | 4.00 | 4.33 | 3.67 | 4.33 |

## 3. Triangulación Técnico-Operativa

| Eje de Análisis | Evidencia Técnica | Evidencia Operativa (Anexo A) | Diagnóstico |
|---|---|---|---|
| Detección visual vs. Confianza operativa | mAP@0.5=0.684, Factualidad=0.809 | Confianza Likert=3.83/5 | **REQUIERE_MEJORA** |
| Control de errores críticos vs. Claridad de alertas | Tasa FN Crítico=0.373, Cobertura=0.724 | Claridad alertas=4.50/5 | **REQUIERE_MEJORA** |
| Registro auditable vs. Trazabilidad percibida | Completitud registro=100.0% | Trazabilidad Likert=4.58/5 | **ALINEADO** |
| Eficiencia en ingreso vs. Utilidad y adopción | Latencia p95=123.5 ms (10.4 FPS) | Utilidad=4.58/5, Adopción=4.50/5 | **ALINEADO** |
