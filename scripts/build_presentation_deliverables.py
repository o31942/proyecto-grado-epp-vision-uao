"""Generador de entregables listos para sustentación y presentación académica (UAO).

Genera en `entregables_presentacion/`:
1. `evidencias_visuales/demo_ingreso_incumplimiento.jpg` y `demo_cumple_vs_incumplimiento.jpg`
   (muestras reales anonimizadas con el modelo entrenado `best.pt`).
2. `Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx` (15 diapositivas widescreen 16:9).
3. `Documento_Trabajo_de_Grado_EPP_Vision_UAO.docx` (Capítulos 1–8 + Anexos + figuras reales).
4. `Carta_Autorizacion_Fanalca_UAO.docx` (carta formal lista para imprimir/firmar).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches as DocxInches
from docx.shared import Pt as DocxPt
from docx.shared import RGBColor as DocxRGB
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from epp_vision.config import PROJECT_ROOT
from epp_vision.modeling.detector import UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.rules.compliance_engine import ComplianceRuleEngine

# Paleta institucional UAO + Ingeniería
UAO_RED = RGBColor(200, 16, 46)       # #C8102E
NAVY = RGBColor(15, 23, 42)           # #0F172A
SLATE = RGBColor(51, 65, 85)          # #334155
MUTED = RGBColor(100, 116, 139)       # #64748B
LIGHT_BG = RGBColor(248, 250, 252)    # #F8FAFC
CARD_BORDER = RGBColor(226, 232, 240) # #E2E8F0
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(21, 128, 61)         # #15803D
BLUE = RGBColor(29, 78, 216)          # #1D4ED8
AMBER = RGBColor(180, 83, 9)          # #B45309

OUT_DIR = PROJECT_ROOT / "entregables_presentacion"
EVID_DIR = OUT_DIR / "evidencias_visuales"
FIG_DIR = PROJECT_ROOT / "reports" / "baseline_v1_0_0_public" / "figures"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public" / "images" / "test"


def generate_clean_visual_samples() -> tuple[Path, Path]:
    """Genera 2 evidencias visuales nítidas y anonimizadas con el modelo real `best.pt`."""
    EVID_DIR.mkdir(parents=True, exist_ok=True)
    weights = PROJECT_ROOT / "models" / "weights" / "best.pt"
    detector = UltralyticsYOLODetector(weights, model_version="baseline_yolo11n", conf=0.20, imgsz=416)
    pipe = EPPMonitoringPipeline(detector=detector, rule_engine=ComplianceRuleEngine())

    sample_a_src = next(TEST_IMG_DIR.glob("cppe_train_000005_*.jpg"))
    sample_b_src = next(TEST_IMG_DIR.glob("cppe_train_000007_*.jpg"))

    out_a = EVID_DIR / "demo_ingreso_incumplimiento.jpg"
    out_b = EVID_DIR / "demo_cumple_vs_incumplimiento.jpg"

    for src, dst in [(sample_a_src, out_a), (sample_b_src, out_b)]:
        rgb = np.array(Image.open(src).convert("RGB"))
        res = pipe.process_frame(
            rgb,
            access_point="acceso_produccion_general",
            camera_id="CAM_DEMO_UAO",
            anonymize_output=True,
            save_evidence=False,
            log_events=False,
        )
        # Guardar a tamaño limpio de presentación (ancho máx 1280px)
        im_out = Image.fromarray(res.annotated_rgb)
        im_out.thumbnail((1280, 960))
        im_out.save(dst, quality=92)

    return out_a, out_b


# ==============================================================================
# 1. PRESENTACIÓN EJECUTIVA EN POWERPOINT (15 DIAPOSITIVAS — 16:9)
# ==============================================================================
def _add_slide_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    # Franja superior UAO
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = UAO_RED
    bar.line.fill.background()

    # Título
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(11.8), Inches(0.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Subtítulo
    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.82), Inches(11.8), Inches(0.35))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = subtitle
    p2.font.name = "Calibri"
    p2.font.size = Pt(13)
    p2.font.color.rgb = MUTED

    # Línea separadora
    sep = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.2), Inches(12.13), Inches(0.02))
    sep.fill.solid()
    sep.fill.fore_color.rgb = CARD_BORDER
    sep.line.fill.background()

    # Pie de página institucional
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(10.5), Inches(0.3))
    pf = ft.text_frame.paragraphs[0]
    pf.text = "Universidad Autónoma de Occidente — Maestría en IA y Ciencia de Datos | Omar David Sánchez Jiménez (2026)"
    pf.font.name = "Calibri"
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = MUTED

    num_box = slide.shapes.add_textbox(Inches(12.0), Inches(7.05), Inches(0.8), Inches(0.3))
    pn = num_box.text_frame.paragraphs[0]
    pn.alignment = PP_ALIGN.RIGHT
    pn.text = f"{slide_num} / 15"
    pn.font.name = "Calibri"
    pn.font.size = Pt(10)
    pn.font.bold = True
    pn.font.color.rgb = UAO_RED


def _add_card(slide, left: float, top: float, width: float, height: float, title: str, bullets: list[str], accent: RGBColor = UAO_RED) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Calibri"
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(12.5)
        p.font.color.rgb = SLATE
        p.space_after = Pt(4)


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, value: str, label: str, accent: RGBColor = UAO_RED) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.75)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.12), Inches(width - 0.24), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.name = "Calibri"
    p1.font.size = Pt(26)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.name = "Calibri"
    p2.font.size = Pt(11)
    p2.font.color.rgb = SLATE


def _add_styled_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: int = 11) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for i, r in enumerate(rows, start=1):
        bg = WHITE if i % 2 == 1 else LIGHT_BG
        for j, val in enumerate(r):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.color.rgb = NAVY if j == 0 else SLATE
            if j == 0:
                p.font.bold = True


def build_pptx(sample_a: Path, sample_b: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: PORTADA OFICIAL UAO ---
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = UAO_RED
    accent.line.fill.background()

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(0.85), Inches(4.5), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = UAO_RED
    badge.line.fill.background()
    bp = badge.text_frame.paragraphs[0]
    bp.text = "  UNIVERSIDAD AUTÓNOMA DE OCCIDENTE (UAO)"
    bp.font.name = "Calibri"
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.65), Inches(11.6), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    pt = tf.paragraphs[0]
    pt.text = "Desarrollo de un sistema basado en visión por computador mediante técnicas de aprendizaje profundo para la detección de elementos de protección personal en el ingreso a una planta industrial"
    pt.font.name = "Calibri"
    pt.font.size = Pt(28)
    pt.font.bold = True
    pt.font.color.rgb = WHITE

    sub = s1.shapes.add_textbox(Inches(0.9), Inches(4.25), Inches(11.4), Inches(0.6))
    ps = sub.text_frame.paragraphs[0]
    ps.text = "Proyecto de Grado — Maestría en Inteligencia Artificial y Ciencia de Datos | Facultad de Ingeniería y Ciencias Básicas"
    ps.font.name = "Calibri"
    ps.font.size = Pt(15)
    ps.font.color.rgb = RGBColor(203, 213, 225)

    meta = s1.shapes.add_textbox(Inches(0.9), Inches(5.35), Inches(11.4), Inches(1.4))
    mtf = meta.text_frame
    mtf.word_wrap = True
    for line in [
        "Autor: Omar David Sánchez Jiménez (C.C. 1144060855) — omar_dav.sanchez@uao.edu.co",
        "Director: Jesús Alfonso López Sotelo — jalopez@uao.edu.co",
        "Santiago de Cali, Valle del Cauca — 2026 | Contexto de referencia: Control preventivo en planta industrial (Fanalca)",
    ]:
        pm = mtf.add_paragraph() if mtf.paragraphs[0].text else mtf.paragraphs[0]
        pm.text = line
        pm.font.name = "Calibri"
        pm.font.size = Pt(13)
        pm.font.color.rgb = RGBColor(226, 232, 240)
        pm.space_after = Pt(4)

    # --- SLIDE 2: PROBLEMA Y PREGUNTA DE INVESTIGACIÓN ---
    s2 = prs.slides.add_slide(blank)
    _add_slide_header(s2, "1. Planteamiento del Problema y Pregunta de Investigación", "Limitaciones de la verificación manual en ingresos de alto flujo", 2)
    _add_card(s2, 0.6, 1.45, 5.9, 3.6, "Brecha Operativa en Ingreso a Planta", [
        "Alto flujo de trabajadores, contratistas y visitantes en cambios de turno.",
        "La inspección visual manual sufre fatiga, cobertura desigual entre accesos y ausencia de trazabilidad auditable.",
        "Retos visuales reales: iluminación variable, distancia a cámara, oclusión parcial, uniformes similares y objetos pequeños (gafas, guantes).",
        "Los modelos entrenados solo en construcción degradan su desempeño sin validación contextual ni motor de reglas."
    ], UAO_RED)
    _add_card(s2, 6.8, 1.45, 5.9, 3.6, "Alineación Estratégica y Alcance Responsable", [
        "Alineado con ODS 3 (Salud), ODS 8 (Trabajo decente), ODS 9 (Innovación) y ODS 12 (Producción responsable).",
        "Enfoque: Apoyo preventivo a la gestión de SST con validación humana obligatoria.",
        "Exclusiones explícitas: Sin identificación biométrica, sin bloqueo automático de torniquetes, sin uso disciplinario automatizado ni almacenamiento indefinido."
    ], BLUE)
    qbox = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(5.3), Inches(12.1), Inches(1.45))
    qbox.fill.solid()
    qbox.fill.fore_color.rgb = NAVY
    qbox.line.fill.background()
    qtf = qbox.text_frame
    qtf.word_wrap = True
    qtf.margin_left, qtf.margin_right, qtf.margin_top = Inches(0.3), Inches(0.3), Inches(0.18)
    qp1 = qtf.paragraphs[0]
    qp1.text = "PREGUNTA DE INVESTIGACIÓN"
    qp1.font.name = "Calibri"
    qp1.font.size = Pt(11)
    qp1.font.bold = True
    qp1.font.color.rgb = RGBColor(248, 113, 113)
    qp2 = qtf.add_paragraph()
    qp2.text = "¿Cómo desarrollar un sistema de visión por computador basado en aprendizaje profundo que permita detectar, registrar y evaluar incumplimientos en el uso de EPP durante el ingreso a una planta industrial, garantizando desempeño técnico, viabilidad operativa y criterios responsables de uso de datos visuales?"
    qp2.font.name = "Calibri"
    qp2.font.size = Pt(14)
    qp2.font.color.rgb = WHITE

    # --- SLIDE 3: OBJETIVOS Y MATRIZ DE COHERENCIA ---
    s3 = prs.slides.add_slide(blank)
    _add_slide_header(s3, "2. Objetivos y Matriz de Coherencia", "Alineación entre objetivos específicos, artefactos de ingeniería y productos verificables", 3)
    _add_card(s3, 0.6, 1.4, 12.1, 1.25, "Objetivo General", [
        "Desarrollar un sistema de visión por computador mediante técnicas de aprendizaje profundo para la detección automática de EPP en personas que ingresan a una planta industrial para el apoyo a la toma de decisiones en la gestión preventiva de seguridad laboral."
    ], UAO_RED)
    _add_styled_table(
        s3, 0.6, 2.85, 12.1, 3.85,
        ["Objetivo Específico", "Fase", "Implementación en Repositorio", "Producto Verificable / Estado"],
        [
            ["OE1. Construir dataset de EPP (fuentes públicas + propios)", "Fase 1\n(S1–S12)", "data/ (schema, harmonize, audit, splitter, versioning) + privacy/anonymizer", "Dataset v1.0.0-public (992 imgs, 0 fugas, SHA-256) + Carta Fanalca lista [COMPLETO BASE]"],
            ["OE2. Implementar modelo profundo y prototipo funcional", "Fase 2\n(S9–S20)", "modeling/ (YOLO11/ONNX, calibrator) + rules/ + storage/SQLite + Streamlit/FastAPI", "Modelo YOLO11n+ONNX entrenado (val mAP@50=0.785) + Prototipo en vivo [COMPLETO BASE]"],
            ["OE3. Evaluar desempeño técnico y viabilidad operativa", "Fase 3\n(S17–S24)", "evaluation/ (métricas+bootstrap, FN críticos, escenarios, Anexo A, reportes PNG/MD)", "Informe técnico real (test=147 imgs) + Instrumento Anexo A integrado [TÉCNICO COMPLETO]"],
        ],
        font_size=11.5,
    )

    # --- SLIDE 4: ARQUITECTURA FUNCIONAL MODULAR (FIGURA 1) ---
    s4 = prs.slides.add_slide(blank)
    _add_slide_header(s4, "3. Arquitectura Funcional Modular del Sistema (Figura 1)", "Componentes desacoplados que permiten auditar modelo, reglas, trazabilidad e interfaz por separado", 4)
    boxes = [
        (0.6, 1.65, "1. Captura\nImágenes / Video / IP", SLATE),
        (3.65, 1.65, "2. Preprocesamiento\nNormalización RGB\n+ Latencia etapa", BLUE),
        (6.7, 1.65, "3. Modelo Profundo\nYOLO11n (.pt / .onnx)\n6 Clases Anexo C", UAO_RED),
        (9.75, 1.65, "4. Motor de Reglas\nAsociación anatómica\n+ Tracker IoU", AMBER),
        (0.6, 3.9, "5. Privacidad\nAnonimización facial\n+ Retención 15 días", GREEN),
        (3.65, 3.9, "6. Registro Trazable\nSQLite (100% campos)\n+ Exportación CSV", NAVY),
        (6.7, 3.9, "7. Tablero y API\nStreamlit + FastAPI\n+ Validación HITL", BLUE),
        (9.75, 3.9, "8. Evaluación OE3\nmAP, FN Crítico,\nEscenarios y Anexo A", UAO_RED),
    ]
    for (lx, ty, txt, col) in boxes:
        sh = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx), Inches(ty), Inches(2.85), Inches(1.55))
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        tf = sh.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = txt
        p.font.name = "Calibri"
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = WHITE

    _add_card(s4, 0.6, 5.75, 12.1, 1.15, "Aporte Arquitectónico Clave", [
        "El incumplimiento NO depende de clases negativas frágiles ('no_helmet'): el Motor de Reglas contrasta cada persona contra los EPP obligatorios del punto de acceso (YAML), permitiendo adaptar reglas por área/turno sin reentrenar la red neuronal."
    ], NAVY)

    # --- SLIDE 5: OE1 — DATASET REAL v1.0.0-public ---
    s5 = prs.slides.add_slide(blank)
    _add_slide_header(s5, "4. Resultados OE1 — Construcción y Gobierno del Dataset (v1.0.0-public)", "Armonización de Ultralytics Construction-PPE (CC BY 4.0) al esquema canónico Anexo C", 5)
    _add_kpi_box(s5, 0.6, 1.45, 2.8, 1.25, "992", "Imágenes reales únicas\n(0 corruptas, 0 duplicados)", BLUE)
    _add_kpi_box(s5, 3.7, 1.45, 2.8, 1.25, "8.515", "Anotaciones canónicas\n(5 clases activas Anexo C)", UAO_RED)
    _add_kpi_box(s5, 6.8, 1.45, 2.8, 1.25, "3.25 : 1", "Ratio de desbalance\n(meta saludable < 5:1)", GREEN)
    _add_kpi_box(s5, 9.9, 1.45, 2.8, 1.25, "0 Fugas", "Leakage MD5 y group_id\nQuality Gate: PASSED", NAVY)

    _add_styled_table(
        s5, 0.6, 2.95, 6.3, 3.75,
        ["ID", "Clase Canónica (Anexo C)", "Instancias", "Zona Anatómica"],
        [
            ["0", "persona", "2.443", "Cuerpo completo (sujeto)"],
            ["1", "casco", "1.576", "Cabeza (superior)"],
            ["2", "chaleco", "1.816", "Torso (alta visibilidad)"],
            ["3", "gafas", "751", "Zona facial (objeto pequeño)"],
            ["4", "guantes", "1.929", "Manos / alcance lateral"],
            ["5", "proteccion_auditiva", "0 (opcional)", "Orejas / cuello (fase planta)"],
        ],
        font_size=11.5,
    )
    _add_card(s5, 7.2, 2.95, 5.5, 3.75, "Controles de Calidad y Trazabilidad", [
        "Partición estratificada libre de fuga: train=697 (70%), val=148 (15%), test=147 (15%).",
        "Etiquetado objetivo de variables contextuales: iluminación (luminancia), distancia (altura relativa), densidad y oclusión.",
        "Huella criptográfica SHA-256 registrada en data/manifests/dataset_v1.0.0-public.json.",
        "Política de privacidad activa: .gitignore bloquea datos crudos; FaceAnonymizer + purga a 15 días.",
        "Listo para integrar videos propios autorizados de Fanalca (versión v2.0.0-hybrid)."
    ], BLUE)

    # --- SLIDE 6: OE2 — ENTRENAMIENTO YOLO11n + ONNX + CALIBRACIÓN ---
    s6 = prs.slides.add_slide(blank)
    _add_slide_header(s6, "5. Resultados OE2 — Modelo Profundo YOLO11n, Exportación ONNX y Calibración", "Experimento EXP-20261201-171003-baseline_yolo11n (transfer learning desde COCO)", 6)
    _add_kpi_box(s6, 0.6, 1.45, 2.8, 1.25, "0.7851", "mAP@0.50 en Validación\n(Meta PoC >= 0.75)", GREEN)
    _add_kpi_box(s6, 3.7, 1.45, 2.8, 1.25, "0.8907", "Precisión en Validación\n(F1 = 0.7922)", BLUE)
    _add_kpi_box(s6, 6.8, 1.45, 2.8, 1.25, "5.5 MB", "best.pt (2.59M params)\n+ best.onnx (10.0 MB)", NAVY)
    _add_kpi_box(s6, 9.9, 1.45, 2.8, 1.25, "10.5 FPS", "Inferencia + Reglas en CPU\n(sin GPU dedicada)", UAO_RED)

    _add_card(s6, 0.6, 2.95, 5.9, 3.85, "Configuración Experimental Reproducible", [
        "Arquitectura: YOLO11n (101 capas fusionadas, 6.4 GFLOPs), 12 épocas a imgsz=416, batch=16, semilla fija 42.",
        "Ajuste crítico detectado en entrenamiento: AdamW con lr0=0.0012 (cosine LR) evitó divergencia inicial y elevó mAP@50 de 0.011 a 0.505 ya en época 2.",
        "Aumentos orientados a planta: brillo/contraste (hsv_v=0.45), escala (0.50), mosaic (0.80) y mixup (0.10).",
        "Notebook GPU listo (notebooks/02_oe2_entrenamiento_colab_gpu.ipynb) para comparar yolo11s, yolo11m@800 y yolov8s en Google Colab."
    ], NAVY)
    _add_card(s6, 6.8, 2.95, 5.9, 3.85, "Calibración Asimétrica de Umbrales (Solo en VAL)", [
        "Optimización F-beta orientada a seguridad laboral: evita acreditar falsos EPP (que causan FN críticos).",
        "Umbrales calibrados aplicados a configs/access_rules.yaml:",
        "  - casco: 0.35 (banda revisión humana: 0.20–0.35)",
        "  - chaleco: 0.40 (banda revisión humana: 0.22–0.40)",
        "  - gafas: 0.25 (banda revisión humana: 0.18–0.25)",
        "  - guantes: 0.35 (banda revisión humana: 0.20–0.35)",
        "  - persona: 0.30 (prioriza alta cobertura de sujetos)."
    ], UAO_RED)

    # --- SLIDE 7: OE2 — MOTOR DE REGLAS Y TRAZABILIDAD ---
    s7 = prs.slides.add_slide(blank)
    _add_slide_header(s7, "6. Resultados OE2 — Motor de Reglas Anatómico y Trazabilidad SQLite", "De detecciones aisladas a decisiones de cumplimiento trazables por persona", 7)
    _add_card(s7, 0.6, 1.45, 5.9, 5.25, "Motor de Reglas por Punto de Acceso", [
        "Asociación espacial única EPP <-> Persona mediante IoA sobre 5 zonas anatómicas normalizadas (cabeza, rostro, torso, manos, oídos/cuello) + proximidad al centroide.",
        "Evita que un único casco se acredite erróneamente a dos personas adyacentes u ocluidas.",
        "4 perfiles de acceso preconfigurados en YAML (Producción General, Ensamble, Alto Ruido y Portería Contratistas).",
        "Estados por persona: CUMPLE (INFO), REVISION_HUMANA (ADVERTENCIA) e INCUMPLIMIENTO (CRÍTICO si falta EPP crítico).",
        "Estabilización temporal en video (SimpleIoUTracker + TemporalAlertDebouncer de 3 frames) para evitar fatiga de alertas."
    ], AMBER)
    _add_card(s7, 6.8, 1.45, 5.9, 5.25, "Registro Estructurado SQLite y Validación Humana", [
        "Base de datos SQLite auditable con 13 campos obligatorios (event_id, timestamp UTC, punto de acceso, cámara, versiones de modelo/dataset/reglas, clases, confianzas, EPP faltantes, estado, alerta, latencia y evidencia anonimizada).",
        "Completitud verificada en pruebas reales: 100.0% de los eventos con trazabilidad íntegra.",
        "Bandeja Human-in-the-Loop (HITL): personal de SST/Vigilancia clasifica alertas como CONFIRMADO, FALSO_POSITIVO o FALSO_NEGATIVO con observaciones.",
        "Tabla dedicada para capturar en vivo las encuestas Likert del Anexo A y exportar todo a CSV."
    ], GREEN)

    # --- SLIDE 8: OE2 — EVIDENCIAS REALES DEL PROTOTIPO ---
    s8 = prs.slides.add_slide(blank)
    _add_slide_header(s8, "7. Prototipo Funcional — Evidencias Reales Anonimizadas (Test No Visto)", "Detección real YOLO11n + Motor de Reglas + Privacidad por Diseño (rostros difuminados)", 8)
    s8.shapes.add_picture(str(sample_a), Inches(0.6), Inches(1.45), width=Inches(5.85))
    s8.shapes.add_picture(str(sample_b), Inches(6.85), Inches(1.45), width=Inches(5.85))

    cap1 = s8.shapes.add_textbox(Inches(0.6), Inches(5.95), Inches(5.85), Inches(0.9))
    cp1 = cap1.text_frame
    cp1.word_wrap = True
    p_c1 = cp1.paragraphs[0]
    p_c1.text = "Caso A (Ingreso por puerta): Persona sin EPP detectada como INCUMPLIMIENTO CRÍTICO (falta casco, chaleco y gafas) con rostro anonimizado automáticamente."
    p_c1.font.name = "Calibri"
    p_c1.font.size = Pt(11.5)
    p_c1.font.color.rgb = SLATE

    cap2 = s8.shapes.add_textbox(Inches(6.85), Inches(5.95), Inches(5.85), Inches(0.9))
    cp2 = cap2.text_frame
    cp2.word_wrap = True
    p_c2 = cp2.paragraphs[0]
    p_c2.text = "Caso B (Múltiples trabajadores): ID 1 clasificado CUMPLE (verde: casco, chaleco, gafas y guantes); ID 2 y 3 alertados como INCUMPLIMIENTO (rojo: falta gafas)."
    p_c2.font.name = "Calibri"
    p_c2.font.size = Pt(11.5)
    p_c2.font.color.rgb = SLATE

    # --- SLIDE 9: OE3 — DESEMPEÑO GLOBAL Y POR CLASE ---
    s9 = prs.slides.add_slide(blank)
    _add_slide_header(s9, "8. Resultados OE3 — Desempeño Técnico en Partición Test No Vista", "Evaluación única sobre 147 imágenes reales (377 personas) con intervalos de confianza Bootstrap 95%", 9)
    s9.shapes.add_picture(str(FIG_DIR / "metrics_by_class.png"), Inches(0.55), Inches(1.45), width=Inches(7.35))
    _add_styled_table(
        s9, 8.1, 1.45, 4.65, 3.25,
        ["Clase", "Prec.", "Rec.", "F1", "AP@50"],
        [
            ["persona", "0.900", "0.791", "0.842", "0.785"],
            ["chaleco", "0.892", "0.785", "0.835", "0.779"],
            ["casco", "0.764", "0.681", "0.720", "0.666"],
            ["gafas", "0.711", "0.723", "0.717", "0.640"],
            ["guantes", "0.693", "0.605", "0.646", "0.550"],
            ["GLOBAL", "0.809", "0.721", "0.763", "0.684"],
        ],
        font_size=11,
    )
    _add_card(s9, 8.1, 4.9, 4.65, 1.9, "Intervalos Bootstrap (95% CI)", [
        "Factualidad visual: 0.809 [0.783, 0.834] (Cumple ≥0.80).",
        "Recall global: 0.721 [0.667, 0.777].",
        "F1 global: 0.763 [0.724, 0.798].",
        "Chaleco (F1=0.835) y gafas (F1=0.717) ya superan metas PoC."
    ], GREEN)

    # --- SLIDE 10: OE3 — MATRIZ DE CONFUSIÓN ---
    s10 = prs.slides.add_slide(blank)
    _add_slide_header(s10, "9. Resultados OE3 — Matriz de Confusión de Detección (IoU ≥ 0.50)", "Separación limpia entre clases de EPP; errores concentrados en omisión frente al fondo", 10)
    s10.shapes.add_picture(str(FIG_DIR / "confusion_matrix.png"), Inches(0.6), Inches(1.4), height=Inches(5.4))
    _add_card(s10, 7.35, 1.55, 5.35, 5.05, "Lectura Diagnóstica de la Matriz", [
        "Casi nula confusión cruzada entre clases de EPP (el modelo no confunde casco con chaleco ni gafas con guantes).",
        "Los principales falsos negativos (columna background) ocurren en objetos pequeños a larga distancia: guantes (115) y personas lejanas (79).",
        "Los falsos positivos de fondo (fila background) se concentran en guantes (78) y cascos (50) en escenas saturadas.",
        "Acción técnica directa: aumentar imgsz a 640/800 en entrenamiento GPU Colab y usar cámaras dedicadas al corredor de ingreso."
    ], BLUE)

    # --- SLIDE 11: OE3 — ERRORES CRÍTICOS DE SEGURIDAD ---
    s11 = prs.slides.add_slide(blank)
    _add_slide_header(s11, "10. Resultados OE3 — Análisis Diferenciado de Errores Críticos (Sección 5.2)", "Distinción metodológica entre FN Críticos, FP Operativos y Baja Criticidad", 11)
    s11.shapes.add_picture(str(FIG_DIR / "error_criticality.png"), Inches(0.55), Inches(1.45), width=Inches(6.6))
    _add_card(s11, 7.35, 1.45, 5.35, 2.55, "Hallazgo Clave de Causa Raíz (89.6%)", [
        "De 115 FN Críticos totales en test, 103 (89.6%) fueron personas pequeñas/lejanas no detectadas a 416 px.",
        "Sobre personas SÍ detectadas, solo hubo 12 FN críticos y la precisión de alerta de incumplimiento alcanzó 95.1%.",
        "Solo 10 FP operativos (baja fatiga de alertas, recuperables con revisión humana)."
    ], UAO_RED)
    _add_card(s11, 7.35, 4.2, 5.35, 2.55, "Implicación para Diseño del Sistema", [
        "El cuello de botella no es el motor de reglas, sino el recall de personas pequeñas en tomas abiertas.",
        "En acceso controlado de planta (2–5 m), la persona ocupa >50% del alto de imagen y ese error se reduce drásticamente.",
        "Justifica validar yolo11s/m@800 y ajustar person_min_conf=0.30."
    ], NAVY)

    # --- SLIDE 12: OE3 — ROBUSTEZ POR ESCENARIO CONTEXTUAL ---
    s12 = prs.slides.add_slide(blank)
    _add_slide_header(s12, "11. Resultados OE3 — Robustez por Escenario Contextual", "Evidencia cuantitativa del impacto de distancia, densidad, iluminación y oclusión", 12)
    s12.shapes.add_picture(str(FIG_DIR / "scenario_robustness.png"), Inches(0.5), Inches(1.45), width=Inches(7.7))
    _add_card(s12, 8.35, 1.45, 4.4, 2.6, "Escenario Torniquete (¡Sobresaliente!)", [
        "Distancia corta (102 imgs): mAP@50 = 0.8673 | F1 = 0.8590 | Cobertura = 94.52%.",
        "Densidad baja 1–2 personas (102 imgs): mAP@50 = 0.8589 | Cobertura = 95.56%.",
        "Valida la factibilidad técnica en un corredor controlado de ingreso."
    ], GREEN)
    _add_card(s12, 8.35, 4.25, 4.4, 2.55, "Escenarios Críticos de Degradación", [
        "Distancia larga (28 imgs): mAP@50 cae a 0.298 (caída F1 = -24.3%).",
        "Alta densidad ≥6 personas (15 imgs): cobertura cae a 42.2% (FN crítico = 60%).",
        "Baja iluminación: caída moderada de F1 (-3.1%), pero requiere ≥300 lux en planta."
    ], UAO_RED)

    # --- SLIDE 13: LATENCIA, TRAZABILIDAD Y VALIDACIÓN OPERATIVA ANEXO A ---
    s13 = prs.slides.add_slide(blank)
    _add_slide_header(s13, "12. Latencia en CPU, Trazabilidad y Validación Operativa (Anexo A)", "Eficiencia compatible con flujo de ingreso y protocolo mixto con usuarios técnicos", 13)
    _add_kpi_box(s13, 0.6, 1.45, 2.8, 1.25, "95.7 ms", "Latencia media CPU\n(p50: 92.8 ms | p95: 123.5 ms)", GREEN)
    _add_kpi_box(s13, 3.7, 1.45, 2.8, 1.25, "10.5 FPS", "Throughput en CPU local\n(Meta PoC: <= 250 ms p95)", BLUE)
    _add_kpi_box(s13, 6.8, 1.45, 2.8, 1.25, "53.5 ms", "Mínimo ONNX Runtime CPU\n(requiere warmup inicial)", NAVY)
    _add_kpi_box(s13, 9.9, 1.45, 2.8, 1.25, "100.0%", "Completitud Trazabilidad\n(13/13 campos en SQLite)", UAO_RED)

    _add_card(s13, 0.6, 2.95, 12.1, 3.85, "Instrumento de Validación Operativa (Anexo A) — Listo en Tablero Interactivo", [
        "6 criterios en escala Likert (1 a 5) integrados en la Pestaña 4 del tablero Streamlit: Claridad de alertas, Utilidad operativa, Trazabilidad, Facilidad de uso, Confianza y Adopción potencial.",
        "Motor estadístico automatizado (operational_eval.py): calcula media, mediana, desviación estándar, IQR, % favorable (≥4), consistencia interna (Alfa de Cronbach) y tabla de triangulación técnico-operativa.",
        "Estado transparente: la arquitectura y validación estadística están verificadas con pruebas automatizadas; la aplicación de encuestas a personal real de SST, TI, Vigilancia y Operaciones de Fanalca se ejecutará tras aprobación institucional (carta lista en entregables)."
    ], BLUE)

    # --- SLIDE 14: GOBERNANZA, PRIVACIDAD Y LINEAMIENTOS PILOTO ---
    s14 = prs.slides.add_slide(blank)
    _add_slide_header(s14, "13. Gobernanza, Privacidad (Anexo B) y Lineamientos de Piloto Responsable", "Controles técnicos implementados y compuertas Go/No-Go antes de operar en planta", 14)
    _add_card(s14, 0.6, 1.45, 5.9, 5.25, "Controles Éticos Implementados en Código", [
        "Privacidad (Ley 1581/2012): anonimización facial automática, eliminación de EXIF, evidencia guardada solo ante alerta y purga a 15 días.",
        "Protección en repositorio: .gitignore impide subir fotos, videos o bases de datos a GitHub.",
        "Validación humana obligatoria: bandera block_access_automatically=false, aviso ético permanente y bandeja HITL.",
        "Sin biometría ni uso disciplinario automatizado.",
        "Auditoría completa: versiones de modelo, dataset (SHA-256) y reglas registradas por evento."
    ], GREEN)
    _add_card(s14, 6.8, 1.45, 5.9, 5.25, "Requisitos Mínimos para Prueba Piloto (Go/No-Go)", [
        "Cámara IP 1080p frontal a 2.2–2.8 m de altura, inclinación ≤25° y distancia de control de 2 a 5 m.",
        "Iluminación uniforme ≥300 lux sin contraluz directo (WDR habilitado).",
        "Despliegue escalonado: 2 semanas en Modo Sombra (sin intervenir acceso) + 2 semanas en Modo Asistido con inspector SST.",
        "Mantenimiento ante deriva (drift): auditoría quincenal de etiquetas HITL (FP/FN) y reentrenamiento versionado controlado."
    ], NAVY)

    # --- SLIDE 15: CONCLUSIONES Y RUTA DE CIERRE ---
    s15 = prs.slides.add_slide(blank)
    _add_slide_header(s15, "14. Conclusiones, Limitaciones y Ruta hacia Fase Híbrida Fanalca", "Evidencia verificable alcanzada y pasos concretos para validación institucional", 15)
    _add_card(s15, 0.6, 1.45, 5.9, 5.25, "Conclusiones Principales", [
        "Se materializó un sistema modular, probado (13/13 tests, CI) y reproducible que articula los 3 objetivos específicos.",
        "Con datos reales públicos (992 imgs, 0 fugas), el baseline YOLO11n demostró en el escenario de torniquete (distancia corta) mAP@50=0.867, F1=0.859, cobertura=94.5%, trazabilidad=100% y 10.5 FPS en CPU.",
        "El análisis diferenciado de errores identificó que el 89.6% de los FN críticos provienen de personas lejanas a 416 px, ofreciendo una ruta cuantitativa clara de mejora.",
        "El prototipo visual (Streamlit + FastAPI) permite demostrar de inmediato detección, reglas, anonimización y validación humana."
    ], GREEN)
    _add_card(s15, 6.8, 1.45, 5.9, 5.25, "Limitaciones y Siguiente Iteración (Fase Fanalca)", [
        "Limitación actual: entrenamiento ejecutado solo con fuente pública (v1.0.0-public) y en CPU (12 épocas, 416 px); aún sin datos propios de Fanalca ni encuestas reales de personal.",
        "Paso 1: Enviar carta formal lista (Carta_Autorizacion_Fanalca_UAO.docx) y recolectar videos cortos en 1–2 accesos.",
        "Paso 2: Generar dataset híbrido v2.0.0-hybrid y entrenar yolo11s / yolo11m@800 en Google Colab GPU (cuaderno ya listo).",
        "Paso 3: Ejecutar sesión demostrativa de 30 min con SST/TI/Vigilancia/Operaciones para cerrar el Informe Operativo Anexo A."
    ], UAO_RED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pptx = OUT_DIR / "Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ==============================================================================
# 2. DOCUMENTO COMPLETO DE TRABAJO DE GRADO EN WORD (.docx)
# ==============================================================================
def _add_word_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = DocxPt(9.5)
    for i, r in enumerate(rows, start=1):
        for j, val in enumerate(r):
            cell = tbl.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = DocxPt(9.5)
    doc.add_paragraph()


def build_thesis_docx(sample_a: Path, sample_b: Path) -> Path:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = DocxPt(11)

    # --- PORTADA OFICIAL UAO (CORREGIDA) ---
    p_u = doc.add_paragraph()
    p_u.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_u = p_u.add_run("UNIVERSIDAD AUTÓNOMA DE OCCIDENTE\n")
    r_u.bold = True
    r_u.font.size = DocxPt(16)
    r_u.font.color.rgb = DocxRGB(200, 16, 46)

    p_f = doc.add_paragraph()
    p_f.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_f.add_run("FACULTAD DE INGENIERÍA Y CIENCIAS BÁSICAS\nPROGRAMA DE MAESTRÍA EN INTELIGENCIA ARTIFICIAL Y CIENCIA DE DATOS\n\n\n")

    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_t.add_run(
        "DESARROLLO DE UN SISTEMA BASADO EN VISIÓN POR COMPUTADOR MEDIANTE TÉCNICAS DE "
        "APRENDIZAJE PROFUNDO PARA LA DETECCIÓN DE ELEMENTOS DE PROTECCIÓN PERSONAL EN EL "
        "INGRESO A UNA PLANTA INDUSTRIAL\n\n\n"
    )
    r_t.bold = True
    r_t.font.size = DocxPt(15)

    p_a = doc.add_paragraph()
    p_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_a.add_run(
        "OMAR DAVID SÁNCHEZ JIMÉNEZ\n"
        "C.C. 1144060855 | Código estudiantil: [Diligenciar código UAO]\n"
        "omar_dav.sanchez@uao.edu.co\n\n"
        "Trabajo de grado para optar al título de Magíster en Inteligencia Artificial y Ciencia de Datos\n\n"
        "Director\n"
        "JESÚS ALFONSO LÓPEZ SOTELO\n"
        "jalopez@uao.edu.co\n\n\n"
        "SANTIAGO DE CALI\n2026"
    )
    doc.add_page_break()

    # --- RESUMEN ---
    doc.add_heading("RESUMEN", level=1)
    doc.add_paragraph(
        "Este trabajo de grado presenta el diseño, implementación y evaluación de un sistema modular "
        "de visión por computador basado en aprendizaje profundo para la detección automática de "
        "elementos de protección personal (EPP) en el ingreso a una planta industrial, como herramienta "
        "de apoyo preventivo para la gestión de Seguridad y Salud en el Trabajo (SST). La solución "
        "articula tres componentes alineados con los objetivos específicos: (1) construcción y gobierno "
        "de un dataset versionado conforme al esquema canónico de seis clases (persona, casco, chaleco, "
        "gafas, guantes y protección auditiva opcional), iniciando con una línea base pública real de "
        "992 imágenes únicas y 8.515 anotaciones (Ultralytics Construction-PPE, CC BY 4.0) auditada "
        "sin fuga de datos y preparada para fusión híbrida con capturas propias de planta; "
        "(2) implementación de un detector YOLO11n exportado a ONNX, calibrado asimétricamente en "
        "validación (mAP@0.50 = 0.7851) e integrado con un motor de reglas anatómico, estabilización "
        "temporal, anonimización facial por diseño, registro trazable en SQLite y un prototipo web "
        "interactivo (Streamlit y FastAPI) con validación humana; y (3) evaluación técnica en 147 "
        "imágenes de prueba no vistas (377 personas) mediante métricas globales, por clase, intervalos "
        "de confianza bootstrap al 95%, análisis diferenciado de falsos negativos críticos, latencia y "
        "robustez por escenario contextual. En el escenario representativo de ingreso por torniquete "
        "(distancia corta, 102 imágenes), el sistema alcanzó mAP@0.50 = 0.8673, F1 = 0.8590, cobertura "
        "de cumplimiento del 94.52%, factualidad visual de 0.8305, trazabilidad del 100.0% y latencia "
        "p95 de 123.5 ms en CPU (10.5 FPS sin GPU). Se entregan asimismo el instrumento de validación "
        "operativa (Anexo A), la matriz viva de riesgos éticos (Anexo B) y los lineamientos para una "
        "prueba piloto responsable."
    )
    doc.add_paragraph(
        "Palabras clave: Visión por computador; elementos de protección personal; detección de objetos; "
        "aprendizaje profundo; YOLO; seguridad industrial; trazabilidad; videoanalítica."
    )

    # --- CAPÍTULO 1 ---
    doc.add_heading("1. INTRODUCCIÓN, PROBLEMA, OBJETIVOS Y ALCANCE", level=1)
    doc.add_paragraph(
        "En plantas industriales con alta densidad operativa y múltiples puntos de acceso, la verificación "
        "manual del cumplimiento de EPP enfrenta limitaciones de oportunidad, cobertura, fatiga del "
        "inspector y trazabilidad. La pregunta de investigación abordada es: ¿cómo desarrollar un sistema "
        "de visión por computador basado en técnicas de aprendizaje profundo que permita detectar, registrar "
        "y evaluar incumplimientos en el uso de EPP durante el ingreso a una planta industrial, garantizando "
        "desempeño técnico, viabilidad operativa y criterios responsables de uso de datos visuales?"
    )
    doc.add_heading("1.1 Objetivo General y Objetivos Específicos", level=2)
    doc.add_paragraph(
        "Objetivo General: Desarrollar un sistema de visión por computador mediante técnicas de aprendizaje "
        "profundo para la detección automática de elementos de protección personal (EPP) en personas que "
        "ingresan a una planta industrial para el apoyo a la toma de decisiones en la gestión preventiva de "
        "seguridad laboral."
    )
    for oe in [
        "OE1: Construir un dataset para la detección de EPP con fuentes públicas y datos propios del ingreso a planta industrial.",
        "OE2: Implementar un modelo de visión por computador basado en aprendizaje profundo para la detección automática de EPP.",
        "OE3: Evaluar el desempeño técnico y la viabilidad operativa de un prototipo desplegado en condiciones representativas de ingreso a la planta industrial mediante métricas adecuadas.",
    ]:
        doc.add_paragraph(oe, style="List Bullet")

    doc.add_heading("1.2 Alcance y Exclusiones Responsables", level=2)
    doc.add_paragraph(
        "El proyecto tiene alcance de prueba de concepto (PoC) investigativa y de validación controlada. "
        "Excluye explícitamente el despliegue productivo definitivo, la integración automática con "
        "torniquetes sin validación humana, la identificación biométrica de personas, decisiones "
        "disciplinarias automatizadas y el almacenamiento indefinido de imágenes personales."
    )

    # --- CAPÍTULO 2 ---
    doc.add_heading("2. MARCO REFERENCIAL Y ESTADO DEL ARTE", level=1)
    doc.add_paragraph(
        "El proyecto toma como contexto regional la industria manufacturera del Valle del Cauca y la "
        "necesidad preventiva reportada en entornos como Fanalca. En el estado del arte internacional, "
        "arquitecturas de una etapa como SSD y la familia YOLO [4], [5], [7] han desplazado a detectores "
        "de dos etapas [2], [3] en monitoreo en tiempo real. Investigaciones previas han validado la "
        "detección de casco y chaleco en construcción e industria [8]–[16], evidenciando tres retos "
        "vigentes: generalización a contextos específicos, asociación espacial EPP-persona para evaluar "
        "cumplimiento individual y reducción de falsos negativos críticos bajo gobernanza de datos."
    )

    # --- CAPÍTULO 3 ---
    doc.add_heading("3. DISEÑO METODOLÓGICO Y ARQUITECTURA", level=1)
    doc.add_paragraph(
        "Se aplicó un enfoque de investigación aplicada con metodología mixta (cuantitativa en métricas "
        "técnicas y cualitativa/descriptiva en validación operativa Anexo A) en tres fases incrementales. "
        "La arquitectura modular implementada en el paquete Python `epp_vision` separa explícitamente: "
        "(1) captura y preprocesamiento, (2) detector profundo intercambiable (`UltralyticsYOLODetector`), "
        "(3) motor de reglas anatómico y tracker temporal IoU, (4) módulo de privacidad (`FaceAnonymizer` "
        "y purga de evidencias), (5) registro estructurado SQLite con trazabilidad 100%, y (6) tablero "
        "interactivo Streamlit y API FastAPI."
    )

    # --- CAPÍTULO 4: RESULTADOS OE1 ---
    doc.add_heading("4. CONSTRUCCIÓN Y GOBIERNO DEL DATASET DE EPP (RESULTADOS OE1)", level=1)
    doc.add_paragraph(
        "Se consolidó la versión base real `v1.0.0-public` a partir del dataset abierto Ultralytics "
        "Construction-PPE (licencia CC BY 4.0), armonizando sus 12 clases originales hacia la taxonomía "
        "canónica del Anexo C mediante `scripts/oe1_build_public_v1.py`. Las clases negativas externas "
        "(`no_helmet`, `no_vest`, `no_goggle`, `no_gloves`) fueron filtradas deliberadamente porque el "
        "incumplimiento se determina con trazabilidad en el motor de reglas por persona."
    )
    _add_word_table(
        doc,
        ["Clase Canónica (Anexo C)", "ID", "Instancias Totales", "Estado"],
        [
            ["persona", "0", "2.443", "Activa (sujeto base)"],
            ["casco", "1", "1.576", "Activa"],
            ["chaleco", "2", "1.816", "Activa"],
            ["gafas", "3", "751", "Activa (objeto pequeño)"],
            ["guantes", "4", "1.929", "Activa (objeto pequeño)"],
            ["proteccion_auditiva", "5", "0", "Opcional (pendiente datos planta)"],
        ],
    )
    doc.add_paragraph(
        "Controles verificados (Quality Gate = PASSED): 992 imágenes únicas, 8.515 cajas válidas, ratio "
        "de desbalance 3.25:1, particiones estratificadas `train = 697`, `val = 148`, `test = 147`, "
        "0 imágenes corruptas, 0 fugas por hash MD5 y 0 fugas por `group_id`. Huella criptográfica SHA-256 "
        "registrada en `data/manifests/dataset_v1.0.0-public.json`. [NOTA DE CONTINUIDAD: La incorporación "
        "de fotogramas propios anonimizados del ingreso a planta Fanalca generará la versión `v2.0.0-hybrid` "
        "una vez aprobada la solicitud en `Carta_Autorizacion_Fanalca_UAO.docx`.]"
    )

    # --- CAPÍTULO 5: RESULTADOS OE2 ---
    doc.add_heading("5. MODELO PROFUNDO Y PROTOTIPO FUNCIONAL (RESULTADOS OE2)", level=1)
    doc.add_paragraph(
        "Se entrenó el modelo baseline `EXP-20261201-171003-baseline_yolo11n` (YOLO11n, 2.59M parámetros, "
        "12 épocas, `imgsz=416`, `batch=16`, `AdamW lr0=0.0012`, semilla 42) sobre `v1.0.0-public`. "
        "En validación (148 imágenes) alcanzó `mAP@0.50 = 0.7851`, `mAP@0.50:0.95 = 0.5007`, "
        "`Precisión = 0.8907`, `Recall = 0.7133` y `F1 = 0.7922`, y se exportó exitosamente a ONNX "
        "(`best.onnx`, 10.0 MB). La calibración asimétrica sobre `val` determinó umbrales óptimos de "
        "`casco=0.35`, `chaleco=0.40`, `gafas=0.25` y `guantes=0.35` (`person_min_conf=0.30`)."
    )
    doc.add_paragraph(
        "A continuación se muestran dos evidencias reales producidas por el prototipo sobre imágenes no "
        "vistas del conjunto `test`, verificando el funcionamiento simultáneo de detección, motor de reglas "
        "y anonimización facial por diseño:"
    )
    p_im1 = doc.add_paragraph()
    p_im1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_im1.add_run().add_picture(str(sample_a), width=DocxInches(5.4))
    p_cap1 = doc.add_paragraph("Figura 2. Evidencia real anonimizada — Detección de incumplimiento crítico en ingreso por puerta (falta casco, chaleco y gafas).")
    p_cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_im2 = doc.add_paragraph()
    p_im2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_im2.add_run().add_picture(str(sample_b), width=DocxInches(5.4))
    p_cap2 = doc.add_paragraph("Figura 3. Evidencia real anonimizada — Asociación anatómica multi-persona diferenciando CUMPLE (verde) e INCUMPLIMIENTO (rojo).")
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # --- CAPÍTULO 6: RESULTADOS OE3 ---
    doc.add_heading("6. EVALUACIÓN TÉCNICA Y VIABILIDAD OPERATIVA (RESULTADOS OE3)", level=1)
    doc.add_heading("6.1 Desempeño Global y por Clase en Test No Visto (147 Imágenes)", level=2)
    _add_word_table(
        doc,
        ["Clase", "Soporte (GT)", "TP", "FP", "FN", "Precisión", "Recall", "F1-score", "AP@0.50"],
        [
            ["persona", "377", "298", "33", "79", "0.9003", "0.7905", "0.8418", "0.7849"],
            ["casco", "238", "162", "50", "76", "0.7642", "0.6807", "0.7200", "0.6664"],
            ["chaleco", "274", "215", "26", "59", "0.8921", "0.7847", "0.8350", "0.7789"],
            ["gafas", "112", "81", "33", "31", "0.7105", "0.7232", "0.7168", "0.6400"],
            ["guantes", "291", "176", "78", "115", "0.6929", "0.6048", "0.6459", "0.5495"],
            ["GLOBAL", "1.292", "932", "220", "360", "0.8090", "0.7214", "0.7627", "0.6839"],
        ],
    )
    doc.add_paragraph(
        "Intervalos de confianza Bootstrap al 95% (500 iteraciones): Factualidad visual / Precisión "
        "0.8090 [0.7825, 0.8340]; Recall global 0.7214 [0.6665, 0.7768]; F1 global 0.7627 [0.7238, 0.7982]. "
        "Trazabilidad en SQLite: 100.0%. Latencia en CPU (Intel Core Ultra 5 125U, sin GPU): media 95.73 ms, "
        "p50 92.84 ms, p95 123.52 ms (10.45 FPS), cumpliendo holgadamente la meta PoC (≤ 250 ms)."
    )

    for fig_name, caption in [
        ("metrics_by_class.png", "Figura 4. Desempeño técnico desagregado por clase visual (Anexo C)."),
        ("confusion_matrix.png", "Figura 5. Matriz de confusión de detección de EPP en test (IoU ≥ 0.50)."),
        ("error_criticality.png", "Figura 6. Clasificación diferenciada de errores por nivel de criticidad (Sección 5.2)."),
        ("scenario_robustness.png", "Figura 7. Robustez del sistema por escenario contextual (F1 vs. tasa de FN críticos)."),
    ]:
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(FIG_DIR / fig_name), width=DocxInches(5.5))
        p_c = doc.add_paragraph(caption)
        p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("6.2 Análisis de Errores Críticos y Robustez por Escenario", level=2)
    doc.add_paragraph(
        "El análisis diferenciado mostró que el 89.6% de los Falsos Negativos Críticos (103 de 115) "
        "corresponden a personas pequeñas/lejanas no detectadas en tomas abiertas a 416 px; entre las "
        "personas sí detectadas, la precisión de alerta de incumplimiento fue de 95.07% con solo 10 "
        "falsos positivos operativos. Al desagregar por escenario contextual, el resultado más relevante "
        "ocurre en condiciones representativas de un torniquete de acceso: en distancia corta (102 "
        "imágenes) el modelo alcanzó mAP@0.50 = 0.8673, F1 = 0.8590 y cobertura de cumplimiento del "
        "94.52%; en densidad baja (1–2 personas, 102 imágenes) logró mAP@0.50 = 0.8589 y cobertura del "
        "95.56%. En contraste, la distancia larga (mAP@0.50 = 0.2979) y la densidad alta ≥6 personas "
        "(cobertura = 42.19%) confirman la necesidad de cámaras frontales cercanas (2–5 m) y entrenamiento "
        "de mayor resolución (imgsz=640/800) en GPU."
    )

    doc.add_heading("6.3 Protocolo de Validación Operativa (Anexo A)", level=2)
    doc.add_paragraph(
        "El instrumento Likert de 6 dimensiones (Claridad de alertas, Utilidad operativa, Trazabilidad, "
        "Facilidad de uso, Confianza y Adopción potencial) quedó implementado directamente en la Pestaña 4 "
        "del tablero Streamlit junto con su módulo de análisis estadístico (media, mediana, IQR, Alfa de "
        "Cronbach y triangulación técnico-operativa). [PENDIENTE DE EJECUCIÓN EN CAMPO: Consolidar las "
        "respuestas de la sesión demostrativa con personal técnico de SST, TI, Vigilancia y Operaciones "
        "de Fanalca para insertar la Tabla de Triangulación definitiva.]"
    )

    # --- CAPÍTULO 7 ---
    doc.add_heading("7. GOBERNANZA, RIESGOS Y LINEAMIENTOS PARA PRUEBA PILOTO RESPONSABLE", level=1)
    doc.add_paragraph(
        "Se operacionalizaron los 6 riesgos del Anexo B en controles técnicos verificables: anonimización "
        "facial y purga a 15 días (Ley 1581 de 2012), bloqueo de datos visuales en .gitignore, calibración "
        "anti-FN críticos, estabilización temporal, validación humana obligatoria (`block_access_automatically=false`) "
        "y evaluación desagregada por escenario. Para evolucionar hacia un piloto controlado en planta se "
        "establecen compuertas Go/No-Go (cámara 1080p a 2–5 m, iluminación ≥300 lux, 2 semanas en modo "
        "sombra + 2 en modo asistido y auditoría quincenal de deriva con retroalimentación HITL)."
    )

    # --- CAPÍTULO 8 ---
    doc.add_heading("8. CONCLUSIONES Y TRABAJO FUTURO", level=1)
    doc.add_paragraph(
        "Se demostró técnica y metodológicamente la viabilidad de un sistema modular de visión por computador "
        "basado en aprendizaje profundo para apoyar la gestión preventiva de EPP en ingreso a planta. "
        "El prototipo completo (código probado, modelo entrenado YOLO11n/ONNX, reglas configurables, "
        "trazabilidad 100%, anonimización facial y tablero web) entrega evidencia reproducible y sienta las "
        "bases directas para incorporar datos propios de Fanalca (`v2.0.0-hybrid`), entrenar variantes de "
        "mayor resolución en GPU (`yolo11s`/`yolo11m@800`) y cerrar la triangulación operativa con usuarios."
    )

    doc.add_heading("REFERENCIAS", level=1)
    refs = [
        "[1] A. Krizhevsky, I. Sutskever y G. E. Hinton, 'ImageNet classification with deep convolutional neural networks,' NeurIPS, 2012.",
        "[2] R. Girshick, 'Fast R-CNN,' IEEE ICCV, 2015.",
        "[3] S. Ren et al., 'Faster R-CNN: Towards real-time object detection with region proposal networks,' NeurIPS, 2015.",
        "[4] W. Liu et al., 'SSD: Single shot multibox detector,' ECCV, 2016.",
        "[5] J. Redmon et al., 'You only look once: Unified, real-time object detection,' IEEE CVPR, 2016.",
        "[8] Q. Fang et al., 'Detecting non-hardhat-use by a deep learning method from far-field surveillance videos,' Automation in Construction, 2018.",
        "[9] N. D. Nath, A. H. Behzadan y S. G. Paal, 'Deep learning for site safety: Real-time detection of PPE,' Automation in Construction, 2020.",
        "[10] Z. Wang et al., 'Fast personal protective equipment detection for real construction sites,' Sensors, 2021.",
        "[11] J. H. Lo, C. H. Chien y Y. C. Lin, 'Real-time PPE compliance detection based on deep learning,' Sustainability, 2023.",
        "[12] A. Vukićević et al., 'Generic compliance of industrial PPE by using deep learning techniques,' Safety Science, 2022.",
        "[15] B. Tong et al., 'A deep learning-based algorithm for the detection of PPE worn on construction sites,' PLOS ONE, 2025.",
        "[16] A. Vukićević et al., 'Computer vision-based PPE compliance: A systematic review,' 2024.",
        "[17] Naciones Unidas, 'Objetivos de Desarrollo Sostenible,' Agenda 2030.",
        "[18] Ministerio del Trabajo de Colombia, 'Sistema de Gestión de Seguridad y Salud en el Trabajo (SG-SST)'.",
        "[21] Ultralytics, 'Construction-PPE Dataset (CC BY 4.0)' y 'YOLO11 Architecture Documentation,' 2024–2026.",
    ]
    for ref in refs:
        p_r = doc.add_paragraph(ref)
        p_r.paragraph_format.space_after = DocxPt(3)

    out_docx = OUT_DIR / "Documento_Trabajo_de_Grado_EPP_Vision_UAO.docx"
    doc.save(str(out_docx))
    return out_docx


# ==============================================================================
# 3. CARTA FORMAL DE AUTORIZACIÓN FANALCA EN WORD (.docx)
# ==============================================================================
def build_fanalca_letter_docx() -> Path:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = DocxPt(11)

    p_hdr = doc.add_paragraph()
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_hdr.add_run("Santiago de Cali, ____ de ____________ de 2026\n")

    doc.add_paragraph(
        "Señores\n"
        "Áreas de Seguridad y Salud en el Trabajo (SST), Tecnología de la Información y Operaciones\n"
        "Fanalca S.A. / Planta Industrial\n"
        "Santiago de Cali, Valle del Cauca"
    )

    p_as = doc.add_paragraph()
    r_as = p_as.add_run(
        "Asunto: Solicitud de autorización para recolección controlada de material visual y validación "
        "operativa académica — Proyecto de Grado Maestría en Inteligencia Artificial y Ciencia de Datos (UAO)"
    )
    r_as.bold = True

    doc.add_paragraph("Respetados(as) líderes:")
    doc.add_paragraph(
        "Por medio de la presente, Omar David Sánchez Jiménez, identificado con cédula de ciudadanía "
        "N.° 1144060855, estudiante de la Maestría en Inteligencia Artificial y Ciencia de Datos de la "
        "Universidad Autónoma de Occidente (UAO), bajo la dirección del profesor Jesús Alfonso López Sotelo "
        "(jalopez@uao.edu.co), solicito respetuosamente autorización para desarrollar la fase de validación "
        "contextual del proyecto de grado aprobado titulado: «Desarrollo de un sistema basado en visión por "
        "computador mediante técnicas de aprendizaje profundo para la detección de elementos de protección "
        "personal en el ingreso a una planta industrial»."
    )

    doc.add_heading("1. Alcance estrictamente académico (Prueba de Concepto)", level=2)
    for item in [
        "Caracterización técnica de 1 o 2 puntos de ingreso (iluminación, ubicación de cámara y EPP obligatorios).",
        "Captura controlada o acceso a fragmentos cortos de video representativos de ingreso a planta para complementar una línea base pública ya construida y validada (CC BY 4.0).",
        "Sesión demostrativa controlada (30–40 min) con personal de SST, TI, Vigilancia y Operaciones para aplicar una encuesta breve de percepción operativa (6 preguntas, escala 1 a 5).",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("2. Compromisos verificables de privacidad y gobierno de datos (Ley 1581 de 2012)", level=2)
    for item in [
        "Anonimización facial automática y eliminación de metadatos EXIF en todos los fotogramas procesados.",
        "Prohibición explícita de identificación biométrica y de uso disciplinario automatizado.",
        "Sin intervención ni bloqueo automático de torniquetes (sistema de apoyo preventivo con validación humana).",
        "Almacenamiento local cifrado (nunca subido a repositorios públicos) y eliminación segura al finalizar la sustentación.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("3. Entregables sin costo para la organización", level=2)
    doc.add_paragraph(
        "Al cierre del proyecto, la empresa recibirá el informe técnico de desempeño y robustez por escenario, "
        "el informe de viabilidad operativa y el documento de Lineamientos para una Prueba Piloto Responsable."
    )

    doc.add_paragraph("\nAgradezco de antemano su atención y quedo atento a coordinar una reunión breve.\n\nCordialmente,\n\n")
    p_sig = doc.add_paragraph(
        "________________________________________          ________________________________________\n"
        "Omar David Sánchez Jiménez                        Jesús Alfonso López Sotelo\n"
        "C.C. 1144060855 — Estudiante Maestría UAO         Director de Trabajo de Grado — UAO\n"
        "omar_dav.sanchez@uao.edu.co                       jalopez@uao.edu.co"
    )
    p_sig.paragraph_format.space_before = DocxPt(12)

    out_letter = OUT_DIR / "Carta_Autorizacion_Fanalca_UAO.docx"
    doc.save(str(out_letter))
    return out_letter


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_a, sample_b = generate_clean_visual_samples()
    pptx_path = build_pptx(sample_a, sample_b)
    thesis_path = build_thesis_docx(sample_a, sample_b)
    letter_path = build_fanalca_letter_docx()
    print(json.dumps({
        "sample_a": str(sample_a),
        "sample_b": str(sample_b),
        "presentation_pptx": str(pptx_path),
        "thesis_docx": str(thesis_path),
        "fanalca_letter_docx": str(letter_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
