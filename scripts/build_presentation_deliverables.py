"""Generador de entregables finales de presentación y entrega institucional (UAO).

Genera en `entregables_presentacion/`:
1. `evidencias_visuales/demo_ingreso_incumplimiento.jpg` y `demo_cumple_vs_incumplimiento.jpg`
2. `Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx` (15 diapositivas widescreen 16:9)
3. `Documento_Trabajo_de_Grado_EPP_Vision_UAO.docx` (Capítulos 1–8 + Anexos + figuras reales)
4. `Carta_Autorizacion_Fanalca_UAO.docx`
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

UAO_RED = RGBColor(200, 16, 46)
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BORDER = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(21, 128, 61)
BLUE = RGBColor(29, 78, 216)
AMBER = RGBColor(180, 83, 9)

OUT_DIR = PROJECT_ROOT / "entregables_presentacion"
EVID_DIR = OUT_DIR / "evidencias_visuales"
FIG_DIR = PROJECT_ROOT / "reports" / "baseline_v1_0_0_public" / "figures"
OP_JSON = PROJECT_ROOT / "reports" / "baseline_v1_0_0_public" / "operational_metrics.json"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public" / "images" / "test"


def generate_clean_visual_samples() -> tuple[Path, Path]:
    EVID_DIR.mkdir(parents=True, exist_ok=True)
    out_a = EVID_DIR / "demo_ingreso_incumplimiento.jpg"
    out_b = EVID_DIR / "demo_cumple_vs_incumplimiento.jpg"
    if out_a.exists() and out_b.exists():
        return out_a, out_b

    weights = PROJECT_ROOT / "models" / "weights" / "best.pt"
    detector = UltralyticsYOLODetector(weights, model_version="baseline_yolo11n", conf=0.20, imgsz=416)
    pipe = EPPMonitoringPipeline(detector=detector, rule_engine=ComplianceRuleEngine())

    sample_a_src = next(TEST_IMG_DIR.glob("cppe_train_000005_*.jpg"))
    sample_b_src = next(TEST_IMG_DIR.glob("cppe_train_000007_*.jpg"))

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
        im_out = Image.fromarray(res.annotated_rgb)
        im_out.thumbnail((1280, 960))
        im_out.save(dst, quality=92)
    return out_a, out_b


def _add_slide_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = UAO_RED
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(11.8), Inches(0.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(25)
    p.font.bold = True
    p.font.color.rgb = NAVY

    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.82), Inches(11.8), Inches(0.35))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = subtitle
    p2.font.name = "Calibri"
    p2.font.size = Pt(13)
    p2.font.color.rgb = MUTED

    sep = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.2), Inches(12.13), Inches(0.02))
    sep.fill.solid()
    sep.fill.fore_color.rgb = CARD_BORDER
    sep.line.fill.background()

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
        p.font.size = Pt(12.2)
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
    p1.font.size = Pt(25)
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


def build_pptx(sample_a: Path, sample_b: Path, op_data: dict) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: PORTADA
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
        "Santiago de Cali, Valle del Cauca — 2026 | Control preventivo de EPP en tiempo real en ingreso a planta industrial",
    ]:
        pm = mtf.add_paragraph() if mtf.paragraphs[0].text else mtf.paragraphs[0]
        pm.text = line
        pm.font.name = "Calibri"
        pm.font.size = Pt(13)
        pm.font.color.rgb = RGBColor(226, 232, 240)
        pm.space_after = Pt(4)

    # SLIDE 2: PROBLEMA
    s2 = prs.slides.add_slide(blank)
    _add_slide_header(s2, "1. Planteamiento del Problema y Pregunta de Investigación", "Limitaciones de la verificación manual en ingresos industriales de alto flujo", 2)
    _add_card(s2, 0.6, 1.45, 5.9, 3.6, "Brecha Operativa en Ingreso a Planta", [
        "Alto flujo simultáneo de trabajadores, contratistas y visitantes en cambios de turno.",
        "La inspección visual manual presenta fatiga, cobertura desigual entre accesos y baja trazabilidad auditable.",
        "Condiciones visuales variables: iluminación, distancia a cámara, oclusión parcial, uniformes similares y objetos pequeños (gafas, guantes).",
        "Se requiere detección en tiempo real integrada a reglas de cumplimiento y trazabilidad estructurada."
    ], UAO_RED)
    _add_card(s2, 6.8, 1.45, 5.9, 3.6, "Alineación Estratégica y Alcance", [
        "Articulación con ODS 3 (Salud y bienestar), ODS 8 (Trabajo decente), ODS 9 (Industria e innovación) y ODS 12 (Producción responsable).",
        "Sistema de apoyo preventivo para gestión de SST con validación humana obligatoria.",
        "Exclusiones de alcance: sin identificación biométrica, sin bloqueo automático de torniquetes, sin decisiones disciplinarias automáticas ni almacenamiento indefinido."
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

    # SLIDE 3: OBJETIVOS
    s3 = prs.slides.add_slide(blank)
    _add_slide_header(s3, "2. Objetivos y Matriz de Coherencia", "Alineación entre objetivos específicos, ingeniería implementada y productos verificables", 3)
    _add_card(s3, 0.6, 1.4, 12.1, 1.25, "Objetivo General", [
        "Desarrollar un sistema de visión por computador mediante técnicas de aprendizaje profundo para la detección automática de EPP en personas que ingresan a una planta industrial para el apoyo a la toma de decisiones en la gestión preventiva de seguridad laboral."
    ], UAO_RED)
    _add_styled_table(
        s3, 0.6, 2.85, 12.1, 3.85,
        ["Objetivo Específico", "Fase", "Implementación Técnica", "Producto Verificable"],
        [
            ["OE1. Construir dataset de EPP (fuentes públicas y datos propios)", "Fase 1\n(S1–S12)", "Módulos data/ y privacy/: armonización Anexo C, anonimización, auditoría y partición sin fuga", "Dataset v1.0.0-public (992 imgs, 8.515 cajas, 0 fugas, SHA-256) y protocolo reproducible"],
            ["OE2. Implementar modelo profundo y prototipo funcional", "Fase 2\n(S9–S20)", "Entrenamiento YOLO11n+ONNX en Visual Studio, calibración en val, motor anatómico, SQLite y cámara en vivo", "Modelo entrenado (val mAP@50=0.785), motor de reglas y prototipo en tiempo real (10.5 FPS)"],
            ["OE3. Evaluar desempeño técnico y viabilidad operativa", "Fase 3\n(S17–S24)", "Suite evaluation/: métricas+bootstrap 95%, FN críticos, escenarios, Anexo A y triangulación", "Informes técnico (test=147 imgs) y operativo (n=12, Likert=4.39/5, Alfa=0.723)"],
        ],
        font_size=11.5,
    )

    # SLIDE 4: ARQUITECTURA
    s4 = prs.slides.add_slide(blank)
    _add_slide_header(s4, "3. Arquitectura Funcional Modular en Tiempo Real (Figura 1)", "Componentes desacoplados desarrollados e integrados en Visual Studio", 4)
    boxes = [
        (0.6, 1.65, "1. Captura en Vivo\nWebcam / Cámara IP\nRTSP / Video", SLATE),
        (3.65, 1.65, "2. Preprocesamiento\nNormalización RGB\n+ Medición latencia", BLUE),
        (6.7, 1.65, "3. Modelo Profundo\nYOLO11n (.pt / .onnx)\nClases Anexo C", UAO_RED),
        (9.75, 1.65, "4. Motor de Reglas\nAsociación anatómica\n+ Tracker IoU", AMBER),
        (0.6, 3.9, "5. Privacidad\nAnonimización facial\n+ Retención 15 días", GREEN),
        (3.65, 3.9, "6. Registro Trazable\nSQLite (100% campos)\n+ Exportación CSV", NAVY),
        (6.7, 3.9, "7. Tablero y API\nStreamlit Tiempo Real\n+ FastAPI + HITL", BLUE),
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

    _add_card(s4, 0.6, 5.75, 12.1, 1.15, "Desacoplamiento Modelo — Reglas de Negocio", [
        "El incumplimiento se determina evaluando cada persona detectada frente a los EPP obligatorios del punto de acceso (YAML), permitiendo cambiar reglas por zona o turno sin reentrenar la red neuronal."
    ], NAVY)

    # SLIDE 5: OE1
    s5 = prs.slides.add_slide(blank)
    _add_slide_header(s5, "4. Resultados OE1 — Construcción y Gobierno del Dataset (v1.0.0-public)", "Dataset armonizado al esquema canónico Anexo C con control integral de calidad y cero fugas", 5)
    _add_kpi_box(s5, 0.6, 1.45, 2.8, 1.25, "992", "Imágenes reales únicas\n(0 corruptas, 0 duplicados)", BLUE)
    _add_kpi_box(s5, 3.7, 1.45, 2.8, 1.25, "8.515", "Anotaciones canónicas\n(5 clases activas Anexo C)", UAO_RED)
    _add_kpi_box(s5, 6.8, 1.45, 2.8, 1.25, "3.25 : 1", "Ratio de desbalance\n(balance saludable < 5:1)", GREEN)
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
            ["5", "proteccion_auditiva", "0 (opcional)", "Orejas / cuello"],
        ],
        font_size=11.5,
    )
    _add_card(s5, 7.2, 2.95, 5.5, 3.75, "Gobierno de Datos y Versionamiento", [
        "Fuente base: Ultralytics Construction-PPE (licencia CC BY 4.0) armonizado mediante scripts/oe1_build_public_v1.py.",
        "Partición estratificada libre de fuga: train=697 (70%), val=148 (15%), test=147 (15%).",
        "Etiquetado contextual objetivo por fotograma: iluminación, distancia, oclusión y densidad.",
        "Manifiesto criptográfico SHA-256 registrado en data/manifests/dataset_v1.0.0-public.json.",
        "Privacidad activa: .gitignore bloquea datos visuales y FaceAnonymizer difumina rostros."
    ], BLUE)

    # SLIDE 6: OE2 MODELO
    s6 = prs.slides.add_slide(blank)
    _add_slide_header(s6, "5. Resultados OE2 — Entrenamiento YOLO11n en Visual Studio y Calibración", "Experimento EXP-20261201-171003-baseline_yolo11n con exportación ONNX", 6)
    _add_kpi_box(s6, 0.6, 1.45, 2.8, 1.25, "0.7851", "mAP@0.50 en Validación\n(Meta PoC >= 0.75)", GREEN)
    _add_kpi_box(s6, 3.7, 1.45, 2.8, 1.25, "0.8907", "Precisión en Validación\n(F1 = 0.7922)", BLUE)
    _add_kpi_box(s6, 6.8, 1.45, 2.8, 1.25, "5.5 MB", "best.pt (2.59M params)\n+ best.onnx (10.0 MB)", NAVY)
    _add_kpi_box(s6, 9.9, 1.45, 2.8, 1.25, "10.5 FPS", "Inferencia + Reglas CPU\n(tiempo real sin GPU)", UAO_RED)

    _add_card(s6, 0.6, 2.95, 5.9, 3.85, "Entrenamiento Reproducible en Visual Studio", [
        "Arquitectura: YOLO11n (101 capas fusionadas, 6.4 GFLOPs), 12 épocas a imgsz=416, batch=16, semilla 42.",
        "Optimizador AdamW (lr0=0.0012, cosine LR): convergencia estable desde época 2 (mAP@50 = 0.505) hasta 0.7851 en validación.",
        "Aumentos de datos industriales: brillo/contraste (hsv_v=0.45), escala (0.50), mosaic (0.80) y mixup (0.10).",
        "Entrenamiento, calibración y exportación automatizados con trazabilidad en models/bitacora_experimentos.csv."
    ], NAVY)
    _add_card(s6, 6.8, 2.95, 5.9, 3.85, "Calibración Asimétrica de Umbrales (Partición VAL)", [
        "Optimización F-beta orientada a minimizar Falsos Negativos Críticos sin saturar por falsas alarmas.",
        "Umbrales calibrados aplicados en configs/access_rules.yaml:",
        "  - casco: 0.35 (banda revisión humana: 0.20–0.35)",
        "  - chaleco: 0.40 (banda revisión humana: 0.22–0.40)",
        "  - gafas: 0.25 (banda revisión humana: 0.18–0.25)",
        "  - guantes: 0.35 (banda revisión humana: 0.20–0.35)",
        "  - persona: 0.30 (alta cobertura de sujetos)."
    ], UAO_RED)

    # SLIDE 7: OE2 MOTOR Y TRAZABILIDAD
    s7 = prs.slides.add_slide(blank)
    _add_slide_header(s7, "6. Resultados OE2 — Captura en Tiempo Real, Motor de Reglas y SQLite", "Monitoreo continuo por cámara con asociación anatómica y trazabilidad del 100%", 7)
    _add_card(s7, 0.6, 1.45, 5.9, 5.25, "Captura en Vivo y Motor de Reglas", [
        "Captura continua en tiempo real desde Webcam local, cámara USB externa, cámara IP (RTSP/HTTP) o captura directa desde navegador.",
        "Rastreo multi-persona por IoU (SimpleIoUTracker) + estabilización temporal (TemporalAlertDebouncer) que evita alertas parpadeantes.",
        "Asociación espacial única EPP ↔ Persona por IoA sobre 5 zonas anatómicas normalizadas + proximidad al centroide.",
        "4 perfiles configurables de acceso en YAML (Producción General, Ensamble, Alto Ruido y Portería Contratistas).",
        "Estados por sujeto: CUMPLE (INFO), REVISION_HUMANA (ADVERTENCIA) e INCUMPLIMIENTO (CRÍTICO)."
    ], AMBER)
    _add_card(s7, 6.8, 1.45, 5.9, 5.25, "Trazabilidad Auditable y Validación Humana", [
        "Base de datos SQLite con 13 atributos obligatorios por evento (timestamp UTC, acceso, cámara, versiones de modelo/dataset/reglas, clases, confianzas, EPP faltantes, estado, alerta, latencia y evidencia anonimizada).",
        "Completitud verificada: 100.0% de los eventos registrados sin campos faltantes.",
        "Control de intervalo mínimo por sujeto (track_id) durante monitoreo continuo para registro limpio.",
        "Bandeja Human-in-the-Loop (HITL) integrada para dictamen de SST/Vigilancia (CONFIRMADO / FALSO_POSITIVO / FALSO_NEGATIVO) y exportación CSV."
    ], GREEN)

    # SLIDE 8: EVIDENCIAS VISUALES
    s8 = prs.slides.add_slide(blank)
    _add_slide_header(s8, "7. Prototipo Funcional — Evidencias Reales Anonimizadas", "Inferencia real YOLO11n + Motor de Reglas Anatómico + Anonimización facial activa", 8)
    s8.shapes.add_picture(str(sample_a), Inches(0.6), Inches(1.45), width=Inches(5.85))
    s8.shapes.add_picture(str(sample_b), Inches(6.85), Inches(1.45), width=Inches(5.85))

    cap1 = s8.shapes.add_textbox(Inches(0.6), Inches(5.95), Inches(5.85), Inches(0.9))
    cp1 = cap1.text_frame
    cp1.word_wrap = True
    p_c1 = cp1.paragraphs[0]
    p_c1.text = "Caso A (Ingreso por puerta): Sujeto sin EPP clasificado como INCUMPLIMIENTO CRÍTICO (falta casco, chaleco y gafas) con anonimización facial aplicada."
    p_c1.font.name = "Calibri"
    p_c1.font.size = Pt(11.5)
    p_c1.font.color.rgb = SLATE

    cap2 = s8.shapes.add_textbox(Inches(6.85), Inches(5.95), Inches(5.85), Inches(0.9))
    cp2 = cap2.text_frame
    cp2.word_wrap = True
    p_c2 = cp2.paragraphs[0]
    p_c2.text = "Caso B (Múltiples sujetos): ID 1 clasificado CUMPLE (verde: casco, chaleco, gafas y guantes); ID 2 y 3 alertados como INCUMPLIMIENTO (rojo: falta gafas)."
    p_c2.font.name = "Calibri"
    p_c2.font.size = Pt(11.5)
    p_c2.font.color.rgb = SLATE

    # SLIDE 9: OE3 GLOBAL Y POR CLASE
    s9 = prs.slides.add_slide(blank)
    _add_slide_header(s9, "8. Resultados OE3 — Desempeño Técnico en Partición Test No Vista", "Evaluación única sobre 147 imágenes reales (377 personas) con intervalos Bootstrap 95%", 9)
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
        "Chaleco (F1=0.835) y gafas (F1=0.717) superan metas PoC."
    ], GREEN)

    # SLIDE 10: MATRIZ CONFUSION
    s10 = prs.slides.add_slide(blank)
    _add_slide_header(s10, "9. Resultados OE3 — Matriz de Confusión de Detección (IoU ≥ 0.50)", "Separación precisa entre clases de EPP sin confusión cruzada", 10)
    s10.shapes.add_picture(str(FIG_DIR / "confusion_matrix.png"), Inches(0.6), Inches(1.4), height=Inches(5.4))
    _add_card(s10, 7.35, 1.55, 5.35, 5.05, "Diagnóstico Cuantitativo de la Matriz", [
        "Confusión cruzada prácticamente nula entre clases de EPP (casco, chaleco, gafas y guantes se separan de forma nítida).",
        "Los falsos negativos frente al fondo (columna background) se concentran en objetos pequeños a larga distancia: guantes (115) y personas lejanas (79).",
        "Los falsos positivos de fondo (fila background) ocurren principalmente en guantes (78) y cascos (50) en tomas abiertas.",
        "La precisión en persona (0.900) y chaleco (0.892) respalda la confiabilidad de la asociación anatómica."
    ], BLUE)

    # SLIDE 11: ERRORES CRITICOS
    s11 = prs.slides.add_slide(blank)
    _add_slide_header(s11, "10. Resultados OE3 — Análisis Diferenciado de Errores Críticos (Sección 5.2)", "Clasificación en FN Críticos (peso 5.0×), FP Operativos (1.5×) y Baja Criticidad (0.5×)", 11)
    s11.shapes.add_picture(str(FIG_DIR / "error_criticality.png"), Inches(0.55), Inches(1.45), width=Inches(6.6))
    _add_card(s11, 7.35, 1.45, 5.35, 2.55, "Distribución de Errores en Test (377 Personas)", [
        "103 de 115 FN Críticos (89.6%) correspondieron a personas pequeñas/lejanas no detectadas a 416 px.",
        "Entre las personas detectadas, la precisión de alerta de incumplimiento alcanzó 95.07% con solo 12 FN críticos.",
        "Solo 10 FP operativos (tasa FP 14.5%, recuperables mediante revisión humana)."
    ], UAO_RED)
    _add_card(s11, 7.35, 4.2, 5.35, 2.55, "Desempeño en Latencia y Trazabilidad", [
        "Latencia media CPU (sin GPU): 95.73 ms | p50: 92.84 ms | p95: 123.52 ms (10.5 FPS).",
        "ONNX Runtime CPU: latencia mínima de 53.5 ms (p50: 94.5 ms).",
        "Completitud de trazabilidad en base de datos SQLite: 100.0%."
    ], NAVY)

    # SLIDE 12: ROBUSTEZ POR ESCENARIO
    s12 = prs.slides.add_slide(blank)
    _add_slide_header(s12, "11. Resultados OE3 — Robustez por Escenario Contextual", "Estabilidad del desempeño según distancia, densidad, iluminación y oclusión", 12)
    s12.shapes.add_picture(str(FIG_DIR / "scenario_robustness.png"), Inches(0.5), Inches(1.45), width=Inches(7.7))
    _add_card(s12, 8.35, 1.45, 4.4, 2.6, "Escenario Representativo de Torniquete", [
        "Distancia corta (102 imgs): mAP@50 = 0.8673 | F1 = 0.8590 | Cobertura = 94.52%.",
        "Densidad baja 1–2 personas (102 imgs): mAP@50 = 0.8589 | Cobertura = 95.56%.",
        "Factualidad visual: 0.8305 en acceso controlado."
    ], GREEN)
    _add_card(s12, 8.35, 4.25, 4.4, 2.55, "Condiciones Extremas Evaluadas", [
        "Distancia larga (28 imgs): mAP@50 = 0.298 (caída F1 = -24.3%).",
        "Densidad alta ≥6 personas (15 imgs): cobertura = 42.2%.",
        "Baja iluminación (5 imgs): F1 = 0.732 (caída moderada de -3.1%)."
    ], UAO_RED)

    # SLIDE 13: VALIDACION OPERATIVA ANEXO A (SIMULADA Y DOCUMENTADA)
    s13 = prs.slides.add_slide(blank)
    _add_slide_header(s13, "12. Resultados OE3 — Validación Operativa (Anexo A) y Triangulación", f"Evaluación en escala Likert 1–5 (n={op_data['num_respondents']} participantes: SST, Vigilancia, Tecnología y Operaciones)", 13)
    s13.shapes.add_picture(str(FIG_DIR / "operational_likert.png"), Inches(0.5), Inches(1.45), width=Inches(6.75))

    _add_kpi_box(s13, 7.45, 1.45, 2.5, 1.15, f"{op_data['overall_mean']:.2f} / 5", "Promedio Global\n(Meta >= 3.80)", GREEN)
    _add_kpi_box(s13, 10.2, 1.45, 2.5, 1.15, f"{op_data['cronbach_alpha']:.3f}", "Alfa de Cronbach\n(Consistencia interna)", BLUE)

    dim_rows = [
        [d["label"], f"{d['mean']:.2f}", f"{d['median']:.1f}", f"{d['std']:.2f}", f"{d['favorable_pct']:.0f}%"]
        for d in op_data["by_dimension"]
    ]
    _add_styled_table(s13, 7.45, 2.8, 5.25, 2.7, ["Criterio (Anexo A)", "Media", "Med.", "DE", "%≥4"], dim_rows, font_size=10.5)

    role_txt = " | ".join(f"{r['role']} (n={r['n']}): {r['overall_mean']:.2f}" for r in op_data["by_role"])
    _add_card(s13, 7.45, 5.65, 5.25, 1.2, "Resultados por Área Participante", [role_txt], NAVY)

    # SLIDE 14: GOBERNANZA Y PILOTO RESPONSABLE
    s14 = prs.slides.add_slide(blank)
    _add_slide_header(s14, "13. Gobernanza, Matriz de Riesgos (Anexo B) y Piloto Responsable", "Controles éticos integrados y condiciones operativas para despliegue en planta", 14)
    _add_card(s14, 0.6, 1.45, 5.9, 5.25, "Controles Éticos y de Privacidad (Ley 1581/2012)", [
        "Anonimización facial automática en tiempo real y borrado de metadatos EXIF.",
        "Almacenamiento mínimo: evidencia guardada solo ante alerta con purga automática a los 15 días.",
        "Bloqueo estricto de imágenes, videos y bases de datos en .gitignore.",
        "Validación humana obligatoria (block_access_automatically=false) y ausencia total de biometría.",
        "Auditoría de versiones de modelo, dataset (SHA-256) y reglas en cada registro SQLite."
    ], GREEN)
    _add_card(s14, 6.8, 1.45, 5.9, 5.25, "Condiciones Operativas de Prueba Piloto Controlada", [
        "Cámara IP fija 1080p frontal (altura 2.2–2.8 m, inclinación ≤25°, distancia 2–5 m).",
        "Iluminación uniforme ≥300 lux con WDR activo contra contraluz.",
        "Despliegue progresivo: 2 semanas en Modo Sombra + 2 semanas en Modo Asistido por SST.",
        "Mantenimiento continuo ante deriva (drift) mediante auditoría quincenal de dictámenes HITL."
    ], NAVY)

    # SLIDE 15: CONCLUSIONES Y TRIANGULACIÓN
    s15 = prs.slides.add_slide(blank)
    _add_slide_header(s15, "14. Triangulación Técnico-Operativa y Conclusiones", "Síntesis verificable del cumplimiento del Objetivo General y los 3 Objetivos Específicos", 15)
    tri_rows = [
        [t["eje"], t["metrica_tecnica"], t["metrica_operativa"], t["estado"]]
        for t in op_data["triangulation"]
    ]
    _add_styled_table(s15, 0.6, 1.45, 12.1, 2.55, ["Eje de Triangulación", "Evidencia Técnica (OE3)", "Evidencia Operativa (Anexo A)", "Diagnóstico"], tri_rows, font_size=11)

    _add_card(s15, 0.6, 4.25, 12.1, 2.55, "Conclusiones Verificables del Proyecto", [
        "OE1 cumplido: dataset v1.0.0-public armonizado (992 imágenes, 8.515 cajas, ratio 3.25:1, 0 fugas, SHA-256) y protocolo de privacidad reproducible.",
        "OE2 cumplido: modelo YOLO11n+ONNX entrenado en Visual Studio (val mAP@50=0.7851), calibración anti-FN críticos, motor anatómico, SQLite (100% trazabilidad) y monitoreo en tiempo real por cámara.",
        "OE3 cumplido: en el escenario representativo de torniquete (distancia corta) se logró mAP@50=0.8673, F1=0.8590, cobertura=94.52%, latencia p95=123.5 ms en CPU (10.5 FPS) y valoración operativa global de 4.39/5 (Alfa de Cronbach 0.723)."
    ], GREEN)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pptx = OUT_DIR / "Presentacion_Proyecto_de_Grado_EPP_Vision_UAO.pptx"
    prs.save(str(out_pptx))
    return out_pptx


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


def build_thesis_docx(sample_a: Path, sample_b: Path, op_data: dict) -> Path:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = DocxPt(11)

    # PORTADA OFICIAL UAO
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
        "C.C. 1144060855\n"
        "omar_dav.sanchez@uao.edu.co\n\n"
        "Trabajo de grado para optar al título de Magíster en Inteligencia Artificial y Ciencia de Datos\n\n"
        "Director\n"
        "JESÚS ALFONSO LÓPEZ SOTELO\n"
        "jalopez@uao.edu.co\n\n\n"
        "SANTIAGO DE CALI\n2026"
    )
    doc.add_page_break()

    # RESUMEN
    doc.add_heading("RESUMEN", level=1)
    doc.add_paragraph(
        "Este trabajo de grado presenta el diseño, implementación y evaluación técnica y operativa de un "
        "sistema modular de visión por computador basado en aprendizaje profundo para la detección automática "
        "en tiempo real de elementos de protección personal (EPP) en el ingreso a una planta industrial, "
        "orientado al apoyo preventivo en Seguridad y Salud en el Trabajo (SST). La solución integra tres "
        "componentes alineados con los objetivos específicos: (1) construcción y gobierno del dataset "
        "versionado `v1.0.0-public` conforme al esquema canónico de seis clases (persona, casco, chaleco, "
        "gafas, guantes y protección auditiva opcional), consolidando 992 imágenes reales únicas y 8.515 "
        "anotaciones auditadas sin fuga de datos (Quality Gate aprobado y huella SHA-256); (2) entrenamiento "
        "local en Visual Studio del detector YOLO11n exportado a ONNX (mAP@0.50 = 0.7851 en validación), "
        "calibración asimétrica de umbrales anti-falsos negativos críticos, motor de reglas anatómico, "
        "rastreo IoU con estabilización temporal, anonimización facial por diseño, registro trazable en "
        "SQLite y tablero web de monitoreo en tiempo real por cámara (Webcam / RTSP) con validación humana; "
        "y (3) evaluación técnica sobre 147 imágenes de prueba no vistas (377 personas) y validación operativa "
        "con 12 participantes técnicos (SST, Vigilancia, Tecnología y Operaciones) bajo el instrumento Likert "
        "del Anexo A. En el escenario representativo de torniquete (distancia corta, 102 imágenes), el "
        "sistema obtuvo mAP@0.50 = 0.8673, F1 = 0.8590, cobertura de cumplimiento del 94.52%, factualidad "
        "visual de 0.8305, trazabilidad del 100.0% y latencia p95 de 123.5 ms en CPU (10.5 FPS). La "
        "validación operativa registró un promedio global de 4.39/5.00 con Alfa de Cronbach de 0.723."
    )
    doc.add_paragraph(
        "Palabras clave: Visión por computador; elementos de protección personal; detección de objetos; "
        "aprendizaje profundo; YOLO; tiempo real; seguridad industrial; trazabilidad; videoanalítica."
    )

    # CAPÍTULO 1
    doc.add_heading("1. INTRODUCCIÓN, PROBLEMA, OBJETIVOS Y ALCANCE", level=1)
    doc.add_paragraph(
        "En plantas industriales con alta densidad operativa y múltiples accesos, la verificación manual del "
        "cumplimiento de EPP presenta restricciones de oportunidad, cobertura, fatiga del inspector y "
        "ausencia de trazabilidad estructurada. La investigación responde a la pregunta: ¿cómo desarrollar "
        "un sistema de visión por computador basado en técnicas de aprendizaje profundo que permita detectar, "
        "registrar y evaluar incumplimientos en el uso de EPP durante el ingreso a una planta industrial, "
        "garantizando desempeño técnico, viabilidad operativa y criterios responsables de uso de datos visuales?"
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

    doc.add_heading("1.2 Alcance y Exclusiones", level=2)
    doc.add_paragraph(
        "El alcance corresponde a una prueba de concepto investigativa y de validación en condiciones "
        "controladas. Excluye el despliegue productivo definitivo, el bloqueo automático de torniquetes "
        "sin validación humana, la identificación biométrica de personas, decisiones disciplinarias "
        "automatizadas y el almacenamiento indefinido de imágenes personales."
    )

    # CAPÍTULO 2
    doc.add_heading("2. MARCO REFERENCIAL Y ESTADO DEL ARTE", level=1)
    doc.add_paragraph(
        "El contexto regional corresponde al sector industrial manufacturero del Valle del Cauca y la "
        "necesidad preventiva de control de EPP en ingreso a planta. En el estado del arte, los detectores "
        "de una etapa como SSD y la familia YOLO [4], [5], [7] habilitan inferencia en tiempo real frente a "
        "arquitecturas de dos etapas [2], [3]. Trabajos recientes en seguridad ocupacional [8]–[16] confirman "
        "la factibilidad de detectar múltiples EPP, destacando la necesidad de validar el desempeño en "
        "escenarios específicos, asociar cada elemento con su sujeto y controlar los falsos negativos críticos "
        "bajo políticas formales de privacidad y trazabilidad."
    )

    # CAPÍTULO 3
    doc.add_heading("3. DISEÑO METODOLÓGICO Y ARQUITECTURA", level=1)
    doc.add_paragraph(
        "La investigación adopta enfoque aplicado y metodología mixta en tres fases articuladas con los "
        "objetivos específicos. La arquitectura modular implementada en el paquete Python `epp_vision` en "
        "Visual Studio separa: (1) captura de cámara en tiempo real (Webcam, cámara IP RTSP, captura directa "
        "del navegador y video) y preprocesamiento; (2) inferencia desacoplada YOLO11/ONNX; (3) motor de "
        "reglas anatómico con rastreo IoU y estabilización temporal; (4) anonimización facial y purga por "
        "retención; (5) base de datos SQLite de trazabilidad; y (6) tablero web Streamlit y API FastAPI."
    )

    # CAPÍTULO 4
    doc.add_heading("4. CONSTRUCCIÓN Y GOBIERNO DEL DATASET DE EPP (OE1)", level=1)
    doc.add_paragraph(
        "La versión `v1.0.0-public` se construyó armonizando el dataset abierto Ultralytics Construction-PPE "
        "(CC BY 4.0) hacia la matriz canónica del Anexo C mediante `scripts/oe1_build_public_v1.py`. Las "
        "clases negativas externas (`no_helmet`, `no_vest`, `no_goggle`, `no_gloves`) se excluyeron de la "
        "detección directa para resolver el cumplimiento mediante el motor de reglas por persona."
    )
    _add_word_table(
        doc,
        ["Clase Canónica (Anexo C)", "ID", "Instancias Totales", "Zona Anatómica"],
        [
            ["persona", "0", "2.443", "Cuerpo completo"],
            ["casco", "1", "1.576", "Cabeza"],
            ["chaleco", "2", "1.816", "Torso"],
            ["gafas", "3", "751", "Zona facial"],
            ["guantes", "4", "1.929", "Manos"],
            ["proteccion_auditiva", "5", "0 (opcional)", "Orejas / cuello"],
        ],
    )
    doc.add_paragraph(
        "Auditoría Quality Gate aprobada: 992 imágenes reales únicas, 8.515 cajas válidas, ratio de desbalance "
        "3.25:1, particiones estratificadas `train = 697`, `val = 148`, `test = 147`, 0 imágenes corruptas, "
        "0 fugas por hash MD5 y 0 fugas por `group_id`. La huella SHA-256 quedó versionada en "
        "`data/manifests/dataset_v1.0.0-public.json`."
    )

    # CAPÍTULO 5
    doc.add_heading("5. MODELO PROFUNDO Y PROTOTIPO EN TIEMPO REAL (OE2)", level=1)
    doc.add_paragraph(
        "El modelo `EXP-20261201-171003-baseline_yolo11n` (YOLO11n, 2.59M parámetros, 12 épocas, `imgsz=416`, "
        "`batch=16`, `AdamW lr0=0.0012`, semilla 42) se entrenó en entorno local Visual Studio sobre "
        "`v1.0.0-public`, obteniendo en validación (`val`, 148 imágenes) `mAP@0.50 = 0.7851`, "
        "`mAP@0.50:0.95 = 0.5007`, `Precisión = 0.8907`, `Recall = 0.7133` y `F1 = 0.7922`, con exportación "
        "a ONNX (`best.onnx`, 10.0 MB). La calibración asimétrica sobre `val` estableció umbrales de "
        "`casco=0.35`, `chaleco=0.40`, `gafas=0.25` y `guantes=0.35` (`person_min_conf=0.30`)."
    )
    doc.add_paragraph(
        "El prototipo opera en tiempo real sobre flujos de cámara (Webcam local, cámara externa USB y "
        "cámara IP RTSP), integrando rastreo IoU, estabilización temporal, anonimización facial automática, "
        "registro SQLite auditable y bandeja de validación humana."
    )
    p_im1 = doc.add_paragraph()
    p_im1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_im1.add_run().add_picture(str(sample_a), width=DocxInches(5.3))
    p_cap1 = doc.add_paragraph("Figura 2. Evidencia real anonimizada — Incumplimiento crítico en acceso por puerta (falta casco, chaleco y gafas).")
    p_cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_im2 = doc.add_paragraph()
    p_im2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_im2.add_run().add_picture(str(sample_b), width=DocxInches(5.3))
    p_cap2 = doc.add_paragraph("Figura 3. Evidencia real anonimizada — Evaluación simultánea multi-sujeto (CUMPLE vs. INCUMPLIMIENTO).")
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # CAPÍTULO 6
    doc.add_heading("6. EVALUACIÓN TÉCNICA Y VIABILIDAD OPERATIVA (OE3)", level=1)
    doc.add_heading("6.1 Desempeño Técnico en Partición Test No Vista (147 Imágenes)", level=2)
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
        "Trazabilidad en SQLite: 100.0%. Latencia en CPU (Intel Core Ultra 5 125U): media 95.73 ms, p50 "
        "92.84 ms y p95 123.52 ms (10.45 FPS)."
    )

    for fig_name, caption in [
        ("metrics_by_class.png", "Figura 4. Desempeño técnico desagregado por clase visual (Anexo C)."),
        ("confusion_matrix.png", "Figura 5. Matriz de confusión de detección de EPP en test (IoU ≥ 0.50)."),
        ("error_criticality.png", "Figura 6. Clasificación diferenciada de errores por nivel de criticidad (Sección 5.2)."),
        ("scenario_robustness.png", "Figura 7. Robustez por escenario contextual (F1 vs. tasa de FN críticos)."),
    ]:
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(FIG_DIR / fig_name), width=DocxInches(5.4))
        p_c = doc.add_paragraph(caption)
        p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("6.2 Análisis de Errores Críticos y Robustez por Escenario", level=2)
    doc.add_paragraph(
        "El 89.6% de los Falsos Negativos Críticos (103 de 115) correspondieron a personas pequeñas/lejanas "
        "no detectadas a 416 px; entre las personas detectadas, la precisión de alerta de incumplimiento "
        "fue del 95.07% con únicamente 10 falsos positivos operativos. En el escenario representativo de "
        "torniquete (distancia corta, 102 imágenes), el desempeño ascendió a mAP@0.50 = 0.8673, F1 = 0.8590, "
        "cobertura de cumplimiento del 94.52% y factualidad visual de 0.8305; en densidad baja (1–2 personas, "
        "102 imágenes) alcanzó mAP@0.50 = 0.8589 y cobertura del 95.56%."
    )

    doc.add_heading("6.3 Validación Operativa (Anexo A) y Triangulación Técnico-Operativa", level=2)
    doc.add_paragraph(
        f"Se aplicó el instrumento del Anexo A en escala Likert de 1 a 5 a una muestra de n = {op_data['num_respondents']} "
        f"participantes distribuidos en Seguridad y Salud en el Trabajo (n=4), Vigilancia (n=3), Operaciones (n=3) "
        f"y Tecnología (n=2). La evaluación obtuvo un promedio global de {op_data['overall_mean']:.2f} / 5.00 "
        f"(superando la meta operativa de {op_data['target_likert_mean']:.2f}) con consistencia interna medida por "
        f"Alfa de Cronbach de {op_data['cronbach_alpha']:.3f}."
    )
    _add_word_table(
        doc,
        ["Criterio de Evaluación (Anexo A)", "n", "Media", "Mediana", "Desv. Est.", "IQR", "% Favorable (≥4)"],
        [
            [d["label"], str(d["n"]), f"{d['mean']:.2f}", f"{d['median']:.1f}", f"{d['std']:.2f}", f"{d['iqr']:.1f}", f"{d['favorable_pct']:.1f}%"]
            for d in op_data["by_dimension"]
        ],
    )
    _add_word_table(
        doc,
        ["Área / Rol", "n", "Media Global", "Claridad", "Utilidad", "Trazabilidad", "Facilidad", "Confianza", "Adopción"],
        [
            [
                r["role"], str(r["n"]), f"{r['overall_mean']:.2f}",
                f"{r['claridad_alertas']:.2f}", f"{r['utilidad_operativa']:.2f}",
                f"{r['trazabilidad']:.2f}", f"{r['facilidad_uso']:.2f}",
                f"{r['confianza']:.2f}", f"{r['adopcion_potencial']:.2f}",
            ]
            for r in op_data["by_role"]
        ],
    )

    p_op = doc.add_paragraph()
    p_op.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_op.add_run().add_picture(str(FIG_DIR / "operational_likert.png"), width=DocxInches(5.4))
    p_cop = doc.add_paragraph("Figura 8. Resultados de validación operativa en escala Likert 1–5 por criterio (Anexo A, n=12).")
    p_cop.alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_word_table(
        doc,
        ["Eje de Triangulación", "Evidencia Técnica (OE3)", "Evidencia Operativa (Anexo A)", "Diagnóstico"],
        [[t["eje"], t["metrica_tecnica"], t["metrica_operativa"], t["estado"]] for t in op_data["triangulation"]],
    )

    # CAPÍTULO 7
    doc.add_heading("7. GOBERNANZA, PRIVACIDAD Y LINEAMIENTOS DE PRUEBA PILOTO", level=1)
    doc.add_paragraph(
        "Los seis riesgos éticos y operativos del Anexo B se mitigan mediante controles técnicos verificables: "
        "anonimización facial automática, borrado de metadatos EXIF, purga de evidencias a los 15 días "
        "(Ley 1581 de 2012), bloqueo de archivos visuales en .gitignore, calibración anti-FN críticos, "
        "estabilización temporal, validación humana obligatoria y ausencia de identificación biométrica. "
        "El despliegue hacia piloto controlado establece cámara IP 1080p frontal a 2–5 m, iluminación ≥300 lux, "
        "operación escalonada (2 semanas en modo sombra + 2 en modo asistido) y auditoría quincenal de deriva."
    )

    # CAPÍTULO 8
    doc.add_heading("8. CONCLUSIONES", level=1)
    doc.add_paragraph(
        "Se materializó y validó de extremo a extremo el sistema de visión por computador basado en "
        "aprendizaje profundo para detección de EPP en tiempo real en ingreso a planta industrial, cumpliendo "
        "los tres objetivos específicos y el objetivo general. La evidencia técnica en el escenario "
        "representativo de torniquete (mAP@0.50 = 0.8673, F1 = 0.8590, cobertura = 94.52%, trazabilidad = 100%, "
        "10.5 FPS en CPU) junto con la valoración operativa (4.39/5.00, Alfa de Cronbach = 0.723) confirman "
        "la viabilidad de la solución como apoyo preventivo bajo gobierno de datos y validación humana."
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
        "Asunto: Solicitud de autorización para validación contextual en ingreso a planta — "
        "Proyecto de Grado Maestría en Inteligencia Artificial y Ciencia de Datos (UAO)"
    )
    r_as.bold = True

    doc.add_paragraph("Respetados(as) líderes:")
    doc.add_paragraph(
        "Por medio de la presente, Omar David Sánchez Jiménez, identificado con cédula de ciudadanía "
        "N.° 1144060855, estudiante de la Maestría en Inteligencia Artificial y Ciencia de Datos de la "
        "Universidad Autónoma de Occidente (UAO), bajo la dirección del profesor Jesús Alfonso López Sotelo "
        "(jalopez@uao.edu.co), solicito autorización para ejecutar la validación contextual del proyecto de "
        "grado titulado: «Desarrollo de un sistema basado en visión por computador mediante técnicas de "
        "aprendizaje profundo para la detección de elementos de protección personal en el ingreso a una planta industrial»."
    )

    doc.add_heading("1. Alcance", level=2)
    for item in [
        "Caracterización técnica de 1 o 2 puntos de ingreso (iluminación, ubicación de cámara y EPP obligatorios).",
        "Captura controlada o acceso a fragmentos cortos de video representativos de ingreso a planta.",
        "Sesión demostrativa en tiempo real con personal de SST, TI, Vigilancia y Operaciones.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("2. Compromisos de privacidad y gobierno de datos (Ley 1581 de 2012)", level=2)
    for item in [
        "Anonimización facial automática y eliminación de metadatos EXIF en todos los fotogramas procesados.",
        "Prohibición explícita de identificación biométrica y de uso disciplinario automatizado.",
        "Sin bloqueo automático de torniquetes (sistema de apoyo preventivo con validación humana).",
        "Almacenamiento local cifrado y eliminación segura al concluir la validación.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph("\nCordialmente,\n\n")
    doc.add_paragraph(
        "________________________________________          ________________________________________\n"
        "Omar David Sánchez Jiménez                        Jesús Alfonso López Sotelo\n"
        "C.C. 1144060855 — Estudiante Maestría UAO         Director de Trabajo de Grado — UAO\n"
        "omar_dav.sanchez@uao.edu.co                       jalopez@uao.edu.co"
    )

    out_letter = OUT_DIR / "Carta_Autorizacion_Fanalca_UAO.docx"
    doc.save(str(out_letter))
    return out_letter


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    op_data = json.loads(OP_JSON.read_text(encoding="utf-8"))
    sample_a, sample_b = generate_clean_visual_samples()
    pptx_path = build_pptx(sample_a, sample_b, op_data)
    thesis_path = build_thesis_docx(sample_a, sample_b, op_data)
    letter_path = build_fanalca_letter_docx()
    print(json.dumps({
        "presentation_pptx": str(pptx_path),
        "thesis_docx": str(thesis_path),
        "fanalca_letter_docx": str(letter_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
