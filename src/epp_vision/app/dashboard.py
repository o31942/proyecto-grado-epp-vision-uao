"""Tablero interactivo del prototipo funcional de detección de EPP (OE2 y OE3).

Ejecución local:
    streamlit run src/epp_vision/app/dashboard.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from epp_vision.config import PROJECT_ROOT, load_eval_config
from epp_vision.data.synthetic_demo import generate_synthetic_demo_dataset
from epp_vision.modeling.detector import SimulatedDemoDetector, UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.privacy.anonymizer import purge_expired_evidence
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore

DB_PATH = PROJECT_ROOT / "data" / "events" / "epp_events.db"
EVIDENCE_DIR = PROJECT_ROOT / "data" / "events" / "evidence"
WEIGHTS_DIR = PROJECT_ROOT / "models" / "weights"
DEMO_DIR = PROJECT_ROOT / "data" / "demo" / "raw_synth"
REAL_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public" / "images" / "test"


def _discover_weights() -> list[Path]:
    if not WEIGHTS_DIR.exists():
        return []
    # Priorizar pesos entrenados de EPP (`best.pt`, `best.onnx`) sobre pesos base COCO (`yolo11n.pt`)
    found = [
        p for p in WEIGHTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pt", ".onnx"}
    ]
    return sorted(found, key=lambda p: (0 if p.stem == "best" else 1, p.name))


@st.cache_resource
def _load_rule_engine() -> ComplianceRuleEngine:
    return ComplianceRuleEngine()


@st.cache_resource
def _load_event_store() -> TraceabilityEventStore:
    return TraceabilityEventStore(DB_PATH)


def _build_detector(mode: str, weights_path: Path | None, conf_min: float):
    if mode == "Modelo YOLO entrenado (.pt/.onnx)" and weights_path is not None:
        return UltralyticsYOLODetector(weights_path=weights_path, conf=conf_min, imgsz=416)
    labels_dir = DEMO_DIR / "labels" if (DEMO_DIR / "labels").exists() else None
    return SimulatedDemoDetector(labels_dir=labels_dir, model_version="demo-heuristico-v0.1")


def main() -> None:
    st.set_page_config(
        page_title="EPP Vision UAO — Prototipo de Control Preventivo",
        page_icon="🦺",
        layout="wide",
    )

    st.title("🦺 EPP Vision — Detección Automática de EPP en Ingreso a Planta")
    st.caption(
        "Proyecto de Grado — Maestría en Inteligencia Artificial y Ciencia de Datos | "
        "Universidad Autónoma de Occidente (UAO) | Autor: Omar David Sánchez Jiménez"
    )

    # Banner ético obligatorio (Anexo B y Sección 3.2)
    st.info(
        "**Aviso de Uso Responsable y Validación Humana (Anexo B):** "
        "Este prototipo es una herramienta de **apoyo preventivo** para gestión de SST. "
        "No realiza identificación biométrica, no bloquea accesos automáticamente y no está "
        "autorizado para decisiones disciplinarias sin revisión humana y políticas institucionales."
    )

    rule_engine = _load_rule_engine()
    store = _load_event_store()
    eval_cfg = load_eval_config()

    # Barra lateral de configuración modular
    with st.sidebar:
        st.header("⚙️ Configuración del Prototipo")

        available_weights = _discover_weights()
        modes = ["Modo Demostración (sin GPU)"]
        if available_weights:
            modes.insert(0, "Modelo YOLO entrenado (.pt/.onnx)")

        detector_mode = st.selectbox("Motor de detección", modes)
        selected_weight = None
        if detector_mode == "Modelo YOLO entrenado (.pt/.onnx)":
            selected_weight = st.selectbox(
                "Archivo de pesos", available_weights, format_func=lambda p: p.name
            )

        access_points = rule_engine.list_access_points()
        selected_ap = st.selectbox(
            "Punto de acceso",
            access_points,
            format_func=lambda k: rule_engine.get_access_point_rule(k)["display_name"],
        )
        ap_rule = rule_engine.get_access_point_rule(selected_ap)
        st.caption(ap_rule["description"])

        all_epp = ["casco", "chaleco", "gafas", "guantes", "proteccion_auditiva"]
        required_override = st.multiselect(
            "EPP obligatorios activos",
            options=all_epp,
            default=ap_rule["required_ppe"],
        )

        st.divider()
        st.subheader("🎯 Umbrales y Privacidad")
        conf_casco = st.slider("Umbral casco", 0.15, 0.90, 0.35, 0.05)
        conf_chaleco = st.slider("Umbral chaleco", 0.15, 0.90, 0.40, 0.05)
        conf_gafas = st.slider("Umbral gafas", 0.15, 0.90, 0.25, 0.05)
        conf_guantes = st.slider("Umbral guantes", 0.15, 0.90, 0.35, 0.05)
        anonymize = st.checkbox("Anonimizar rostros (Privacidad por Diseño)", value=True)
        save_ev = st.checkbox("Guardar evidencia anonimizada solo ante alerta", value=True)
        camera_id = st.text_input("ID de cámara", value="CAM_INGRESO_01")
        scenario_tag = st.selectbox(
            "Etiqueta de escenario contextual",
            ["normal", "baja_iluminacion", "contraluz", "oclusion_parcial", "alta_densidad", "larga_distancia"],
        )

    conf_overrides = {
        "casco": conf_casco,
        "chaleco": conf_chaleco,
        "gafas": conf_gafas,
        "guantes": conf_guantes,
    }

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📷 Monitoreo e Inferencia",
            "✅ Alertas y Validación Humana",
            "📊 Trazabilidad y Analítica",
            "📝 Validación Operativa (Anexo A)",
            "🛡️ Gobernanza y Auditoría",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: MONITOREO E INFERENCIA
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Evaluación de Fotograma o Escena de Ingreso")
        source_options = [
            "Cargar imagen local (.jpg/.png)",
            "Usar escena sintética de demostración",
            "Procesar video corto (.mp4)",
        ]
        if REAL_TEST_DIR.exists():
            source_options.insert(0, "Imagen real de prueba (v1.0.0-public)")

        source_opt = st.radio(
            "Fuente de entrada",
            source_options,
            horizontal=True,
        )

        detector = _build_detector(detector_mode, selected_weight, min(conf_overrides.values()))
        pipeline = EPPMonitoringPipeline(
            detector=detector,
            rule_engine=rule_engine,
            event_store=store,
            evidence_dir=EVIDENCE_DIR,
            dataset_version="v1.0.0-public",
        )

        img_rgb: np.ndarray | None = None
        img_id: str | None = None

        if source_opt == "Imagen real de prueba (v1.0.0-public)":
            real_imgs = sorted(REAL_TEST_DIR.glob("*.jpg"))[:30]
            chosen_real = st.selectbox(
                "Selecciona una imagen real del conjunto test (no vista en entrenamiento)",
                real_imgs,
                format_func=lambda p: p.name,
            )
            if chosen_real is not None:
                img_rgb = np.array(Image.open(chosen_real).convert("RGB"))
                img_id = chosen_real.stem

        elif source_opt == "Cargar imagen local (.jpg/.png)":
            uploaded = st.file_uploader("Sube una imagen de ingreso a planta", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                pil = Image.open(uploaded).convert("RGB")
                img_rgb = np.array(pil)
                img_id = Path(uploaded.name).stem

        elif source_opt == "Usar escena sintética de demostración":
            if not (DEMO_DIR / "images").exists():
                generate_synthetic_demo_dataset(DEMO_DIR, num_sessions=6, frames_per_session=2)
            demo_imgs = sorted((DEMO_DIR / "images").glob("*.jpg"))
            chosen_demo = st.selectbox("Selecciona escena de demostración", demo_imgs, format_func=lambda p: p.name)
            if chosen_demo is not None:
                img_rgb = np.array(Image.open(chosen_demo).convert("RGB"))
                img_id = chosen_demo.stem

        else:
            vid_file = st.file_uploader("Sube un video corto (.mp4/.avi)", type=["mp4", "avi", "mov"])
            max_v_frames = st.number_input("Máximo de fotogramas muestreados", 5, 120, 20)
            if vid_file is not None and st.button("Procesar video con estabilización temporal"):
                try:
                    import cv2
                except ImportError:
                    st.error("El procesamiento de video requiere `opencv-python-headless` instalado.")
                else:
                    vid_pipe = EPPMonitoringPipeline(
                        detector=detector,
                        rule_engine=rule_engine,
                        event_store=store,
                        evidence_dir=EVIDENCE_DIR,
                        enable_tracking=True,
                        min_consecutive_noncompliant=2,
                    )
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                        tmp.write(vid_file.read())
                        tmp_path = tmp.name
                    cap = cv2.VideoCapture(tmp_path)
                    processed = 0
                    latencies = []
                    alerts_total = 0
                    last_frame = None
                    while processed < int(max_v_frames):
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        out = vid_pipe.process_frame(
                            rgb,
                            access_point=selected_ap,
                            camera_id=camera_id,
                            scenario_tag=scenario_tag,
                            anonymize_output=anonymize,
                            save_evidence=save_ev,
                            custom_required_ppe=required_override,
                            conf_overrides=conf_overrides,
                        )
                        latencies.append(out.latency.total_ms)
                        alerts_total += len(out.alerts_triggered)
                        last_frame = out.annotated_rgb
                        processed += 1
                    cap.release()
                    st.success(
                        f"Video procesado: {processed} fotogramas | Alertas confirmadas: {alerts_total} | "
                        f"Latencia promedio: {np.mean(latencies):.1f} ms"
                    )
                    if last_frame is not None:
                        st.image(last_frame, caption="Último fotograma anotado (anonimizado)", use_container_width=True)

        if img_rgb is not None:
            col_in, col_out = st.columns(2)
            with col_in:
                st.image(img_rgb, caption="Entrada capturada", use_container_width=True)

            if st.button("🚀 Ejecutar Detección y Evaluar Cumplimiento", type="primary"):
                out = pipeline.process_frame(
                    image_rgb=img_rgb,
                    access_point=selected_ap,
                    camera_id=camera_id,
                    scenario_tag=scenario_tag,
                    image_id=img_id,
                    anonymize_output=anonymize,
                    save_evidence=save_ev,
                    log_events=True,
                    custom_required_ppe=required_override,
                    conf_overrides=conf_overrides,
                )
                with col_out:
                    st.image(out.annotated_rgb, caption="Salida anotada + reglas de cumplimiento", use_container_width=True)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Personas evaluadas", len(out.compliance_results))
                m2.metric("Alertas emitidas", len(out.alerts_triggered))
                m3.metric("Latencia inferencia + reglas", f"{out.latency.inference_ms + out.latency.rules_ms:.1f} ms")
                m4.metric("Latencia total", f"{out.latency.total_ms:.1f} ms")

                if out.alerts_triggered:
                    for al in out.alerts_triggered:
                        if al["alert_level"] == "CRITICO":
                            st.error(al["message"])
                        else:
                            st.warning(al["message"])
                elif out.compliance_results:
                    st.success("Todas las personas evaluadas cumplen con los EPP requeridos.")

                if out.compliance_results:
                    st.dataframe(
                        pd.DataFrame([r.to_dict() for r in out.compliance_results]),
                        use_container_width=True,
                    )

    # ------------------------------------------------------------------
    # TAB 2: ALERTAS Y VALIDACIÓN HUMANA (HITL)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Bandeja de Revisión Humana (Human-in-the-Loop)")
        pending_df = store.list_events(limit=100, human_validation_status="PENDIENTE")
        if pending_df.empty:
            st.success("No hay alertas pendientes de validación humana.")
        else:
            st.write(f"Alertas pendientes de revisión: **{len(pending_df)}**")
            selected_evt = st.selectbox("Selecciona un evento para validar", pending_df["event_id"].tolist())
            row = pending_df[pending_df["event_id"] == selected_evt].iloc[0]

            c_left, c_right = st.columns([1.2, 1.0])
            with c_left:
                st.json(
                    {
                        "event_id": row["event_id"],
                        "timestamp_utc": row["timestamp_utc"],
                        "access_point": row["access_point"],
                        "compliance_status": row["compliance_status"],
                        "alert_level": row["alert_level"],
                        "missing_ppe": json.loads(row["missing_ppe_json"]),
                        "detected_classes": json.loads(row["detected_classes_json"]),
                        "confidences": json.loads(row["confidences_json"]),
                    }
                )
            with c_right:
                ev_path = row["evidence_path"]
                if ev_path and Path(ev_path).exists():
                    st.image(ev_path, caption="Evidencia anonimizada asociada", use_container_width=True)
                else:
                    st.caption("Sin imagen de evidencia almacenada para este evento.")

            with st.form("hitl_form"):
                val_status = st.selectbox(
                    "Dictamen de revisión humana",
                    ["CONFIRMADO", "FALSO_POSITIVO", "FALSO_NEGATIVO"],
                )
                val_role = st.selectbox("Rol del validador", ["SST", "Vigilancia", "Operaciones", "Tecnologia"])
                val_notes = st.text_area("Observaciones (ej. oclusión parcial, casco detrás de columna)")
                if st.form_submit_button("Guardar validación humana"):
                    ok = store.record_human_validation(selected_evt, val_status, val_role, val_notes)
                    if ok:
                        st.success(f"Evento {selected_evt} actualizado como {val_status}.")
                        st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: TRAZABILIDAD Y ANALÍTICA
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Registro Trazable de Eventos e Indicadores")
        all_df = store.list_events(limit=2000)
        trace_stats = store.compute_traceability_completeness()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Eventos registrados", trace_stats["total_events"])
        k2.metric("Completitud de trazabilidad", f"{trace_stats['completeness_rate'] * 100:.1f}%")
        if not all_df.empty:
            noncomp_rate = (all_df["compliance_status"] == "INCUMPLIMIENTO").mean() * 100
            k3.metric("% Incumplimiento detectado", f"{noncomp_rate:.1f}%")
            k4.metric("Latencia p95", f"{all_df['latency_ms'].quantile(0.95):.1f} ms")
        else:
            k3.metric("% Incumplimiento detectado", "0.0%")
            k4.metric("Latencia p95", "0.0 ms")

        if not all_df.empty:
            st.dataframe(all_df, use_container_width=True)
            csv_bytes = all_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Exportar bitácora de eventos (CSV)",
                data=csv_bytes,
                file_name="epp_events_traceability.csv",
                mime="text/csv",
            )
        else:
            st.info("Ejecuta una inferencia en la pestaña 'Monitoreo e Inferencia' para registrar eventos.")

    # ------------------------------------------------------------------
    # TAB 4: VALIDACIÓN OPERATIVA (ANEXO A)
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Instrumento de Validación Operativa — Anexo A (Escala Likert 1 a 5)")
        st.caption("1 = Nivel muy bajo | 3 = Nivel moderado | 5 = Nivel muy alto")

        with st.form("anexo_a_form"):
            r_col1, r_col2, r_col3 = st.columns(3)
            resp_role = r_col1.selectbox("Área / Rol del participante", ["SST", "Tecnologia", "Vigilancia", "Operaciones"])
            exp_years = r_col2.number_input("Años de experiencia", 0, 50, 3)
            sess_scen = r_col3.selectbox("Escenario evaluado", access_points)

            answers = {}
            for dim in eval_cfg["operational_survey_dimensions"]:
                answers[dim["key"]] = st.slider(
                    f"**{dim['label']}** — {dim['question']}",
                    min_value=1,
                    max_value=5,
                    value=4,
                )
            obs = st.text_area("Observaciones cualitativas y recomendaciones operativas")
            if st.form_submit_button("Registrar respuesta de validación operativa"):
                sid = store.log_operational_survey(
                    respondent_role=resp_role,
                    session_scenario=sess_scen,
                    experience_years=int(exp_years),
                    observations=obs,
                    **answers,
                )
                st.success(f"Respuesta registrada con ID: {sid}")

        surv_df = store.list_operational_surveys()
        if not surv_df.empty:
            st.divider()
            st.markdown("### Resumen Acumulado de Validación Operativa")
            dim_keys = [d["key"] for d in eval_cfg["operational_survey_dimensions"]]
            summary = pd.DataFrame(
                {
                    "Dimensión": [d["label"] for d in eval_cfg["operational_survey_dimensions"]],
                    "Media": [round(surv_df[k].mean(), 2) for k in dim_keys],
                    "Mediana": [round(surv_df[k].median(), 2) for k in dim_keys],
                    "Desv. Est.": [round(surv_df[k].std(ddof=1), 2) if len(surv_df) > 1 else 0.0 for k in dim_keys],
                }
            )
            st.dataframe(summary, use_container_width=True)
            st.download_button(
                "⬇️ Exportar respuestas Anexo A (CSV)",
                data=surv_df.to_csv(index=False).encode("utf-8"),
                file_name="encuestas_validacion_operativa.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 5: GOBERNANZA Y AUDITORÍA
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Gobernanza de Videoanalítica, Versionamiento y Control de Privacidad")
        priv = rule_engine.rules_cfg["privacy_policy"]
        st.json(
            {
                "rules_version": rule_engine.rules_version,
                "active_detector_mode": detector_mode,
                "privacy_policy": priv,
                "db_location": str(DB_PATH),
                "evidence_location": str(EVIDENCE_DIR),
            }
        )
        retention_days = int(priv.get("evidence_retention_days", 15))
        if st.button(f"🧹 Ejecutar purga de evidencias mayores a {retention_days} días"):
            removed = purge_expired_evidence(EVIDENCE_DIR, retention_days=retention_days)
            st.success(f"Purga completada. Archivos eliminados: {len(removed)}")


if __name__ == "__main__":
    main()
