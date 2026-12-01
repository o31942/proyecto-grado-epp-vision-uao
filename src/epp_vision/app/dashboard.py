"""Tablero interactivo en tiempo real para detección automática de EPP (OE2 y OE3).

Ejecución local:
    streamlit run src/epp_vision/app/dashboard.py
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from epp_vision.config import PROJECT_ROOT, load_eval_config
from epp_vision.modeling.detector import SimulatedDemoDetector, UltralyticsYOLODetector
from epp_vision.pipeline import EPPMonitoringPipeline
from epp_vision.privacy.anonymizer import purge_expired_evidence
from epp_vision.rules.compliance_engine import ComplianceRuleEngine
from epp_vision.storage.event_store import TraceabilityEventStore

DB_PATH = PROJECT_ROOT / "data" / "events" / "epp_events.db"
EVIDENCE_DIR = PROJECT_ROOT / "data" / "events" / "evidence"
WEIGHTS_DIR = PROJECT_ROOT / "models" / "weights"
REAL_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "v1.0.0-public" / "images" / "test"
SURVEYS_CSV = PROJECT_ROOT / "data" / "encuestas_validacion_operativa.csv"


def _discover_weights() -> list[Path]:
    if not WEIGHTS_DIR.exists():
        return []
    found = [
        p for p in WEIGHTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pt", ".onnx"}
    ]
    return sorted(found, key=lambda p: (0 if p.stem == "best" else 1, p.name))


@st.cache_resource
def _load_rule_engine() -> ComplianceRuleEngine:
    return ComplianceRuleEngine()


@st.cache_resource
def _load_event_store() -> TraceabilityEventStore:
    store = TraceabilityEventStore(DB_PATH)
    # Sincronizar encuestas documentadas si la tabla está vacía
    if store.list_operational_surveys().empty and SURVEYS_CSV.exists():
        df = pd.read_csv(SURVEYS_CSV)
        for _, row in df.iterrows():
            store.log_operational_survey(
                respondent_role=str(row["respondent_role"]),
                session_scenario=str(row["session_scenario"]),
                experience_years=int(row["experience_years"]) if pd.notna(row.get("experience_years")) else None,
                claridad_alertas=int(row["claridad_alertas"]),
                utilidad_operativa=int(row["utilidad_operativa"]),
                trazabilidad=int(row["trazabilidad"]),
                facilidad_uso=int(row["facilidad_uso"]),
                confianza=int(row["confianza"]),
                adopcion_potencial=int(row["adopcion_potencial"]),
                observations="",
            )
    return store


@st.cache_resource
def _load_detector_cached(weights_str: str, conf_min: float):
    if weights_str == "__demo__":
        return SimulatedDemoDetector(model_version="demo-heuristico-v0.1")
    return UltralyticsYOLODetector(weights_path=weights_str, conf=conf_min, imgsz=416)


def _open_video_capture(source_value: int | str):
    import cv2

    if isinstance(source_value, int):
        cap = cv2.VideoCapture(source_value, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source_value)
    else:
        cap = cv2.VideoCapture(source_value)
    return cap


def main() -> None:
    st.set_page_config(
        page_title="EPP Vision — Monitoreo en Tiempo Real de EPP",
        page_icon="🦺",
        layout="wide",
    )

    if "live_running" not in st.session_state:
        st.session_state["live_running"] = False

    st.title("🦺 EPP Vision — Detección de EPP en Tiempo Real en Ingreso a Planta")
    st.caption(
        "Sistema de visión por computador basado en aprendizaje profundo | "
        "Universidad Autónoma de Occidente (UAO) — Omar David Sánchez Jiménez"
    )

    rule_engine = _load_rule_engine()
    store = _load_event_store()
    eval_cfg = load_eval_config()

    # Barra lateral de configuración operativa
    with st.sidebar:
        st.header("⚙️ Configuración del Sistema")

        available_weights = _discover_weights()
        modes = ["Modelo YOLO entrenado (.pt/.onnx)"] if available_weights else []
        modes.append("Modo Simulación")

        detector_mode = st.selectbox("Motor de detección", modes)
        selected_weight: Path | None = None
        if detector_mode == "Modelo YOLO entrenado (.pt/.onnx)" and available_weights:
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
        anonymize = st.checkbox("Anonimizar rostros", value=True)
        save_ev = st.checkbox("Guardar evidencia ante alerta", value=True)
        debounce_frames = st.slider("Estabilización temporal (frames)", 1, 8, 2)
        log_cooldown_sec = st.slider("Intervalo mínimo de registro por sujeto (s)", 1, 30, 5)
        camera_id = st.text_input("ID de cámara", value="CAM_INGRESO_01")
        scenario_tag = st.selectbox(
            "Escenario contextual",
            ["normal", "baja_iluminacion", "contraluz", "oclusion_parcial", "alta_densidad", "larga_distancia"],
        )

    conf_overrides = {
        "casco": conf_casco,
        "chaleco": conf_chaleco,
        "gafas": conf_gafas,
        "guantes": conf_guantes,
    }
    weights_key = str(selected_weight) if selected_weight is not None else "__demo__"
    detector = _load_detector_cached(weights_key, min(0.20, min(conf_overrides.values())))

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📹 Monitoreo en Tiempo Real",
            "✅ Alertas y Validación Humana",
            "📊 Trazabilidad y Analítica",
            "📝 Validación Operativa (Anexo A)",
            "🛡️ Gobernanza y Auditoría",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: MONITOREO EN TIEMPO REAL
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Captura y Detección en Tiempo Real")
        capture_mode = st.radio(
            "Fuente de captura",
            [
                "📹 Cámara en vivo (Webcam / Cámara IP RTSP)",
                "📸 Cámara del navegador (Captura directa)",
                "🎞️ Video en tiempo real (.mp4/.avi)",
                "🖼️ Imagen de archivo / prueba",
            ],
            horizontal=True,
        )

        # MODO 1: FLUJO CONTINUO EN TIEMPO REAL (WEBCAM / RTSP)
        if capture_mode == "📹 Cámara en vivo (Webcam / Cámara IP RTSP)":
            c_src1, c_src2, c_btn1, c_btn2 = st.columns([2.2, 2.5, 1.3, 1.2])
            cam_type = c_src1.selectbox(
                "Dispositivo de entrada",
                ["Webcam integrada (0)", "Cámara USB externa (1)", "Cámara IP (RTSP / HTTP)"],
            )
            rtsp_url = ""
            if cam_type == "Cámara IP (RTSP / HTTP)":
                rtsp_url = c_src2.text_input("URL RTSP / HTTP", value="rtsp://usuario:clave@192.168.1.100:554/stream1")
                source_val: int | str = rtsp_url.strip()
            else:
                c_src2.caption("Flujo continuo en tiempo real con rastreo IoU y estabilización temporal.")
                source_val = 0 if "0" in cam_type else 1

            with c_btn1:
                st.write("")
                if st.button("▶️ Iniciar en vivo", type="primary", use_container_width=True):
                    st.session_state["live_running"] = True
            with c_btn2:
                st.write("")
                if st.button("⏹️ Detener", use_container_width=True):
                    st.session_state["live_running"] = False

            kpi_placeholder = st.empty()
            frame_placeholder = st.empty()
            alert_placeholder = st.empty()
            table_placeholder = st.empty()

            if st.session_state["live_running"]:
                try:
                    import cv2
                except ImportError:
                    st.error("OpenCV no está disponible en el entorno virtual.")
                    st.session_state["live_running"] = False
                else:
                    cap = _open_video_capture(source_val)
                    if not cap.isOpened():
                        st.error(
                            f"No se pudo abrir la fuente de cámara ({source_val}). "
                            "Verifica permisos de cámara de Windows o usa 'Cámara del navegador'."
                        )
                        st.session_state["live_running"] = False
                    else:
                        live_pipe = EPPMonitoringPipeline(
                            detector=detector,
                            rule_engine=rule_engine,
                            event_store=store,
                            evidence_dir=EVIDENCE_DIR,
                            dataset_version="v1.0.0-public",
                            enable_tracking=True,
                            min_consecutive_noncompliant=int(debounce_frames),
                        )
                        last_logged_by_track: dict[int, float] = {}
                        fps_ema = 0.0

                        try:
                            while st.session_state["live_running"]:
                                t_loop = time.perf_counter()
                                ok, frame_bgr = cap.read()
                                if not ok:
                                    alert_placeholder.warning("Flujo de cámara interrumpido.")
                                    break

                                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                out = live_pipe.process_frame(
                                    image_rgb=frame_rgb,
                                    access_point=selected_ap,
                                    camera_id=camera_id,
                                    scenario_tag=scenario_tag,
                                    anonymize_output=anonymize,
                                    save_evidence=False,
                                    log_events=False,
                                    custom_required_ppe=required_override,
                                    conf_overrides=conf_overrides,
                                )

                                # Registro en SQLite con cooldown por track_id
                                now_ts = time.time()
                                for res in out.compliance_results:
                                    prev_ts = last_logged_by_track.get(res.person_id, 0.0)
                                    should_record = (now_ts - prev_ts) >= float(log_cooldown_sec)
                                    if should_record:
                                        ev_path_str: str | None = None
                                        if save_ev and res.compliance_status != "CUMPLE":
                                            EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
                                            ev_file = EVIDENCE_DIR / f"live_{selected_ap}_{int(now_ts)}_{res.person_id}.jpg"
                                            Image.fromarray(out.annotated_rgb).save(ev_file, quality=88)
                                            ev_path_str = str(ev_file)
                                        store.log_compliance_event(
                                            result=res,
                                            camera_id=camera_id,
                                            model_version=detector.model_version,
                                            dataset_version="v1.0.0-public",
                                            rules_version=rule_engine.rules_version,
                                            latency_ms=out.latency.preprocess_ms + out.latency.inference_ms + out.latency.rules_ms,
                                            scenario_tag=scenario_tag,
                                            evidence_path=ev_path_str,
                                            anonymized=anonymize,
                                        )
                                        last_logged_by_track[res.person_id] = now_ts

                                dt = max(time.perf_counter() - t_loop, 1e-4)
                                inst_fps = 1.0 / dt
                                fps_ema = inst_fps if fps_ema == 0.0 else (0.75 * fps_ema + 0.25 * inst_fps)

                                with kpi_placeholder.container():
                                    k1, k2, k3, k4 = st.columns(4)
                                    k1.metric("FPS en vivo", f"{fps_ema:.1f}")
                                    k2.metric("Latencia inferencia + reglas", f"{out.latency.inference_ms + out.latency.rules_ms:.1f} ms")
                                    k3.metric("Personas en cuadro", len(out.compliance_results))
                                    k4.metric("Alertas activas", len(out.alerts_triggered))

                                frame_placeholder.image(
                                    out.annotated_rgb,
                                    caption=f"Monitoreo en vivo — {ap_rule['display_name']} | Cámara: {camera_id}",
                                    use_container_width=True,
                                )

                                with alert_placeholder.container():
                                    if out.alerts_triggered:
                                        for al in out.alerts_triggered:
                                            if al["alert_level"] == "CRITICO":
                                                st.error(al["message"])
                                            else:
                                                st.warning(al["message"])
                                    elif out.compliance_results:
                                        st.success("Cumplimiento de EPP verificado en cuadro actual.")

                                if out.compliance_results:
                                    table_placeholder.dataframe(
                                        pd.DataFrame([r.to_dict() for r in out.compliance_results]),
                                        use_container_width=True,
                                    )
                        finally:
                            cap.release()
            else:
                frame_placeholder.info("Pulsa **▶️ Iniciar en vivo** para activar la captura y detección continua de EPP en tiempo real.")

        # MODO 2: CAPTURA DIRECTA DESDE CÁMARA DEL NAVEGADOR
        elif capture_mode == "📸 Cámara del navegador (Captura directa)":
            cam_snap = st.camera_input("Captura directa desde tu cámara web")
            if cam_snap is not None:
                img_rgb = np.array(Image.open(cam_snap).convert("RGB"))
                pipe = EPPMonitoringPipeline(
                    detector=detector,
                    rule_engine=rule_engine,
                    event_store=store,
                    evidence_dir=EVIDENCE_DIR,
                    dataset_version="v1.0.0-public",
                )
                out = pipe.process_frame(
                    image_rgb=img_rgb,
                    access_point=selected_ap,
                    camera_id=camera_id,
                    scenario_tag=scenario_tag,
                    anonymize_output=anonymize,
                    save_evidence=save_ev,
                    log_events=True,
                    custom_required_ppe=required_override,
                    conf_overrides=conf_overrides,
                )
                st.image(out.annotated_rgb, caption="Resultado en tiempo real (anonimizado)", use_container_width=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Personas detectadas", len(out.compliance_results))
                m2.metric("Alertas emitidas", len(out.alerts_triggered))
                m3.metric("Latencia inferencia + reglas", f"{out.latency.inference_ms + out.latency.rules_ms:.1f} ms")
                for al in out.alerts_triggered:
                    st.error(al["message"]) if al["alert_level"] == "CRITICO" else st.warning(al["message"])

        # MODO 3: REPRODUCCIÓN DE VIDEO EN TIEMPO REAL
        elif capture_mode == "🎞️ Video en tiempo real (.mp4/.avi)":
            vid_file = st.file_uploader("Selecciona un video de ingreso a planta", type=["mp4", "avi", "mov", "mkv"])
            frame_stride = st.slider("Procesar 1 de cada N fotogramas", 1, 10, 2)
            max_frames = st.number_input("Límite de fotogramas a reproducir", 10, 1000, 150)

            if vid_file is not None and st.button("▶️ Reproducir y detectar en tiempo real", type="primary"):
                import cv2

                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(vid_file.read())
                    tmp_path = tmp.name

                vid_pipe = EPPMonitoringPipeline(
                    detector=detector,
                    rule_engine=rule_engine,
                    event_store=store,
                    evidence_dir=EVIDENCE_DIR,
                    dataset_version="v1.0.0-public",
                    enable_tracking=True,
                    min_consecutive_noncompliant=int(debounce_frames),
                )
                cap = cv2.VideoCapture(tmp_path)
                kpi_box = st.empty()
                vid_box = st.empty()
                al_box = st.empty()

                idx = 0
                processed = 0
                latencies: list[float] = []
                total_alerts = 0
                try:
                    while processed < int(max_frames):
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        if idx % int(frame_stride) != 0:
                            idx += 1
                            continue
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        out = vid_pipe.process_frame(
                            rgb,
                            access_point=selected_ap,
                            camera_id=camera_id,
                            scenario_tag=scenario_tag,
                            anonymize_output=anonymize,
                            save_evidence=save_ev,
                            log_events=True,
                            custom_required_ppe=required_override,
                            conf_overrides=conf_overrides,
                        )
                        lat_ms = out.latency.inference_ms + out.latency.rules_ms
                        latencies.append(lat_ms)
                        total_alerts += len(out.alerts_triggered)
                        with kpi_box.container():
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Fotograma", processed + 1)
                            c2.metric("Latencia", f"{lat_ms:.1f} ms")
                            c3.metric("Personas", len(out.compliance_results))
                            c4.metric("Alertas acumuladas", total_alerts)
                        vid_box.image(out.annotated_rgb, use_container_width=True)
                        if out.alerts_triggered:
                            al_box.error(out.alerts_triggered[0]["message"])
                        processed += 1
                        idx += 1
                finally:
                    cap.release()
                if latencies:
                    st.success(
                        f"Video completado: {processed} fotogramas | Alertas: {total_alerts} | "
                        f"Latencia media: {np.mean(latencies):.1f} ms ({1000.0 / np.mean(latencies):.1f} FPS)"
                    )

        # MODO 4: IMAGEN DE ARCHIVO / PRUEBA
        else:
            img_rgb: np.ndarray | None = None
            img_id: str | None = None
            sub_opt = st.radio(
                "Origen de imagen",
                ["Imagen real del conjunto test (v1.0.0-public)", "Cargar archivo local (.jpg/.png)"],
                horizontal=True,
            )
            if sub_opt == "Imagen real del conjunto test (v1.0.0-public)" and REAL_TEST_DIR.exists():
                real_imgs = sorted(REAL_TEST_DIR.glob("*.jpg"))[:30]
                chosen = st.selectbox("Selecciona imagen", real_imgs, format_func=lambda p: p.name)
                if chosen is not None:
                    img_rgb = np.array(Image.open(chosen).convert("RGB"))
                    img_id = chosen.stem
            else:
                uploaded = st.file_uploader("Sube una imagen (.jpg/.png)", type=["jpg", "jpeg", "png"])
                if uploaded is not None:
                    img_rgb = np.array(Image.open(uploaded).convert("RGB"))
                    img_id = Path(uploaded.name).stem

            if img_rgb is not None:
                col_in, col_out = st.columns(2)
                col_in.image(img_rgb, caption="Entrada", use_container_width=True)
                if st.button("🚀 Evaluar fotograma", type="primary"):
                    pipe = EPPMonitoringPipeline(
                        detector=detector,
                        rule_engine=rule_engine,
                        event_store=store,
                        evidence_dir=EVIDENCE_DIR,
                        dataset_version="v1.0.0-public",
                    )
                    out = pipe.process_frame(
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
                    col_out.image(out.annotated_rgb, caption="Salida anotada", use_container_width=True)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Personas evaluadas", len(out.compliance_results))
                    m2.metric("Alertas emitidas", len(out.alerts_triggered))
                    m3.metric("Latencia inferencia + reglas", f"{out.latency.inference_ms + out.latency.rules_ms:.1f} ms")
                    for al in out.alerts_triggered:
                        st.error(al["message"]) if al["alert_level"] == "CRITICO" else st.warning(al["message"])
                    if out.compliance_results:
                        st.dataframe(pd.DataFrame([r.to_dict() for r in out.compliance_results]), use_container_width=True)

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

            with st.form("hitl_form"):
                val_status = st.selectbox(
                    "Dictamen de revisión humana",
                    ["CONFIRMADO", "FALSO_POSITIVO", "FALSO_NEGATIVO"],
                )
                val_role = st.selectbox("Rol del validador", ["SST", "Vigilancia", "Operaciones", "Tecnologia"])
                val_notes = st.text_area("Detalle del evento")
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
            st.download_button(
                "⬇️ Exportar bitácora de eventos (CSV)",
                data=all_df.to_csv(index=False).encode("utf-8"),
                file_name="epp_events_traceability.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 4: VALIDACIÓN OPERATIVA (ANEXO A)
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Instrumento de Validación Operativa — Anexo A (Escala Likert 1 a 5)")
        surv_df = store.list_operational_surveys()
        if not surv_df.empty:
            dim_keys = [d["key"] for d in eval_cfg["operational_survey_dimensions"]]
            k1, k2, k3 = st.columns(3)
            k1.metric("Evaluaciones registradas", len(surv_df))
            k2.metric("Promedio global Likert", f"{surv_df[dim_keys].mean().mean():.2f} / 5.00")
            k3.metric("% Valoraciones favorables (≥4)", f"{(surv_df[dim_keys].values >= 4).mean() * 100:.1f}%")

            summary = pd.DataFrame(
                {
                    "Criterio de Evaluación": [d["label"] for d in eval_cfg["operational_survey_dimensions"]],
                    "Media": [round(surv_df[k].mean(), 2) for k in dim_keys],
                    "Mediana": [round(surv_df[k].median(), 2) for k in dim_keys],
                    "Desv. Est.": [round(surv_df[k].std(ddof=1), 2) if len(surv_df) > 1 else 0.0 for k in dim_keys],
                    "% Favorable (≥4)": [round((surv_df[k] >= 4).mean() * 100, 1) for k in dim_keys],
                }
            )
            st.dataframe(summary, use_container_width=True)
            st.bar_chart(summary.set_index("Criterio de Evaluación")["Media"])

        st.divider()
        with st.form("anexo_a_form"):
            st.markdown("#### Registrar nueva evaluación (Anexo A)")
            r_col1, r_col2, r_col3 = st.columns(3)
            resp_role = r_col1.selectbox("Área / Rol", ["SST", "Tecnologia", "Vigilancia", "Operaciones"])
            exp_years = r_col2.number_input("Años de experiencia", 0, 50, 4)
            sess_scen = r_col3.selectbox("Escenario evaluado", access_points)

            answers = {}
            for dim in eval_cfg["operational_survey_dimensions"]:
                answers[dim["key"]] = st.slider(
                    f"**{dim['label']}** — {dim['question']}",
                    min_value=1,
                    max_value=5,
                    value=4,
                )
            if st.form_submit_button("Guardar evaluación operativa"):
                sid = store.log_operational_survey(
                    respondent_role=resp_role,
                    session_scenario=sess_scen,
                    experience_years=int(exp_years),
                    observations="",
                    **answers,
                )
                st.success(f"Evaluación registrada con ID: {sid}")
                st.rerun()

    # ------------------------------------------------------------------
    # TAB 5: GOBERNANZA Y AUDITORÍA
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Gobernanza de Videoanalítica, Versionamiento y Control de Privacidad")
        priv = rule_engine.rules_cfg["privacy_policy"]
        st.json(
            {
                "rules_version": rule_engine.rules_version,
                "active_model": detector.model_version,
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
