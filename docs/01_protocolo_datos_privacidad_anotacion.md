# Protocolo Reproducible de Recolección, Etiquetado, Calidad y Gobierno de Datos Visuales (OE1)

**Alineación:** Objetivo Específico 1, Fase 1, Sección 4.3 (Buenas prácticas éticas), Anexo B y Anexo C.  
**Marco normativo Colombia:** Ley 1581 de 2012 (Protección de Datos Personales — Habeas Data), Decreto 1377 de 2013 y lineamientos SG-SST (Decreto 1072 de 2015 / Ministerio del Trabajo).

---

## 1. Estrategia de Dataset Híbrido

Para balancear capacidad de generalización y adaptación contextual al ingreso de planta industrial:
1. **Fuentes públicas (~60%–70% del volumen inicial):**
   - Fuentes con licencia abierta verificable (CC-BY-4.0 / MIT / académica): Roboflow Universe PPE / Construction-PPE, SHWD (Safety Helmet Wearing Dataset), Pictor-v3.
   - Armonización automática mediante `scripts/oe1_prepare_dataset.py harmonize-yolo` o `harmonize-coco`, usando el diccionario de sinónimos de `configs/classes.yaml`.
   - **Regla clave:** Las clases negativas de datasets externos (`no_helmet`, `no_vest`) NO se usan como clases primarias del detector; el incumplimiento se determina mediante el **Motor de Reglas** al contrastar cada `persona` con los EPP obligatorios del acceso.
2. **Datos propios del ingreso a planta (~30%–40% del volumen total y ≥50% de las particiones `val`/`test`):**
   - Capturados bajo autorización formal institucional (Fanalca / escenario industrial controlado).
   - Deben cubrir variabilidad en: **iluminación** (`normal`, `baja`, `contraluz`), **distancia** (`corta`, `media`, `larga`), **oclusión** (`ninguna`, `parcial`, `alta`), **densidad** (`baja_1_2`, `media_3_5`, `alta_6_mas`) y **uniformes reales**.

---

## 2. Privacidad por Diseño y Autorización Institucional

### Controles obligatorios
1. **Minimización:** Recolectar únicamente los fragmentos de video necesarios para entrenar y validar la prueba de concepto; nunca grabación continua indiscriminada.
2. **Anonimización facial:** Ejecutar `extract-video` con anonimización activa (`FaceAnonymizer`) antes de compartir o almacenar evidencias. La anonimización difumina la región facial preservando el área superior de la cabeza (`casco`) y, en evidencia operativa, elimina metadatos EXIF.
3. **Almacenamiento seguro y exclusión de Git:** Los archivos originales y procesados residen exclusivamente en disco local/externo cifrado (`data/raw/`, `data/processed/`, `data/events/`), bloqueados explícitamente en `.gitignore`.
4. **Retención acotada:** Eliminar evidencias temporales pasados 15 días mediante `purge_expired_evidence` y destruir copias crudas no anonimizadas al finalizar la sustentación académica, según acuerdo institucional.
5. **No biometría / No uso disciplinario:** Prohibido asociar rostros a nombres, cédulas o registros laborales.

### Plantilla de Solicitud de Autorización Institucional (Empresa Colaboradora)

> **Asunto:** Solicitud de autorización para recolección controlada de material visual con fines académicos de investigación (Maestría en IA y Ciencia de Datos — UAO)
>
> Respetado(a) líder de Seguridad y Salud en el Trabajo / Tecnología / Operaciones:
>
> En el marco del proyecto de grado de Maestría en Inteligencia Artificial y Ciencia de Datos de la Universidad Autónoma de Occidente titulado *"Desarrollo de un sistema basado en visión por computador mediante técnicas de aprendizaje profundo para la detección de elementos de protección personal en el ingreso a una planta industrial"*, liderado por Omar David Sánchez Jiménez bajo la dirección del profesor Jesús Alfonso López Sotelo, solicitamos autorización para capturar material visual controlado en puntos de ingreso seleccionados.
>
> **Compromisos de gobierno de datos y privacidad:**
> 1. Uso exclusivamente académico y de prueba de concepto (sin despliegue productivo ni bloqueo automático de accesos).
> 2. Aplicación de anonimización facial y eliminación de metadatos identificables.
> 3. Sin identificación biométrica ni uso disciplinario sobre el personal.
> 4. Control de acceso restringido, respaldo cifrado y eliminación segura de material crudo al cierre del estudio.
> 5. Entrega de informe técnico-operativo y lineamientos de prueba piloto responsable a la organización.

---

## 3. Guía de Anotación en CVAT / LabelImg (Anexo C)

Formato de exportación obligatorio: **YOLO 1.1** (`class_id x_center y_center width height`, normalizados `[0, 1]`).

| ID | Clase | Regla Exacta de Caja Delimitadora | Casos Borde / Errores a Evitar |
|---:|---|---|---|
| `0` | `persona` | Cubrir desde la parte superior de la cabeza (o borde superior del casco) hasta la parte visible inferior del cuerpo/pies. | Anotar incluso personas parcialmente ocluidas (>35% visibles). Si la persona está cortada en el borde, ajustar al límite de la imagen. |
| `1` | `casco` | Ajustar exactamente al contorno del casco puesto sobre la cabeza. | **NO etiquetar** un casco cargado en la mano o colgado en la cintura (no constituye uso correcto; ver Sección 1 p. 10). |
| `2` | `chaleco` | Cubrir la prenda de alta visibilidad sobre el torso. | No confundir camisetas de color claro o uniformes corporativos sin cintas reflectivas / alta visibilidad. |
| `3` | `gafas` | Ajustar a las gafas de protección ocular sobre el rostro. | No etiquetar si están levantadas sobre el casco; verificar resolución mínima (≥10 px). |
| `4` | `guantes` | Etiquetar cada guante visible por separado o par compacto cuando estén juntos en las manos. | Si las manos están ocultas en bolsillos o fuera de cuadro, no inferir ni etiquetar. |
| `5` | `proteccion_auditiva` | Etiquetar orejeras o protectores auditivos visibles en oídos/cuello según protocolo. | Clase opcional; activar solo si se superan ≥150 instancias etiquetadas consistentes. |

---

## 4. Control de Calidad, Balance y Prevención de Fuga de Datos

Antes de aprobar cualquier versión del dataset (`v1.0.0`, `v1.1.0`, ...):
1. Registrar cada fuente en `data/bitacora_datos.csv`.
2. Ejecutar auditoría automática:
   ```powershell
   epp-audit --dataset-dir data/processed/v1.0.0 --metadata-csv data/processed/v1.0.0/splits_metadata.csv
   ```
3. Verificar los **5 criterios obligatorios del Quality Gate**:
   - `corrupt_images == 0`
   - `label_format_errors == 0`
   - `split_hash_leakage == 0` (cero duplicados entre `train`, `val` y `test`)
   - `split_group_leakage == 0` (ningún video o sesión repetida entre particiones)
   - Revisión cruzada (doble chequeo manual) de al menos el 10% de las anotaciones propias.
4. Congelar la versión generando su manifiesto criptográfico SHA-256 en `data/manifests/dataset_v1.0.0.json`.
