# Guion de Video — NormaVial (Duración exacta: 5:00 minutos)

**Objetivo:** Presentar **NormaVial**, el asistente **Retrieval-Augmented Generation (RAG)** verificable sobre normativa oficial de tránsito del Perú, cumpliendo con los requisitos de la **Actividad Grupal 01-U3** (problema, ingesta limpia, arquitectura RAG híbrida con ablación real, demo en vivo en la nube pública y despliegue automatizado CI/CD).

**Configuración sugerida antes de grabar:**
- Resolución: `1920x1080` (1080p), zoom del navegador en `110 %` para legibilidad de citas y tablas.
- Pestañas abiertas en orden:
  1. Repositorio `https://github.com/Kiara1616/NormaVial`
  2. `data/corpus/corpus_manifest.json` y `docs/EVALUACION_RAG.md` (o VS Code en pantalla limpia)
  3. Aplicación **NormaVial** en vivo (`https://huggingface.co/spaces/kiarakiu/NormaVial` y/o `https://normavial-peru.streamlit.app/`)
  4. Pestaña **Actions** en GitHub (`ci.yml` y `deploy-hf.yml`)

---

## Bloque 1 — `0:00–0:35` (35 s): El problema real y conexión con VíaSegura

**[EN PANTALLA]**
- Portada del repositorio `Kiara1616/NormaVial` mostrando el título, badges de CI y la conexión con `ViaSegura`.
- Transición rápida a la interfaz principal de **NormaVial**.

**[LOCUCIÓN]**
> Hola. Presento **NormaVial**, un asistente basado en **Retrieval-Augmented Generation** para consultar la normativa oficial de tránsito terrestre del Perú con citas verificables y protección explícita contra alucinaciones.
>
> NormaVial continúa el trabajo de nuestro proyecto anterior, **VíaSegura**. Si VíaSegura analiza siniestralidad vial observada, NormaVial resuelve la consulta legal inmediata: qué dice exactamente la norma vigente sobre velocidades, infracciones, licencias, alcoholemia o SOAT, sin inventar artículos ni mezclar leyes de otros países.

---

## Bloque 2 — `0:35–1:25` (50 s): Auditoría y limpieza real de los 4 PDFs oficiales

**[EN PANTALLA]**
- Tabla del corpus en `README.md` y extracto de `data/corpus/corpus_manifest.json` (resaltar `total_paginas: 195`, `total_chunks: 915`, `codigos_infraccion_unicos: 74` y `hallazgos_limpieza`).
- Mostrar brevemente `rag/ingest.py`.

**[LOCUCIÓN]**
> Antes de diseñar el recuperador, auditamos cuatro PDFs oficiales descargados directamente de `gob.pe`: el **D.S. 016-2009-MTC** (TUO del Reglamento Nacional de Tránsito), el **D.S. 007-2016-MTC** de licencias, el **D.S. 025-2021-MTC** sobre límites de velocidad y sistema por puntos, y la **Ley 27181**. En total son **195 páginas oficiales**.
>
> Al revisar los archivos detectamos ruido crítico que arruinaría un RAG ingenuo: el recorte de *El Peruano* del **D.S. 025-2021-MTC** traía pegado al inicio el **D.S. 039-2021-RE** de Relaciones Exteriores sobre SENASA —3.302 caracteres ajenos— y al final la **Resolución Ministerial 692-2021-MTC/01.03** sobre telecomunicaciones —4.352 caracteres más—.
>
> Nuestro módulo `rag/ingest.py` recortó el 100 % de esas normas ajenas, reconstruyó la lectura en doble columna de *El Peruano*, extrajo las tablas completas de infracciones, normalizó **364 ligaduras** rotas y eliminó **127 cabeceras repetitivas**, generando **915 chunks limpios** con **74 códigos únicos** `M`, `G` y `L` y metadatos auditables de norma, artículo, página y enlace a `gob.pe`.

---

## Bloque 3 — `1:25–2:30` (65 s): Arquitectura RAG híbrida y estudio de ablación

**[EN PANTALLA]**
- Diagrama de arquitectura en `README.md` / `docs/ARQUITECTURA_RAG.md`.
- Tabla de ablación en la pestaña **Metodología y Evaluación** de NormaVial (o `docs/EVALUACION_RAG.md`).

**[LOCUCIÓN]**
> Para recuperar artículos con precisión tanto cuando el usuario escribe un código exacto como `M20` o `G28` como cuando pregunta en lenguaje coloquial —por ejemplo *"manejar borracho"* o *"usar celular"*—, implementamos una **búsqueda híbrida** que corre 100 % en CPU:
>
> La primera rama usa **BM25 léxico legal** sobre 5.552 términos normalizados con expansión de códigos y artículos. La segunda rama usa **TF-IDF de palabras y subpalabras proyectado con SVD a 256 dimensiones** con normalización L2 y un diccionario explícito de sinónimos viales peruanos. Ambas ramas se combinan mediante **Reciprocal Rank Fusion** con `k = 60`.
>
> Para validar la arquitectura construimos un benchmark de **20 preguntas**: 16 en dominio sobre las cuatro normas y 4 preguntas trampa fuera de dominio. En el estudio de ablación, **BM25 solo** logró un **Recall@1 de 0,6875**, **Semántico solo** logró **0,6250**, y el modo **Híbrido RRF** subió a **0,8750** —una ganancia de **+18,75 puntos porcentuales**—, con **Recall@3 y Recall@5 perfectos de 1,0000**, **MRR@5 de 0,9271** y una latencia media de apenas **3,64 milisegundos** en CPU.
>
> Antes de generar, un guardrail verifica cuatro señales de respaldo y fuerza abstención cuando la consulta está fuera de dominio. Además, el generador soporta proveedores LLM por variables de entorno y cuenta con un **Modo Extractivo Verificado** determinista que funciona sin claves API.

---

## Bloque 4 — `2:30–3:45` (75 s): Demostración en vivo en NormaVial

**[EN PANTALLA]**
- Interfaz en vivo de **NormaVial** (pestaña **Consultar Norma**).
- **Demo 1 (consulta en dominio):** escribir o seleccionar: *«¿Cuál es el límite máximo de velocidad en calles, jirones y avenidas de zona urbana?»*. Mostrar la respuesta (`30 km/h` y `50 km/h`), la cita `[D.S. N° 025-2021-MTC · Artículo 162 · Pág. 3]`, el enlace oficial a `gob.pe` y abrir el desplegable de fragmentos recuperados con puntajes BM25, Semántico y RRF.
- **Demo 2 (código de infracción):** consultar *«¿Cuál es la multa y los puntos de la infracción M20 por exceso de velocidad?»*. Mostrar la fila estructurada del Cuadro de Infracciones (`D.S. N° 025-2021-MTC · Pág. 4`).
- **Demo 3 (abstención fuera de dominio):** consultar *«¿Cuál es la receta tradicional del ceviche peruano?»*. Mostrar el aviso explícito de abstención (`status=abstained`) y **0 citas inventadas**.
- **Demo 4 (explorador):** cambiar a la pestaña **Explorar Normas**, filtrar por norma o código `G28` / `M40` y mostrar el texto auditable.

**[LOCUCIÓN]**
> Veámoslo funcionando en vivo. En la pestaña **Consultar Norma**, pregunto por los límites máximos de velocidad en zona urbana. En milisegundos, NormaVial responde con **30 km/h en calles y jirones** y **50 km/h en avenidas**, respaldado con la cita exacta **D.S. N° 025-2021-MTC, Artículo 162, página 3** y enlace directo a `gob.pe`. Si desplegamos la evidencia recuperada, vemos el texto original y los puntajes BM25, semántico y RRF.
>
> Si ahora consultamos por un código específico como la infracción **M20**, el sistema recupera directamente la fila estructurada del Cuadro de Infracciones en la página 4 del decreto.
>
> Ahora pongamos a prueba el guardrail anti-alucinación con una pregunta fuera de dominio: *«¿Cuál es la receta tradicional del ceviche peruano?»*. En lugar de improvisar, NormaVial activa la **abstención explícita**, informa que no existe respaldo en las cuatro normas indexadas y devuelve cero citas. En nuestro benchmark, las cuatro consultas fuera de dominio se abstuvieron con **100 % de precisión** y **0 % de falsas abstenciones**.
>
> Finalmente, en **Explorar Normas** cualquier usuario puede auditar directamente los 915 chunks por decreto o filtrar cualquiera de los 74 códigos de infracción.

---

## Bloque 5 — `3:45–4:30` (45 s): Pruebas automatizadas, CI/CD y despliegue en la nube

**[EN PANTALLA]**
- Pestaña **GitHub Actions** del repositorio mostrando el workflow `NormaVial CI` (`.github/workflows/ci.yml`) en verde con ambos jobs (`rag-quality-and-tests` y `docker-build-check`).
- Mostrar brevemente `.github/workflows/deploy-hf.yml` y `Dockerfile` (puerto `7860`).
- Mostrar la URL pública activa en **Hugging Face Spaces** (`https://huggingface.co/spaces/kiarakiu/NormaVial`) y **Streamlit Community Cloud** (`https://normavial-peru.streamlit.app/`).

**[LOCUCIÓN]**
> Todo el ciclo de calidad y despliegue está automatizado. Como versionamos los 915 chunks auditados en `chunks.jsonl`, cada `push` o `pull request` a `main` dispara **GitHub Actions**: el workflow `ci.yml` instala Python 3.12, reconstruye el índice híbrido desde cero en menos de diez segundos, ejecuta `python -m rag.evaluate`, verifica automáticamente los gates de calidad (`Recall@5 >= 0,85`, `Abstention Accuracy == 1,0` y `Citation Rate == 1,0`), corre toda la suite `pytest` y valida la construcción de la imagen Docker en el puerto `7860`.
>
> A la par, `deploy-hf.yml` sincroniza automáticamente la app Gradio hacia **Hugging Face Spaces** inyectando el encabezado YAML de Spaces en tiempo de despliegue, y el repositorio también alimenta la versión de **Streamlit Community Cloud**, dejando ambas disponibles sin requerir credenciales del visitante.

---

## Bloque 6 — `4:30–5:00` (30 s): Límites honestos y cierre

**[EN PANTALLA]**
- Pestaña **Metodología y Evaluación** o sección de límites en `README.md`, cerrando en la portada del repositorio `https://github.com/Kiara1616/NormaVial`.

**[LOCUCIÓN]**
> Como todo sistema técnico serio, NormaVial declara sus límites: es una herramienta informativa sobre cuatro normas oficiales —no sustituye asesoría legal— y como próximos pasos planteamos un re-ranker temporal para priorizar modificatorias por fecha y la incorporación del Anexo I consolidado completo.
>
> El código fuente, las pruebas, el reporte de evaluación, el artículo técnico y la aplicación en vivo quedan disponibles públicamente en `github.com/Kiara1616/NormaVial`. Gracias por su atención.

---

## Resumen de Control de Tiempo

| Bloque | Intervalo | Duración | Foco |
| --- | --- | ---: | --- |
| 1 | `0:00–0:35` | 35 s | Problema y continuidad con VíaSegura |
| 2 | `0:35–1:25` | 50 s | Limpieza de los 4 PDFs (195 págs, 915 chunks, normas ajenas recortadas) |
| 3 | `1:25–2:30` | 65 s | Arquitectura híbrida BM25 + LSA + RRF y tabla de ablación |
| 4 | `2:30–3:45` | 75 s | Demo en vivo: consulta con citas, código M20, abstención y explorador |
| 5 | `3:45–4:30` | 45 s | Pytest, GitHub Actions CI, Docker 7860 y Hugging Face Spaces |
| 6 | `4:30–5:00` | 30 s | Límites honestos y cierre con enlaces |
| **Total** | **`0:00–5:00`** | **300 s (5:00 min)** | **Cumple restricción `<= 5:00 min`** |
