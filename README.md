# NormaVial — Asistente RAG de Normativa Oficial de Tránsito del Perú

[![NormaVial CI](https://github.com/Kiara1616/NormaVial/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiara1616/NormaVial/actions/workflows/ci.yml)
[![Deploy to Hugging Face Spaces](https://github.com/Kiara1616/NormaVial/actions/workflows/deploy-hf.yml/badge.svg)](https://github.com/Kiara1616/NormaVial/actions/workflows/deploy-hf.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/downloads/)
[![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-NormaVial-F59E0B.svg)](https://huggingface.co/spaces/kiarakiu/NormaVial)
[![Streamlit App](https://img.shields.io/badge/Streamlit-normavial--peru-EA580C.svg)](https://normavial-peru.streamlit.app/)

**NormaVial** es un sistema **Retrieval-Augmented Generation (RAG)** verificable para consultar la normativa oficial de tránsito terrestre del Perú (**D.S. N° 016-2009-MTC**, **D.S. N° 007-2016-MTC**, **D.S. N° 025-2021-MTC** y **Ley N° 27181**). Cada respuesta exige respaldo textual recuperado de los documentos oficiales del Estado Peruano, cita explícitamente **`[Norma · Artículo · Pág.]`** con enlace directo a `gob.pe`, y activa una **abstención explícita** cuando una consulta está fuera de dominio o carece de sustento suficiente.

## Aplicación en Vivo

- **Hugging Face Spaces (Gradio · despliegue automatizado):** [https://huggingface.co/spaces/kiarakiu/NormaVial](https://huggingface.co/spaces/kiarakiu/NormaVial)
- **Streamlit Community Cloud (`app.py`):** [https://normavial-peru.streamlit.app/](https://normavial-peru.streamlit.app/)
- **Workflows CI/CD (GitHub Actions):** [https://github.com/Kiara1616/NormaVial/actions](https://github.com/Kiara1616/NormaVial/actions)

> **Continuidad con VíaSegura:** NormaVial extiende el ecosistema iniciado en [`Kiara1616/ViaSegura`](https://github.com/Kiara1616/ViaSegura). Mientras VíaSegura analiza siniestralidad vial observada en territorio peruano, NormaVial permite consultar en segundos el marco legal vigente que regula límites de velocidad, infracciones, sistema por puntos, licencias de conducir, SOAT y competencias institucionales.

---

## Corpus Oficial Auditado

El corpus indexado (`data/corpus/chunks.jsonl`, auditado en [`data/corpus/corpus_manifest.json`](data/corpus/corpus_manifest.json)) proviene exclusivamente de cuatro PDFs oficiales descargados desde `gob.pe` (MTC y Congreso de la República):

| `doc_id` | Norma Oficial | Páginas | Chunks | Cobertura Principal | Fuente Oficial |
| --- | --- | ---: | ---: | --- | --- |
| `ds_016_2009_mtc` | **D.S. N° 016-2009-MTC** — TUO del Reglamento Nacional de Tránsito (Código de Tránsito) | 125 | 496 | Circulación, semáforos, derecho de paso del peatón, alcoholemia (Art. 307), medidas preventivas (Arts. 299–301), procedimiento sancionador (Art. 336) | [gob.pe](https://www.gob.pe/institucion/mtc/normas-legales/9897-016-2009-mtc) |
| `ds_007_2016_mtc` | **D.S. N° 007-2016-MTC** — Reglamento Nacional del Sistema de Emisión de Licencias de Conducir | 32 | 244 | Clases y categorías A/B, requisitos A-I (Art. 13), vigencia (Art. 18), revalidación (Art. 19), escuelas de conductores, infracción `M40` | [gob.pe](https://www.gob.pe/institucion/mtc/normas-legales/9961-007-2016-mtc) |
| `ds_025_2021_mtc` | **D.S. N° 025-2021-MTC** — Sistema por Puntos y modificatoria de límites de velocidad (RNT) | 10 | 73 | Límites urbanos 30/50 km/h (Arts. 162–163), tolerancia 5 km/h (Art. 168-A), control por puntos, Cuadro de Infracciones (`M07`–`L07`, incl. `M20`, `G18`, `G28`, `G59`) | [gob.pe](https://www.gob.pe/institucion/mtc/normas-legales/2026176-025-2021-mtc) |
| `ley_27181` | **Ley N° 27181** — Ley General de Transporte y Tránsito Terrestre | 28 | 102 | Competencias del MTC y Municipalidades Provinciales (Arts. 15–18), responsabilidad civil y obligatoriedad del SOAT (Art. 30) | [gob.pe](https://www.gob.pe/institucion/congreso-de-la-republica/normas-legales/9868-27181) |
| **Total** | **4 normas oficiales** | **195** | **915** | **74 códigos únicos de infracción (`M`/`G`/`L`)** · longitud mediana `716` chars (mín. `103`, p95 `1,369`, máx. `1,457`) | `gob.pe` |

### Hallazgos Reales de Limpieza en *El Peruano* y SPIJ

Antes de indexar, la ingesta estructural (`rag/ingest.py`) auditó y limpió anomalías reales presentes en los PDFs oficiales:

- **Eliminación de normas ajenas incrustadas en el recorte de *El Peruano* (`D.S. N° 025-2021-MTC`):**
  - En la **página 1**, el recorte oficial incluía al inicio el **`D.S. N° 039-2021-RE`** (Relaciones Exteriores / cuotas internacionales SENASA). Se recortó el 100 % del texto ajeno (**28 segmentos / 3,302 caracteres**).
  - En la **página 10**, tras el cierre del `D.S. N° 025-2021-MTC` (código `1974058-2`), aparecía la **`R.M. N° 692-2021-MTC/01.03`** (concesión de telecomunicaciones de *TV Conectando los Pueblos E.I.R.L.*). Se recortó el 100 % (**15 segmentos / 4,352 caracteres**).
- **Lectura en doble columna y tablas de ancho completo:** en `D.S. N° 007-2016-MTC` y `D.S. N° 025-2021-MTC`, las columnas de *El Peruano* se ordenan izquierda -> derecha y arriba -> abajo, extrayendo por separado las tablas de infracciones (32 filas del Anexo I en `D.S. N° 025-2021-MTC` págs. 4–5; 1 fila `M40` en pág. 3 y 27 filas de anexos ECSAL/Escuelas en págs. 31–32 de `D.S. N° 007-2016-MTC`).
- **Limpieza tipográfica y cabeceras repetitivas:** normalización de **364 ligaduras** rotas (`fi`/`fl`), omisión de la página en blanco `#2` de `D.S. N° 007-2016-MTC`, y eliminación de **127 cabeceras/pies repetitivos** (85 en `Ley N° 27181`, 31 en `D.S. N° 007-2016-MTC` y 11 en `D.S. N° 025-2021-MTC`).

---

## Arquitectura RAG Híbrida

Detalle completo en [`docs/ARQUITECTURA_RAG.md`](docs/ARQUITECTURA_RAG.md).

```mermaid
flowchart LR
    PDFs["4 PDFs Oficiales MTC / Congreso (195 pags)"] --> Ingest["Ingesta Estructural Legal (rag/ingest.py)"]
    Ingest --> Corpus["915 Chunks Auditados (data/corpus/chunks.jsonl)"]
    Corpus --> Build["Construccion de Indices (rag/retriever.py)"]
    Build --> BM25["BM25 Lexico Legal (5,552 terminos)"]
    Build --> LSA["TF-IDF word+char_wb + SVD 256d L2"]

    Query["Consulta Ciudadana"] --> Norm["Normalizacion Legal y Sinonimos Viales"]
    Norm --> BM25
    Norm --> LSA
    BM25 --> RRF["Fusion Hibrida RRF (k=60, pool=20)"]
    LSA --> RRF
    RRF --> Guardrail["Guardrail de Abstencion Anti-Alucinacion"]

    Guardrail -->|"Fuera de dominio / Evidencia insuficiente"| Abstain["Abstencion Explicita (status=abstained, citations=[])"]
    Guardrail -->|"Respaldo verificado"| Router["Router de Generacion (rag/generator.py)"]

    Router -->|"GROQ / GEMINI / HF / OPENAI"| LLM["LLM con Citas Obligatorias"]
    Router -->|"Sin API key o fallback"| Extractive["Modo Extractivo Verificado (determinista)"]

    LLM --> Resp["Respuesta con Citas [Norma · Art. · Pag.] + URL gob.pe"]
    Extractive --> Resp
```

---

## Evaluación Cuantitativa y Estudio de Ablación

Métricas reales generadas con `python -m rag.evaluate` sobre el benchmark verificado de **20 preguntas** (`16` en dominio cubriendo las 4 normas + `4` consultas trampa fuera de dominio) en [`data/eval/eval_report.json`](data/eval/eval_report.json) y analizadas en [`docs/EVALUACION_RAG.md`](docs/EVALUACION_RAG.md):

| Modo de Recuperación | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latencia Media (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BM25 solo** (léxico legal) | 0.6875 (11/16) | 0.9375 (15/16) | 1.0000 (16/16) | 0.8250 | 3.54 ms |
| **Semántico solo** (TF-IDF + LSA 256d) | 0.6250 (10/16) | 0.8750 (14/16) | 1.0000 (16/16) | 0.7708 | 3.51 ms |
| **Híbrido RRF** (BM25 + Semántico, `k=60`) | **0.8750 (14/16)** | **1.0000 (16/16)** | **1.0000 (16/16)** | **0.9271** | **3.64 ms** |

### Gates de Calidad del Pipeline Extremo a Extremo (20 Preguntas)

- **Recall@1 Híbrido RRF:** `0.8750` (**+18.75 puntos porcentuales** frente a BM25 solo y **+25.00 pp** frente a Semántico solo).
- **Recall@5 Híbrido RRF:** `1.0000` (gate `>= 0.85`).
- **MRR@5 Híbrido RRF:** `0.9271` (**+0.1021** sobre BM25 y **+0.1563** sobre Semántico).
- **Citation Rate (en dominio):** `1.0000` (`16/16` respuestas con citas verificadas `[Norma · Artículo · Pág.]`).
- **Abstention Accuracy (fuera de dominio):** `1.0000` (`4/4` — ceviche, Mundial Qatar 2022, Impuesto a la Renta SUNAT y PyTorch GPU rechazadas con `citations=[]`).
- **False Abstention Rate (en dominio):** `0.0000` (`0/16`).
- **Latencia media extremo a extremo (modo extractivo):** `9.10 ms` en CPU.

---

## Ejecución Local

### 1. Entorno virtual e instalación

```powershell
git clone https://github.com/Kiara1616/NormaVial.git
cd NormaVial
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 2. Reconstruir índice, evaluar y correr pruebas

El repositorio versiona los chunks auditados (`data/corpus/chunks.jsonl`), por lo que el índice híbrido se reconstruye en ~8–9 segundos sin descargar modelos pesados ni PDFs:

```powershell
# Reconstruir índice híbrido determinista en data/index/
python -m rag.retriever --build

# Ejecutar estudio de ablación y regenerar data/eval/eval_report.json
python -m rag.evaluate

# Ejecutar suite completa de pruebas automatizadas (ingesta + RAG + smoke UI)
pytest -v
```

### 3. Levantar la aplicación web con Streamlit

```powershell
streamlit run app.py
```

### 4. Ejecutar con Docker (puerto 7860, listo para Hugging Face Spaces)

```powershell
docker build -t normavial .
docker run --rm -p 7860:7860 normavial
```

Abre `http://localhost:7860` en tu navegador.

---

## Proveedores LLM Opcionales (Variables de Entorno)

NormaVial funciona **100 % sin claves API** gracias a su **Modo Extractivo Verificado** (`mode="extractive"`). Si deseas habilitar síntesis redactada por un LLM manteniendo el mismo guardrail anti-alucinación y verificación estricta de citas, define cualquiera de estas variables de entorno (se selecciona la primera disponible en orden de prioridad):

| Prioridad | Variable de Entorno | Proveedor | Modelo por Defecto (override) |
| --- | --- | --- | --- |
| 1 | `GROQ_API_KEY` | Groq API (OpenAI-compatible) | `llama-3.3-70b-versatile` (`GROQ_MODEL`) |
| 2 | `GEMINI_API_KEY` | Google Gemini REST API | `gemini-2.5-flash` (`GEMINI_MODEL`) |
| 3 | `HF_TOKEN` | Hugging Face Router Inference API | `mistralai/Mistral-7B-Instruct-v0.3` (`HF_MODEL`) |
| 4 | `OPENAI_API_KEY` | OpenAI / compatible (`OPENAI_BASE_URL`) | `gpt-4o-mini` (`OPENAI_MODEL`) |
| 5 (Default) | *(ninguna)* | **Modo Extractivo Verificado** (local) | Determinista offline, latencia ~9 ms |

Nunca guardes claves en el repositorio; configúralas únicamente en variables locales o en los *Secrets* de Hugging Face Spaces / Streamlit Cloud.

---

## Despliegue en la Nube Pública

### Opción A — Hugging Face Spaces (Gradio gratuito, automatizado)

- **URL en vivo:** [https://huggingface.co/spaces/kiarakiu/NormaVial](https://huggingface.co/spaces/kiarakiu/NormaVial)
- **Interfaz publicada:** [`hf_app.py`](hf_app.py) (Gradio SDK con las 3 vistas: *Consultar Norma*, *Explorar Normas* y *Metodología y Evaluación*).
- **Automatización:** en cada `push` a `main` o ejecución manual (`workflow_dispatch`), el workflow [`.github/workflows/deploy-hf.yml`](.github/workflows/deploy-hf.yml) inyecta el encabezado YAML de Spaces (`sdk: gradio`, `app_file: hf_app.py`), construye `requirements.txt` compatible con el Space y sincroniza el repositorio hacia `kiarakiu/NormaVial` usando el secreto `HF_TOKEN` y la variable `HF_SPACE_REPO`.
- **Modo sin claves:** si no se configuran `GROQ_API_KEY` o `GEMINI_API_KEY` en *Settings > Variables and secrets* del Space, opera de inmediato en **Modo Extractivo Verificado**.

### Opción B — Streamlit Community Cloud

- **URL en vivo:** [https://normavial-peru.streamlit.app/](https://normavial-peru.streamlit.app/)
- **Interfaz publicada:** [`app.py`](app.py) conectada a `Kiara1616/NormaVial` (rama `main`, Python `3.12`), con alternancia de tema claro/oscuro, panel de citas verificables y explorador de los 915 chunks.
- **Arranque rápido:** reconstruye automáticamente el índice híbrido determinista desde `data/corpus/chunks.jsonl` (~8–9 s, <120 MB RAM).

### Opción C — Contenedor Docker reproducible

- [`Dockerfile`](Dockerfile) empaqueta `app.py` sobre `python:3.12-slim` (usuario no privilegiado `UID 1000`, puerto `7860`, índice preconstruido durante `docker build`) y se verifica en cada ejecución de [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Entregables — Actividad Grupal 01-U3 (RAG)

| Entregable | Ubicación en el Repositorio | Descripción |
| --- | --- | --- |
| **Arquitectura técnica** | [`docs/ARQUITECTURA_RAG.md`](docs/ARQUITECTURA_RAG.md) | Capas de ingesta, BM25 + LSA + RRF, guardrail de abstención y router de generación |
| **Evaluación y ablación** | [`docs/EVALUACION_RAG.md`](docs/EVALUACION_RAG.md) · [`data/eval/eval_report.json`](data/eval/eval_report.json) | Benchmark de 20 preguntas, comparación BM25 vs Semántico vs Híbrido y gates cuantitativos |
| **Artículo técnico (Dev.to)** | [`ARTICLE_DRAFT.md`](ARTICLE_DRAFT.md) | Borrador editorial en primera persona listo para publicar (sin emojis, cifras auditadas) |
| **Guion de video (5:00 min)** | [`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) | Guion cronometrado exacto con bloques de demostración en vivo |
| **Checklist y enlaces de entrega** | [`docs/ENTREGA.md`](docs/ENTREGA.md) · [`LINKS_TEMPLATE.txt`](LINKS_TEMPLATE.txt) | Verificación completa de requisitos de la Actividad 01-U3 |
| **CI/CD y Contenedor** | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) · [`.github/workflows/deploy-hf.yml`](.github/workflows/deploy-hf.yml) · [`Dockerfile`](Dockerfile) | Pruebas automatizadas, gates cuantitativos, Docker check y sync a HF Spaces |

---

## Límites de Interpretación y Aviso Legal

- **Alcance documental:** NormaVial responde únicamente sobre los cuatro textos oficiales indexados (`D.S. N° 016-2009-MTC`, `D.S. N° 007-2016-MTC`, `D.S. N° 025-2021-MTC` y `Ley N° 27181`). No cubre ordenanzas municipales locales, reglamentos aeronáuticos/marítimos ni normas tributarias.
- **Edición SPIJ del Anexo I:** la edición SPIJ del `D.S. N° 016-2009-MTC` incluye el articulado completo y notas de referencia a los códigos del Anexo I; los cuadros tabulares estructurados indexados provienen de las tablas actualizadas del `D.S. N° 025-2021-MTC` (`M07`–`L07`, incl. `M20`, `G18`, `G28`, `G59`) y del `D.S. N° 007-2016-MTC` (`M40`).
- **Naturaleza informativa:** esta herramienta tiene fines académicos e informativos con citas textuales verificables. No reemplaza asesoría jurídica formal ni sustituye la verificación directa en el Diario Oficial *El Peruano* o el SPIJ.

## Licencia

Distribuido bajo licencia **MIT** ([`LICENSE`](LICENSE)). Los textos normativos indexados son documentos públicos oficiales del Estado Peruano (MTC / Congreso de la República / El Peruano / SPIJ vía `gob.pe`).
