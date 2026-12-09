# Arquitectura del Sistema RAG — NormaVial

Este documento describe la arquitectura técnica del motor **Retrieval-Augmented Generation (RAG)** de **NormaVial**, diseñado para responder consultas ciudadanas sobre la normativa oficial de tránsito terrestre del Perú con trazabilidad verificable por artículo y página, baja latencia en CPU y protección explícita contra alucinaciones.

---

## 1. Visión General y Diagrama de Flujo

NormaVial sigue una arquitectura desacoplada en cuatro capas reproducibles: **Ingesta estructural legal**, **Recuperación híbrida BM25 + LSA + RRF**, **Guardrail de abstención anti-alucinación** y **Generación con citas obligatorias** (multi-proveedor vía variables de entorno + fallback determinista offline).

```mermaid
flowchart LR
    PDFs["4 PDFs Oficiales MTC / Congreso (195 pags)"] --> Ingest["Ingesta Estructural Legal (rag/ingest.py)"]
    Ingest --> Corpus["Corpus Verificado: 915 chunks (data/corpus/chunks.jsonl)"]
    Corpus --> IndexBuild["Construccion de Indices (rag/retriever.py --build)"]
    IndexBuild --> BM25["Rama 1: BM25 Lexico Legal (5,552 terminos)"]
    IndexBuild --> LSA["Rama 2: TF-IDF word+char + SVD 256d L2"]

    UserQ["Consulta Ciudadana"] --> Norm["Normalizacion Legal y Sinonimos Viales"]
    Norm --> BM25
    Norm --> LSA
    BM25 --> RRF["Fusion Hibrida RRF (k=60, pool=20)"]
    LSA --> RRF
    RRF --> Guardrail["Guardrail Anti-Alucinacion (BM25 + Sem + Cobertura + Dominio)"]

    Guardrail -->|"Evidencia insuficiente / Fuera de dominio"| Abstain["Abstencion Explicita (status=abstained, citations=[])"]
    Guardrail -->|"Respaldo normativo verificado"| GenRouter["Router de Generacion (rag/generator.py)"]

    GenRouter -->|"GROQ / GEMINI / HF / OPENAI"| LLM["LLM con Prompt Estricto de Citas"]
    GenRouter -->|"Sin API key o fallback ante error"| Extractive["Modo Extractivo Verificado (determinista)"]

    LLM --> Output["RagResponse con Citas [Norma · Art. · Pag.] y URL gob.pe"]
    Extractive --> Output
    Output --> UI["Despliegue Web: Streamlit / Hugging Face Spaces"]
```

---

## 2. Capa 1: Ingesta Estructural Legal (`rag/ingest.py`)

El corpus oficial indexado proviene de cuatro normas peruanas descargadas directamente de **Gob.pe / MTC / Congreso**:

| `doc_id` | Norma Oficial | Páginas | Chunks | Cobertura Principal |
| --- | --- | ---: | ---: | --- |
| `ds_016_2009_mtc` | **D.S. N° 016-2009-MTC** (TUO del RNT) | 125 | 496 | Reglas de circulación, semáforos, peatones, alcoholemia, medidas preventivas, procedimiento sancionador |
| `ds_007_2016_mtc` | **D.S. N° 007-2016-MTC** (Licencias) | 32 | 244 | Clasificación A/B, requisitos A-I, vigencia, revalidación, escuelas de conductores, infracción M40 |
| `ds_025_2021_mtc` | **D.S. N° 025-2021-MTC** (Velocidades y Puntos) | 10 | 73 | Límites 30/50 km/h (Arts. 162, 163), tolerancia 5 km/h (Art. 168-A), Sistema por Puntos, Cuadro M07–L07 |
| `ley_27181` | **Ley N° 27181** (Ley General de Transporte) | 28 | 102 | Competencias del MTC y Municipalidades, responsabilidad civil, obligatoriedad del SOAT |
| **Total** | **4 normas oficiales** | **195** | **915** | **74 códigos únicos de infracción indexados** |

Cada chunk en `data/corpus/chunks.jsonl` conserva metadatos legales auditables: `chunk_id`, `doc_id`, `norma`, `titulo_norma`, `seccion`, `articulo`, `codigos_infraccion`, `pagina_inicio`, `pagina_fin`, `url_oficial` y `texto`.

---

## 3. Capa 2: Recuperador Híbrido Real (`rag/retriever.py`)

El motor `HybridLegalRetriever` persiste sus artefactos compactos en `data/index/` (`semantic_index.npz` de ~11.6 MB con embeddings `float32` y proyección SVD, más `index_bundle.pkl` de ~2.0 MB con el índice invertido BM25 y vectorizadores TF-IDF) validados por **SHA-256** del corpus. Si falta el índice o cambia `chunks.jsonl`, se reconstruye automáticamente en ~8 s; una vez persistido, carga en ~285 ms y responde en **3–5 ms por consulta en CPU**.

### 3.1 Rama 1 — BM25 Léxico Legal (Python + NumPy)

- **Implementación:** Okapi BM25 (`k1 = 1.5`, `b = 0.75`) con índice invertido en memoria y fórmula IDF estable tipo Lucene.
- **Preprocesamiento legal en español:**
  - Plegado Unicode NFKD de tildes y eliminación de stopwords mínimas (preservando números y siglas).
  - Normalización ligera de plurales en español (`hospitales -> hospital`, `luces -> luz`, `infracciones -> infraccion`, `peatones -> peaton`), reduciendo el vocabulario a 5,552 términos canónicos.
  - Expansión bidireccional de patrones legales: `M01 <-> M1`, `G05 <-> G5`, `A-IIa <-> A-II-a <-> Clase A Categoría II-a`, `Art. 162 <-> articulo 162`, `30 km/h -> 30_kmh`, `0,50 -> 0_5`.
- **Boosts deterministas por coincidencia exacta:**
  - **Códigos de infracción (`codigos_infraccion`):** impulso prioritario a chunks de `Cuadro de Infracciones` que tipifican el código citado y refuerzo escalado por especificidad ($1/\sqrt{|C|}$) en artículos que referencian múltiples códigos.
  - **Artículo explícito (`Artículo N`):** refuerzo cuando la consulta cita directamente un artículo.
  - **Norma explícita (`27181`, `025-2021`, `007-2016`, `016-2009`):** refuerzo multiplicativo limpio sobre el `doc_id` correspondiente.

### 3.2 Rama 2 — Búsqueda Vectorial Semántica (TF-IDF word+char_wb + LSA 256d L2)

- **Representación híbrida de subpalabras y n-gramas:** `FeatureUnion` de TF-IDF por palabras (`ngram_range=(1, 2)`, `max_features=7000`, `sublinear_tf=True`) y n-gramas de caracteres (`analyzer="char_wb"`, `ngram_range=(3, 5)`, `max_features=5000`, peso `0.65`) que capturan morfología española (`conducir/conductor/conducción`, `alcohólico/alcoholemia`).
- **Compresión densa determinista:** `TruncatedSVD(n_components=256, random_state=42)` con normalización L2 exacta ($\|v\|_2 = 1$) y producto punto en NumPy `float32` (similitud coseno en <1 ms).
- **Diccionario transparente de sinónimos viales (`DOMAIN_SYNONYMS`):** traduce lenguaje ciudadano coloquial peruano hacia terminología oficial MTC (*borracho -> alcohol/alcoholemia/dosaje*, *brevete -> licencia conducir*, *corralón/depósito -> internamiento DMV*, *colegio -> zona escolar*, *papeleta -> infracción/multa/UIT*, *pasarse la roja -> semáforo luz roja*, *celular -> dispositivo móvil*).
- **Justificación técnica:** evita descargas de modelos de 500 MB–1.5 GB en CI y contenedores gratuitos (Streamlit Cloud / Hugging Face Spaces CPU Basic), garantiza **100 % determinismo reproducible** y corre en <5 ms en CPU.

### 3.3 Fusión Híbrida — Reciprocal Rank Fusion (RRF)

Combina ambos rankings sobre el pool top-20 de cada rama (`k = 60`):

$$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{LSA}\}} \frac{\mathbb{I}[\text{rank}_r(d) \le P]}{60 + \text{rank}_r(d)}$$

El truncamiento al pool $P = \max(20, 2 \cdot \text{top\_k})$ evita que colas largas de baja relevancia en una rama diluyan un acierto Top-1/Top-2 de la otra rama. El método `retrieve(query, top_k, mode, doc_ids)` permite cambiar entre `"hybrid"`, `"bm25"` y `"semantic"` (para estudios de ablación) y filtrar por una o varias normas mediante `doc_ids`.

---

## 4. Capa 3: Guardrail de Abstención Anti-Alucinación (`rag/pipeline.py`)

Antes de invocar cualquier generador, `evaluate_abstention_guardrail(...)` evalúa cuatro señales sobre los fragmentos recuperados:

1. **Mejor puntaje BM25 (`top_bm25`)** en los chunks recuperados.
2. **Mejor similitud coseno LSA (`top_semantic`)** en los chunks recuperados.
3. **Cobertura léxica de la consulta (`token_coverage`)** en los top-3 chunks (incluyendo sinónimos viales).
4. **Ancla de dominio vial (`has_domain_anchor`)**: presencia de términos de tránsito terrestre, códigos de infracción, categorías de licencia o números de norma del corpus.

Si la consulta carece de ancla vial y no supera umbrales estrictos combinados (`bm25 >= 20.0`, `sem >= 0.58`, `coverage >= 0.60`), o si la evidencia recuperada es insuficiente (`bm25 < 6.0` y `sem < 0.42`), el pipeline **aborta la generación** y retorna `RagResponse(status="abstained", citations=[], abstention_reason=...)` con una explicación transparente en español.

---

## 5. Capa 4: Generación con Citas Obligatorias (`rag/generator.py`)

### 5.1 Proveedores LLM Opcionales vía Variables de Entorno

El sistema nunca almacena ni hardcodea credenciales. Detecta automáticamente el primer proveedor disponible en entorno vía `httpx` (timeout 20 s):

| Prioridad | Variable de Entorno | Proveedor / Endpoint | Modelo por Defecto (override) |
| --- | --- | --- | --- |
| 1 | `GROQ_API_KEY` | Groq OpenAI-compatible API | `llama-3.3-70b-versatile` (`GROQ_MODEL`) |
| 2 | `GEMINI_API_KEY` | Google Gemini REST API (`x-goog-api-key`) | `gemini-2.5-flash` (`GEMINI_MODEL`) |
| 3 | `HF_TOKEN` | Hugging Face Router Inference API | `mistralai/Mistral-7B-Instruct-v0.3` (`HF_MODEL`) |
| 4 | `OPENAI_API_KEY` | OpenAI / endpoint compatible (`OPENAI_BASE_URL`) | `gpt-4o-mini` (`OPENAI_MODEL`) |
| 5 (Fallback) | *(ninguna)* | **Modo Extractivo Verificado** (local) | Determinista offline (`mode="extractive"`) |

Todas las llamadas LLM usan un prompt del sistema estricto que prohíbe inventar artículos, montos o plazos y exige etiquetas `[Norma · Artículo · Pág.]` verificadas en cada afirmación, con post-verificación de citas y fallback automático al modo extractivo ante fallos de red, cuota o timeout.

### 5.2 Modo Extractivo Verificado (`mode="extractive"`)

Funciona sin dependencias externas ni claves API:
- Segmenta chunks de texto legal en párrafos/oraciones completas y chunks de `Cuadro de Infracciones` en entradas completas por código (`Código: M20 | ...`), evitando truncamientos a mitad de frase.
- Puntúa cada unidad según coincidencia directa con la consulta, sinónimos viales, código de infracción exacto, número de artículo y datos cuantitativos (`km/h`, `% UIT`, `puntos`, `años`, `días`, `grs./lt.`).
- Redacta una síntesis estructurada en viñetas donde cada afirmación lleva su cita exacta `[Norma · Artículo · Pág.]` y devuelve objetos `Citation` tipados con `url_oficial` directa a Gob.pe.

---

## 6. Despliegue en Streamlit y Hugging Face Spaces

La arquitectura está optimizada para ejecutarse en entornos CPU gratuitos (2 vCPU, 16 GB RAM en HF Spaces o Streamlit Community Cloud):
- **Cero descargas de modelos pesados en arranque:** carga el índice precalculado en `data/index/` en ~285 ms.
- **Uso de memoria mínimo:** <120 MB RAM en ejecución.
- **Operación segura sin secretos:** funciona en **Modo Extractivo Verificado** desde el primer despliegue y habilita síntesis generativa con solo configurar `GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` u `OPENAI_API_KEY` en los *Secrets* del Space.
