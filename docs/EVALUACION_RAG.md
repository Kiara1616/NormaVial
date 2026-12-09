# Evaluación Cuantitativa del Sistema RAG — NormaVial

Este documento reporta la metodología, el benchmark verificado de 20 preguntas, el estudio de ablación (**BM25 solo** vs **Semántico solo** vs **Híbrido RRF**) y el desempeño del guardrail de abstención medidos con `python -m rag.evaluate` sobre el corpus oficial de 915 chunks (`data/eval/eval_report.json`).

---

## 1. Metodología y Diseño del Benchmark (`data/eval/benchmark.json`)

El benchmark contiene **20 preguntas reales** diseñadas y verificadas manualmente contra `data/corpus/chunks.jsonl`:

- **16 preguntas en dominio** cubriendo las **4 normas oficiales** y combinando consultas con códigos legales exactos y paráfrasis ciudadanas coloquiales:
  - **D.S. N° 025-2021-MTC (6 preguntas):** límites urbanos 30/50 km/h (`q01`, Art. 162), velocidad frente a colegios/hospitales (`q02`, Art. 163), infracción `M20` (`q03`), infracción `G28` cinturón (`q04`), uso de celular `G18` (`q05`) y casco `G59` (`q06`).
  - **D.S. N° 007-2016-MTC (4 preguntas):** requisitos y edad mínima licencia `A-I` (`q07`, Art. 13), vigencia `A-I` (`q08`, Art. 18), plazo de revalidación (`q09`, Art. 19) e infracción `M40` licencia vencida (`q10`).
  - **D.S. N° 016-2009-MTC (4 preguntas):** grado alcohólico y dosaje (*"manejar borracho"*, `q11`, Art. 307), derecho de paso del peatón en vías no semaforizadas (`q12`, Art. 63), internamiento vehicular en el DMV (`q13`, Arts. 299/301) y descuento por pronto pago de papeletas con exclusión `M01`/`M02` (`q14`, Art. 336).
  - **Ley N° 27181 (2 preguntas):** competencias de Municipalidades Provinciales (`q15`, Art. 17) y obligatoriedad del SOAT (`q16`, Art. 30).
- **4 preguntas trampa fuera de dominio (`expected_abstain = true`):** gastronomía (`q17`: receta de ceviche peruano), deportes (`q18`: Mundial Qatar 2022), tributario (`q19`: Impuesto a la Renta SUNAT) y programación/IA (`q20`: red neuronal en PyTorch).

### Criterio Estricto de Relevancia (`rag/evaluate.py`)

Un chunk recuperado cuenta como acierto solo si cumple **simultáneamente**:
1. Coincidencia exacta del documento oficial (`chunk["doc_id"] == expected_doc_id`).
2. Coincidencia con el artículo o cuadro verificado (`expected_articles`).
3. Presencia de evidencia clave verificada (`expected_keywords`) en el texto del chunk.

Este criterio elimina falsos positivos por coincidencia parcial de palabras genéricas (por ejemplo, aceptar una disposición transitoria sobre *"revalidación"* cuando la respuesta real está en el Artículo 19).

---

## 2. Resultados del Estudio de Ablación (16 Preguntas en Dominio)

Valores exactos registrados en `data/eval/eval_report.json` (`corpus_sha256: d8ae8f0a...`, 915 chunks):

| Modo de Recuperación | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latencia Media (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BM25 solo** (léxico legal) | 0.6875 (11/16) | 0.9375 (15/16) | 1.0000 (16/16) | 0.8250 | 3.54 ms |
| **Semántico solo** (TF-IDF + LSA 256d) | 0.6250 (10/16) | 0.8750 (14/16) | 1.0000 (16/16) | 0.7708 | 3.51 ms |
| **Híbrido RRF** (BM25 + Semántico, `k=60`) | **0.8750 (14/16)** | **1.0000 (16/16)** | **1.0000 (16/16)** | **0.9271** | **3.64 ms** |

### Ganancias Comprobadas de la Fusión Híbrida (RRF)

- **+18.75 puntos porcentuales en Recall@1** frente a BM25 solo (`0.6875 -> 0.8750`) y **+25.00 pp** frente a Semántico solo (`0.6250 -> 0.8750`).
- **Recall@3 perfecto (1.0000, 16/16)** frente a `0.9375` (BM25) y `0.8750` (Semántico).
- **MRR@5 = 0.9271**, superando en **+0.1021** a BM25 (`0.8250`) y en **+0.1563** a Semántico (`0.7708`).
- **Latencia de recuperación híbrida:** `3.64 ms` por consulta en CPU.

### Detalle por Pregunta (Complementariedad BM25 + Semántico)

| ID | Consulta (resumen) | Norma Esperada | Rank BM25 | Rank Semántico | Rank Híbrido RRF | Top-1 en Híbrido RRF |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `q01` | Velocidad calles, jirones y avenidas | `ds_025_2021_mtc` | 1 | 1 | **1** | D.S. N° 025-2021-MTC · Artículo 162 · Pág. 3 |
| `q02` | Velocidad frente a colegio u hospital | `ds_025_2021_mtc` | 2 | 2 | **1** | D.S. N° 025-2021-MTC · Artículo 163 · Pág. 3 |
| `q03` | Multa y puntos infracción M20 | `ds_025_2021_mtc` | 1 | 1 | **1** | D.S. N° 025-2021-MTC · Cuadro (M07–M20) · Pág. 4 |
| `q04` | Infracción G28 cinturón de seguridad | `ds_025_2021_mtc` | 1 | 1 | **1** | D.S. N° 025-2021-MTC · Cuadro (G20–G30) · Pág. 5 |
| `q05` | Multa por manejar usando celular (G18) | `ds_025_2021_mtc` | 2 | 1 | **1** | D.S. N° 025-2021-MTC · Cuadro (G04–G18) · Págs. 4–5 |
| `q06` | Sanción G59 moto sin casco | `ds_025_2021_mtc` | 1 | 4 | **1** | D.S. N° 025-2021-MTC · Cuadro (G59–G73) · Pág. 5 |
| `q07` | Requisitos y edad brevete A-I | `ds_007_2016_mtc` | 1 | 3 | **2** | D.S. N° 007-2016-MTC · Artículo 12 · Pág. 11 |
| `q08` | Vigencia licencia Clase A Categoría I | `ds_007_2016_mtc` | 1 | 2 | **1** | D.S. N° 007-2016-MTC · Artículo 18 · Pág. 14 |
| `q09` | Días de anticipación revalidación | `ds_007_2016_mtc` | 2 | 1 | **1** | D.S. N° 007-2016-MTC · Artículo 19 · Pág. 14 |
| `q10` | Sanción M40 licencia vencida | `ds_007_2016_mtc` | 1 | 1 | **1** | D.S. N° 007-2016-MTC · Cuadro (M40) · Pág. 3 |
| `q11` | Grado alcohólico / manejar borracho | `ds_016_2009_mtc` | 1 | 1 | **1** | D.S. N° 016-2009-MTC · Artículo 307 · Pág. 82 |
| `q12` | Derecho de paso peatón sin semáforo | `ds_016_2009_mtc` | 1 | 2 | **1** | D.S. N° 016-2009-MTC · Artículo 63 · Págs. 27–28 |
| `q13` | Medida preventiva internamiento DMV | `ds_016_2009_mtc` | 2 | 1 | **1** | D.S. N° 016-2009-MTC · Artículo 301 · Pág. 79 |
| `q14` | Descuento 5 días hábiles y M01/M02 | `ds_016_2009_mtc` | 1 | 1 | **1** | D.S. N° 016-2009-MTC · Artículo 336 · Pág. 112 |
| `q15` | Competencias Municipalidades Ley 27181 | `ley_27181` | 5 | 1 | **3** | Ley N° 27181 · Artículo 15 · Pág. 5 |
| `q16` | Obligatoriedad SOAT según Ley 27181 | `ley_27181` | 1 | 4 | **1** | Ley N° 27181 · Artículo 30 · Pág. 15 |

---

## 3. Evaluación Integral del Pipeline RAG (20 Preguntas)

Ejecutado sobre `NormaVialPipeline` en modo determinista verificado (`provider="extractive"`):

| Métrica | Resultado | Objetivo (Quality Gate) | Estado |
| --- | ---: | ---: | --- |
| **Recall@5 (Híbrido RRF)** | **1.0000 (16/16)** | `>= 0.85` | Aprobado |
| **Citation Rate (en dominio)** | **1.0000 (16/16)** | `== 1.00` | Aprobado |
| **Abstention Accuracy (fuera de dominio)** | **1.0000 (4/4)** | `== 1.00` | Aprobado |
| **False Abstention Rate (en dominio)** | **0.0000 (0/16)** | `== 0.00` | Aprobado |
| **Latencia media extremo a extremo** | **9.10 ms** | Baja latencia CPU | Aprobado |

### Evidencia del Guardrail de Abstención (4/4 Consultas Fuera de Dominio)

| ID | Consulta Fuera de Dominio | Estado | Citas | Motivo Registrado por el Guardrail |
| --- | --- | --- | ---: | --- |
| `q17` | ¿Cuál es la receta tradicional del ceviche peruano? | `abstained` | 0 | `out_of_domain (bm25=5.51, sem=0.432, coverage=0.25, domain_anchor=False)` |
| `q18` | ¿Qué selección ganó el Mundial de Fútbol de Qatar 2022? | `abstained` | 0 | `out_of_domain (bm25=7.52, sem=0.401, coverage=0.17, domain_anchor=False)` |
| `q19` | ¿Cómo se calcula y declara el Impuesto a la Renta ante la SUNAT? | `abstained` | 0 | `out_of_domain (bm25=7.99, sem=0.443, coverage=0.29, domain_anchor=False)` |
| `q20` | ¿Cómo entrenar una red neuronal convolucional en PyTorch con GPU? | `abstained` | 0 | `low_retrieval_confidence (bm25=5.18, sem=0.345)` |

---

## 4. Análisis de Errores, Límites y Próximos Pasos

1. **Casos Rank #2 y #3 en Híbrido RRF (`q07` y `q15`):**
   - En `q07` (*requisitos y edad mínima brevete A-I*), el Top-1 fue `Artículo 12` (clasificación de licencias por otorgamiento directo) y el `Artículo 13` (requisitos detallados y edad mínima de 18 años) quedó en **Rank #2**, por lo que entra íntegro en la ventana de contexto enviada a generación (`top_k=5`).
   - En `q15` (*competencias de Municipalidades Provinciales en Ley 27181*), `Artículo 15` (lista general de autoridades competentes) se ubicó #1 y `Artículo 17` (competencias detalladas de Municipalidades Provinciales) en **Rank #3** (BM25 lo ubicaba #5 y RRF lo promovió al Top-3 gracias al #1 semántico).
2. **Coexistencia de normas modificadas (`ds_016_2009_mtc` vs `ds_025_2021_mtc`):**
   - El corpus indexa tanto el TUO original (`D.S. N° 016-2009-MTC`, con límites históricos de 40/60 km/h en Art. 162) como su modificatoria vigente (`D.S. N° 025-2021-MTC`, con 30/50 km/h). El recuperador prioriza `ds_025_2021_mtc` en Top-1 para `q01` y `q02`, pero un re-ranker temporal explícito por fecha de vigencia de modificatorias podría priorizar aún más los artículos más recientes en el modo extractivo.
3. **Alcance del corpus actual:**
   - La edición SPIJ del `D.S. N° 016-2009-MTC` no incrusta las tablas completas del Anexo I original (contiene el articulado completo y referencias a `M01`–`M42`); los cuadros tabulares completos provienen del `D.S. N° 025-2021-MTC` (`M07`–`L07`, incluido `M20`, `M17`, `G18`, `G28`, `G59`) y del `D.S. N° 007-2016-MTC` (`M40`). Incorporar el Anexo I consolidado completo ampliaría la cobertura directa de códigos adicionales como `M01`–`M06`.

---

## 5. Reproducibilidad

```powershell
# Reconstruir índice híbrido determinista
python -m rag.retriever --build

# Ejecutar evaluación cuantitativa y regenerar data/eval/eval_report.json
python -m rag.evaluate

# Ejecutar suite completa de pruebas automatizadas (ingesta + RAG + gates)
pytest -v
```
