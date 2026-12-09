<!--
Título sugerido para Dev.to:
NormaVial: cómo construí un asistente RAG verificable sobre normativa oficial de tránsito del Perú sin inventar artículos

Tags recomendados en Dev.to (máximo 4):
python, rag, ai, opensource
-->

# NormaVial: cómo construí un asistente RAG verificable sobre normativa oficial de tránsito del Perú sin inventar artículos

La mayoría de los tutoriales sobre **Retrieval-Augmented Generation (RAG)** se resuelven en cuarenta líneas: cargas unos PDFs con un lector genérico, los partes cada 1.000 caracteres, los pasas a un índice vectorial y conectas un LLM. Cuando intenté aplicar esa receta sobre las normas oficiales de tránsito del Perú, el primer problema ni siquiera vino del modelo de lenguaje: vino de los propios PDFs oficiales.

Al inspeccionar el PDF del **D.S. N° 025-2021-MTC** descargado directamente de `gob.pe` (el recorte del Diario Oficial *El Peruano* que fijó los límites urbanos de 30 km/h y 50 km/h y reguló el sistema de control de licencias por puntos), descubrí que la página 1 empezaba con otra norma completamente ajena: el **D.S. N° 039-2021-RE**, del Ministerio de Relaciones Exteriores, sobre el pago de cuotas internacionales para SENASA. Y al final de la página 10, justo después del código de publicación del decreto del MTC, venía pegada la **R.M. N° 692-2021-MTC/01.03**, una resolución sobre concesión de telecomunicaciones para una empresa de televisión. Si hubiera metido ese archivo tal cual en un RAG ingenuo, habría indexado 7.654 caracteres de normas ajenas al tránsito terrestre bajo la etiqueta del Reglamento Nacional de Tránsito.

Así nació **NormaVial**, la continuación natural de mi proyecto anterior [VíaSegura](https://github.com/Kiara1616/ViaSegura). Mientras VíaSegura permite explorar la siniestralidad vial observada en el país, NormaVial responde la pregunta complementaria: qué dice exactamente la norma oficial vigente sobre límites de velocidad, infracciones, licencias, alcoholemia, SOAT y competencias institucionales, siempre con cita verificable por norma, artículo y página, y con una regla explícita para abstenerse cuando la pregunta no tiene sustento en el corpus.

- [Aplicación en vivo en Hugging Face Spaces](https://huggingface.co/spaces/kiarakiu/NormaVial)
- [Aplicación en vivo en Streamlit Community Cloud](https://normavial-peru.streamlit.app/)
- [Código fuente en GitHub](https://github.com/Kiara1616/NormaVial)
- [Workflows de GitHub Actions](https://github.com/Kiara1616/NormaVial/actions)
- [Portal de normas del MTC](https://www.gob.pe/mtc)

---

## El verdadero problema no era conectar un LLM

Cuando una persona pregunta en español cotidiano *"qué pasa si manejo borracho"*, *"cuál es la multa por usar celular"* o *"cuánto dura el brevete A-I"*, un LLM genérico suele responder con seguridad aparente, pero mezclando reglamentos de otros países, cifras desactualizadas (como los límites urbanos antiguos de 40 y 60 km/h) o códigos de infracción inventados.

En un dominio legal, una respuesta "casi correcta" es peor que no responder. Por eso fijé cuatro requisitos técnicos antes de escribir una sola línea de interfaz:

1. **Trazabilidad exacta:** ninguna afirmación sin etiqueta verificable `[Norma · Artículo · Pág.]` y enlace directo al documento oficial en `gob.pe`.
2. **Abstención explícita:** si la consulta está fuera del ámbito de tránsito terrestre o la evidencia recuperada es débil, el sistema debe negarse a responder y devolver cero citas, en lugar de improvisar.
3. **Evaluación medible:** un benchmark cerrado con métricas de recuperación (`Recall@1`, `Recall@3`, `Recall@5`, `MRR@5`) y un estudio de ablación real para comprobar si el diseño híbrido realmente aportaba valor.
4. **Operación determinista en CPU gratuito:** la aplicación tenía que arrancar en pocos segundos, consumir poca memoria y funcionar incluso sin claves API de pago configuradas, usando un modo extractivo verificado como respaldo offline.

---

## Primero audité los cuatro PDFs; después diseñé el chunking

Descargué cuatro documentos oficiales directamente de `gob.pe` (MTC y Congreso de la República), sumando **195 páginas oficiales**:

| Norma oficial | Páginas | Chunks limpios | Qué cubre |
| --- | ---: | ---: | --- |
| **D.S. N° 016-2009-MTC** (TUO del RNT, edición SPIJ) | 125 | 496 | Reglas de circulación, semáforos, derecho de paso del peatón, alcoholemia (Art. 307), internamiento vehicular (Art. 301) y descuento por pronto pago (Art. 336) |
| **D.S. N° 007-2016-MTC** (Licencias, *El Peruano*) | 32 | 244 | Clasificación A/B, requisitos y edad mínima A-I (Art. 13), vigencia (Art. 18), revalidación (Art. 19), anexos de escuelas y la infracción `M40` |
| **D.S. N° 025-2021-MTC** (Velocidades y Puntos, *El Peruano*) | 10 | 73 | Límites urbanos de 30/50 km/h (Arts. 162 y 163), tolerancia de 5 km/h (Art. 168-A), control por puntos y Cuadro de Infracciones (`M07` a `L07`, incluidos `M20`, `G18`, `G28` y `G59`) |
| **Ley N° 27181** (Ley General de Transporte, SPIJ) | 28 | 102 | Competencias del MTC y Municipalidades Provinciales (Arts. 15 a 18) y obligatoriedad del SOAT (Art. 30) |
| **Total** | **195** | **915** | **74 códigos únicos de infracción (`M`/`G`/`L`)** |

Antes de fragmentar el texto, tuve que resolver problemas muy concretos de maquetación en *El Peruano* y en el SPIJ:

- **Normas vecinas incrustadas en `D.S. N° 025-2021-MTC`:** recorté el 100 % del `D.S. N° 039-2021-RE` en la página 1 (28 segmentos, 3.302 caracteres) y el 100 % de la `R.M. N° 692-2021-MTC/01.03` en la página 10 (15 segmentos, 4.352 caracteres).
- **Lectura en doble columna y tablas de ancho completo:** en `D.S. N° 007-2016-MTC` y `D.S. N° 025-2021-MTC`, una lectura lineal simple mezcla la línea 1 de la columna izquierda con la línea 1 de la columna derecha. Separé los bloques por columna (izquierda a derecha, arriba hacia abajo) y detecté las tablas de ancho completo del Anexo I (32 filas en págs. 4 y 5 del `D.S. N° 025-2021-MTC`, más 1 fila de `M40` en pág. 3 y 27 filas de anexos ECSAL/Escuelas en págs. 31 y 32 del `D.S. N° 007-2016-MTC`).
- **Ligaduras rotas y ruido repetitivo:** normalicé **364 ligaduras** en `D.S. N° 007-2016-MTC` donde el PDF separaba palabras como `certifi cados`, omití la página en blanco número 2 del mismo archivo, y eliminé **127 cabeceras y pies repetitivos** (85 en `Ley N° 27181`, 31 en `D.S. N° 007-2016-MTC` y 11 en `D.S. N° 025-2021-MTC`).
- **Falsos positivos en códigos de infracción:** en el Artículo 9 del reglamento de licencias aparecen categorías vehiculares `M1`, `M2`, `M3` y `L5`. Si el extractor de códigos no distingue entre "vehículos de la categoría M1" y "la infracción M01", contamina la búsqueda de sanciones. Escribí filtros contextuales y pruebas unitarias específicas para asegurar que el Artículo 9 devuelva cero códigos de infracción falsos.

El resultado quedó guardado en `data/corpus/chunks.jsonl` y auditado en `data/corpus/corpus_manifest.json`: **915 chunks** respetando límites de artículos, disposiciones y filas de tablas, con una longitud mediana de **716 caracteres** (mínimo 103, percentil 95 de 1.369 y máximo 1.457). Además dejé documentada una limitación importante: la edición SPIJ del `D.S. N° 016-2009-MTC` contiene el articulado completo y referencias a los códigos del Anexo I, pero sus tablas originales viven como enlace externo del SPIJ; los cuadros tabulares completos que indexa NormaVial provienen de las tablas actualizadas del `D.S. N° 025-2021-MTC` y del `D.S. N° 007-2016-MTC`.

---

## Una estructura que pueda mantener sin perderme en app.py

En proyectos previos aprendí que meter ingesta, recuperación, evaluación y vistas en un solo archivo termina frenando cualquier prueba seria. En NormaVial separé el motor RAG puro de la interfaz web de Streamlit:

```text
NormaVial/
|-- app.py                         # Interfaz web Streamlit (3 pestanas + tema claro/oscuro)
|-- hf_app.py                      # Interfaz web Gradio para Hugging Face Spaces (nivel gratuito)
|-- Dockerfile                     # Contenedor Python 3.12-slim reproducible (puerto 7860)
|-- requirements.txt               # Dependencias de ejecucion (CPU ligero)
|-- requirements-dev.txt           # Dependencias de pruebas (pytest)
|-- rag/
|   |-- ingest.py                  # Descarga, limpieza estructural y auditoria de los 4 PDFs
|   |-- retriever.py               # Indice hibrido BM25 + TF-IDF/LSA 256d + fusion RRF
|   |-- generator.py               # Router multi-proveedor LLM + Modo Extractivo Verificado
|   |-- pipeline.py                # Orquestacion y guardrail anti-alucinacion
|   `-- evaluate.py                # Benchmark de 20 preguntas, ablacion y quality gates
|-- data/
|   |-- corpus/
|   |   |-- chunks.jsonl           # 915 chunks auditados (versionados en Git)
|   |   `-- corpus_manifest.json   # Hashes SHA-256, estadisticas y hallazgos de limpieza
|   `-- eval/
|       |-- benchmark.json         # 16 preguntas en dominio + 4 fuera de dominio
|       `-- eval_report.json       # Metricas reproducibles de ablacion y gates
|-- docs/
|   |-- ARQUITECTURA_RAG.md
|   |-- EVALUACION_RAG.md
|   `-- ENTREGA.md
|-- tests/
|   |-- test_ingest.py             # Integridad del corpus, limpieza y cero normas ajenas
|   |-- test_rag_pipeline.py       # Recuperacion, citas, abstencion y gates cuantitativos
|   `-- test_app_smoke.py          # Pruebas smoke de la interfaz Streamlit
`-- .github/workflows/
    |-- ci.yml                     # Build del indice, evaluacion, pytest y Docker check
    `-- deploy-hf.yml              # Sincronizacion automatica hacia Hugging Face Spaces
```

El flujo completo de cada consulta sigue un recorrido lineal y auditable:

```text
Consulta ciudadana
       ↓
Normalizacion legal + sinonimos viales (brevete -> licencia, borracho -> alcoholemia)
       ↓
Recuperacion en paralelo: BM25 lexico legal (5.552 terminos) + TF-IDF word/char + LSA 256d L2
       ↓
Fusion hibrida Reciprocal Rank Fusion (RRF, k=60, pool top-20)
       ↓
Guardrail anti-alucinacion (BM25 + similitud coseno + cobertura lexica + ancla vial)
       ↓
  [Sin respaldo]  -> Abstencion explicita (status=abstained, citations=[])
  [Con respaldo]  -> Router de generacion (GROQ / GEMINI / HF / OPENAI o Modo Extractivo Verificado)
       ↓
Respuesta con citas exactas [Norma · Articulo · Pag.] + enlace directo a gob.pe
```

---

## Por qué búsqueda híbrida (BM25 + semántica con RRF) en lugar de un solo índice

Las consultas legales combinan dos extremos opuestos. Por un lado, hay búsquedas literales donde importa el código exacto (`M20`, `G28`, `M40`, `Artículo 162`, `Ley 27181`). Por otro lado, hay consultas ciudadanas con sinónimos y paráfrasis (*"manejar borracho"*, *"usar el celular con la mano"*, *"frente a un colegio u hospital"*).

Construí dos ramas complementarias que corren 100 % en CPU sin descargar modelos gigantes:

1. **Rama léxica (Okapi BM25):** con normalización de tildes, plurales en español (`hospitales -> hospital`, `infracciones -> infraccion`) y expansión de patrones legales (`M1 <-> M01`, `A-IIa <-> A-II-a`, `Art. 162 <-> articulo 162`), sobre un vocabulario de 5.552 términos canónicos y refuerzos deterministas cuando el usuario menciona explícitamente un código de infracción, un artículo o una norma.
2. **Rama semántica ligera (TF-IDF word+char_wb + TruncatedSVD 256d L2):** combina n-gramas de palabras `(1, 2)` con n-gramas de caracteres `(3, 5)` para capturar morfología española (`alcohólico`/`alcoholemia`, `conducir`/`conductor`), proyectados a 256 dimensiones normalizadas en L2, apoyados por un diccionario explícito de sinónimos viales peruanos (`brevete`, `papeleta`, `corralón`, `pasarse la roja`).
3. **Fusión híbrida con Reciprocal Rank Fusion (RRF):** combina el pool top-20 de ambas ramas con `k = 60`, sin tener que calibrar a mano escalas incompatibles entre BM25 y similitud coseno.

Elegí `TF-IDF + LSA 256d` en lugar de un modelo transformer de embeddings de 500 MB a 1,5 GB por una razón práctica: en CI y contenedores gratuitos de Hugging Face Spaces o Streamlit Cloud, este índice se reconstruye desde `chunks.jsonl` en unos 8 a 9 segundos, pesa ~13,5 MB en disco (`semantic_index.npz` + `index_bundle.pkl`), ocupa menos de 120 MB de RAM y responde en **3,64 milisegundos** en CPU, con 100 % de determinismo.

Para comprobar si la fusión híbrida realmente valía la pena, armé un benchmark verificado de **20 preguntas** (`16` en dominio cubriendo las cuatro normas + `4` preguntas trampa fuera de dominio) con un criterio estricto de acierto: un chunk solo cuenta como relevante si coincide simultáneamente en `doc_id`, artículo o cuadro esperado y evidencia clave verificada. Estos son los números reales registrados en `data/eval/eval_report.json`:

| Modo de recuperación | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latencia media (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BM25 solo** (léxico legal) | 0,6875 (11/16) | 0,9375 (15/16) | 1,0000 (16/16) | 0,8250 | 3,54 ms |
| **Semántico solo** (TF-IDF + LSA 256d) | 0,6250 (10/16) | 0,8750 (14/16) | 1,0000 (16/16) | 0,7708 | 3,51 ms |
| **Híbrido RRF** (BM25 + Semántico, `k=60`) | **0,8750 (14/16)** | **1,0000 (16/16)** | **1,0000 (16/16)** | **0,9271** | **3,64 ms** |

El resultado del estudio de ablación fue muy claro:

- La fusión híbrida RRF gana **+18,75 puntos porcentuales en Recall@1** frente a BM25 solo (`0,6875 -> 0,8750`) y **+25,00 puntos porcentuales** frente a Semántico solo (`0,6250 -> 0,8750`).
- Alcanza **Recall@3 de 1,0000 (16/16)** y **MRR@5 de 0,9271**, superando en `+0,1021` a BM25 y en `+0,1563` a la rama semántica.
- La complementariedad se ve caso por caso: en la pregunta sobre casco en motocicleta (`q06`, código `G59`) y en obligatoriedad del SOAT (`q16`, Ley 27181), la rama semántica sola caía al puesto 4 mientras BM25 acertaba en el puesto 1; en cambio, en la consulta coloquial sobre manejar usando celular (`q05`, `G18`), plazo de revalidación (`q09`, Art. 19) e internamiento en el depósito (`q13`, Art. 301), BM25 quedaba en el puesto 2 y la rama semántica subía el artículo exacto al primer lugar. Al combinarlas con RRF, 14 de 16 consultas quedaron en el puesto 1 y las 2 restantes (`q07` en puesto 2 y `q15` en puesto 3) entraron igualmente dentro del contexto enviado a generación.

---

## Evitar alucinaciones: citas obligatorias y abstención explícita

Recuperar bien es solo la mitad del problema. Antes de generar cualquier texto, `rag/pipeline.py` ejecuta un guardrail de abstención que revisa cuatro señales conjuntas: puntaje máximo BM25, similitud coseno LSA, cobertura léxica de la consulta en los tres mejores fragmentos y presencia de un ancla de dominio vial (términos de tránsito, códigos `M/G/L`, categorías de licencia o números de norma).

Si la consulta no tiene ancla de dominio y tampoco cruza umbrales estrictos combinados (`bm25 >= 20,0`, `sem >= 0,58` y `coverage >= 0,60`), o si la confianza global es baja (`bm25 < 6,0` y `sem < 0,42`), el pipeline corta la ejecución y responde de forma transparente que no encontró respaldo suficiente en las cuatro normas indexadas, devolviendo `status="abstained"` y `citations=[]`.

En el benchmark de 20 preguntas, las cuatro consultas fuera de dominio (receta de ceviche peruano, ganador del Mundial Qatar 2022, Impuesto a la Renta ante la SUNAT y entrenamiento de una red neuronal en PyTorch) fueron rechazadas con **100 % de precisión (`abstention_accuracy = 1,0000`, 4/4)** y **0 % de falsas abstenciones (`false_abstention_rate = 0,0000`, 0/16)** en las preguntas válidas.

Para la etapa de redacción, `rag/generator.py` detecta automáticamente si hay alguna clave configurada en entorno (`GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` u `OPENAI_API_KEY`) con un prompt estricto que prohíbe inventar datos y post-verifica las citas devueltas. Si no existe ninguna clave o falla el proveedor externo por red o cuota, cae automáticamente al **Modo Extractivo Verificado**, que arma viñetas directamente desde las oraciones o filas completas del Cuadro de Infracciones con sus citas `[Norma · Artículo · Pág.]`. En las 16 preguntas en dominio evaluadas con el modo extractivo, la tasa de citas verificadas fue **1,0000 (16/16)** con una latencia media extremo a extremo de **9,10 ms**.

---

## Qué puede explorar alguien en NormaVial

La interfaz en `app.py` está organizada en tres pestañas pensadas para que cualquier persona pueda tanto consultar una duda puntual como auditar de dónde salió cada respuesta:

1. **Consultar Norma:** permite escribir una pregunta en lenguaje natural o probar ejemplos rápidos, filtrar opcionalmente por una o varias normas, elegir el modo de recuperación (`hybrid`, `bm25` o `semantic`) y ver la respuesta acompañada de tarjetas de citas verificables con enlaces directos a `gob.pe` y un bloque desplegable con los fragmentos exactos recuperados y sus puntajes BM25, semántico y RRF.
2. **Explorar Normas:** funciona como visor directo de los 915 chunks auditados, con filtros por norma oficial, búsqueda de texto y filtrado por cualquiera de los 74 códigos únicos de infracción (`M`, `G`, `L`).
3. **Metodología y Evaluación:** expone en vivo el manifiesto del corpus (`corpus_manifest.json`), los hallazgos reales de limpieza de *El Peruano*, la tabla comparativa del estudio de ablación (`eval_report.json`) y el detalle de los gates de calidad.

Además incluye alternancia entre tema claro y oscuro y muestra en todo momento si está respondiendo en Modo Extractivo Verificado o mediante un proveedor LLM configurado por variables de entorno.

---

## Pruebas, Docker y automatización

Para que el proyecto no dependa de "en mi máquina funciona", automaticé las verificaciones en dos niveles:

- **Suite de pruebas (`pytest -v`):**
  - `tests/test_ingest.py` valida el esquema de los 915 chunks, los rangos de páginas, la ausencia total de `039-2021-RE`, `SENASA`, `692-2021-MTC/01.03`, ligaduras rotas y cabeceras de *El Peruano* / SPIJ, y la ausencia de falsos positivos de infracciones en el Artículo 9 de licencias.
  - `tests/test_rag_pipeline.py` valida la normalización legal, el filtro por `doc_id`, las citas verificadas, las 4 abstenciones fuera de dominio, la resiliencia sin API keys y los gates cuantitativos (`Recall@5 >= 0,85`, `abstention_accuracy == 1,0`, `false_abstention_rate == 0,0` y `citation_rate == 1,0`).
  - `tests/test_app_smoke.py` verifica que la aplicación Streamlit cargue correctamente y responda sin errores.
- **GitHub Actions (`.github/workflows/ci.yml`):** en cada `push` y `pull_request` sobre `main`, instala dependencias en Python 3.12, verifica la compilación de `app.py` y `rag/`, reconstruye el índice con `python -m rag.retriever --build`, ejecuta `python -m rag.evaluate`, comprueba los gates cuantitativos, corre `pytest -v` y construye la imagen Docker (`docker build -t normavial:ci .`) para validar el contenedor del puerto `7860`.

Una decisión práctica de repositorio fue mantener versionados en Git `data/corpus/chunks.jsonl` (~1,18 MB), `corpus_manifest.json`, `benchmark.json` y `eval_report.json`, mientras `.gitignore` excluye los PDFs originales (`data/raw/*.pdf`) y los índices binarios (`data/index/*.npz`, `*.pkl`). Así el repositorio sigue liviano y tanto CI como Docker reconstruyen el índice híbrido determinista en menos de 10 segundos.

---

## Del repositorio a la nube pública (Hugging Face Spaces y Streamlit)

Para publicar la aplicación en la nube pública sin depender de planes de pago, separé el núcleo RAG (`rag/`) de dos interfaces ligeras que comparten exactamente el mismo motor de recuperación, citas y abstención:

- **Hugging Face Spaces ([kiarakiu/NormaVial](https://huggingface.co/spaces/kiarakiu/NormaVial)):** como el SDK Docker pasó a requerir plan de pago en Spaces, publiqué una interfaz dedicada en `hf_app.py` con el **SDK gratuito de Gradio**. El workflow `.github/workflows/deploy-hf.yml` sincroniza el proyecto automáticamente en cada `push` a `main`, anteponiendo el encabezado YAML de Spaces (`sdk: gradio`, `app_file: hf_app.py`) con `HF_TOKEN` y `HF_SPACE_REPO`.
- **Streamlit Community Cloud ([normavial-peru.streamlit.app](https://normavial-peru.streamlit.app/)):** conectado directamente a la rama `main` y a `app.py`, reconstruyendo el índice híbrido desde `data/corpus/chunks.jsonl` en el primer arranque.
- **Contenedor reproducible (`Dockerfile`):** usa `python:3.12-slim` como usuario no privilegiado (`UID 1000`), preconstruye el índice durante `docker build` y levanta Streamlit en el puerto `7860`, validado en cada corrida de GitHub Actions.

---

## Lo que aprendí y lo que todavía mejoraría

Construir NormaVial me dejó tres lecciones claras y varias mejoras pendientes que prefiero dejar por escrito con honestidad:

1. **La calidad de un RAG legal se define antes de los embeddings.** Si no hubiera revisado manualmente las páginas 1 y 10 del `D.S. N° 025-2021-MTC` ni las columnas de *El Peruano*, ningún LLM habría podido salvar un corpus contaminado con resoluciones de telecomunicaciones y ligaduras rotas.
2. **Medir ablaciones evita decisiones a ciegas.** Pasar de `0,6875` (BM25) o `0,6250` (semántico) a `0,8750` en `Recall@1` con RRF demostró con datos por qué valía la pena mantener dos ramas ligeras en lugar de apostar por un solo recuperador.
3. **Lo que todavía mejoraría en una siguiente iteración:**
   - **Re-ranking temporal por vigencia:** el corpus indexa tanto el TUO original (`D.S. N° 016-2009-MTC`, con los límites históricos de 40/60 km/h en el Art. 162) como su modificatoria vigente (`D.S. N° 025-2021-MTC`, con 30/50 km/h). Aunque el recuperador ya prioriza `ds_025_2021_mtc` en Top-1, un re-ranker temporal explícito ayudaría a resolver automáticamente cualquier artículo modificado a futuro.
   - **Anexo I consolidado completo:** incorporar el cuadro tabular completo del Anexo I para cubrir directamente códigos adicionales como `M01` a `M06` con la misma estructura fila por fila que hoy tienen `M07` a `L07` y `M40`.
   - **Evaluación de fidelidad con LLM:** ampliar el benchmark actual de 20 preguntas para medir también fidelidad de síntesis cuando se activa un proveedor generativo externo (`Groq` o `Gemini`) frente al modo extractivo.

---

## Para cerrar

NormaVial no busca reemplazar asesoría jurídica ni pretender que un modelo de lenguaje lo sabe todo. Su objetivo es más concreto: demostrar que con una auditoría cuidadosa de fuentes públicas, búsqueda híbrida medible, abstención explícita y despliegue automatizado se puede construir un asistente RAG útil, rápido y verificable sobre normativa real del Perú. Si te sirve la estructura del pipeline, el esquema de evaluación o las pruebas de limpieza sobre PDFs de *El Peruano*, todo el código está disponible bajo licencia MIT en GitHub.

**Fuente y atribución:** El código fuente de NormaVial se distribuye bajo licencia MIT. Los textos normativos indexados son documentos públicos oficiales del Estado Peruano (Ministerio de Transportes y Comunicaciones, Congreso de la República, Diario Oficial *El Peruano* y SPIJ) obtenidos directamente desde `gob.pe`: D.S. N° 016-2009-MTC, D.S. N° 007-2016-MTC, D.S. N° 025-2021-MTC y Ley N° 27181. Esta herramienta tiene fines informativos y académicos y no sustituye la consulta directa de las publicaciones oficiales vigentes ni asesoría legal profesional.
