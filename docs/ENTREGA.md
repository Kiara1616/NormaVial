# Checklist de Entrega — Actividad Grupal 01-U3 (Retrieval-Augmented Generation)

Este documento resume el estado de cada requisito de la **Actividad Grupal 01-U3: Retrieval-Augmented Generation (RAG)** para el proyecto **NormaVial** (`Kiara1616/NormaVial`) y la ruta exacta de cada evidencia dentro del repositorio.

---

## 1. Resumen del Proyecto

- **Nombre del proyecto:** NormaVial — Asistente RAG de Normativa Oficial de Tránsito del Perú
- **Continuidad académica:** Extensión normativa de [`Kiara1616/ViaSegura`](https://github.com/Kiara1616/ViaSegura)
- **Repositorio público:** `https://github.com/Kiara1616/NormaVial`
- **Aplicación en vivo (Hugging Face Spaces):** `https://huggingface.co/spaces/kiarakiu/NormaVial`
- **Aplicación en vivo (Streamlit Community Cloud):** `https://normavial-peru.streamlit.app/`
- **Corpus oficial auditado:** 4 normas del MTC y Congreso de la República (`D.S. N° 016-2009-MTC`, `D.S. N° 007-2016-MTC`, `D.S. N° 025-2021-MTC`, `Ley N° 27181`), 195 páginas oficiales, 915 chunks verificados y 74 códigos únicos de infracción (`M/G/L`).
- **Métricas reales verificadas (`data/eval/eval_report.json`):**
  - `Recall@1` (Híbrido RRF): `0.8750` (14/16) — mejora de `+18.75 pp` frente a BM25 solo (`0.6875`) y `+25.00 pp` frente a Semántico solo (`0.6250`).
  - `Recall@3` (Híbrido RRF): `1.0000` (16/16).
  - `Recall@5` (Híbrido RRF): `1.0000` (16/16) — objetivo `>= 0.85`.
  - `MRR@5` (Híbrido RRF): `0.9271`.
  - `Citation Rate` (en dominio): `1.0000` (16/16).
  - `Abstention Accuracy` (fuera de dominio): `1.0000` (4/4).
  - `False Abstention Rate` (en dominio): `0.0000` (0/16).
  - Latencia media de recuperación híbrida: `3.64 ms` en CPU (`9.10 ms` extremo a extremo en modo extractivo verificado).

---

## 2. Checklist de Entregables Obligatorios (Actividad 01-U3)

| # | Requisito de la Actividad | Evidencia en el Repositorio | Estado Local | Acción Final de Publicación |
| --- | --- | --- | --- | --- |
| 1 | **Artículo técnico publicado** (Dev.to / Medium / Hashnode) explicando arquitectura RAG, limpieza del corpus, ablación y despliegue | [`ARTICLE_DRAFT.md`](../ARTICLE_DRAFT.md) (listo para Dev.to, 0 emojis, cifras reales auditadas) | Listo | Publicar en Dev.to y registrar la URL en `LINKS_TEMPLATE.txt` |
| 2 | **Repositorio público en GitHub** con código modular, tests y documentación | [`README.md`](../README.md), [`rag/`](../rag/), [`tests/`](../tests/), [`docs/ARQUITECTURA_RAG.md`](ARQUITECTURA_RAG.md), [`docs/EVALUACION_RAG.md`](EVALUACION_RAG.md), [`LICENSE`](../LICENSE) | Listo | Verificar visibilidad pública en `https://github.com/Kiara1616/NormaVial` |
| 3 | **Despliegue automatizado (CI/CD + Contenedor)** | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/deploy-hf.yml`](../.github/workflows/deploy-hf.yml), [`Dockerfile`](../Dockerfile) | Listo | Verificar ejecución en verde en GitHub Actions y configurar `HF_TOKEN` + `HF_SPACE_REPO` |
| 4 | **Aplicación en vivo en entorno Cloud / SaaS público** | [`hf_app.py`](../hf_app.py) (Gradio en HF Spaces), [`app.py`](../app.py) (Streamlit Cloud), [`Dockerfile`](../Dockerfile) | Desplegado | En vivo en [`https://huggingface.co/spaces/kiarakiu/NormaVial`](https://huggingface.co/spaces/kiarakiu/NormaVial) y [`https://normavial-peru.streamlit.app/`](https://normavial-peru.streamlit.app/) |
| 5 | **Video explicativo (duración máxima 5:00 min)** con demo en vivo | [`VIDEO_SCRIPT.md`](../VIDEO_SCRIPT.md) (guion cronometrado exacto de `5:00`) | Guion listo | Grabar video <= 5:00 min, subir a YouTube (No listado o Público) y copiar URL |
| 6 | **Registro de enlaces y entrega final (Telegram + ZIP)** | [`LINKS_TEMPLATE.txt`](../LINKS_TEMPLATE.txt) | Plantilla lista | Completar todas las URLs reales, enviar al grupo de Telegram y empaquetar el `.zip` de entrega |

---

## 3. Verificación Técnica Antes de Enviar

Ejecuta localmente antes de empaquetar la entrega final:

```powershell
# 1. Reconstruir el índice híbrido determinista desde chunks.jsonl
python -m rag.retriever --build

# 2. Reejecutar la evaluación cuantitativa (20 preguntas: 16 en dominio + 4 fuera de dominio)
python -m rag.evaluate

# 3. Ejecutar la suite completa de pruebas automatizadas
pytest -v

# 4. Probar la aplicación web localmente
streamlit run app.py
```

### Validaciones clave que deben pasar

- [ ] `pytest -v` termina con 100 % de pruebas en verde (`test_ingest.py`, `test_rag_pipeline.py` y `test_app_smoke.py`).
- [ ] Workflow **NormaVial CI** (`.github/workflows/ci.yml`) en verde sobre `main` (job `rag-quality-and-tests` y job `docker-build-check`).
- [ ] Workflow **Deploy to Hugging Face Spaces** (`.github/workflows/deploy-hf.yml`) ejecutado sin errores.
- [ ] Aplicación pública accesible sin solicitar credenciales al usuario visitante (funciona en **Modo Extractivo Verificado** por defecto y opcionalmente con LLM vía *Secrets*).
- [ ] Consulta en vivo de prueba en dominio (ejemplo: *«¿Cuál es el límite máximo de velocidad en calles, jirones y avenidas de zona urbana?»* o *«¿Cuál es la multa y los puntos de la infracción M20?»*) devuelve citas exactas `[Norma · Artículo · Pág.]` y enlace oficial a `gob.pe`.
- [ ] Consulta en vivo fuera de dominio (ejemplo: *«¿Cuál es la receta tradicional del ceviche peruano?»*) activa la abstención explícita (`status=abstained`, 0 citas inventadas).
- [ ] Artículo publicado en Dev.to incluye enlaces funcionando al repositorio, Actions, demo en vivo y portal del MTC.
- [ ] Video dura como máximo **5:00 minutos** y muestra la demo en vivo y el pipeline CI/CD.
- [ ] Archivo `LINKS_TEMPLATE.txt` renombrado/completado con URLs reales, empaquetado en `.zip` y enviado junto con el mensaje al grupo de Telegram del curso.

---

## 4. Estructura de Artefactos de Corpus y Evaluación Versionados

Para garantizar reproducibilidad rápida (~8–9 s en CI y despliegues gratuitos sin almacenar PDFs ni binarios grandes en Git):

- **Versionados en Git:**
  - `data/corpus/chunks.jsonl` (915 chunks limpios con metadatos legales y URLs `gob.pe`)
  - `data/corpus/corpus_manifest.json` (auditoría de los 4 PDFs, hashes SHA-256 y hallazgos de limpieza)
  - `data/eval/benchmark.json` (20 preguntas verificadas)
  - `data/eval/eval_report.json` (resultados reproducibles de ablación y quality gates)
- **Ignorados en `.gitignore` y reconstruidos automáticamente:**
  - `data/raw/*.pdf` (descargables desde las URLs oficiales registradas en `corpus_manifest.json` con `python -m rag.ingest`)
  - `data/index/*.npz` y `data/index/*.pkl` (reconstruidos con `python -m rag.retriever --build` o al arrancar la app)
