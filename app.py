"""Interfaz editorial de NormaVial para consulta normativa de tránsito del Perú."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from rag.generator import Citation, RagResponse
from rag.pipeline import NormaVialPipeline
from rag.retriever import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_DIR,
    HybridLegalRetriever,
    RetrievedChunk,
    extract_query_infraction_codes,
    strip_accents,
)

# ---------------------------------------------------------------------------
# Constantes de proyecto y navegación
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus" / "corpus_manifest.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_report.json"

GITHUB_REPO_URL = "https://github.com/Kiara1616/NormaVial"
DOCS_ARCH_URL = f"{GITHUB_REPO_URL}/blob/main/docs/ARQUITECTURA_RAG.md"
DOCS_EVAL_URL = f"{GITHUB_REPO_URL}/blob/main/docs/EVALUACION_RAG.md"

ALL_NORMS_LABEL = "Todas las normas (4)"

NORM_OPTIONS: list[tuple[str, str | None]] = [
    (ALL_NORMS_LABEL, None),
    ("D.S. N° 016-2009-MTC", "ds_016_2009_mtc"),
    ("D.S. N° 007-2016-MTC", "ds_007_2016_mtc"),
    ("D.S. N° 025-2021-MTC", "ds_025_2021_mtc"),
    ("Ley N° 27181", "ley_27181"),
]
NORM_LABEL_TO_DOC_ID: dict[str, str | None] = dict(NORM_OPTIONS)

EXAMPLE_QUERIES: list[tuple[str, str]] = [
    (
        "¿Cuál es la sanción y multa por la infracción M20 por exceso de velocidad?",
        "¿Cuál es la sanción y multa por la infracción M20 por exceso de velocidad?",
    ),
    (
        "¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
        "¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
    ),
    (
        "¿Qué requisitos se exigen para obtener la licencia A-I?",
        "¿Qué requisitos se exigen para obtener la licencia A-I?",
    ),
    (
        "¿Cuándo corresponde el internamiento del vehículo?",
        "¿Cuándo corresponde el internamiento del vehículo?",
    ),
    (
        "Fuera de alcance: ¿Cómo se prepara el ceviche?",
        "¿Cómo se prepara el ceviche?",
    ),
]

EXPLORER_PAGE_SIZE = 12

_RE_INLINE_CITATION = re.compile(r"\[([^\[\]]+·[^\[\]]+Pág[^\]]*)\]")


# ---------------------------------------------------------------------------
# Carga de datos y pipeline (con caché segura en disco o memoria)
# ---------------------------------------------------------------------------


def load_corpus_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Lee el manifiesto verificado del corpus oficial."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_evaluation_report(path: Path = EVAL_REPORT_PATH) -> dict[str, Any]:
    """Lee el reporte de evaluación y ablación del recuperador."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_corpus_chunks(path: Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Carga los fragmentos oficiales indexados desde chunks.jsonl."""
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_pipeline_resilient(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
) -> NormaVialPipeline:
    """Inicializa NormaVialPipeline asegurando reconstrucción en disco o memoria."""
    try:
        return NormaVialPipeline(chunks_path=chunks_path, index_dir=index_dir)
    except OSError:
        # Entornos de solo lectura (ej. contenedores restringidos): construir en memoria
        retriever = HybridLegalRetriever(
            chunks_path=chunks_path,
            index_dir=index_dir,
            auto_build=False,
        )
        retriever.build_index(save=False)
        return NormaVialPipeline(retriever=retriever)


@st.cache_resource(show_spinner="Cargando índice normativo oficial...")
def get_pipeline() -> NormaVialPipeline:
    return build_pipeline_resilient()


@st.cache_data(show_spinner=False)
def get_manifest() -> dict[str, Any]:
    return load_corpus_manifest()


@st.cache_data(show_spinner=False)
def get_eval_report() -> dict[str, Any]:
    return load_evaluation_report()


@st.cache_data(show_spinner=False)
def get_chunks() -> list[dict[str, Any]]:
    return load_corpus_chunks()


# ---------------------------------------------------------------------------
# Utilidades puras de formato y filtrado (auditables y testeables)
# ---------------------------------------------------------------------------


def format_page_range(pagina_inicio: int | None, pagina_fin: int | None) -> str:
    """Devuelve etiqueta editorial de página (Pág. X o Págs. X–Y)."""
    if pagina_inicio and pagina_fin and pagina_inicio != pagina_fin:
        return f"Págs. {pagina_inicio}–{pagina_fin}"
    if pagina_inicio:
        return f"Pág. {pagina_inicio}"
    return "Pág. s/n"


def format_mode_caption(mode: str) -> str:
    """Traduce el identificador interno de modo a una aclaración sobria."""
    if mode.startswith("llm:"):
        return "Síntesis generativa con LLM respaldada sobre texto oficial"
    return "Modo extractivo verificable sobre texto oficial"


def filter_corpus_chunks(
    chunks: list[dict[str, Any]],
    *,
    doc_id: str | None = None,
    search_query: str = "",
) -> list[dict[str, Any]]:
    """Filtra fragmentos oficiales por norma y palabra clave o código de infracción."""
    filtered = chunks
    if doc_id:
        filtered = [c for c in filtered if c.get("doc_id") == doc_id]

    cleaned = search_query.strip()
    if not cleaned:
        return filtered

    folded_query = strip_accents(cleaned)
    query_codes = set(extract_query_infraction_codes(cleaned))
    terms = [t for t in re.split(r"\s+", folded_query) if t]

    results: list[dict[str, Any]] = []
    for chunk in filtered:
        chunk_codes = {str(code).upper() for code in chunk.get("codigos_infraccion", [])}
        if query_codes and (query_codes & chunk_codes):
            results.append(chunk)
            continue

        haystack = strip_accents(
            " ".join(
                [
                    str(chunk.get("norma", "")),
                    str(chunk.get("articulo", "")),
                    str(chunk.get("seccion", "")),
                    " ".join(chunk.get("codigos_infraccion", [])),
                    str(chunk.get("texto", "")),
                ]
            )
        )
        if all(term in haystack for term in terms):
            results.append(chunk)
    return results


def _highlight_inline_citations(escaped_text: str) -> str:
    """Resalta citas [Norma · Artículo · Pág.] dentro de texto ya escapado."""
    return _RE_INLINE_CITATION.sub(
        r'<span class="nv-inline-cite">\1</span>',
        escaped_text,
    )


def render_answer_body_html(answer: str) -> str:
    """Convierte la respuesta en HTML editorial limpio y escapado."""
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    blocks: list[str] = []
    bullet_items: list[str] = []

    def _flush_bullets() -> None:
        if bullet_items:
            items_html = "".join(f"<li>{item}</li>" for item in bullet_items)
            blocks.append(f'<ul class="nv-answer-list">{items_html}</ul>')
            bullet_items.clear()

    for line in lines:
        if line.startswith("- ") or line.startswith("* "):
            body = _highlight_inline_citations(html.escape(line[2:].strip()))
            bullet_items.append(body)
        else:
            _flush_bullets()
            body = _highlight_inline_citations(html.escape(line))
            blocks.append(f'<p class="nv-answer-para">{body}</p>')

    _flush_bullets()
    return "".join(blocks)


def build_ablation_rows(eval_report: dict[str, Any]) -> list[dict[str, str]]:
    """Prepara filas ordenadas de la tabla de ablación desde eval_report.json."""
    ablation = eval_report.get("ablation", {})
    mode_specs = [
        ("bm25", "BM25 léxico", False),
        ("semantic", "Semántico vectorial (LSA 256d)", False),
        ("hybrid", "Híbrido RRF (activo)", True),
    ]
    rows: list[dict[str, str]] = []
    for key, label, is_active in mode_specs:
        metrics = ablation.get(key)
        if not metrics:
            continue
        rows.append(
            {
                "key": key,
                "label": label,
                "active": "true" if is_active else "false",
                "recall_at_1": f"{float(metrics.get('recall_at_1', 0.0)) * 100:.1f} %",
                "recall_at_3": f"{float(metrics.get('recall_at_3', 0.0)) * 100:.1f} %",
                "recall_at_5": f"{float(metrics.get('recall_at_5', 0.0)) * 100:.1f} %",
                "mrr_at_5": f"{float(metrics.get('mrr_at_5', 0.0)):.3f}",
                "mean_latency_ms": f"{float(metrics.get('mean_latency_ms', 0.0)):.2f} ms",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Estilos editoriales (Modo Claro y Modo Oscuro Obsidiana)
# ---------------------------------------------------------------------------


def build_theme_css(dark_mode: bool) -> str:
    """Genera hoja de estilos editorial para Modo Claro o Modo Oscuro Obsidiana."""
    if dark_mode:
        palette = {
            "bg": "#111318",
            "surface": "#181B22",
            "surface_alt": "#1F242E",
            "border": "#2A2F3A",
            "border_strong": "#374050",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "accent": "#F59E0B",
            "accent_hover": "#FBBF24",
            "accent_soft": "rgba(245, 158, 11, 0.14)",
            "accent_border": "rgba(245, 158, 11, 0.36)",
            "ok_bg": "rgba(34, 197, 94, 0.14)",
            "ok_text": "#86EFAC",
            "ok_border": "rgba(74, 222, 128, 0.35)",
            "warn_bg": "rgba(234, 88, 12, 0.16)",
            "warn_text": "#FDBA74",
            "warn_border": "rgba(251, 146, 60, 0.40)",
            "table_head": "#1C212B",
            "row_highlight": "rgba(245, 158, 11, 0.11)",
            "shadow": "0 1px 2px rgba(0, 0, 0, 0.35)",
            "btn_primary_text": "#111318",
        }
    else:
        palette = {
            "bg": "#FAF8F5",
            "surface": "#FFFFFF",
            "surface_alt": "#F5F2EC",
            "border": "#E5E0D8",
            "border_strong": "#D1C9BC",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#B45309",
            "accent_hover": "#92400E",
            "accent_soft": "#FEF3C7",
            "accent_border": "#FCD34D",
            "ok_bg": "#ECFDF5",
            "ok_text": "#065F46",
            "ok_border": "#A7F3D0",
            "warn_bg": "#FFF7ED",
            "warn_text": "#9A3412",
            "warn_border": "#FDBA74",
            "table_head": "#F8F6F2",
            "row_highlight": "#FFFBEB",
            "shadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
            "btn_primary_text": "#FFFFFF",
        }

    return f"""
<style>
:root {{
    --nv-bg: {palette["bg"]};
    --nv-surface: {palette["surface"]};
    --nv-surface-alt: {palette["surface_alt"]};
    --nv-border: {palette["border"]};
    --nv-border-strong: {palette["border_strong"]};
    --nv-text: {palette["text"]};
    --nv-muted: {palette["muted"]};
    --nv-accent: {palette["accent"]};
    --nv-accent-hover: {palette["accent_hover"]};
    --nv-accent-soft: {palette["accent_soft"]};
    --nv-accent-border: {palette["accent_border"]};
    --nv-ok-bg: {palette["ok_bg"]};
    --nv-ok-text: {palette["ok_text"]};
    --nv-ok-border: {palette["ok_border"]};
    --nv-warn-bg: {palette["warn_bg"]};
    --nv-warn-text: {palette["warn_text"]};
    --nv-warn-border: {palette["warn_border"]};
    --nv-table-head: {palette["table_head"]};
    --nv-row-highlight: {palette["row_highlight"]};
    --nv-shadow: {palette["shadow"]};
    --nv-btn-primary-text: {palette["btn_primary_text"]};
}}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--nv-bg) !important;
    color: var(--nv-text) !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}

[data-testid="stHeader"] {{
    background-color: var(--nv-bg) !important;
    border-bottom: none !important;
}}

[data-testid="stToolbar"] {{
    opacity: 0.55;
}}

.block-container {{
    max-width: 1120px !important;
    padding-top: 3.25rem !important;
    padding-bottom: 3rem !important;
}}

/* Tipografía y etiquetas nativas de Streamlit */
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stWidgetLabel"] p {{
    color: var(--nv-text) !important;
}}

.stApp [data-testid="stCaptionContainer"] p {{
    color: var(--nv-muted) !important;
}}

.stApp .nv-hero, .stApp .nv-hero h1, .stApp .nv-hero span, .stApp .nv-hero a {{
    color: #FFFFFF !important;
}}

.stApp .nv-hero .nv-hero-subtitle {{
    color: rgba(254, 243, 199, 0.94) !important;
}}

.stApp .stButton > button[kind="primary"],
.stApp .stButton > button[kind="primary"] p,
.stApp .stButton > button[kind="primary"] span {{
    color: var(--nv-btn-primary-text) !important;
}}

.stApp [data-testid="stSelectbox"] *,
.stApp [data-baseweb="select"] *,
.stApp [data-baseweb="select"] input {{
    color: var(--nv-text) !important;
    -webkit-text-fill-color: var(--nv-text) !important;
}}

/* Botones Streamlit */
.stButton > button {{
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}}

.stButton > button[kind="secondary"] {{
    background-color: var(--nv-surface) !important;
    color: var(--nv-text) !important;
    border: 1px solid var(--nv-border) !important;
    box-shadow: var(--nv-shadow) !important;
}}

.stButton > button[kind="secondary"]:hover {{
    background-color: var(--nv-surface-alt) !important;
    border-color: var(--nv-accent) !important;
    color: var(--nv-accent) !important;
}}

.stButton > button[kind="primary"] {{
    background-color: var(--nv-accent) !important;
    color: var(--nv-btn-primary-text) !important;
    border: 1px solid var(--nv-accent) !important;
}}

.stButton > button[kind="primary"]:hover {{
    background-color: var(--nv-accent-hover) !important;
    border-color: var(--nv-accent-hover) !important;
}}

/* Inputs y selectores */
[data-testid="stTextInput"] input {{
    background-color: var(--nv-surface) !important;
    color: var(--nv-text) !important;
    border: 1px solid var(--nv-border-strong) !important;
    border-radius: 10px !important;
    padding: 0.58rem 0.85rem !important;
}}

[data-testid="stTextInput"] input::placeholder {{
    color: var(--nv-muted) !important;
    opacity: 0.85 !important;
}}

[data-testid="stTextInput"] input:focus {{
    border-color: var(--nv-accent) !important;
    box-shadow: 0 0 0 1px var(--nv-accent) !important;
}}

[data-testid="stSelectbox"] > div > div {{
    background-color: var(--nv-surface) !important;
    color: var(--nv-text) !important;
    border: 1px solid var(--nv-border-strong) !important;
    border-radius: 10px !important;
}}

[data-testid="stSelectbox"] svg {{
    fill: var(--nv-muted) !important;
}}

div[data-baseweb="popover"], ul[role="listbox"] {{
    background-color: var(--nv-surface) !important;
    color: var(--nv-text) !important;
    border: 1px solid var(--nv-border) !important;
}}

li[role="option"] {{
    background-color: var(--nv-surface) !important;
    color: var(--nv-text) !important;
}}

li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
    background-color: var(--nv-surface-alt) !important;
    color: var(--nv-accent) !important;
}}

/* Pestañas editoriales */
[data-baseweb="tab-list"] {{
    gap: 0.4rem !important;
    border-bottom: 1px solid var(--nv-border) !important;
    margin-bottom: 1.35rem !important;
    background-color: transparent !important;
}}

[data-baseweb="tab"] {{
    background-color: transparent !important;
    color: var(--nv-muted) !important;
    font-weight: 500 !important;
    font-size: 0.94rem !important;
    padding: 0.65rem 1.05rem !important;
    border-radius: 8px 8px 0 0 !important;
}}

[data-baseweb="tab"]:hover {{
    color: var(--nv-text) !important;
}}

[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--nv-accent) !important;
    font-weight: 600 !important;
}}

[data-baseweb="tab-highlight"] {{
    background-color: var(--nv-accent) !important;
    height: 2.5px !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
    background-color: var(--nv-surface) !important;
    border: 1px solid var(--nv-border) !important;
    border-radius: 12px !important;
}}

[data-testid="stExpander"] summary {{
    color: var(--nv-text) !important;
    font-weight: 600 !important;
}}

[data-testid="stExpander"] summary svg {{
    fill: var(--nv-muted) !important;
}}

/* Hero Banner señalética vial (ámbar quemado / ocre) */
.nv-hero {{
    background: linear-gradient(115deg, #3B1206 0%, #9A3412 52%, #D97706 100%);
    border-radius: 18px;
    padding: 2.1rem 2.35rem 2rem;
    margin-top: 0.35rem;
    margin-bottom: 1.5rem;
    color: #FFFFFF;
    box-shadow: 0 10px 30px rgba(59, 18, 6, 0.18);
}}

.nv-hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
}}

.nv-hero-kicker {{
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: rgba(226, 232, 240, 0.88);
}}

.nv-hero-link {{
    font-size: 0.82rem;
    font-weight: 500;
    color: rgba(241, 245, 249, 0.92) !important;
    text-decoration: none !important;
    border: 1px solid rgba(255, 255, 255, 0.24);
    background: rgba(255, 255, 255, 0.08);
    padding: 0.32rem 0.8rem;
    border-radius: 999px;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}

.nv-hero-link:hover {{
    background: rgba(255, 255, 255, 0.16);
    border-color: rgba(255, 255, 255, 0.42);
    color: #FFFFFF !important;
}}

.nv-hero-title {{
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.12;
    color: #FFFFFF;
    margin: 0 0 0.65rem 0;
}}

.nv-hero-subtitle {{
    font-size: 1.01rem;
    line-height: 1.58;
    color: rgba(241, 245, 249, 0.90);
    max-width: 740px;
    margin: 0 0 1.25rem 0;
}}

.nv-hero-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
}}

.nv-hero-pill {{
    display: inline-block;
    font-size: 0.81rem;
    font-weight: 500;
    color: #F1F5F9;
    border: 1px solid rgba(255, 255, 255, 0.26);
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
}}

/* Secciones y tarjetas editoriales */
.nv-section-label {{
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--nv-muted);
    margin: 0.4rem 0 0.55rem 0;
}}

.nv-section-title {{
    font-size: 1.16rem;
    font-weight: 650;
    letter-spacing: -0.015em;
    color: var(--nv-text);
    margin: 1.35rem 0 0.65rem 0;
}}

.nv-card {{
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    margin: 0.85rem 0 1.15rem 0;
    box-shadow: var(--nv-shadow);
}}

.nv-card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--nv-border);
}}

.nv-card-title {{
    font-size: 1.02rem;
    font-weight: 650;
    color: var(--nv-text);
    margin: 0;
}}

.nv-mode-note {{
    font-size: 0.81rem;
    color: var(--nv-muted);
    margin-top: 0.2rem;
}}

.nv-badge {{
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
    border: 1px solid transparent;
}}

.nv-badge-ok {{
    background-color: var(--nv-ok-bg);
    color: var(--nv-ok-text);
    border-color: var(--nv-ok-border);
}}

.nv-badge-warn {{
    background-color: var(--nv-warn-bg);
    color: var(--nv-warn-text);
    border-color: var(--nv-warn-border);
}}

.nv-answer-para {{
    font-size: 0.96rem;
    line-height: 1.65;
    color: var(--nv-text);
    margin: 0 0 0.8rem 0;
}}

.nv-answer-list {{
    margin: 0.35rem 0 0.25rem 1.15rem;
    padding: 0;
}}

.nv-answer-list li {{
    font-size: 0.95rem;
    line-height: 1.65;
    color: var(--nv-text);
    margin-bottom: 0.65rem;
}}

.nv-inline-cite {{
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--nv-accent);
    background-color: var(--nv-accent-soft);
    border: 1px solid var(--nv-accent-border);
    border-radius: 6px;
    padding: 0.08rem 0.45rem;
    margin-left: 0.25rem;
    vertical-align: baseline;
}}

/* Citas verificables */
.nv-citations-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1.25rem 0;
}}

.nv-cite-card {{
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.45rem;
    box-shadow: var(--nv-shadow);
}}

.nv-cite-norma {{
    font-size: 0.76rem;
    font-weight: 650;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--nv-accent);
}}

.nv-cite-art {{
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--nv-text);
}}

.nv-cite-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.82rem;
    color: var(--nv-muted);
    padding-top: 0.35rem;
    border-top: 1px solid var(--nv-border);
}}

.nv-link {{
    color: var(--nv-accent) !important;
    text-decoration: none !important;
    font-weight: 500;
}}

.nv-link:hover {{
    text-decoration: underline !important;
}}

/* Fragmentos recuperados y explorador */
.nv-chunk-card {{
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 12px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.8rem;
    box-shadow: var(--nv-shadow);
}}

.nv-chunk-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-bottom: 0.45rem;
}}

.nv-chunk-title {{
    font-size: 0.94rem;
    font-weight: 650;
    color: var(--nv-text);
}}

.nv-chunk-sub {{
    font-size: 0.81rem;
    color: var(--nv-muted);
    margin-bottom: 0.6rem;
}}

.nv-chunk-text {{
    font-size: 0.9rem;
    line-height: 1.62;
    color: var(--nv-text);
    white-space: pre-wrap;
    background-color: var(--nv-surface-alt);
    border: 1px solid var(--nv-border);
    border-radius: 8px;
    padding: 0.8rem 0.95rem;
    margin: 0;
}}

.nv-code-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.55rem;
}}

.nv-code-tag {{
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--nv-accent);
    background-color: var(--nv-accent-soft);
    border: 1px solid var(--nv-accent-border);
    border-radius: 6px;
    padding: 0.1rem 0.45rem;
}}

/* Tarjetas KPI uniformes */
.nv-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.5rem 0 1.4rem 0;
}}

@media (max-width: 820px) {{
    .nv-kpi-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.nv-kpi-card {{
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 12px;
    padding: 1.15rem 1.2rem;
    box-shadow: var(--nv-shadow);
}}

.nv-kpi-value {{
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--nv-text);
    line-height: 1.15;
    margin-bottom: 0.3rem;
}}

.nv-kpi-label {{
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--nv-text);
    margin-bottom: 0.18rem;
}}

.nv-kpi-sub {{
    font-size: 0.78rem;
    color: var(--nv-muted);
}}

/* Tablas editoriales limpias */
.nv-table-wrap {{
    overflow-x: auto;
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 12px;
    box-shadow: var(--nv-shadow);
    margin-bottom: 1.25rem;
}}

.nv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.87rem;
}}

.nv-table th {{
    text-align: left;
    font-size: 0.76rem;
    font-weight: 650;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--nv-muted);
    background-color: var(--nv-table-head);
    padding: 0.75rem 0.9rem;
    border-bottom: 1px solid var(--nv-border);
    white-space: nowrap;
}}

.nv-table td {{
    padding: 0.75rem 0.9rem;
    color: var(--nv-text);
    border-bottom: 1px solid var(--nv-border);
    vertical-align: top;
}}

.nv-table tr:last-child td {{
    border-bottom: none;
}}

.nv-table tr.nv-row-active td {{
    background-color: var(--nv-row-highlight);
    font-weight: 600;
}}

.nv-mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem;
    color: var(--nv-muted);
}}

/* Límites de interpretación y estado vacío */
.nv-empty {{
    background-color: var(--nv-surface);
    border: 1px dashed var(--nv-border-strong);
    border-radius: 12px;
    padding: 1.5rem 1.6rem;
    text-align: center;
    color: var(--nv-muted);
    font-size: 0.93rem;
    margin-top: 0.8rem;
}}

.nv-limits-card {{
    background-color: var(--nv-surface);
    border: 1px solid var(--nv-border);
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    box-shadow: var(--nv-shadow);
}}

.nv-limits-card ul {{
    margin: 0.25rem 0 0.9rem 1.15rem;
    padding: 0;
}}

.nv-limits-card li {{
    font-size: 0.92rem;
    line-height: 1.6;
    color: var(--nv-text);
    margin-bottom: 0.45rem;
}}

.nv-doc-links {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--nv-border);
}}

.nv-doc-link {{
    display: inline-block;
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--nv-accent) !important;
    background-color: var(--nv-accent-soft);
    border: 1px solid var(--nv-accent-border);
    border-radius: 8px;
    padding: 0.4rem 0.85rem;
    text-decoration: none !important;
}}

.nv-doc-link:hover {{
    text-decoration: underline !important;
}}

/* Footer discreto */
.nv-footer {{
    margin-top: 2.6rem;
    padding-top: 1.1rem;
    border-top: 1px solid var(--nv-border);
    font-size: 0.81rem;
    color: var(--nv-muted);
    text-align: center;
}}
</style>
"""


# ---------------------------------------------------------------------------
# Callbacks de estado de Streamlit
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "dark_mode": False,
        "query_input": "",
        "norm_filter": ALL_NORMS_LABEL,
        "pending_query_run": False,
        "last_response": None,
        "last_norm_filter": ALL_NORMS_LABEL,
        "explorer_norm": ALL_NORMS_LABEL,
        "explorer_search": "",
        "explorer_page": 1,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def _apply_example_query(query_text: str) -> None:
    st.session_state["query_input"] = query_text
    st.session_state["norm_filter"] = ALL_NORMS_LABEL
    st.session_state["pending_query_run"] = True


def _mark_query_submit() -> None:
    if str(st.session_state.get("query_input", "")).strip():
        st.session_state["pending_query_run"] = True


def _reset_explorer_page() -> None:
    st.session_state["explorer_page"] = 1


def _set_explorer_page(new_page: int) -> None:
    st.session_state["explorer_page"] = max(1, new_page)


# ---------------------------------------------------------------------------
# Componentes de renderizado
# ---------------------------------------------------------------------------


def _render_top_bar_and_hero(manifest: dict[str, Any]) -> None:
    toggle_label = (
        "Cambiar a modo claro"
        if st.session_state.get("dark_mode", False)
        else "Cambiar a modo oscuro"
    )
    spacer_col, btn_col = st.columns([5.2, 1.4])
    with spacer_col:
        st.write("")
    with btn_col:
        st.button(
            toggle_label,
            key="theme_toggle_btn",
            on_click=_toggle_theme,
            use_container_width=True,
        )

    total_docs = int(manifest.get("total_documentos", 4))
    total_chunks = int(manifest.get("total_chunks", 915))

    hero_html = f"""
<section class="nv-hero">
    <div class="nv-hero-top">
        <span class="nv-hero-kicker">CONSULTA NORMATIVA DE TRÁNSITO · PERÚ</span>
        <a class="nv-hero-link" href="{html.escape(GITHUB_REPO_URL)}" target="_blank" rel="noopener noreferrer">
            GitHub · Repositorio ↗
        </a>
    </div>
    <h1 class="nv-hero-title">NormaVial</h1>
    <p class="nv-hero-subtitle">
        Consulta el Reglamento Nacional de Tránsito, la tabla de infracciones y licencias de conducir
        con citas verificables al artículo y página oficial.
    </p>
    <div class="nv-hero-pills">
        <span class="nv-hero-pill">{total_docs} normas oficiales MTC · Gob.pe</span>
        <span class="nv-hero-pill">{total_chunks} fragmentos indexados</span>
    </div>
</section>
"""
    st.markdown(hero_html, unsafe_allow_html=True)


def _render_citations_section(citations: list[Citation]) -> None:
    if not citations:
        return
    st.markdown('<div class="nv-section-title">Citas verificables</div>', unsafe_allow_html=True)
    cards: list[str] = []
    for c in citations:
        page_str = format_page_range(c.pagina_inicio, c.pagina_fin)
        url_escaped = html.escape(c.url_oficial)
        cards.append(
            f"""
<div class="nv-cite-card">
    <div>
        <div class="nv-cite-norma">{html.escape(c.norma)}</div>
        <div class="nv-cite-art">{html.escape(c.articulo)}</div>
    </div>
    <div class="nv-cite-meta">
        <span>{html.escape(page_str)}</span>
        <a class="nv-link" href="{url_escaped}" target="_blank" rel="noopener noreferrer">
            Documento oficial en Gob.pe ↗
        </a>
    </div>
</div>
"""
        )
    st.markdown(f'<div class="nv-citations-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_retrieved_chunks_expander(
    retrieved_chunks: list[RetrievedChunk],
    abstained: bool,
) -> None:
    if not retrieved_chunks:
        return
    with st.expander("Ver fragmentos oficiales consultados", expanded=False):
        if abstained:
            st.caption(
                "Estos son los fragmentos más cercanos revisados en el índice oficial antes de determinar "
                "que no existía respaldo suficiente para responder."
            )
        for rc in retrieved_chunks:
            ch = rc.chunk
            norma = html.escape(str(ch.get("norma", "")))
            articulo = html.escape(str(ch.get("articulo", "")))
            seccion = html.escape(str(ch.get("seccion", "")))
            page_str = html.escape(format_page_range(ch.get("pagina_inicio"), ch.get("pagina_fin")))
            url_oficial = html.escape(str(ch.get("url_oficial", "")))
            texto = html.escape(str(ch.get("texto", "")).strip())
            codes = ch.get("codigos_infraccion") or []
            codes_html = ""
            if codes:
                tags = "".join(
                    f'<span class="nv-code-tag">{html.escape(str(code))}</span>'
                    for code in codes[:12]
                )
                codes_html = f'<div class="nv-code-tags">{tags}</div>'

            card_html = (
                f'<div class="nv-chunk-card">'
                f'<div class="nv-chunk-header">'
                f'<div class="nv-chunk-title">Fragmento #{rc.rank} · {norma} · {articulo}</div>'
                f'<a class="nv-link" href="{url_oficial}" target="_blank" rel="noopener noreferrer">{page_str} · Gob.pe ↗</a>'
                f'</div>'
                f'<div class="nv-chunk-sub">{seccion}</div>'
                f'{codes_html}'
                f'<pre class="nv-chunk-text">{texto}</pre>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)


def _render_response_block(resp: RagResponse, norm_filter_label: str) -> None:
    is_abstained = resp.status == "abstained"
    badge_class = "nv-badge-warn" if is_abstained else "nv-badge-ok"
    badge_text = "Sin respaldo en el corpus" if is_abstained else "Respaldado en normativa"
    mode_caption = format_mode_caption(resp.mode)
    scope_note = (
        f" · Filtro activo: {norm_filter_label}"
        if norm_filter_label != ALL_NORMS_LABEL
        else ""
    )
    body_html = render_answer_body_html(resp.answer)

    st.markdown(
        f"""
<div class="nv-card">
    <div class="nv-card-header">
        <div>
            <div class="nv-card-title">Respuesta fundamentada</div>
            <div class="nv-mode-note">{html.escape(mode_caption)}{html.escape(scope_note)}</div>
        </div>
        <span class="nv-badge {badge_class}">{badge_text}</span>
    </div>
    <div>{body_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    _render_citations_section(resp.citations)
    _render_retrieved_chunks_expander(resp.retrieved_chunks, abstained=is_abstained)


def _render_query_tab(pipeline: NormaVialPipeline) -> None:
    input_col, filter_col, action_col = st.columns([4.1, 2.0, 1.1])
    with input_col:
        st.text_input(
            "Consulta sobre normativa de tránsito del Perú",
            key="query_input",
            placeholder="Ejemplo: ¿Cuál es el límite de velocidad frente a un colegio o hospital?",
            on_change=_mark_query_submit,
        )
    with filter_col:
        st.selectbox(
            "Alcance normativo",
            options=[label for label, _ in NORM_OPTIONS],
            key="norm_filter",
        )
    with action_col:
        st.markdown('<div style="height: 1.72rem;"></div>', unsafe_allow_html=True)
        submit_clicked = st.button(
            "Consultar",
            key="submit_query_btn",
            type="primary",
            use_container_width=True,
        )

    st.markdown('<div class="nv-section-label">Consultas de ejemplo</div>', unsafe_allow_html=True)
    row1 = st.columns(3)
    for idx in range(3):
        btn_label, query_val = EXAMPLE_QUERIES[idx]
        with row1[idx]:
            st.button(
                btn_label,
                key=f"example_q_{idx}",
                on_click=_apply_example_query,
                args=(query_val,),
                use_container_width=True,
            )

    row2 = st.columns(2)
    for idx in range(3, 5):
        btn_label, query_val = EXAMPLE_QUERIES[idx]
        with row2[idx - 3]:
            st.button(
                btn_label,
                key=f"example_q_{idx}",
                on_click=_apply_example_query,
                args=(query_val,),
                use_container_width=True,
            )

    should_run = submit_clicked or bool(st.session_state.get("pending_query_run", False))
    if should_run:
        st.session_state["pending_query_run"] = False
        question = str(st.session_state.get("query_input", "")).strip()
        selected_label = str(st.session_state.get("norm_filter", ALL_NORMS_LABEL))
        doc_id = NORM_LABEL_TO_DOC_ID.get(selected_label)
        if question:
            response = pipeline.ask(
                question,
                top_k=5,
                retrieval_mode="hybrid",
                doc_ids=[doc_id] if doc_id else None,
            )
            st.session_state["last_response"] = response
            st.session_state["last_norm_filter"] = selected_label
        else:
            st.session_state["last_response"] = None

    last_resp: RagResponse | None = st.session_state.get("last_response")
    if last_resp is not None:
        _render_response_block(
            last_resp,
            str(st.session_state.get("last_norm_filter", ALL_NORMS_LABEL)),
        )
    else:
        st.markdown(
            """
<div class="nv-empty">
    Formula una pregunta sobre límites de velocidad, infracciones, puntos, licencias de conducir o
    medidas preventivas, o selecciona una consulta de ejemplo para ver las citas oficiales verificadas.
</div>
""",
            unsafe_allow_html=True,
        )


def _render_explorer_tab(chunks: list[dict[str, Any]]) -> None:
    norm_col, search_col = st.columns([2.2, 4.0])
    with norm_col:
        st.selectbox(
            "Filtrar por norma oficial",
            options=[label for label, _ in NORM_OPTIONS],
            key="explorer_norm",
            on_change=_reset_explorer_page,
        )
    with search_col:
        st.text_input(
            "Buscar por palabra clave, artículo o código de infracción",
            key="explorer_search",
            placeholder="Ejemplo: M20, G28, velocidad, licencia A-I, internamiento...",
            on_change=_reset_explorer_page,
        )

    selected_label = str(st.session_state.get("explorer_norm", ALL_NORMS_LABEL))
    doc_id = NORM_LABEL_TO_DOC_ID.get(selected_label)
    search_term = str(st.session_state.get("explorer_search", ""))

    matched = filter_corpus_chunks(chunks, doc_id=doc_id, search_query=search_term)
    total_matched = len(matched)

    if total_matched == 0:
        st.markdown(
            """
<div class="nv-empty">
    No se encontraron fragmentos que coincidan con el filtro aplicado. Prueba con otro término o código de infracción.
</div>
""",
            unsafe_allow_html=True,
        )
        return

    total_pages = max(1, (total_matched + EXPLORER_PAGE_SIZE - 1) // EXPLORER_PAGE_SIZE)
    current_page = min(max(1, int(st.session_state.get("explorer_page", 1))), total_pages)
    start_idx = (current_page - 1) * EXPLORER_PAGE_SIZE
    end_idx = min(start_idx + EXPLORER_PAGE_SIZE, total_matched)

    info_col, prev_col, next_col = st.columns([4.4, 1.1, 1.1])
    with info_col:
        st.caption(
            f"Mostrando fragmentos {start_idx + 1}–{end_idx} de {total_matched} "
            f"(página {current_page} de {total_pages})."
        )
    with prev_col:
        st.button(
            "Anterior",
            key="exp_prev_btn",
            disabled=current_page <= 1,
            on_click=_set_explorer_page,
            args=(current_page - 1,),
            use_container_width=True,
        )
    with next_col:
        st.button(
            "Siguiente",
            key="exp_next_btn",
            disabled=current_page >= total_pages,
            on_click=_set_explorer_page,
            args=(current_page + 1,),
            use_container_width=True,
        )

    for chunk in matched[start_idx:end_idx]:
        norma = html.escape(str(chunk.get("norma", "")))
        articulo = html.escape(str(chunk.get("articulo", "")))
        seccion = html.escape(str(chunk.get("seccion", "")))
        page_str = html.escape(
            format_page_range(chunk.get("pagina_inicio"), chunk.get("pagina_fin"))
        )
        url_oficial = html.escape(str(chunk.get("url_oficial", "")))
        texto = html.escape(str(chunk.get("texto", "")).strip())
        codes = chunk.get("codigos_infraccion") or []
        codes_html = ""
        if codes:
            tags = "".join(
                f'<span class="nv-code-tag">{html.escape(str(code))}</span>'
                for code in codes[:12]
            )
            codes_html = f'<div class="nv-code-tags">{tags}</div>'

        card_html = (
            f'<div class="nv-chunk-card">'
            f'<div class="nv-chunk-header">'
            f'<div class="nv-chunk-title">{norma} · {articulo}</div>'
            f'<a class="nv-link" href="{url_oficial}" target="_blank" rel="noopener noreferrer">{page_str} · Gob.pe ↗</a>'
            f'</div>'
            f'<div class="nv-chunk-sub">{seccion}</div>'
            f'{codes_html}'
            f'<pre class="nv-chunk-text">{texto}</pre>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)


def _render_methodology_tab(manifest: dict[str, Any], eval_report: dict[str, Any]) -> None:
    summary = eval_report.get("pipeline_summary", {})
    total_docs = int(manifest.get("total_documentos", 4))
    total_pages = int(manifest.get("total_paginas", 195))
    total_chunks = int(manifest.get("total_chunks", 915))
    citation_rate = float(summary.get("citation_rate", 1.0)) * 100
    abstention_acc = float(summary.get("abstention_accuracy", 1.0)) * 100
    combined_quality = min(citation_rate, abstention_acc)

    st.markdown('<div class="nv-section-title">Panorama</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="nv-kpi-grid">
    <div class="nv-kpi-card">
        <div class="nv-kpi-value">{total_docs}</div>
        <div class="nv-kpi-label">Normas oficiales</div>
        <div class="nv-kpi-sub">MTC y Congreso · Gob.pe</div>
    </div>
    <div class="nv-kpi-card">
        <div class="nv-kpi-value">{total_pages}</div>
        <div class="nv-kpi-label">Páginas auditadas</div>
        <div class="nv-kpi-sub">PDFs oficiales verificados</div>
    </div>
    <div class="nv-kpi-card">
        <div class="nv-kpi-value">{total_chunks}</div>
        <div class="nv-kpi-label">Fragmentos legales</div>
        <div class="nv-kpi-sub">Artículos y cuadros indexados</div>
    </div>
    <div class="nv-kpi-card">
        <div class="nv-kpi-value">{combined_quality:.0f} %</div>
        <div class="nv-kpi-label">Citas y abstención</div>
        <div class="nv-kpi-sub">Trazabilidad verificada sin alucinaciones</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Tabla de fuentes oficiales indexadas
    st.markdown(
        '<div class="nv-section-title">Fuentes oficiales indexadas</div>',
        unsafe_allow_html=True,
    )
    source_rows: list[str] = []
    for doc in manifest.get("documentos", []):
        norma = html.escape(str(doc.get("norma", "")))
        titulo = html.escape(str(doc.get("titulo_norma", "")))
        paginas = int(doc.get("paginas", 0))
        doc_chunks = int(doc.get("chunks", 0))
        url_oficial = html.escape(str(doc.get("url_oficial", "")))
        sha256_full = str(doc.get("sha256", ""))
        sha256_short = html.escape(f"{sha256_full[:16]}...") if len(sha256_full) > 16 else html.escape(sha256_full)
        source_rows.append(
            f'<tr>'
            f'<td><strong>{norma}</strong></td>'
            f'<td>{titulo}</td>'
            f'<td>{paginas}</td>'
            f'<td>{doc_chunks}</td>'
            f'<td><a class="nv-link" href="{url_oficial}" target="_blank" rel="noopener noreferrer">Gob.pe ↗</a></td>'
            f'<td><span class="nv-mono" title="{html.escape(sha256_full)}">{sha256_short}</span></td>'
            f'</tr>'
        )

    sources_table_html = (
        '<div class="nv-table-wrap"><table class="nv-table">'
        '<thead><tr>'
        '<th>Norma</th><th>Descripción</th><th>Páginas</th><th>Fragmentos</th><th>Enlace oficial</th><th>SHA-256</th>'
        '</tr></thead>'
        f'<tbody>{"".join(source_rows)}</tbody>'
        '</table></div>'
    )
    st.markdown(sources_table_html, unsafe_allow_html=True)

    # Tabla de evaluación de recuperación (Ablación)
    st.markdown(
        '<div class="nv-section-title">Evaluación de Recuperación (Ablación)</div>',
        unsafe_allow_html=True,
    )
    ablation_rows = build_ablation_rows(eval_report)
    ablation_html_rows: list[str] = []
    for row in ablation_rows:
        row_cls = ' class="nv-row-active"' if row["active"] == "true" else ""
        ablation_html_rows.append(
            f'<tr{row_cls}>'
            f'<td>{html.escape(row["label"])}</td>'
            f'<td>{html.escape(row["recall_at_1"])}</td>'
            f'<td>{html.escape(row["recall_at_3"])}</td>'
            f'<td>{html.escape(row["recall_at_5"])}</td>'
            f'<td>{html.escape(row["mrr_at_5"])}</td>'
            f'<td>{html.escape(row["mean_latency_ms"])}</td>'
            f'</tr>'
        )

    total_q = int(summary.get("total_questions", 20))
    in_dom_q = int(summary.get("in_domain_questions", 16))
    ood_q = int(summary.get("out_of_domain_questions", 4))
    false_abs = float(summary.get("false_abstention_rate", 0.0)) * 100

    ablation_table_html = (
        '<div class="nv-table-wrap"><table class="nv-table">'
        '<thead><tr>'
        '<th>Estrategia de recuperación</th><th>Recall@1</th><th>Recall@3</th><th>Recall@5</th><th>MRR@5</th><th>Latencia media</th>'
        '</tr></thead>'
        f'<tbody>{"".join(ablation_html_rows)}</tbody>'
        '</table></div>'
    )
    st.markdown(ablation_table_html, unsafe_allow_html=True)
    st.caption(
        f"Benchmark reproducible de {total_q} consultas ({in_dom_q} en dominio y {ood_q} fuera de dominio): "
        f"citas verificadas {citation_rate:.0f} %, precisión de abstención {abstention_acc:.0f} % y "
        f"falsas abstenciones {false_abs:.0f} %."
    )

    # Límites de interpretación
    st.markdown(
        '<div class="nv-section-title">Límites de interpretación</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
<div class="nv-limits-card">
    <ul>
        <li>
            <strong>Uso estrictamente informativo:</strong> NormaVial facilita la localización y lectura
            de disposiciones oficiales de tránsito, pero no constituye asesoría legal ni reemplaza la
            consulta directa del Diario Oficial <em>El Peruano</em> o del Sistema Peruano de Información
            Jurídica (SPIJ).
        </li>
        <li>
            <strong>Cobertura documental acotada:</strong> Las respuestas se basan únicamente en las
            cuatro normas indexadas (Ley N° 27181, D.S. N° 016-2009-MTC, D.S. N° 007-2016-MTC y la
            modificatoria D.S. N° 025-2021-MTC). Modificatorias posteriores no incluidas en este corpus
            deben verificarse directamente en las publicaciones oficiales del MTC.
        </li>
        <li>
            <strong>Abstención deliberada ante falta de evidencia:</strong> Cuando una consulta está
            fuera del dominio de tránsito terrestre peruano o carece de respaldo suficiente en los
            fragmentos recuperados, el sistema se abstiene en lugar de extrapolar.
        </li>
    </ul>
    <div class="nv-doc-links">
        <a class="nv-doc-link" href="{html.escape(DOCS_ARCH_URL)}" target="_blank" rel="noopener noreferrer">
            Arquitectura RAG (docs/ARQUITECTURA_RAG.md) ↗
        </a>
        <a class="nv-doc-link" href="{html.escape(DOCS_EVAL_URL)}" target="_blank" rel="noopener noreferrer">
            Evaluación RAG (docs/EVALUACION_RAG.md) ↗
        </a>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_footer() -> None:
    st.markdown(
        """
<footer class="nv-footer">
    NormaVial · Consulta informativa sobre normativa oficial de tránsito (MTC / Gob.pe)
</footer>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Punto de entrada principal
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="NormaVial · Consulta Normativa de Tránsito",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()

    st.markdown(
        build_theme_css(bool(st.session_state.get("dark_mode", False))),
        unsafe_allow_html=True,
    )

    manifest = get_manifest()
    eval_report = get_eval_report()
    chunks = get_chunks()
    pipeline = get_pipeline()

    _render_top_bar_and_hero(manifest)

    tab_query, tab_explorer, tab_methodology = st.tabs(
        [
            "Consultar Norma",
            "Explorar Normas",
            "Metodología y Evaluación",
        ]
    )

    with tab_query:
        _render_query_tab(pipeline)

    with tab_explorer:
        _render_explorer_tab(chunks)

    with tab_methodology:
        _render_methodology_tab(manifest, eval_report)

    _render_footer()


if __name__ == "__main__":
    main()
