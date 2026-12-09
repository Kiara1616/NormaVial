"""NormaVial — Interfaz Gradio editorial para Hugging Face Spaces (SDK Gradio gratuito).

Comparte exactamente el mismo motor RAG híbrido (BM25 + LSA 256d + RRF),
el corpus oficial auditado de 915 fragmentos (4 normas MTC/Gob.pe) y la
evaluación cuantitativa que `app.py` (Streamlit).
"""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr

try:
    import spaces  # Disponible automáticamente en Hugging Face Spaces ZeroGPU
except ImportError:  # pragma: no cover - entorno local/CI sin GPU
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is not None:
                return fn
            return lambda f: f

    spaces = _SpacesFallback()  # type: ignore[assignment]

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

PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus" / "corpus_manifest.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_report.json"
GITHUB_REPO_URL = "https://github.com/Kiara1616/NormaVial"

NORM_OPTIONS: list[tuple[str, str | None]] = [
    ("Todas las normas (4)", None),
    ("D.S. N° 016-2009-MTC (Reglamento Nacional de Tránsito)", "ds_016_2009_mtc"),
    ("D.S. N° 007-2016-MTC (Licencias de Conducir)", "ds_007_2016_mtc"),
    ("D.S. N° 025-2021-MTC (Límites de Velocidad 30/50 km/h)", "ds_025_2021_mtc"),
    ("Ley N° 27181 (Ley General de Transporte y Tránsito)", "ley_27181"),
]
NORM_LABEL_TO_DOC_ID: dict[str, str | None] = dict(NORM_OPTIONS)

EXAMPLE_QUERIES: list[str] = [
    "¿Cuál es la sanción y multa por la infracción M20 por exceso de velocidad?",
    "¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
    "¿Qué requisitos se exigen para obtener la licencia A-I?",
    "¿Cuándo corresponde el internamiento del vehículo?",
    "¿Cómo se prepara el ceviche?",
]

_RE_INLINE_CITATION = re.compile(r"\[([^\[\]]+·[^\[\]]+Pág[^\]]*)\]")


@lru_cache(maxsize=1)
def get_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def get_eval_report() -> dict[str, Any]:
    with EVAL_REPORT_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def get_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with DEFAULT_CHUNKS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


@lru_cache(maxsize=1)
def get_pipeline() -> NormaVialPipeline:
    """Inicializa NormaVialPipeline reconstruyendo índice en disco o memoria si falta."""
    try:
        return NormaVialPipeline(
            chunks_path=DEFAULT_CHUNKS_PATH,
            index_dir=DEFAULT_INDEX_DIR,
        )
    except OSError:
        retriever = HybridLegalRetriever(
            chunks_path=DEFAULT_CHUNKS_PATH,
            index_dir=DEFAULT_INDEX_DIR,
            auto_build=False,
        )
        retriever.build_index(save=False)
        return NormaVialPipeline(retriever=retriever)


def _format_page_range(pagina_inicio: int | None, pagina_fin: int | None) -> str:
    if pagina_inicio and pagina_fin and pagina_inicio != pagina_fin:
        return f"Págs. {pagina_inicio}–{pagina_fin}"
    if pagina_inicio:
        return f"Pág. {pagina_inicio}"
    return "Pág. s/n"


def _format_mode_caption(mode: str) -> str:
    if mode.startswith("llm:"):
        return "Síntesis generativa con LLM respaldada sobre texto oficial"
    return "Modo extractivo verificable sobre texto oficial"


def _render_answer_body(answer: str) -> str:
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    blocks: list[str] = []
    bullets: list[str] = []

    def _flush() -> None:
        if bullets:
            blocks.append("<ul class='nv-list'>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>")
            bullets.clear()

    for line in lines:
        if line.startswith("- ") or line.startswith("* "):
            esc = _RE_INLINE_CITATION.sub(
                r'<span class="nv-inline-cite">\1</span>',
                html.escape(line[2:].strip()),
            )
            bullets.append(esc)
        else:
            _flush()
            esc = _RE_INLINE_CITATION.sub(
                r'<span class="nv-inline-cite">\1</span>',
                html.escape(line),
            )
            blocks.append(f"<p class='nv-para'>{esc}</p>")
    _flush()
    return "".join(blocks)


def _render_citations_html(citations: list[Citation]) -> str:
    if not citations:
        return ""
    cards: list[str] = []
    for c in citations:
        page_str = html.escape(_format_page_range(c.pagina_inicio, c.pagina_fin))
        cards.append(
            '<div class="nv-cite-card">'
            f'<div class="nv-cite-norma">{html.escape(c.norma)}</div>'
            f'<div class="nv-cite-art">{html.escape(c.articulo)}</div>'
            '<div class="nv-cite-meta">'
            f'<span>{page_str}</span>'
            f'<a class="nv-link" href="{html.escape(c.url_oficial)}" target="_blank" rel="noopener noreferrer">Documento oficial en Gob.pe ↗</a>'
            '</div>'
            '</div>'
        )
    return '<div class="nv-section-title">Citas verificables</div><div class="nv-cite-grid">' + "".join(cards) + "</div>"


def _render_chunks_html(retrieved_chunks: list[RetrievedChunk], abstained: bool) -> str:
    if not retrieved_chunks:
        return "<p class='nv-muted'>No se recuperaron fragmentos.</p>"
    intro = (
        "<p class='nv-muted'>Fragmentos más cercanos revisados antes de determinar que no existía respaldo suficiente para responder.</p>"
        if abstained
        else ""
    )
    cards: list[str] = []
    for rc in retrieved_chunks:
        ch = rc.chunk
        norma = html.escape(str(ch.get("norma", "")))
        articulo = html.escape(str(ch.get("articulo", "")))
        seccion = html.escape(str(ch.get("seccion", "")))
        page_str = html.escape(_format_page_range(ch.get("pagina_inicio"), ch.get("pagina_fin")))
        url_oficial = html.escape(str(ch.get("url_oficial", "")))
        texto = html.escape(str(ch.get("texto", "")).strip())
        codes = ch.get("codigos_infraccion") or []
        codes_html = (
            '<div class="nv-code-tags">'
            + "".join(f'<span class="nv-code-tag">{html.escape(str(code))}</span>' for code in codes[:12])
            + "</div>"
            if codes
            else ""
        )
        cards.append(
            '<div class="nv-chunk-card">'
            '<div class="nv-chunk-header">'
            f'<div class="nv-chunk-title">Fragmento #{rc.rank} · {norma} · {articulo}</div>'
            f'<a class="nv-link" href="{url_oficial}" target="_blank" rel="noopener noreferrer">{page_str} · Gob.pe ↗</a>'
            '</div>'
            f'<div class="nv-chunk-sub">{seccion}</div>'
            f'{codes_html}'
            f'<pre class="nv-chunk-text">{texto}</pre>'
            '</div>'
        )
    return intro + "".join(cards)


@spaces.GPU
def answer_question(question: str, norm_label: str) -> tuple[str, str]:
    """Ejecuta consulta RAG y devuelve (HTML de respuesta + citas, HTML de fragmentos)."""
    cleaned = (question or "").strip()
    if not cleaned:
        return (
            '<div class="nv-empty">Escribe una consulta sobre tránsito, infracciones o licencias, o elige una de las preguntas de ejemplo.</div>',
            "",
        )

    doc_id = NORM_LABEL_TO_DOC_ID.get(norm_label)
    doc_ids = [doc_id] if doc_id else None
    resp: RagResponse = get_pipeline().ask(cleaned, doc_ids=doc_ids)

    is_abstained = resp.status == "abstained"
    badge_cls = "nv-badge-warn" if is_abstained else "nv-badge-ok"
    badge_txt = "Sin respaldo en el corpus" if is_abstained else "Respaldado en normativa"
    scope_txt = f" · Filtro activo: {html.escape(norm_label)}" if doc_id else ""

    answer_html = (
        '<div class="nv-answer-card">'
        '<div class="nv-answer-top">'
        f'<span class="{badge_cls}">{badge_txt}</span>'
        f'<span class="nv-mode-note">{html.escape(_format_mode_caption(resp.mode))}{scope_txt}</span>'
        '</div>'
        f'{_render_answer_body(resp.answer)}'
        '</div>'
        f'{_render_citations_html(resp.citations)}'
    )
    chunks_html = _render_chunks_html(resp.retrieved_chunks, abstained=is_abstained)
    return answer_html, chunks_html


def explore_corpus(norm_label: str, search_query: str) -> str:
    """Filtra y renderiza fragmentos del corpus oficial indexado."""
    chunks = get_chunks()
    doc_id = NORM_LABEL_TO_DOC_ID.get(norm_label)
    filtered = [c for c in chunks if c.get("doc_id") == doc_id] if doc_id else chunks

    cleaned = (search_query or "").strip()
    if cleaned:
        folded = strip_accents(cleaned)
        q_codes = set(extract_query_infraction_codes(cleaned))
        terms = [t for t in re.split(r"\s+", folded) if t]
        matched: list[dict[str, Any]] = []
        for ch in filtered:
            ch_codes = {str(code).upper() for code in ch.get("codigos_infraccion", [])}
            if q_codes and (q_codes & ch_codes):
                matched.append(ch)
                continue
            haystack = strip_accents(
                " ".join(
                    [
                        str(ch.get("norma", "")),
                        str(ch.get("articulo", "")),
                        str(ch.get("seccion", "")),
                        " ".join(ch.get("codigos_infraccion", [])),
                        str(ch.get("texto", "")),
                    ]
                )
            )
            if all(term in haystack for term in terms):
                matched.append(ch)
        filtered = matched

    total = len(filtered)
    if total == 0:
        return '<div class="nv-empty">No se encontraron fragmentos para el filtro ingresado.</div>'

    shown = filtered[:20]
    header = f'<p class="nv-muted">Mostrando <strong>1–{len(shown)}</strong> de <strong>{total}</strong> fragmentos oficiales coincidentes.</p>'
    cards: list[str] = []
    for ch in shown:
        norma = html.escape(str(ch.get("norma", "")))
        articulo = html.escape(str(ch.get("articulo", "")))
        seccion = html.escape(str(ch.get("seccion", "")))
        page_str = html.escape(_format_page_range(ch.get("pagina_inicio"), ch.get("pagina_fin")))
        url_oficial = html.escape(str(ch.get("url_oficial", "")))
        texto = html.escape(str(ch.get("texto", "")).strip())
        codes = ch.get("codigos_infraccion") or []
        codes_html = (
            '<div class="nv-code-tags">'
            + "".join(f'<span class="nv-code-tag">{html.escape(str(code))}</span>' for code in codes[:12])
            + "</div>"
            if codes
            else ""
        )
        cards.append(
            '<div class="nv-chunk-card">'
            '<div class="nv-chunk-header">'
            f'<div class="nv-chunk-title">{norma} · {articulo}</div>'
            f'<a class="nv-link" href="{url_oficial}" target="_blank" rel="noopener noreferrer">{page_str} · Gob.pe ↗</a>'
            '</div>'
            f'<div class="nv-chunk-sub">{seccion}</div>'
            f'{codes_html}'
            f'<pre class="nv-chunk-text">{texto}</pre>'
            '</div>'
        )
    return header + "".join(cards)


def render_methodology_html() -> str:
    """Genera la vista editorial de Panorama, Fuentes oficiales, Ablación y Límites."""
    manifest = get_manifest()
    report = get_eval_report()
    summary = report.get("pipeline_summary", {})
    ablation = report.get("ablation", {})

    total_docs = int(manifest.get("total_documentos", 4))
    total_pages = int(manifest.get("total_paginas", 195))
    total_chunks = int(manifest.get("total_chunks", 915))
    cit_pct = float(summary.get("citation_rate", 1.0)) * 100
    abs_pct = float(summary.get("abstention_accuracy", 1.0)) * 100

    kpis = (
        '<div class="nv-section-title">Panorama</div>'
        '<div class="nv-kpi-grid">'
        f'<div class="nv-kpi-card"><div class="nv-kpi-label">Normas oficiales</div><div class="nv-kpi-val">{total_docs}</div><div class="nv-kpi-sub">Decretos y Ley vigentes</div></div>'
        f'<div class="nv-kpi-card"><div class="nv-kpi-label">Páginas auditadas</div><div class="nv-kpi-val">{total_pages}</div><div class="nv-kpi-sub">Texto nativo verificado</div></div>'
        f'<div class="nv-kpi-card"><div class="nv-kpi-label">Fragmentos legales</div><div class="nv-kpi-val">{total_chunks}</div><div class="nv-kpi-sub">Chunking por artículo</div></div>'
        f'<div class="nv-kpi-card"><div class="nv-kpi-label">Citas y abstención</div><div class="nv-kpi-val">{min(cit_pct, abs_pct):.0f} %</div><div class="nv-kpi-sub">Benchmark de 20 consultas</div></div>'
        '</div>'
    )

    src_rows: list[str] = []
    for doc in manifest.get("documentos", []):
        sha = str(doc.get("sha256", ""))
        src_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(doc.get('norma', '')))}</strong></td>"
            f"<td>{html.escape(str(doc.get('titulo_norma', '')))}</td>"
            f"<td>{int(doc.get('paginas', 0))}</td>"
            f"<td>{int(doc.get('chunks', 0))}</td>"
            f'<td><a class="nv-link" href="{html.escape(str(doc.get("url_oficial", "")))}" target="_blank" rel="noopener noreferrer">Gob.pe ↗</a></td>'
            f'<td><span class="nv-mono" title="{html.escape(sha)}">{html.escape(sha[:16])}...</span></td>'
            "</tr>"
        )
    sources_tbl = (
        '<div class="nv-section-title">Fuentes oficiales indexadas</div>'
        '<div class="nv-table-wrap"><table class="nv-table">'
        '<thead><tr><th>Norma</th><th>Descripción</th><th>Páginas</th><th>Fragmentos</th><th>Enlace oficial</th><th>SHA-256</th></tr></thead>'
        f'<tbody>{"".join(src_rows)}</tbody></table></div>'
    )

    mode_specs = [
        ("bm25", "BM25 léxico", False),
        ("semantic", "Semántico vectorial (LSA 256d)", False),
        ("hybrid", "Híbrido RRF (activo)", True),
    ]
    abl_rows: list[str] = []
    for key, label, active in mode_specs:
        m = ablation.get(key, {})
        cls = ' class="nv-row-active"' if active else ""
        abl_rows.append(
            f"<tr{cls}>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{float(m.get('recall_at_1', 0.0))*100:.1f} %</td>"
            f"<td>{float(m.get('recall_at_3', 0.0))*100:.1f} %</td>"
            f"<td>{float(m.get('recall_at_5', 0.0))*100:.1f} %</td>"
            f"<td>{float(m.get('mrr_at_5', 0.0)):.4f}</td>"
            f"<td>{float(m.get('mean_latency_ms', 0.0)):.2f} ms</td>"
            "</tr>"
        )
    abl_tbl = (
        '<div class="nv-section-title">Evaluación de Recuperación (Ablación)</div>'
        '<div class="nv-table-wrap"><table class="nv-table">'
        '<thead><tr><th>Estrategia</th><th>Recall@1</th><th>Recall@3</th><th>Recall@5</th><th>MRR@5</th><th>Latencia media</th></tr></thead>'
        f'<tbody>{"".join(abl_rows)}</tbody></table></div>'
    )

    limits = (
        '<div class="nv-section-title">Límites de interpretación</div>'
        '<div class="nv-limits-card"><ul>'
        '<li><strong>Uso informativo:</strong> NormaVial facilita la búsqueda normativa, pero no constituye asesoría legal ni sustituye la verificación directa en el Diario Oficial El Peruano o el SPIJ.</li>'
        '<li><strong>Alcance del corpus:</strong> las respuestas se restringen exclusivamente a las cuatro normas indexadas (D.S. 016-2009-MTC, D.S. 007-2016-MTC, D.S. 025-2021-MTC y Ley 27181).</li>'
        '<li><strong>Documentación técnica:</strong> revisa '
        f'<a class="nv-link" href="{GITHUB_REPO_URL}/blob/main/docs/ARQUITECTURA_RAG.md" target="_blank" rel="noopener noreferrer">Arquitectura RAG ↗</a> y '
        f'<a class="nv-link" href="{GITHUB_REPO_URL}/blob/main/docs/EVALUACION_RAG.md" target="_blank" rel="noopener noreferrer">Evaluación RAG ↗</a> en GitHub.</li>'
        '</ul></div>'
    )
    return kpis + sources_tbl + abl_tbl + limits


CUSTOM_STYLE_HTML = """
<style>
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
.nv-hero {
    background: linear-gradient(115deg, #3B1206 0%, #9A3412 52%, #D97706 100%);
    border-radius: 18px;
    padding: 2rem 2.25rem 1.85rem;
    color: #FFFFFF !important;
    box-shadow: 0 10px 28px rgba(59, 18, 6, 0.18);
    margin-bottom: 1rem;
}
.nv-hero-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem; }
.nv-hero-kicker { font-size: 0.74rem; font-weight: 600; letter-spacing: 0.11em; text-transform: uppercase; color: rgba(254, 243, 199, 0.92) !important; }
.nv-hero-link { font-size: 0.82rem; font-weight: 500; color: #FFFFFF !important; text-decoration: none !important; border: 1px solid rgba(255,255,255,0.28); background: rgba(255,255,255,0.08); padding: 0.3rem 0.8rem; border-radius: 999px; }
.nv-hero-title { font-size: 2.55rem; font-weight: 800; letter-spacing: -0.025em; margin: 0 0 0.45rem 0; color: #FFFFFF !important; line-height: 1.08; }
.nv-hero-subtitle { font-size: 0.98rem; line-height: 1.5; max-width: 680px; margin: 0 0 1.25rem 0; color: rgba(254, 243, 199, 0.94) !important; }
.nv-hero-pills { display: flex; flex-wrap: wrap; gap: 0.55rem; }
.nv-hero-pill { font-size: 0.78rem; font-weight: 500; color: #FFFFFF !important; border: 1px solid rgba(255,255,255,0.32); background: rgba(255,255,255,0.07); padding: 0.32rem 0.82rem; border-radius: 999px; }
.nv-section-title { font-size: 1rem; font-weight: 700; margin: 1.25rem 0 0.65rem; }
.nv-answer-card { border: 1px solid rgba(148, 163, 184, 0.28); border-top: 3px solid #D97706; border-radius: 14px; padding: 1.25rem 1.4rem; background: var(--background-fill-primary, #FFFFFF); }
.nv-answer-top { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.85rem; }
.nv-badge-ok { display: inline-block; font-size: 0.78rem; font-weight: 700; background: #065F46 !important; color: #ECFDF5 !important; border: 1px solid #10B981 !important; padding: 0.24rem 0.72rem; border-radius: 999px; }
.nv-badge-warn { display: inline-block; font-size: 0.78rem; font-weight: 700; background: #9A3412 !important; color: #FFF7ED !important; border: 1px solid #F97316 !important; padding: 0.24rem 0.72rem; border-radius: 999px; }
.nv-mode-note { font-size: 0.78rem; opacity: 0.82; }
.nv-para { margin: 0.45rem 0; line-height: 1.64; font-size: 0.94rem; }
.nv-list { margin: 0.5rem 0 0.2rem 1.25rem; padding: 0; line-height: 1.64; font-size: 0.93rem; }
.nv-list li { margin-bottom: 0.5rem; }
.nv-inline-cite { display: inline-block; font-size: 0.79rem; font-weight: 600; background: #78350F !important; color: #FEF3C7 !important; border: 1px solid #D97706 !important; padding: 0.08rem 0.48rem; border-radius: 6px; margin-left: 0.2rem; }
.nv-cite-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 0.75rem; }
.nv-cite-card { border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 12px; padding: 0.9rem 1rem; background: var(--background-fill-primary, #FFFFFF); display: flex; flex-direction: column; justify-content: space-between; gap: 0.5rem; }
.nv-cite-norma { font-size: 0.76rem; font-weight: 700; text-transform: uppercase; color: #D97706 !important; }
.nv-cite-art { font-size: 0.93rem; font-weight: 600; }
.nv-cite-meta { display: flex; justify-content: space-between; align-items: center; font-size: 0.8rem; opacity: 0.88; }
.nv-link { color: #F59E0B !important; font-weight: 600; text-decoration: none !important; }
.nv-link:hover { text-decoration: underline !important; }
.nv-chunk-card { border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 12px; padding: 0.95rem 1.1rem; margin-bottom: 0.75rem; background: var(--background-fill-primary, #FFFFFF); }
.nv-chunk-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; }
.nv-chunk-title { font-size: 0.9rem; font-weight: 700; }
.nv-chunk-sub { font-size: 0.78rem; opacity: 0.75; margin: 0.2rem 0 0.55rem; }
.nv-code-tags { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.55rem; }
.nv-code-tag { font-family: ui-monospace, monospace; font-size: 0.74rem; font-weight: 600; background: #78350F !important; color: #FEF3C7 !important; border: 1px solid #D97706 !important; padding: 0.1rem 0.45rem; border-radius: 6px; }
.nv-chunk-text { white-space: pre-wrap; font-family: inherit; font-size: 0.85rem; line-height: 1.55; margin: 0; padding: 0.7rem 0.85rem; border-radius: 8px; background: rgba(217, 119, 6, 0.08); border: 1px solid rgba(217, 119, 6, 0.22); }
.nv-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.85rem; }
.nv-kpi-card { border: 1px solid rgba(148, 163, 184, 0.28); border-top: 2.5px solid #D97706; border-radius: 12px; padding: 1rem 1.15rem; background: var(--background-fill-primary, #FFFFFF); }
.nv-kpi-label { font-size: 0.8rem; opacity: 0.78; }
.nv-kpi-val { font-size: 1.75rem; font-weight: 800; margin: 0.25rem 0; }
.nv-kpi-sub { font-size: 0.78rem; opacity: 0.74; }
.nv-table-wrap { overflow-x: auto; border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 12px; }
.nv-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.nv-table th, .nv-table td { padding: 0.65rem 0.85rem; text-align: left; border-bottom: 1px solid rgba(148, 163, 184, 0.22); }
.nv-table thead th { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; background: rgba(217, 119, 6, 0.10); }
.nv-row-active td { font-weight: 700; background: rgba(217, 119, 6, 0.16); }
.nv-mono { font-family: ui-monospace, monospace; font-size: 0.78rem; }
.nv-limits-card { border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 12px; padding: 1rem 1.25rem; font-size: 0.88rem; line-height: 1.6; }
.nv-limits-card ul { margin: 0; padding-left: 1.2rem; }
.nv-empty { border: 1px dashed rgba(148, 163, 184, 0.45); border-radius: 12px; padding: 1.25rem; text-align: center; opacity: 0.84; }
.nv-muted { font-size: 0.84rem; opacity: 0.8; margin-bottom: 0.6rem; }
.nv-footer { text-align: center; font-size: 0.8rem; opacity: 0.74; margin-top: 1.75rem; padding-top: 0.9rem; border-top: 1px solid rgba(148, 163, 184, 0.25); }
</style>
"""


def build_demo() -> gr.Blocks:
    manifest = get_manifest()
    total_docs = int(manifest.get("total_documentos", 4))
    total_chunks = int(manifest.get("total_chunks", 915))

    hero_html = (
        CUSTOM_STYLE_HTML
        + '<section class="nv-hero">'
        + '<div class="nv-hero-top">'
        + '<span class="nv-hero-kicker">CONSULTA NORMATIVA DE TRÁNSITO · PERÚ</span>'
        + f'<a class="nv-hero-link" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub · Repositorio ↗</a>'
        + "</div>"
        + '<h1 class="nv-hero-title">NormaVial</h1>'
        + '<p class="nv-hero-subtitle">Consulta el Reglamento Nacional de Tránsito, la tabla de infracciones y licencias de conducir con citas verificables al artículo y página oficial.</p>'
        + '<div class="nv-hero-pills">'
        + f'<span class="nv-hero-pill">{total_docs} normas oficiales MTC · Gob.pe</span>'
        + f'<span class="nv-hero-pill">{total_chunks} fragmentos indexados</span>'
        + "</div></section>"
    )

    norm_choices = [lbl for lbl, _ in NORM_OPTIONS]

    with gr.Blocks(title="NormaVial · Consulta Normativa de Tránsito") as demo:
        gr.HTML(hero_html)

        with gr.Tabs():
            with gr.Tab("Consultar Norma"):
                with gr.Row():
                    q_input = gr.Textbox(
                        label="Pregunta sobre normativa de tránsito",
                        placeholder="Ejemplo: ¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
                        scale=4,
                    )
                    norm_dd = gr.Dropdown(
                        label="Alcance normativo",
                        choices=norm_choices,
                        value=norm_choices[0],
                        scale=2,
                    )
                    ask_btn = gr.Button("Consultar", variant="primary", scale=1)

                gr.Markdown("**Consultas de ejemplo (clic para probar):**")
                with gr.Row():
                    ex_btns = [
                        gr.Button(q, size="sm")
                        for q in EXAMPLE_QUERIES[:3]
                    ]
                with gr.Row():
                    ex_btns.extend([
                        gr.Button(EXAMPLE_QUERIES[3], size="sm"),
                        gr.Button(f"Fuera de alcance: {EXAMPLE_QUERIES[4]}", size="sm"),
                    ])

                ans_out = gr.HTML(
                    value='<div class="nv-empty">Formula una consulta normativa o selecciona uno de los ejemplos superiores para ver la respuesta con citas verificables.</div>'
                )
                with gr.Accordion("Ver fragmentos oficiales consultados", open=False):
                    chunks_out = gr.HTML(value="")

                ask_btn.click(answer_question, inputs=[q_input, norm_dd], outputs=[ans_out, chunks_out])
                q_input.submit(answer_question, inputs=[q_input, norm_dd], outputs=[ans_out, chunks_out])

                for btn, ex_q in zip(ex_btns, EXAMPLE_QUERIES):
                    btn.click(
                        lambda n_lbl, q_text=ex_q: (q_text, *answer_question(q_text, n_lbl)),
                        inputs=[norm_dd],
                        outputs=[q_input, ans_out, chunks_out],
                    )

            with gr.Tab("Explorar Normas"):
                with gr.Row():
                    exp_norm = gr.Dropdown(
                        label="Filtrar por norma",
                        choices=norm_choices,
                        value=norm_choices[0],
                        scale=2,
                    )
                    exp_search = gr.Textbox(
                        label="Buscar por palabra clave, artículo o código (ej. M20, 30 km/h, A-I)",
                        placeholder="Escribe un código o término...",
                        scale=3,
                    )
                    exp_btn = gr.Button("Filtrar", variant="primary", scale=1)

                exp_out = gr.HTML(value=explore_corpus(norm_choices[0], ""))
                exp_btn.click(explore_corpus, inputs=[exp_norm, exp_search], outputs=[exp_out])
                exp_norm.change(explore_corpus, inputs=[exp_norm, exp_search], outputs=[exp_out])
                exp_search.submit(explore_corpus, inputs=[exp_norm, exp_search], outputs=[exp_out])

            with gr.Tab("Metodología y Evaluación"):
                gr.HTML(value=render_methodology_html())

        gr.HTML('<div class="nv-footer">NormaVial · Consulta informativa sobre normativa oficial de tránsito (MTC / Gob.pe)</div>')

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
