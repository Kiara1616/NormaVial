"""Generación verificada con citas obligatorias y soporte multi-proveedor LLM para NormaVial.

Provee:
- Dataclasses estructurados ``Citation`` y ``RagResponse``.
- Llamadas HTTP ligeras vía ``httpx`` a proveedores LLM opcionales configurados
  exclusivamente por variables de entorno (``GROQ_API_KEY``, ``GEMINI_API_KEY``,
  ``HF_TOKEN``, ``OPENAI_API_KEY``), sin ningún secreto hardcodeado.
- **Modo Extractivo Verificado** determinista (``mode="extractive"``) que opera
  100% offline/sin API key y actúa como fallback seguro ante errores o timeouts
  de proveedores externos, garantizando citas exactas ``[Norma · Art. · Pág.]``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from rag.retriever import (
    DOMAIN_SYNONYMS,
    RetrievedChunk,
    extract_query_articles,
    extract_query_infraction_codes,
    strip_accents,
    tokenize_legal,
)

# ---------------------------------------------------------------------------
# Prompt del sistema estricto anti-alucinación
# ---------------------------------------------------------------------------

STRICT_SYSTEM_PROMPT = (
    "Eres NormaVial, asistente jurídico especializado en normativa de tránsito terrestre del Perú "
    "(Ley N° 27181, D.S. N° 016-2009-MTC, D.S. N° 007-2016-MTC y D.S. N° 025-2021-MTC). "
    "Responde ÚNICAMENTE usando los fragmentos legales provistos en el contexto. "
    "No inventes artículos, montos, porcentajes, plazos ni sanciones que no figuren en los fragmentos. "
    "Cada afirmación debe incluir su cita exacta entre corchetes usando la etiqueta provista "
    "[Norma · Artículo · Pág.]. "
    "Si los fragmentos no responden la pregunta con certeza, indícalo expresamente."
)

ABSTENTION_ANSWER_TEMPLATE = (
    "No encontré respaldo suficiente en las cuatro normas de tránsito indexadas "
    "(Ley N° 27181, D.S. N° 016-2009-MTC, D.S. N° 007-2016-MTC y D.S. N° 025-2021-MTC) "
    "para responder esta consulta con rigor normativo. "
    "Por favor, reformula tu pregunta sobre tránsito terrestre, límites de velocidad, "
    "infracciones y puntos, licencias de conducir, SOAT o competencias de autoridades viales en el Perú."
)

DEFAULT_HTTP_TIMEOUT_S = 20.0

# ---------------------------------------------------------------------------
# Dataclasses estructurados
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """Cita normativa verificada vinculada a un chunk real del corpus."""

    label: str
    doc_id: str
    norma: str
    articulo: str
    pagina_inicio: int
    pagina_fin: int
    url_oficial: str
    score: float
    chunk_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "doc_id": self.doc_id,
            "norma": self.norma,
            "articulo": self.articulo,
            "pagina_inicio": self.pagina_inicio,
            "pagina_fin": self.pagina_fin,
            "url_oficial": self.url_oficial,
            "score": round(float(self.score), 6),
            "chunk_id": self.chunk_id,
        }


@dataclass
class RagResponse:
    """Respuesta completa del pipeline RAG con trazabilidad y métricas."""

    question: str
    answer: str
    status: str  # "answered" | "abstained"
    mode: str  # "llm:<provider>" | "extractive"
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    abstention_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "status": self.status,
            "mode": self.mode,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_chunks": [r.to_dict() for r in self.retrieved_chunks],
            "latency_ms": round(float(self.latency_ms), 2),
            "abstention_reason": self.abstention_reason,
        }


# ---------------------------------------------------------------------------
# Utilidades de citas y formateo de contexto
# ---------------------------------------------------------------------------


def build_citation_from_retrieved(rc: RetrievedChunk) -> Citation:
    """Construye una ``Citation`` estructurada desde un ``RetrievedChunk``."""
    ch = rc.chunk
    return Citation(
        label=rc.citation_label,
        doc_id=str(ch.get("doc_id", "")),
        norma=str(ch.get("norma", "")),
        articulo=str(ch.get("articulo", "")),
        pagina_inicio=int(ch.get("pagina_inicio") or 0),
        pagina_fin=int(ch.get("pagina_fin") or ch.get("pagina_inicio") or 0),
        url_oficial=str(ch.get("url_oficial", "")),
        score=float(rc.rrf_score if rc.rrf_score > 0 else max(rc.bm25_score, rc.semantic_score)),
        chunk_id=str(ch.get("chunk_id", "")),
    )


def build_context_block(retrieved_chunks: list[RetrievedChunk], max_chunks: int = 5) -> str:
    """Formatea los fragmentos recuperados con sus etiquetas de cita para el prompt."""
    blocks: list[str] = []
    for rc in retrieved_chunks[:max_chunks]:
        texto = str(rc.chunk.get("texto", "")).strip()
        blocks.append(f"[{rc.citation_label}]\n{texto}")
    return "\n\n---\n\n".join(blocks)


def detect_configured_provider() -> str | None:
    """Detecta el primer proveedor LLM configurado mediante variables de entorno."""
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.getenv("HF_TOKEN", "").strip():
        return "huggingface"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return None


# ---------------------------------------------------------------------------
# Modo Extractivo Verificado (determinista, sin API key externa)
# ---------------------------------------------------------------------------

_RE_CONT_HEADER = re.compile(r"^\[[^\]]*\(cont\.\)\]\s*(?:\.\.\.)?\s*", re.IGNORECASE)
_RE_SPIJ_NOTE = re.compile(r"\(\*\)\s*(?:Numeral|Artículo|Párrafo|Inciso|Literal)\s+modificado.*$", re.IGNORECASE)
_RE_CUADRO_SPLIT = re.compile(r"(?=(?:\[[MGL]\.?\s*-\s*[^\]]+\]\s*)?C[oó]digo:\s*[MGL]\.?\s*\d+)", re.IGNORECASE)
_RE_SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-ZÁÉÍÓÚÑ“\"0-9a-z]\)|\d+\.\d|\d+\)|[A-ZÁÉÍÓÚÑ“\"])")


def _clean_legal_segment(text: str) -> str:
    """Limpia prefijos de continuación y espacios redundantes sin truncar palabras."""
    cleaned = _RE_CONT_HEADER.sub("", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Si el fragmento arranca en minúscula por corte de página, omitir el trozo incompleto inicial
    if cleaned and cleaned[0].islower() and ". " in cleaned:
        first_dot = cleaned.find(". ")
        if 0 < first_dot < 180 and len(cleaned) - first_dot > 60:
            cleaned = cleaned[first_dot + 2 :].strip()
    return cleaned


def _split_chunk_into_units(chunk: dict[str, Any]) -> list[str]:
    """Divide un chunk legal en unidades legibles (filas de cuadro o párrafos/oraciones)."""
    raw_text = str(chunk.get("texto", "")).strip()
    if not raw_text:
        return []

    articulo = strip_accents(str(chunk.get("articulo", "")))
    if "cuadro" in articulo and re.search(r"c[oó]digo:\s*[mgl]", strip_accents(raw_text)):
        entries = [e.strip() for e in _RE_CUADRO_SPLIT.split(raw_text) if e.strip()]
        return [re.sub(r"\s+", " ", e) for e in entries if len(e) >= 25]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        cleaned = _clean_legal_segment(para)
        if not cleaned or len(cleaned) < 20:
            continue
        # Ignorar notas puramente de referencia SPIJ sin contenido normativo sustantivo
        if cleaned.startswith("(*)") and "cuyo texto es el siguiente" in cleaned.lower():
            continue
        if cleaned.upper().startswith("CONCORDANCIA"):
            continue
        if len(cleaned) <= 460:
            units.append(cleaned)
        else:
            # Dividir párrafos largos en oraciones completas
            parts = _RE_SENTENCE_SPLIT.split(cleaned)
            buf = ""
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if not buf:
                    buf = part
                elif len(buf) + 1 + len(part) <= 420:
                    buf = f"{buf} {part}"
                else:
                    if len(buf) >= 25:
                        units.append(buf)
                    buf = part
            if buf and len(buf) >= 25:
                units.append(buf)
    if not units:
        fallback = _clean_legal_segment(raw_text)
        if fallback:
            units.append(fallback)
    return units


def _score_unit_for_query(
    unit: str,
    query_tokens: set[str],
    expanded_tokens: set[str],
    query_codes: list[str],
    query_articles: list[str],
    chunk_rank: int,
) -> float:
    """Puntúa relevancia de una oración/entrada respecto a la consulta."""
    unit_tokens = set(tokenize_legal(unit, remove_stopwords=True))
    if not unit_tokens:
        return 0.0

    direct_overlap = len(query_tokens & unit_tokens)
    syn_overlap = len((expanded_tokens - query_tokens) & unit_tokens)
    score = 2.0 * direct_overlap + 0.8 * syn_overlap

    # Fuerte prioridad si la unidad contiene el código exacto de infracción consultado
    unit_folded = strip_accents(unit)
    for code in query_codes:
        letter = code[0].lower()
        num = int(code[1:])
        if re.search(rf"\b{letter}\.?\s*0?{num}\b", unit_folded):
            score += 12.0

    # Prioridad si la unidad contiene el artículo citado
    for art in query_articles:
        if f"articulo {art}" in unit_folded or f"art. {art}" in unit_folded:
            score += 4.0

    # Preferencia por definiciones/valores concretos (km/h, %, UIT, años, días, grs./lt.)
    if re.search(r"\b\d+\s*(?:km/h|%|uit|puntos|anos|años|dias|días|grs|soles)\b", unit_folded):
        score += 1.5

    # Penalización suave por encabezados sueltos muy cortos
    if len(unit) < 45:
        score *= 0.65

    # Factor por ranking del chunk origen
    score += 2.5 / (1.0 + chunk_rank)
    return score


def generate_extractive_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    max_chunks: int = 4,
    max_bullets: int = 4,
) -> tuple[str, list[Citation]]:
    """Genera una respuesta extractiva fiel, clara y con citas ``[Norma · Art. · Pág.]``."""
    if not retrieved_chunks:
        return ABSTENTION_ANSWER_TEMPLATE, []

    query_tokens = set(tokenize_legal(question, remove_stopwords=True))
    expanded_tokens = set(query_tokens)
    for tok in list(query_tokens):
        expanded_tokens.update(DOMAIN_SYNONYMS.get(tok, ()))
    query_codes = extract_query_infraction_codes(question)
    query_articles = extract_query_articles(question)

    candidates: list[tuple[float, int, str, RetrievedChunk]] = []
    for rc in retrieved_chunks[:max_chunks]:
        units = _split_chunk_into_units(rc.chunk)
        for unit in units:
            sc = _score_unit_for_query(
                unit=unit,
                query_tokens=query_tokens,
                expanded_tokens=expanded_tokens,
                query_codes=query_codes,
                query_articles=query_articles,
                chunk_rank=rc.rank,
            )
            candidates.append((sc, rc.rank, unit, rc))

    candidates.sort(key=lambda x: (-x[0], x[1]))

    selected_lines: list[tuple[str, RetrievedChunk]] = []
    seen_fingerprints: set[str] = set()
    used_per_chunk: dict[str, int] = {}

    for _score, _rank, unit, rc in candidates:
        cid = str(rc.chunk.get("chunk_id", ""))
        if used_per_chunk.get(cid, 0) >= 2:
            continue
        fp = strip_accents(unit)[:90]
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)
        used_per_chunk[cid] = used_per_chunk.get(cid, 0) + 1
        selected_lines.append((unit, rc))
        if len(selected_lines) >= max_bullets:
            break

    # Garantizar al menos un extracto del chunk top-1
    if not selected_lines:
        top_rc = retrieved_chunks[0]
        fallback_text = _clean_legal_segment(str(top_rc.chunk.get("texto", "")))
        if len(fallback_text) > 500:
            cut = fallback_text.rfind(".", 0, 500)
            fallback_text = fallback_text[: cut + 1] if cut > 120 else fallback_text[:500].rsplit(" ", 1)[0] + "."
        selected_lines.append((fallback_text, top_rc))

    # Construir lista única de citas efectivamente empleadas
    citations: list[Citation] = []
    seen_labels: set[str] = set()
    for _text, rc in selected_lines:
        if rc.citation_label not in seen_labels:
            seen_labels.add(rc.citation_label)
            citations.append(build_citation_from_retrieved(rc))

    normas_citadas = list(dict.fromkeys(c.norma for c in citations))
    normas_str = ", ".join(normas_citadas)
    header = f"De acuerdo con la normativa vigente consultada ({normas_str}):"

    bullets = [f"- {text} [{rc.citation_label}]" for text, rc in selected_lines]
    answer = "\n\n".join([header, "\n".join(bullets)])
    return answer, citations


# ---------------------------------------------------------------------------
# Proveedores LLM externos vía httpx (sin secretos hardcodeados)
# ---------------------------------------------------------------------------


def _call_openai_compatible(
    *,
    api_url: str,
    api_key: str,
    model: str,
    question: str,
    context: str,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> str:
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Contexto legal oficial:\n\n{context}\n\n"
                    f"Pregunta del ciudadano:\n{question}\n\n"
                    "Responde en español claro y conciso citando cada afirmación con [Norma · Artículo · Pág.]."
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(api_url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return str(content).strip()


def _call_gemini(
    *,
    api_key: str,
    model: str,
    question: str,
    context: str,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> str:
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": STRICT_SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Contexto legal oficial:\n\n{context}\n\n"
                            f"Pregunta del ciudadano:\n{question}\n\n"
                            "Responde en español claro y conciso citando cada afirmación con [Norma · Artículo · Pág.]."
                        )
                    }
                ],
            }
        ],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 700},
    }
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(api_url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    text = "".join(str(p.get("text", "")) for p in parts)
    return text.strip()


def _ensure_citations_present(answer: str, citations: list[Citation]) -> str:
    """Asegura que la respuesta LLM conserve al menos una cita verificada entre corchetes."""
    if not citations:
        return answer
    if any(f"[{c.label}]" in answer for c in citations):
        return answer
    # Si el LLM abrevió las citas, adjuntar bloque verificado de respaldo
    refs = "\n".join(f"- [{c.label}]" for c in citations[:4])
    return f"{answer}\n\nFuentes normativas verificadas:\n{refs}"


class LegalAnswerGenerator:
    """Orquesta generación LLM opcional (Groq/Gemini/HF/OpenAI) con fallback extractivo."""

    def __init__(self, timeout_s: float = DEFAULT_HTTP_TIMEOUT_S) -> None:
        self.timeout_s = timeout_s

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        provider: str = "auto",
    ) -> tuple[str, str, list[Citation]]:
        """Genera respuesta y retorna ``(answer, mode, citations)``.

        Args:
            question: Pregunta original del usuario.
            retrieved_chunks: Chunks ordenados devueltos por el recuperador.
            provider: ``"auto"``, ``"extractive"``, ``"groq"``, ``"gemini"``,
                ``"huggingface"`` u ``"openai"``.
        """
        if not retrieved_chunks:
            return ABSTENTION_ANSWER_TEMPLATE, "extractive", []

        selected = provider.lower().strip()
        if selected == "auto":
            selected = detect_configured_provider() or "extractive"

        if selected == "extractive":
            answer, citations = generate_extractive_answer(question, retrieved_chunks)
            return answer, "extractive", citations

        context = build_context_block(retrieved_chunks, max_chunks=5)
        citations = []
        seen: set[str] = set()
        for rc in retrieved_chunks[:5]:
            if rc.citation_label not in seen:
                seen.add(rc.citation_label)
                citations.append(build_citation_from_retrieved(rc))

        try:
            if selected == "groq":
                key = os.getenv("GROQ_API_KEY", "").strip()
                if not key:
                    raise RuntimeError("GROQ_API_KEY no configurada")
                model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
                raw = _call_openai_compatible(
                    api_url="https://api.groq.com/openai/v1/chat/completions",
                    api_key=key,
                    model=model,
                    question=question,
                    context=context,
                    timeout_s=self.timeout_s,
                )
                return _ensure_citations_present(raw, citations), "llm:groq", citations

            if selected == "gemini":
                key = os.getenv("GEMINI_API_KEY", "").strip()
                if not key:
                    raise RuntimeError("GEMINI_API_KEY no configurada")
                model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
                raw = _call_gemini(
                    api_key=key,
                    model=model,
                    question=question,
                    context=context,
                    timeout_s=self.timeout_s,
                )
                return _ensure_citations_present(raw, citations), "llm:gemini", citations

            if selected == "huggingface":
                token = os.getenv("HF_TOKEN", "").strip()
                if not token:
                    raise RuntimeError("HF_TOKEN no configurada")
                model = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3").strip()
                api_url = os.getenv("HF_API_URL", "https://router.huggingface.co/v1/chat/completions").strip()
                raw = _call_openai_compatible(
                    api_url=api_url,
                    api_key=token,
                    model=model,
                    question=question,
                    context=context,
                    timeout_s=self.timeout_s,
                )
                return _ensure_citations_present(raw, citations), "llm:huggingface", citations

            if selected == "openai":
                key = os.getenv("OPENAI_API_KEY", "").strip()
                if not key:
                    raise RuntimeError("OPENAI_API_KEY no configurada")
                base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
                model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
                raw = _call_openai_compatible(
                    api_url=f"{base_url}/chat/completions",
                    api_key=key,
                    model=model,
                    question=question,
                    context=context,
                    timeout_s=self.timeout_s,
                )
                return _ensure_citations_present(raw, citations), "llm:openai", citations
        except Exception:
            # Fallback seguro y transparente al Modo Extractivo Verificado
            pass

        answer, ext_citations = generate_extractive_answer(question, retrieved_chunks)
        return answer, "extractive", ext_citations
