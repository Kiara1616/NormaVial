"""Pipeline RAG extremo a extremo de NormaVial con guardrail anti-alucinación.

Flujo completo:
    Consulta -> Recuperador Híbrido (BM25 + LSA 256d + RRF)
             -> Guardrail de Abstención Anti-Alucinación (umbral BM25 + semántico + dominio + cobertura)
             -> Generación (LLM por variable de entorno o Modo Extractivo Verificado)
             -> ``RagResponse`` con citas estructuradas verificadas.

Uso CLI:
    python -m rag.pipeline --query "¿Cuál es el límite máximo de velocidad en calles y avenidas?"
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from rag.generator import (
    ABSTENTION_ANSWER_TEMPLATE,
    Citation,
    LegalAnswerGenerator,
    RagResponse,
    detect_configured_provider,
)
from rag.retriever import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_DIR,
    HybridLegalRetriever,
    RetrievalMode,
    RetrievedChunk,
    expand_query_synonyms,
    extract_query_infraction_codes,
    extract_query_norm_docs,
    strip_accents,
    tokenize_legal,
)

# ---------------------------------------------------------------------------
# Vocabulario de anclas de dominio vial (general, transparente y no sobreajustado)
# ---------------------------------------------------------------------------

TRAFFIC_DOMAIN_ANCHORS: frozenset[str] = frozenset(
    {
        # Conceptos centrales de tránsito y transporte
        "transito",
        "transporte",
        "terrestre",
        "vial",
        "viales",
        "circulacion",
        "circular",
        "vehiculo",
        "vehiculos",
        "vehicular",
        "automotor",
        "automotores",
        "automovil",
        "auto",
        "carro",
        "camion",
        "omnibus",
        "bus",
        "taxi",
        "moto",
        "motocicleta",
        "mototaxi",
        "ciclomotor",
        "bicicleta",
        "ciclista",
        "ciclovia",
        "vmp",
        # Sujetos y documentación de conducción
        "conductor",
        "conductores",
        "conducir",
        "conduccion",
        "manejar",
        "manejando",
        "licencia",
        "licencias",
        "brevete",
        "brevetes",
        "revalidacion",
        "revalidar",
        "recategorizacion",
        "vigencia",
        "escuela",
        "escuelas",
        "placa",
        "placas",
        "rodaje",
        "soat",
        "poliza",
        "peaton",
        "peatones",
        "peatonal",
        # Reglas de circulación, velocidades y señalización
        "velocidad",
        "velocidades",
        "kmh",
        "semaforo",
        "semaforos",
        "semaforica",
        "semaforicas",
        "semaforizadas",
        "roja",
        "ambar",
        "calzada",
        "acera",
        "vereda",
        "carril",
        "calle",
        "calles",
        "jiron",
        "jirones",
        "avenida",
        "avenidas",
        "carretera",
        "carreteras",
        "autopista",
        "interseccion",
        "intersecciones",
        "cruce",
        "crucero",
        "estacionar",
        "estacionamiento",
        "parqueo",
        "adelantar",
        "adelantamiento",
        "volante",
        "bocina",
        "luces",
        "parabrisas",
        "escolar",
        "escolares",
        "colegio",
        "colegios",
        "hospital",
        "hospitales",
        # Seguridad vial, alcohol y medidas/sanciones de tránsito
        "cinturon",
        "cinturones",
        "casco",
        "alcoholemia",
        "alcohol",
        "alcoholico",
        "alcoholicas",
        "ebriedad",
        "ebrio",
        "borracho",
        "dosaje",
        "etilico",
        "papeleta",
        "papeletas",
        "internamiento",
        "dmv",
        "deposito",
        "corralon",
        "retencion",
        "remocion",
        "inhabilitacion",
        "punto",
        "puntos",
        "puntaje",
        "accidente",
        "accidentes",
        "siniestro",
        "celular",
        "telefono",
        # Autoridades y normas del dominio
        "mtc",
        "sutran",
        "pnp",
        "rnt",
        "tuo",
        "transportes",
        "comunicacion",
        "comunicaciones",
        "luz",
        "27181",
    }
)


# ---------------------------------------------------------------------------
# Guardrail de Abstención Anti-Alucinación
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AbstentionDecision:
    """Resultado transparente del guardrail de abstención."""

    should_abstain: bool
    reason: str | None
    top_bm25: float
    top_semantic: float
    token_coverage: float
    has_domain_anchor: bool


def _query_has_domain_anchor(question: str) -> bool:
    """Determina si la consulta contiene al menos un ancla del dominio vial."""
    if extract_query_infraction_codes(question):
        return True
    if extract_query_norm_docs(question):
        return True

    # Categorías de licencia explícitas (ej. A-I, A-IIa, B-IIc)
    folded = strip_accents(question)
    if any(tag in folded for tag in ("a-i", "a-ii", "a-iii", "b-i", "b-ii", "km/h")):
        return True

    tokens = set(tokenize_legal(question, remove_stopwords=True))
    if tokens & TRAFFIC_DOMAIN_ANCHORS:
        return True

    # Verificar tokens tras expansión transparente de sinónimos
    expanded_tokens = set(tokenize_legal(expand_query_synonyms(question), remove_stopwords=True))
    if expanded_tokens & TRAFFIC_DOMAIN_ANCHORS:
        return True

    return False


def evaluate_abstention_guardrail(
    question: str,
    retrieved: list[RetrievedChunk],
    retriever: HybridLegalRetriever,
    *,
    min_bm25_with_domain: float = 8.0,
    min_semantic_with_domain: float = 0.45,
    min_coverage_with_domain: float = 0.30,
    min_bm25_without_domain: float = 20.0,
    min_semantic_without_domain: float = 0.58,
    min_coverage_without_domain: float = 0.60,
) -> AbstentionDecision:
    """Evalúa evidencia recuperada ANTES de generar para evitar alucinaciones.

    Combina cuatro señales complementarias:
    1. Mejor puntaje léxico BM25 entre los chunks recuperados.
    2. Mejor similitud coseno semántica (LSA 256d) entre los chunks recuperados.
    3. Cobertura de tokens informativos de la consulta en los top-3 chunks.
    4. Presencia de términos ancla del dominio de tránsito terrestre peruano.
    """
    if not question or not question.strip():
        return AbstentionDecision(True, "empty_query", 0.0, 0.0, 0.0, False)

    query_tokens = tokenize_legal(question, remove_stopwords=True)
    if not query_tokens or not retrieved:
        return AbstentionDecision(True, "no_evidence_retrieved", 0.0, 0.0, 0.0, False)

    top_bm25 = max(r.bm25_score for r in retrieved)
    top_semantic = max(r.semantic_score for r in retrieved)
    coverage = retriever.query_coverage_in_chunks(question, retrieved, top_n=3)
    has_anchor = _query_has_domain_anchor(question)

    # Regla 1: sin evidencia léxica ni semántica mínima
    if top_bm25 < 6.0 and top_semantic < 0.42:
        return AbstentionDecision(
            True,
            f"low_retrieval_confidence (bm25={top_bm25:.2f}, sem={top_semantic:.3f})",
            top_bm25,
            top_semantic,
            coverage,
            has_anchor,
        )

    # Regla 2: consulta sin términos de dominio vial -> exigir alineación muy alta
    if not has_anchor:
        if (
            top_bm25 < min_bm25_without_domain
            or top_semantic < min_semantic_without_domain
            or coverage < min_coverage_without_domain
        ):
            return AbstentionDecision(
                True,
                (
                    f"out_of_domain (bm25={top_bm25:.2f}, sem={top_semantic:.3f}, "
                    f"coverage={coverage:.2f}, domain_anchor=False)"
                ),
                top_bm25,
                top_semantic,
                coverage,
                has_anchor,
            )

    # Regla 3: consulta con ancla de dominio -> verificar respaldo mínimo en corpus
    if (top_bm25 < min_bm25_with_domain and top_semantic < min_semantic_with_domain) or (
        coverage < min_coverage_with_domain and top_bm25 < 14.0
    ):
        return AbstentionDecision(
            True,
            (
                f"insufficient_evidence (bm25={top_bm25:.2f}, sem={top_semantic:.3f}, "
                f"coverage={coverage:.2f})"
            ),
            top_bm25,
            top_semantic,
            coverage,
            has_anchor,
        )

    return AbstentionDecision(False, None, top_bm25, top_semantic, coverage, has_anchor)


# ---------------------------------------------------------------------------
# Pipeline RAG completo
# ---------------------------------------------------------------------------


class NormaVialPipeline:
    """Orquestador principal del sistema RAG de NormaVial."""

    def __init__(
        self,
        chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        retriever: HybridLegalRetriever | None = None,
        generator: LegalAnswerGenerator | None = None,
    ) -> None:
        self.retriever = retriever or HybridLegalRetriever(
            chunks_path=chunks_path,
            index_dir=index_dir,
            auto_build=True,
        )
        self.generator = generator or LegalAnswerGenerator()

    def active_provider(self) -> str:
        """Retorna el modo activo esperado según las variables de entorno actuales."""
        prov = detect_configured_provider()
        return f"llm:{prov}" if prov else "extractive"

    def ask(
        self,
        question: str,
        *,
        top_k: int = 5,
        retrieval_mode: RetrievalMode = "hybrid",
        doc_ids: list[str] | None = None,
        provider: str = "auto",
    ) -> RagResponse:
        """Responde una consulta legal con recuperación híbrida, guardrail y citas verificadas."""
        t0 = time.perf_counter()

        retrieved = self.retriever.retrieve(
            question,
            top_k=top_k,
            mode=retrieval_mode,
            doc_ids=doc_ids,
        )

        decision = evaluate_abstention_guardrail(question, retrieved, self.retriever)
        if decision.should_abstain:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mode = "extractive" if provider in ("auto", "extractive") else f"llm:{provider}"
            return RagResponse(
                question=question,
                answer=ABSTENTION_ANSWER_TEMPLATE,
                status="abstained",
                mode=mode if detect_configured_provider() and provider == "auto" else "extractive",
                citations=[],
                retrieved_chunks=retrieved,
                latency_ms=elapsed_ms,
                abstention_reason=decision.reason,
            )

        answer, mode, citations = self.generator.generate(
            question=question,
            retrieved_chunks=retrieved,
            provider=provider,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RagResponse(
            question=question,
            answer=answer,
            status="answered",
            mode=mode,
            citations=citations,
            retrieved_chunks=retrieved,
            latency_ms=elapsed_ms,
            abstention_reason=None,
        )


# ---------------------------------------------------------------------------
# Interfaz CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consulta CLI del pipeline RAG NormaVial.")
    parser.add_argument("--query", type=str, required=True, help="Pregunta en español sobre tránsito del Perú.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "bm25", "semantic"])
    parser.add_argument("--provider", type=str, default="auto")
    parser.add_argument("--doc-id", action="append", default=None)
    parser.add_argument("--json", action="store_true", help="Imprime salida completa en formato JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pipeline = NormaVialPipeline()
    resp = pipeline.ask(
        args.query,
        top_k=args.top_k,
        retrieval_mode=args.mode,
        doc_ids=args.doc_id,
        provider=args.provider,
    )
    if args.json:
        print(json.dumps(resp.to_dict(), ensure_ascii=False, indent=2))
        return

    print(f"Estado: {resp.status} | Modo: {resp.mode} | Latencia: {resp.latency_ms:.2f} ms")
    if resp.abstention_reason:
        print(f"Motivo abstención: {resp.abstention_reason}")
    print("\n" + resp.answer)
    if resp.citations:
        print("\nCitas verificadas:")
        for c in resp.citations:
            print(f"  - [{c.label}] -> {c.url_oficial}")


__all__ = [
    "ABSTENTION_ANSWER_TEMPLATE",
    "AbstentionDecision",
    "Citation",
    "NormaVialPipeline",
    "RagResponse",
    "evaluate_abstention_guardrail",
]

if __name__ == "__main__":
    main()
