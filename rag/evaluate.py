"""Evaluación cuantitativa y estudio de ablación para NormaVial RAG.

Ejecuta:
1. Ablación comparativa de recuperación sobre las 16 preguntas en dominio de
   ``data/eval/benchmark.json``:
   - ``bm25`` (solo léxico legal)
   - ``semantic`` (solo LSA 256d coseno)
   - ``hybrid`` (BM25 + LSA + Reciprocal Rank Fusion RRF)
   Calcula ``Recall@1``, ``Recall@3``, ``Recall@5``, ``MRR@5`` y latencia media (ms).

2. Evaluación integral del pipeline RAG sobre las 20 preguntas (16 en dominio +
   4 trampa fuera de dominio):
   - ``citation_rate`` (% respuestas en dominio con citas verificadas válidas)
   - ``abstention_accuracy`` (% consultas fuera de dominio correctamente abstenidas)
   - ``false_abstention_rate`` (% consultas en dominio rechazadas por error)
   - Latencia media extremo a extremo (ms).

Guarda el reporte detallado en ``data/eval/eval_report.json``.

Uso CLI:
    python -m rag.evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.pipeline import NormaVialPipeline
from rag.retriever import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_DIR,
    HybridLegalRetriever,
    RetrievalMode,
    RetrievedChunk,
    strip_accents,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "eval" / "benchmark.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_report.json"


def is_chunk_relevant(chunk: dict[str, Any], item: dict[str, Any]) -> bool:
    """Evalúa estrictamente si un chunk recuperado satisface la pregunta esperada.

    Requiere coincidencia exacta de ``doc_id``, coincidencia con el artículo/cuadro
    verificado en ``expected_articles`` y presencia de evidencia clave en ``texto``.
    """
    expected_doc_id = item.get("expected_doc_id")
    if expected_doc_id and chunk.get("doc_id") != expected_doc_id:
        return False

    expected_articles = [strip_accents(a) for a in item.get("expected_articles", []) if a]
    chunk_article = strip_accents(str(chunk.get("articulo", "")))
    article_match = any(
        chunk_article == art or chunk_article.startswith(f"{art} ") or chunk_article.startswith(f"{art}(")
        for art in expected_articles
    )

    expected_keywords = [strip_accents(k) for k in item.get("expected_keywords", []) if k]
    chunk_text = strip_accents(f"{chunk.get('articulo', '')} {chunk.get('texto', '')}")
    if expected_keywords:
        kw_hits = sum(1 for kw in expected_keywords if kw in chunk_text)
        kw_ratio = kw_hits / len(expected_keywords)
    else:
        kw_ratio = 1.0

    if expected_articles:
        return article_match and (not expected_keywords or kw_ratio >= 0.25)
    return kw_ratio >= 0.60


def evaluate_retrieval_mode(
    retriever: HybridLegalRetriever,
    in_domain_items: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evalúa ``Recall@1``, ``Recall@3``, ``Recall@5``, ``MRR@5`` y latencia para un modo."""
    hits_1 = 0
    hits_3 = 0
    hits_5 = 0
    rr_sum = 0.0
    latencies_ms: list[float] = []
    per_question: list[dict[str, Any]] = []

    for item in in_domain_items:
        q = item["question"]
        t0 = time.perf_counter()
        results: list[RetrievedChunk] = retriever.retrieve(q, top_k=top_k, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        first_hit_rank: int | None = None
        for r in results:
            if is_chunk_relevant(r.chunk, item):
                first_hit_rank = r.rank
                break

        if first_hit_rank is not None:
            if first_hit_rank <= 1:
                hits_1 += 1
            if first_hit_rank <= 3:
                hits_3 += 1
            if first_hit_rank <= 5:
                hits_5 += 1
            rr_sum += 1.0 / first_hit_rank

        top1 = results[0] if results else None
        per_question.append(
            {
                "id": item["id"],
                "expected_doc_id": item["expected_doc_id"],
                "first_hit_rank": first_hit_rank,
                "hit_at_5": first_hit_rank is not None,
                "latency_ms": round(elapsed_ms, 2),
                "top1_chunk_id": top1.chunk["chunk_id"] if top1 else None,
                "top1_citation": top1.citation_label if top1 else None,
                "top1_bm25": round(top1.bm25_score, 3) if top1 else 0.0,
                "top1_semantic": round(top1.semantic_score, 4) if top1 else 0.0,
            }
        )

    n = max(1, len(in_domain_items))
    return {
        "mode": mode,
        "evaluated_questions": len(in_domain_items),
        "recall_at_1": round(hits_1 / n, 4),
        "recall_at_3": round(hits_3 / n, 4),
        "recall_at_5": round(hits_5 / n, 4),
        "mrr_at_5": round(rr_sum / n, 4),
        "mean_latency_ms": round(sum(latencies_ms) / n, 2),
        "hits_at_1": hits_1,
        "hits_at_3": hits_3,
        "hits_at_5": hits_5,
        "per_question": per_question,
    }


def run_evaluation(
    benchmark_path: Path | str = DEFAULT_BENCHMARK_PATH,
    report_path: Path | str | None = DEFAULT_REPORT_PATH,
    chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    provider: str = "extractive",
) -> dict[str, Any]:
    """Ejecuta la evaluación completa (ablación + pipeline RAG) y guarda el reporte JSON."""
    bench_file = Path(benchmark_path)
    benchmark = json.loads(bench_file.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = benchmark["questions"]

    in_domain = [q for q in questions if not q.get("expected_abstain", False)]
    out_of_domain = [q for q in questions if q.get("expected_abstain", False)]

    retriever = HybridLegalRetriever(chunks_path=chunks_path, index_dir=index_dir, auto_build=True)
    pipeline = NormaVialPipeline(retriever=retriever)

    # 1. Estudio de ablación de recuperación sobre las preguntas en dominio
    ablation: dict[str, Any] = {}
    for mode in ("bm25", "semantic", "hybrid"):
        ablation[mode] = evaluate_retrieval_mode(retriever, in_domain, mode=mode, top_k=5)

    # 2. Evaluación integral del pipeline RAG sobre las 20 preguntas
    in_domain_answered = 0
    in_domain_with_valid_citations = 0
    false_abstentions = 0
    ood_abstained = 0
    pipeline_latencies: list[float] = []
    pipeline_details: list[dict[str, Any]] = []

    for item in questions:
        resp = pipeline.ask(item["question"], top_k=5, retrieval_mode="hybrid", provider=provider)
        pipeline_latencies.append(resp.latency_ms)

        expected_abstain = bool(item.get("expected_abstain", False))
        has_valid_citations = bool(resp.citations) and all(
            bool(c.label)
            and bool(c.url_oficial)
            and c.pagina_inicio > 0
            and f"[{c.label}]" in resp.answer
            for c in resp.citations
        )

        if expected_abstain:
            if resp.status == "abstained" and len(resp.citations) == 0:
                ood_abstained += 1
        else:
            if resp.status == "abstained":
                false_abstentions += 1
            else:
                in_domain_answered += 1
                if has_valid_citations:
                    in_domain_with_valid_citations += 1

        pipeline_details.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "question": item["question"],
                "expected_abstain": expected_abstain,
                "status": resp.status,
                "mode": resp.mode,
                "citations_count": len(resp.citations),
                "has_valid_citations": has_valid_citations,
                "citations": [c.label for c in resp.citations],
                "abstention_reason": resp.abstention_reason,
                "latency_ms": round(resp.latency_ms, 2),
                "answer_preview": resp.answer[:240],
            }
        )

    n_in = max(1, len(in_domain))
    n_ood = max(1, len(out_of_domain))

    pipeline_summary = {
        "total_questions": len(questions),
        "in_domain_questions": len(in_domain),
        "out_of_domain_questions": len(out_of_domain),
        "provider_evaluated": provider,
        "citation_rate": round(in_domain_with_valid_citations / n_in, 4),
        "in_domain_answered": in_domain_answered,
        "in_domain_with_valid_citations": in_domain_with_valid_citations,
        "abstention_accuracy": round(ood_abstained / n_ood, 4),
        "ood_abstained": ood_abstained,
        "false_abstention_rate": round(false_abstentions / n_in, 4),
        "false_abstentions": false_abstentions,
        "mean_pipeline_latency_ms": round(sum(pipeline_latencies) / max(1, len(pipeline_latencies)), 2),
    }

    hybrid_recall_5 = ablation["hybrid"]["recall_at_5"]
    quality_gates = {
        "hybrid_recall_at_5_gte_0_85": hybrid_recall_5 >= 0.85,
        "abstention_accuracy_eq_1_0": pipeline_summary["abstention_accuracy"] == 1.0,
        "false_abstention_rate_eq_0_0": pipeline_summary["false_abstention_rate"] == 0.0,
        "citation_rate_eq_1_0": pipeline_summary["citation_rate"] == 1.0,
    }
    quality_gates["all_passed"] = all(quality_gates.values())

    report = {
        "proyecto": "NormaVial",
        "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_version": benchmark.get("version", "1.0"),
        "corpus_chunks": len(retriever.chunks),
        "corpus_sha256": retriever.corpus_sha256,
        "ablation": ablation,
        "pipeline_summary": pipeline_summary,
        "quality_gates": quality_gates,
        "pipeline_details": pipeline_details,
    }

    if report_path is not None:
        out_file = Path(report_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("\n=== NormaVial RAG — Estudio de Ablación (16 preguntas en dominio) ===")
    print(f"{'Modo':<12} {'Recall@1':>10} {'Recall@3':>10} {'Recall@5':>10} {'MRR@5':>10} {'Latencia (ms)':>15}")
    print("-" * 72)
    for mode in ("bm25", "semantic", "hybrid"):
        m = report["ablation"][mode]
        print(
            f"{mode:<12} {m['recall_at_1']:>10.4f} {m['recall_at_3']:>10.4f} "
            f"{m['recall_at_5']:>10.4f} {m['mrr_at_5']:>10.4f} {m['mean_latency_ms']:>15.2f}"
        )

    ps = report["pipeline_summary"]
    print("\n=== Evaluación Integral del Pipeline RAG (20 preguntas) ===")
    print(f"  Citation rate (en dominio)  : {ps['citation_rate']:.4f} ({ps['in_domain_with_valid_citations']}/{ps['in_domain_questions']})")
    print(f"  Abstention accuracy (OOD)   : {ps['abstention_accuracy']:.4f} ({ps['ood_abstained']}/{ps['out_of_domain_questions']})")
    print(f"  False abstention rate       : {ps['false_abstention_rate']:.4f} ({ps['false_abstentions']}/{ps['in_domain_questions']})")
    print(f"  Latencia media pipeline     : {ps['mean_pipeline_latency_ms']:.2f} ms")
    print(f"  Quality Gates passed        : {report['quality_gates']['all_passed']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación cuantitativa NormaVial RAG.")
    parser.add_argument("--benchmark", type=str, default=str(DEFAULT_BENCHMARK_PATH))
    parser.add_argument("--output", type=str, default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--provider", type=str, default="extractive")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_evaluation(
        benchmark_path=args.benchmark,
        report_path=args.output,
        provider=args.provider,
    )
    _print_summary(report)
    print(f"\nReporte guardado en: {args.output}")


if __name__ == "__main__":
    main()
