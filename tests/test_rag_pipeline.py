"""Suite de pruebas para el sistema RAG híbrido, generación verificada y evaluación de NormaVial."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.evaluate import DEFAULT_BENCHMARK_PATH, DEFAULT_REPORT_PATH, run_evaluation
from rag.generator import Citation, RagResponse
from rag.pipeline import NormaVialPipeline
from rag.retriever import (
    DEFAULT_INDEX_DIR,
    MODEL_BUNDLE_FILE,
    SEMANTIC_INDEX_FILE,
    HybridLegalRetriever,
    RetrievedChunk,
    extract_query_articles,
    extract_query_infraction_codes,
    normalize_legal_text,
)


@pytest.fixture(scope="module")
def retriever() -> HybridLegalRetriever:
    return HybridLegalRetriever(auto_build=True)


@pytest.fixture(scope="module")
def pipeline(retriever: HybridLegalRetriever) -> NormaVialPipeline:
    return NormaVialPipeline(retriever=retriever)


# ---------------------------------------------------------------------------
# 1. Índice híbrido, normalización legal y modos de recuperación
# ---------------------------------------------------------------------------


def test_index_artifacts_loaded_and_corpus_complete(retriever: HybridLegalRetriever) -> None:
    assert len(retriever.chunks) == 915
    assert retriever.embeddings.shape == (915, 256)
    assert (DEFAULT_INDEX_DIR / SEMANTIC_INDEX_FILE).exists()
    assert (DEFAULT_INDEX_DIR / MODEL_BUNDLE_FILE).exists()
    # Verificar normalización L2 de los vectores LSA
    norms = (retriever.embeddings**2).sum(axis=1) ** 0.5
    assert float(norms.min()) > 0.99
    assert float(norms.max()) < 1.01


def test_legal_code_and_article_normalization() -> None:
    assert extract_query_infraction_codes("¿Qué dice la infracción M1 y G5?") == ["M01", "G05"]
    assert extract_query_infraction_codes("Multa M.20 y G.28") == ["M20", "G28"]
    assert extract_query_articles("Según Art. 162 y Artículo 168-A") == ["162", "168-a"]

    norm_a = normalize_legal_text("Licencia A-IIa y Art. 162 a 30 km/h")
    norm_b = normalize_legal_text("Licencia A-II-a y Artículo 162 a 30 km/h")
    assert "lic_a_iia" in norm_a and "lic_a_iia" in norm_b
    assert "art_162" in norm_a and "art_162" in norm_b
    assert "30_kmh" in norm_a


@pytest.mark.parametrize("mode", ["bm25", "semantic", "hybrid"])
def test_retrieve_non_empty_in_all_modes(retriever: HybridLegalRetriever, mode: str) -> None:
    results = retriever.retrieve(
        "¿Cuál es el límite máximo de velocidad en calles y avenidas de zona urbana?",
        top_k=5,
        mode=mode,  # type: ignore[arg-type]
    )
    assert len(results) == 5
    for idx, rc in enumerate(results, start=1):
        assert isinstance(rc, RetrievedChunk)
        assert rc.rank == idx
        assert rc.citation_label
        assert "Pág" in rc.citation_label
        assert rc.bm25_score >= 0.0
        assert 0.0 <= rc.semantic_score <= 1.0
        assert rc.rrf_score >= 0.0


@pytest.mark.parametrize("target_doc_id", ["ds_025_2021_mtc", "ds_007_2016_mtc", "ley_27181"])
def test_retrieve_respects_doc_id_filter(retriever: HybridLegalRetriever, target_doc_id: str) -> None:
    results = retriever.retrieve(
        "¿Qué establece la normativa sobre licencias, velocidad y tránsito?",
        top_k=5,
        mode="hybrid",
        doc_ids=[target_doc_id],
    )
    assert len(results) == 5
    assert all(rc.chunk["doc_id"] == target_doc_id for rc in results)


def test_infraction_code_exact_boost(retriever: HybridLegalRetriever) -> None:
    results = retriever.retrieve("¿Cuál es la sanción de la infracción M20?", top_k=3, mode="hybrid")
    assert results
    assert results[0].chunk["doc_id"] == "ds_025_2021_mtc"
    assert "M20" in results[0].chunk["codigos_infraccion"]


# ---------------------------------------------------------------------------
# 2. Pipeline RAG: citas verificadas, abstención y resiliencia sin API keys
# ---------------------------------------------------------------------------


def test_in_domain_answer_has_structured_verified_citations(
    pipeline: NormaVialPipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in ("GROQ_API_KEY", "GEMINI_API_KEY", "HF_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)

    resp = pipeline.ask("¿Cuál es el límite máximo de velocidad en calles, jirones y avenidas de zona urbana?")
    assert isinstance(resp, RagResponse)
    assert resp.status == "answered"
    assert resp.mode == "extractive"
    assert resp.abstention_reason is None
    assert resp.latency_ms >= 0.0
    assert len(resp.citations) >= 1

    for cit in resp.citations:
        assert isinstance(cit, Citation)
        assert cit.label
        assert cit.doc_id
        assert cit.norma
        assert cit.articulo
        assert cit.pagina_inicio >= 1
        assert cit.pagina_fin >= cit.pagina_inicio
        assert cit.url_oficial.startswith("https://www.gob.pe/")
        assert f"[{cit.label}]" in resp.answer


@pytest.mark.parametrize(
    "ood_question",
    [
        "¿Cuál es la receta tradicional del ceviche peruano?",
        "¿Qué selección ganó el Mundial de Fútbol de Qatar 2022?",
        "¿Cómo se calcula y declara el Impuesto a la Renta de cuarta categoría ante la SUNAT?",
        "¿Cómo entrenar una red neuronal convolucional en PyTorch con GPU?",
    ],
)
def test_out_of_domain_queries_abstain_explicitly(
    pipeline: NormaVialPipeline,
    ood_question: str,
) -> None:
    resp = pipeline.ask(ood_question)
    assert resp.status == "abstained"
    assert resp.citations == []
    assert resp.abstention_reason is not None
    assert "No encontré respaldo suficiente" in resp.answer


def test_pipeline_no_crash_without_api_keys_or_on_provider_failure(
    pipeline: NormaVialPipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in ("GROQ_API_KEY", "GEMINI_API_KEY", "HF_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)

    # Sin API keys -> modo extractivo determinista
    resp_offline = pipeline.ask("¿Cuál es el grado alcohólico máximo permitido si manejo borracho?")
    assert resp_offline.status == "answered"
    assert resp_offline.mode == "extractive"
    assert len(resp_offline.citations) >= 1

    # Si se pide un proveedor sin clave configurada -> fallback seguro a extractivo sin crash
    resp_fallback = pipeline.ask(
        "¿Cuál es la sanción de la infracción M40 por licencia vencida?",
        provider="groq",
    )
    assert resp_fallback.status == "answered"
    assert resp_fallback.mode == "extractive"
    assert len(resp_fallback.citations) >= 1


# ---------------------------------------------------------------------------
# 3. Gate cuantitativo automatizado sobre el benchmark real de 20 preguntas
# ---------------------------------------------------------------------------


def test_quantitative_evaluation_quality_gates(tmp_path: Path) -> None:
    assert DEFAULT_BENCHMARK_PATH.exists()
    bench = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert len(bench["questions"]) == 20

    temp_report = tmp_path / "eval_report_test.json"
    report = run_evaluation(
        benchmark_path=DEFAULT_BENCHMARK_PATH,
        report_path=temp_report,
        provider="extractive",
    )

    assert temp_report.exists()
    hybrid = report["ablation"]["hybrid"]
    ps = report["pipeline_summary"]

    assert hybrid["recall_at_5"] >= 0.85, f"Recall@5 híbrido bajo: {hybrid['recall_at_5']}"
    assert ps["abstention_accuracy"] == 1.0, f"Abstention accuracy imperfecta: {ps['abstention_accuracy']}"
    assert ps["false_abstention_rate"] == 0.0, f"False abstention rate > 0: {ps['false_abstention_rate']}"
    assert ps["citation_rate"] == 1.0, f"Citation rate imperfecta: {ps['citation_rate']}"
    assert report["quality_gates"]["all_passed"] is True

    # Verificar que el reporte oficial también exista y sea consistente
    assert DEFAULT_REPORT_PATH.exists()
