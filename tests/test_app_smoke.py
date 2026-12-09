"""Pruebas smoke de interfaz editorial, configuración y despliegue de NormaVial."""

from __future__ import annotations

import py_compile
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as normavial_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"
CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"

# Rangos Unicode de emojis/pictografías prohibidos por la guía editorial
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "]"
)


def test_app_py_compiles_without_syntax_errors() -> None:
    compiled = py_compile.compile(str(APP_PATH), doraise=True)
    assert compiled is not None


def test_app_contains_no_emojis() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    matches = _EMOJI_PATTERN.findall(source)
    assert matches == [], f"Se detectaron emojis no permitidos en app.py: {matches}"


def test_streamlit_config_toml_exists_and_valid() -> None:
    assert CONFIG_PATH.exists(), "Falta .streamlit/config.toml"
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert 'primaryColor = "#B45309"' in text
    assert 'backgroundColor = "#FAF8F5"' in text
    assert 'secondaryBackgroundColor = "#FFFFFF"' in text
    assert 'textColor = "#0F172A"' in text
    assert "headless = true" in text
    assert "gatherUsageStats = false" in text


def test_dockerfile_ready_for_hf_spaces_and_local() -> None:
    assert DOCKERFILE_PATH.exists(), "Falta Dockerfile"
    content = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in content
    assert "useradd -m -u 1000 user" in content
    assert "USER user" in content
    assert "python -m rag.retriever --build" in content
    assert "EXPOSE 7860" in content
    assert "--server.port=7860" in content
    assert "--server.address=0.0.0.0" in content
    assert "--server.headless=true" in content


def test_manifest_eval_report_and_ablation_rows_load() -> None:
    manifest = normavial_app.load_corpus_manifest()
    assert manifest["total_documentos"] == 4
    assert manifest["total_paginas"] == 195
    assert manifest["total_chunks"] == 915
    assert len(manifest["documentos"]) == 4

    eval_report = normavial_app.load_evaluation_report()
    assert "ablation" in eval_report
    rows = normavial_app.build_ablation_rows(eval_report)
    assert [r["key"] for r in rows] == ["bm25", "semantic", "hybrid"]
    assert all(r["recall_at_5"].endswith("%") for r in rows)


def test_explorer_filtering_and_theme_css() -> None:
    chunks = normavial_app.load_corpus_chunks()
    assert len(chunks) == 915

    vel_chunks = normavial_app.filter_corpus_chunks(chunks, doc_id="ds_025_2021_mtc")
    assert len(vel_chunks) == 73
    assert all(c["doc_id"] == "ds_025_2021_mtc" for c in vel_chunks)

    m20_chunks = normavial_app.filter_corpus_chunks(chunks, search_query="M20")
    assert len(m20_chunks) > 0
    assert any("M20" in c.get("codigos_infraccion", []) for c in m20_chunks)

    light_css = normavial_app.build_theme_css(dark_mode=False)
    dark_css = normavial_app.build_theme_css(dark_mode=True)
    assert "#FAF8F5" in light_css
    assert "#111318" in dark_css
    assert "#181B22" in dark_css
    assert "#F59E0B" in dark_css


def test_pipeline_in_domain_and_out_of_domain_smoke() -> None:
    pipeline = normavial_app.build_pipeline_resilient()

    in_domain = pipeline.ask(
        "¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
        provider="extractive",
    )
    assert in_domain.status == "answered"
    assert len(in_domain.citations) >= 1
    assert all("gob.pe" in c.url_oficial for c in in_domain.citations)

    out_of_domain = pipeline.ask(
        "¿Cómo se prepara el ceviche?",
        provider="extractive",
    )
    assert out_of_domain.status == "abstained"
    assert out_of_domain.citations == []


def test_streamlit_apptest_renders_and_handles_callbacks() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Alternar modo oscuro vía callback on_click sin errores de Streamlit
    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["dark_mode"] is True

    # Ejecutar consulta de ejemplo en dominio mediante callback on_click
    at.button(key="example_q_1").click().run()
    assert not at.exception
    assert at.session_state["last_response"] is not None
    assert at.session_state["last_response"].status == "answered"

    # Ejecutar consulta de ejemplo fuera de alcance
    at.button(key="example_q_4").click().run()
    assert not at.exception
    assert at.session_state["last_response"] is not None
    assert at.session_state["last_response"].status == "abstained"


def test_hf_gradio_app_compiles_no_emojis_and_answers() -> None:
    hf_path = PROJECT_ROOT / "hf_app.py"
    assert hf_path.exists(), "Falta hf_app.py para Hugging Face Spaces (Gradio)"
    py_compile.compile(str(hf_path), doraise=True)

    source = hf_path.read_text(encoding="utf-8")
    assert _EMOJI_PATTERN.findall(source) == []

    import hf_app

    ans_ok, chunks_ok = hf_app.answer_question(
        "¿Cuáles son los límites máximos de velocidad en zonas urbanas?",
        "Todas las normas (4)",
    )
    assert "Respaldado en normativa" in ans_ok
    assert "gob.pe" in ans_ok.lower()
    assert "Fragmento #1" in chunks_ok

    ans_ood, _ = hf_app.answer_question("¿Cómo se prepara el ceviche?", "Todas las normas (4)")
    assert "Sin respaldo en el corpus" in ans_ood

    exp_html = hf_app.explore_corpus("Todas las normas (4)", "M20")
    assert "M20" in exp_html

    meth_html = hf_app.render_methodology_html()
    assert "Híbrido RRF" in meth_html
    assert "915" in meth_html
