"""Pruebas unitarias y de integridad del corpus legal de NormaVial."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from rag.ingest import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_RAW_DIR,
    SOURCES,
    clean_ligatures_and_spaces,
    compute_sha256,
    dehyphenate_and_unwrap,
    extract_infraction_codes,
)

CHUNKS_PATH = DEFAULT_CORPUS_DIR / "chunks.jsonl"
MANIFEST_PATH = DEFAULT_CORPUS_DIR / "corpus_manifest.json"

REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "doc_id",
    "norma",
    "titulo_norma",
    "seccion",
    "articulo",
    "codigos_infraccion",
    "pagina_inicio",
    "pagina_fin",
    "url_oficial",
    "texto",
    "char_len",
}

EXPECTED_DOC_IDS = {
    "ds_016_2009_mtc",
    "ds_007_2016_mtc",
    "ds_025_2021_mtc",
    "ley_27181",
}


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_PATH.exists(), f"Falta {MANIFEST_PATH}. Ejecuta `python -m rag.ingest --use-local`."
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def chunks() -> list[dict]:
    assert CHUNKS_PATH.exists(), f"Falta {CHUNKS_PATH}. Ejecuta `python -m rag.ingest --use-local`."
    records = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# 1. Existencia, esquema y manifest
# ---------------------------------------------------------------------------


def test_corpus_files_exist() -> None:
    assert CHUNKS_PATH.is_file()
    assert MANIFEST_PATH.is_file()
    assert CHUNKS_PATH.stat().st_size > 100_000
    assert MANIFEST_PATH.stat().st_size > 1_000


def test_manifest_totals_and_hashes(manifest: dict, chunks: list[dict]) -> None:
    assert manifest["total_documentos"] == 4
    assert manifest["total_paginas"] == 195
    assert manifest["total_chunks"] == len(chunks)
    assert len(manifest["documentos"]) == 4

    counts_by_doc = Counter(c["doc_id"] for c in chunks)
    doc_ids_in_manifest = set()
    for doc_entry in manifest["documentos"]:
        doc_id = doc_entry["doc_id"]
        doc_ids_in_manifest.add(doc_id)
        assert doc_entry["chunks"] == counts_by_doc[doc_id]
        assert doc_entry["chunks"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", doc_entry["sha256"])

        assert doc_entry["tamano_bytes"] > 0

        raw_pdf = DEFAULT_RAW_DIR / doc_entry["archivo"]
        if raw_pdf.is_file():
            assert compute_sha256(raw_pdf) == doc_entry["sha256"]
            assert raw_pdf.stat().st_size == doc_entry["tamano_bytes"]

    assert doc_ids_in_manifest == EXPECTED_DOC_IDS


def test_manifest_documents_cleaning_findings(manifest: dict) -> None:
    hallazgos_text = json.dumps(manifest["hallazgos_limpieza"], ensure_ascii=False)
    assert "039-2021-RE" in hallazgos_text
    assert "692-2021-MTC/01.03" in hallazgos_text
    assert "doble columna" in hallazgos_text.lower() or "lectura_doble_columna" in hallazgos_text


# ---------------------------------------------------------------------------
# 2. Integridad de todos los chunks
# ---------------------------------------------------------------------------


def test_all_four_normas_represented(chunks: list[dict]) -> None:
    present = {c["doc_id"] for c in chunks}
    assert present == EXPECTED_DOC_IDS


def test_chunk_ids_unique_and_schema_valid(chunks: list[dict]) -> None:
    seen_ids: set[str] = set()
    for c in chunks:
        assert REQUIRED_CHUNK_FIELDS.issubset(c.keys())
        cid = c["chunk_id"]
        assert isinstance(cid, str) and cid
        assert cid not in seen_ids, f"chunk_id duplicado: {cid}"
        seen_ids.add(cid)

        assert isinstance(c["texto"], str) and c["texto"].strip() != ""
        assert c["char_len"] == len(c["texto"])
        assert c["char_len"] >= 60, f"Chunk demasiado corto ({c['char_len']} chars): {cid}"
        assert isinstance(c["codigos_infraccion"], list)
        assert c["url_oficial"].startswith("https://www.gob.pe/")
        assert isinstance(c["seccion"], str) and c["seccion"].strip() != ""
        assert isinstance(c["articulo"], str) and c["articulo"].strip() != ""


def test_page_ranges_within_pdf_bounds(manifest: dict, chunks: list[dict]) -> None:
    max_pages = {d["doc_id"]: d["paginas"] for d in manifest["documentos"]}
    for c in chunks:
        p_ini = c["pagina_inicio"]
        p_fin = c["pagina_fin"]
        limit = max_pages[c["doc_id"]]
        assert isinstance(p_ini, int) and isinstance(p_fin, int)
        assert 1 <= p_ini <= p_fin <= limit, (
            f"Rango de páginas inválido en {c['chunk_id']} ({c['doc_id']}): {p_ini}-{p_fin} (max {limit})"
        )


# ---------------------------------------------------------------------------
# 3. Limpieza crítica: cero normas ajenas y cero ruido de cabeceras/ligaduras
# ---------------------------------------------------------------------------


def test_foreign_norms_completely_removed_from_ds_025(chunks: list[dict]) -> None:
    vel_chunks = [c for c in chunks if c["doc_id"] == "ds_025_2021_mtc"]
    assert len(vel_chunks) > 0
    combined = "\n".join(c["texto"] for c in vel_chunks)

    # Norma previa ajena (Relaciones Exteriores / SENASA)
    assert "039-2021-RE" not in combined
    assert "SENASA" not in combined
    assert "COSAVE" not in combined

    # Norma posterior ajena en pág. 10 (telecomunicaciones)
    assert "692-2021-MTC/01.03" not in combined
    assert "TV CONECTANDO LOS PUEBLOS" not in combined.upper()


def test_no_header_footer_or_ligature_noise(chunks: list[dict]) -> None:
    forbidden = (
        "Sistema Peruano de Información Jurídica",
        "Firmado Digitalmente por:",
        "EDITORA PERU",
        "NORMAS LEGALES",
        "\ufb01",
        "\ufb02",
        "certifi cados",
        "identifi cador",
    )
    for c in chunks:
        txt = c["texto"]
        for bad in forbidden:
            assert bad not in txt, f"Ruido {bad!r} encontrado en {c['chunk_id']}"


# ---------------------------------------------------------------------------
# 4. Cobertura de contenidos legales clave reales en cada norma
# ---------------------------------------------------------------------------


def test_ds_025_contains_speed_limits_and_m20(chunks: list[dict]) -> None:
    vel_chunks = [c for c in chunks if c["doc_id"] == "ds_025_2021_mtc"]
    speed_hits = [c for c in vel_chunks if "30 km/h" in c["texto"] and "50 km/h" in c["texto"]]
    assert len(speed_hits) >= 2, "Se esperaban límites de 30 km/h y 50 km/h (Arts. 162 y 163)."
    assert any(c["articulo"] == "Artículo 162" for c in speed_hits)

    m20_table = [
        c for c in vel_chunks
        if "M20" in c["codigos_infraccion"] and "Cuadro de Infracciones" in c["articulo"]
    ]
    assert len(m20_table) >= 1, "Se esperaba la fila estructurada de infracción M20."


def test_ds_016_contains_rnt_articles_and_m01_m02_codes(chunks: list[dict]) -> None:
    rnt_chunks = [c for c in chunks if c["doc_id"] == "ds_016_2009_mtc"]
    codes_rnt = {code for c in rnt_chunks for code in c["codigos_infraccion"]}
    assert "M01" in codes_rnt
    assert "M02" in codes_rnt
    assert any(c["articulo"] == "Artículo 1" for c in rnt_chunks)
    assert any(c["articulo"] == "Artículo 162" for c in rnt_chunks)


def test_ds_007_contains_license_categories_and_m40(chunks: list[dict]) -> None:
    lic_chunks = [c for c in chunks if c["doc_id"] == "ds_007_2016_mtc"]
    full_lic = "\n".join(c["texto"] for c in lic_chunks)
    assert "A-I" in full_lic
    assert re.search(r"A-II-?a|CATEGOR[ÍI]A II-a", full_lic, re.IGNORECASE)
    assert any("M40" in c["codigos_infraccion"] for c in lic_chunks)
    # Verificar que Artículo 9 (clasificación vehicular M1/M2/M3) no genera falsos códigos de infracción
    art9_chunks = [c for c in lic_chunks if c["articulo"] == "Artículo 9"]
    assert len(art9_chunks) >= 2
    for c in art9_chunks:
        assert c["codigos_infraccion"] == [], f"Falso positivo vehicular en {c['chunk_id']}: {c['codigos_infraccion']}"


def test_ley_27181_contains_competencias(chunks: list[dict]) -> None:
    ley_chunks = [c for c in chunks if c["doc_id"] == "ley_27181"]
    full_ley = "\n".join(c["texto"] for c in ley_chunks).lower()
    assert "competencias" in full_ley
    assert "municipalidades provinciales" in full_ley
    assert "ministerio de transportes" in full_ley


# ---------------------------------------------------------------------------
# 5. Pruebas unitarias de funciones auxiliares
# ---------------------------------------------------------------------------


def test_extract_infraction_codes_normalization_and_filtering() -> None:
    sample = (
        "Infracciones tipificadas como M1, M.2, M.03, G.28, L.2 y M20. "
        "No aplica a vehículos de la categoría L5 ni a vehículos de las categorías M1, M2 y M3 "
        "de la clasificación vehicular ni Categoría M3 Clase III."
    )
    assert extract_infraction_codes(sample) == ["M01", "M02", "M03", "M20", "G28", "L02"]


def test_dehyphenate_and_ligatures() -> None:
    txt, count = clean_ligatures_and_spaces("Certi\ufb01 cado de clasi\ufb01 cación y \ufb02 ota")
    assert count == 3
    assert txt == "Certificado de clasificación y flota"
    assert dehyphenate_and_unwrap("regla-\nmento nacional de trán-\nsito") == "reglamento nacional de tránsito"


def test_sources_catalog_integrity() -> None:
    assert len(SOURCES) == 4
    assert {s.doc_id for s in SOURCES} == EXPECTED_DOC_IDS
