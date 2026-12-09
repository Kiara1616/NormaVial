"""Pipeline reproducible de ingesta y chunking estructural legal para NormaVial.

Extrae texto limpio de los PDFs oficiales del MTC / Gob.pe en ``data/raw/``,
respeta el orden de lectura de doble columna y tablas de *El Peruano*, recorta
normas ajenas colindantes en recortes diarios (ej. D.S. N° 039-2021-RE y
R.M. N° 692-2021-MTC/01.03 en ``ds_025_2021_mtc_velocidades.pdf``), segmenta
respetando la jerarquía legal (Títulos, Capítulos, Artículos, Disposiciones,
Anexos y Cuadros de Infracciones) y genera:

- ``data/corpus/chunks.jsonl``
- ``data/corpus/corpus_manifest.json``

Uso CLI:
    python -m rag.ingest --use-local
    python -m rag.ingest --download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pymupdf

# ---------------------------------------------------------------------------
# Catálogo oficial de fuentes normativas (100% reales MTC / Gob.pe)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

TARGET_MIN_CHARS = 600
TARGET_MAX_CHARS = 1400
SMALL_UNIT_THRESHOLD = 250
OVERLAP_CHARS = 120
HARD_MIN_CHARS = 80


@dataclass(frozen=True)
class SourceSpec:
    doc_id: str
    prefix: str
    norma: str
    titulo_norma: str
    archivo: str
    url_oficial: str
    url_pdf: str
    layout: str  # "spij_single" | "el_peruano_2col"


SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        doc_id="ds_016_2009_mtc",
        prefix="rnt",
        norma="D.S. N° 016-2009-MTC",
        titulo_norma="TUO del Reglamento Nacional de Tránsito – Código de Tránsito",
        archivo="ds_016_2009_mtc_rnt_spij.pdf",
        url_oficial="https://www.gob.pe/institucion/mtc/normas-legales/9897-016-2009-mtc",
        url_pdf=(
            "https://cdn.www.gob.pe/uploads/document/file/160630/"
            "Publicaci%C3%B3n%20del%20Decreto%20Supremo%20N%C2%B0%20016-2009-MTC"
            "%20en%20el%20Sistema%20Peruano%20de%20Informaci%C3%B3n%20Jur%C3%ADdica"
            "%20-%20SPIJ.pdf"
        ),
        layout="spij_single",
    ),
    SourceSpec(
        doc_id="ds_007_2016_mtc",
        prefix="lic",
        norma="D.S. N° 007-2016-MTC",
        titulo_norma="Reglamento Nacional del Sistema de Emisión de Licencias de Conducir",
        archivo="ds_007_2016_mtc_licencias.pdf",
        url_oficial="https://www.gob.pe/institucion/mtc/normas-legales/9961-007-2016-mtc",
        url_pdf=(
            "https://cdn.www.gob.pe/uploads/document/file/396829/"
            "9961-publicacion-del-decreto-supremo-n-007-2016-mtc-en-el-diario-oficial-el-peruano.pdf"
        ),
        layout="el_peruano_2col",
    ),
    SourceSpec(
        doc_id="ds_025_2021_mtc",
        prefix="vel",
        norma="D.S. N° 025-2021-MTC",
        titulo_norma=(
            "Reglamento del Sistema de Control de Licencias de Conducir por Puntos "
            "y modificatoria de límites de velocidad (RNT)"
        ),
        archivo="ds_025_2021_mtc_velocidades.pdf",
        url_oficial="https://www.gob.pe/institucion/mtc/normas-legales/2026176-025-2021-mtc",
        url_pdf="https://cdn.www.gob.pe/uploads/document/file/2022741/DS%20025-2021-MTC.pdf.pdf",
        layout="el_peruano_2col",
    ),
    SourceSpec(
        doc_id="ley_27181",
        prefix="ley",
        norma="Ley N° 27181",
        titulo_norma="Ley General de Transporte y Tránsito Terrestre",
        archivo="ley_27181_transporte.pdf",
        url_oficial="https://www.gob.pe/institucion/congreso-de-la-republica/normas-legales/9868-27181",
        url_pdf="https://cdn.www.gob.pe/uploads/document/file/19071/1_0_3106.pdf",
        layout="spij_single",
    ),
)


# ---------------------------------------------------------------------------
# Estructuras intermedias
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    text: str
    page: int
    kind: str = "prose"  # "prose" | "table_row"
    row_code: str = ""
    table_section: str = ""


@dataclass
class LegalUnit:
    seccion: str
    articulo: str
    paragraphs: list[tuple[str, int]] = field(default_factory=list)
    kind: str = "prose"  # "prose" | "table" | "index"
    row_codes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p for p, _ in self.paragraphs if p).strip()

    @property
    def page_start(self) -> int:
        return min(pg for _, pg in self.paragraphs)

    @property
    def page_end(self) -> int:
        return max(pg for _, pg in self.paragraphs)


# ---------------------------------------------------------------------------
# Expresiones regulares de limpieza y estructura legal
# ---------------------------------------------------------------------------

RE_SPIJ_HEADER = re.compile(
    r"(?:Sistema Peruano de Informaci[óo]n Jur[íi]dica|Ministerio de Justicia"
    r"|Actualizado al:\s*\d{2}/\d{2}/\d{4}"
    r"|\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}\s*(?:a\.m\.|p\.m\.)?\s*P[áa]gina\s+\d+)",
    re.IGNORECASE,
)

RE_PERUANO_HEADER = re.compile(
    r"(?:NORMAS\s+LEGALES|El\s+Peruano|Firmado\s+Digitalmente\s+por:|EDITORA\s+PERU)",
    re.IGNORECASE,
)

RE_PUB_CODE = re.compile(r"^\s*\d{6,8}-\d{1,2}\s*$")
RE_ISOLATED_PAGE_NUM = re.compile(r"^\s*(?:P[áa]gina\s+)?\d{1,4}\s*$", re.IGNORECASE)

# Ligaduras típicas de El Peruano (DS 007-2016-MTC)
LIGATURE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\ufb01\s?"), "fi"),
    (re.compile(r"\ufb02\s?"), "fl"),
    (re.compile(r"\ufb00"), "ff"),
    (re.compile(r"\ufb03"), "ffi"),
    (re.compile(r"\ufb04"), "ffl"),
)

# Encabezados de jerarquía legal
RE_TITULO = re.compile(
    r"^[\"“«]?\s*(T[ÍI]TULO\s+(?:PRELIMINAR|[IVXLCDM]+|\d+)(?:\s*[:.\-–]\s*.*)?)$",
    re.IGNORECASE,
)
RE_CAPITULO = re.compile(
    r"^[\"“«]?\s*(CAP[ÍI]TULO\s+(?:[IVXLCDM]+|\d+)(?:\s*[:.\-–]\s*.*)?)$",
    re.IGNORECASE,
)
RE_SECCION = re.compile(
    r"^[\"“«]?\s*(SECCI[ÓO]N\s+(?:[IVXLCDM]+|\d+)(?:\s*[:.\-–]\s*.*)?)$",
    re.IGNORECASE,
)
RE_DISP_HEADER = re.compile(
    r"^[\"“«]?\s*(DISPOSICI(?:ÓN|ON|ONES)\s+COMPLEMENTARIAS?(?:\s+[A-ZÁÉÍÓÚÑ]+)*)\s*$",
    re.IGNORECASE,
)
RE_ANEXO_HEADER = re.compile(
    r"^[\"“«]?\s*(ANEXO(?:\s+[IVXLCDM\d]+)?(?:\s*[:.\-–]\s*.*)?)$",
    re.IGNORECASE,
)
RE_ARTICULO = re.compile(
    r"^[\"“«]?\s*Art[íi]culo\s+(\d+(?:-[A-Za-z0-9]+)?)\s*(?:°|º)?\s*(?:\.-|\.|-|°|º)\s*(.*)$"
)
RE_DISPOSICION_ITEM = re.compile(
    r"^[\"“«]?\s*((?:Primera|Segunda|Tercera|Cuarta|Quinta|Sexta|S[ée]ptima|Octava|"
    r"Novena|D[ée]cima(?:\s+(?:Primera|Segunda|Tercera|Cuarta|Quinta))?|[ÚU]nica)"
    r"\s*(?:\.-|\.|-))\s*(.*)$",
    re.IGNORECASE,
)

# Códigos de infracción de tránsito (M01-M44, G01-G74, L01-L08)
RE_INFRACTION_CANDIDATE = re.compile(r"\b([MGL])\.?\s?(\d{1,2})\b")
RE_VEHICLE_CAT_BEFORE = re.compile(
    r"(?:categor[íi]as?|veh[íi]culos?\s+(?:de\s+(?:la\s+|las\s+)?)?(?:categor[íi]as?\s+)?)"
    r"(?:\s+(?:[LMNO]\d?|y|o|u|,|de\s+la|con\s+excepci[óo]n\s+de\s+la))*\s+$",
    re.IGNORECASE,
)
RE_VEHICLE_CAT_AFTER = re.compile(
    r"^\s*(?:Clase\s+[IVX]+|de\s+la\s+clasificaci[óo]n\s+vehicular|\(veh[íi]culos\s+menores)",
    re.IGNORECASE,
)

# Ligaduras descompuestas por PyMuPDF find_tables() que conservan un espacio tras fi/fl
RE_TABLE_SPLIT_LIGATURE = re.compile(
    r"\b([A-Za-zÁÉÍÓÚáéíóúÑñ]*fi|fl)\s+([a-záéíóúñ]{2,})\b"
)

INFRACTION_MAX_NUM = {"M": 44, "G": 74, "L": 8}


# ---------------------------------------------------------------------------
# Utilidades de texto, hashes y descarga
# ---------------------------------------------------------------------------


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def download_official_pdfs(raw_dir: Path, force: bool = False) -> list[Path]:
    """Descarga los 4 PDFs oficiales desde cdn.www.gob.pe a ``raw_dir``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    headers = {
        "User-Agent": (
            "NormaVial-CorpusIngest/1.0 (+https://www.gob.pe; academic RAG corpus)"
        )
    }
    with httpx.Client(follow_redirects=True, timeout=90.0, headers=headers) as client:
        for spec in SOURCES:
            target = raw_dir / spec.archivo
            if target.exists() and target.stat().st_size > 10_000 and not force:
                downloaded.append(target)
                continue
            with client.stream("GET", spec.url_pdf) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(".pdf.part")
                with tmp.open("wb") as out:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        out.write(chunk)
                with tmp.open("rb") as check:
                    magic = check.read(5)
                if magic != b"%PDF-":
                    tmp.unlink(missing_ok=True)
                    raise ValueError(
                        f"El archivo descargado para {spec.doc_id} no es un PDF válido."
                    )
                tmp.replace(target)
            downloaded.append(target)
    return downloaded


def clean_ligatures_and_spaces(text: str) -> tuple[str, int]:
    """Normaliza ligaduras tipográficas, guiones suaves y espacios no rompibles."""
    lig_count = 0
    for pattern, repl in LIGATURE_MAP:
        text, n = pattern.subn(repl, text)
        lig_count += n
    text = text.replace("\xa0", " ").replace("\xad", "").replace("\r\n", "\n").replace("\r", "\n")
    return text, lig_count


def dehyphenate_and_unwrap(block_text: str) -> str:
    """Reconstruye palabras cortadas por guion al final de línea y une saltos suaves."""
    text = block_text.strip()
    if not text:
        return ""

    # Unir guiones de corte de palabra: "regla-\nmento" -> "reglamento"
    text = re.sub(
        r"([A-Za-zÁÉÍÓÚáéíóúÑñ])-\s*\n\s*([a-záéíóúñ])",
        r"\1\2",
        text,
    )
    # Unir números de decretos partidos por línea: "003-\n2014-MTC" -> "003-2014-MTC"
    text = re.sub(
        r"(\d)-\s*\n\s*(\d{4}-(?:MTC|RE|PCM|IN|EF|TR|PRODUCE))",
        r"\1-\2",
        text,
    )

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""

    # Mantener saltos de línea si el bloque contiene múltiples ítems estructurales
    # (como encabezados de índice, viñetas o numerales distintos).
    merged: list[str] = [lines[0]]
    for ln in lines[1:]:
        starts_structural = bool(
            RE_ARTICULO.match(ln)
            or RE_TITULO.match(ln)
            or RE_CAPITULO.match(ln)
            or RE_SECCION.match(ln)
            or RE_DISP_HEADER.match(ln)
            or RE_ANEXO_HEADER.match(ln)
            or re.match(r"^(?:[a-z]\)|•|\*|\d+\.\d+\.?\s)", ln)
        )
        if starts_structural:
            merged.append(ln)
        else:
            merged[-1] = f"{merged[-1]} {ln}"

    result = "\n".join(merged)
    result = re.sub(r"[ \t]+", " ", result)
    return result.strip()


def extract_infraction_codes(text: str) -> list[str]:
    """Extrae códigos de infracción de tránsito normalizados (M01..M44, G01..G74, L01..L08).

    Excluye categorías vehiculares del Reglamento Nacional de Vehículos
    (ej. ``categoría M1, M2 y M3``, ``vehículos de la categoría L5``, ``Categoría M3 Clase III``).
    """
    codes: set[str] = set()
    for match in RE_INFRACTION_CANDIDATE.finditer(text):
        letter = match.group(1).upper()
        num = int(match.group(2))
        if num < 1 or num > INFRACTION_MAX_NUM[letter]:
            continue

        start, end = match.span()
        before = text[max(0, start - 75) : start]
        after = text[end : min(len(text), end + 45)]

        # Descartar menciones a categorías vehiculares (M1/M2/M3, L1..L5)
        if letter in ("M", "L") and num <= 5:
            if RE_VEHICLE_CAT_BEFORE.search(before) or RE_VEHICLE_CAT_AFTER.search(after):
                continue
            # Caso "Vehículos M1", "vehículos M3 y N3", "vehículos L1 o L2"
            if re.search(
                r"(?:veh[íi]culos?|categor[íi]as?)\s+(?:[MLNO]\d?\s*(?:,|o|u|y)\s*)*$",
                before,
                re.IGNORECASE,
            ):
                continue

        codes.add(f"{letter}{num:02d}")

    return sorted(codes, key=lambda c: ({"M": 0, "G": 1, "L": 2}[c[0]], int(c[1:])))


# ---------------------------------------------------------------------------
# Extracción de PDFs (SPIJ 1 columna + El Peruano 2 columnas y tablas)
# ---------------------------------------------------------------------------


def _is_real_data_table(table: Any) -> bool:
    """Distingue tablas reales de datos de falsos positivos por líneas divisorias."""
    rows = table.extract()
    if len(rows) < 3:
        return False
    num_cols = max((len(r) for r in rows), default=0)
    if num_cols < 4:
        return False
    # Evitar tablas falsas donde una celda contiene media columna de prosa
    max_cell = max(
        (len((c or "").strip()) for r in rows for c in r),
        default=0,
    )
    if max_cell > 1500:
        return False
    header_joined = " ".join((c or "") for r in rows[:2] for c in r).lower()
    if any(k in header_joined for k in ("código", "codigo", "infracción", "infraccion", "sanción", "sancion")):
        return True
    return num_cols >= 5


def _format_table_segments(
    page: pymupdf.Page,
    table: Any,
    page_num: int,
    table_section: str,
) -> tuple[list[Segment], int]:
    """Convierte una tabla de infracciones en segmentos estructurados sin partir filas."""
    raw_rows = table.extract()
    tbbox = table.bbox
    need_left_code = 55.0 < tbbox[0] < 90.0

    # Si falta la columna izquierda de códigos (caso DS 007 P31), recuperarla por banda Y
    enriched_rows: list[list[str]] = []
    lig_total = 0
    for idx, row in enumerate(raw_rows):
        cells = []
        for c in row:
            cleaned, lc = clean_ligatures_and_spaces(c or "")
            lig_total += lc
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            cleaned = RE_TABLE_SPLIT_LIGATURE.sub(r"\1\2", cleaned)
            cells.append(cleaned)

        if need_left_code and idx < len(table.rows):
            rbbox = table.rows[idx].bbox
            left_clip = pymupdf.Rect(25.0, rbbox[1] - 2.0, tbbox[0] + 1.0, rbbox[3] + 2.0)
            left_txt = page.get_text("text", clip=left_clip)
            left_txt, lc = clean_ligatures_and_spaces(left_txt)
            lig_total += lc
            left_txt = re.sub(r"\s+", " ", left_txt).strip()
            cells = [left_txt] + cells

        if any(cells):
            enriched_rows.append(cells)

    if not enriched_rows:
        return [], lig_total

    # Detectar fila de encabezados
    header_idx = 0
    for i, r in enumerate(enriched_rows[:3]):
        joined = " ".join(r).lower()
        if "infracci" in joined and ("sanci" in joined or "calificaci" in joined):
            header_idx = i
            break

    raw_headers = enriched_rows[header_idx]
    headers: list[str] = []
    for ci, h in enumerate(raw_headers):
        if h:
            headers.append(h)
        elif ci == 0 and need_left_code:
            headers.append("Código")
        else:
            headers.append("")

    # Normalizar nombres de columnas conocidos
    norm_headers: list[str] = []
    for h in headers:
        hl = h.lower()
        if "código" in hl or "codigo" in hl:
            norm_headers.append("Código")
        elif "infracci" in hl:
            norm_headers.append("Infracción")
        elif "calificaci" in hl:
            norm_headers.append("Calificación")
        elif "sanci" in hl:
            norm_headers.append("Sanción")
        elif "punto" in hl:
            norm_headers.append("Puntos")
        elif "medida" in hl:
            norm_headers.append("Medida Preventiva")
        elif "solidaria" in hl or "prop" in hl:
            norm_headers.append("Resp. Solidaria")
        else:
            norm_headers.append(h)

    code_pattern = re.compile(r"^[MGLSEB]\.?\s?\d{1,2}$", re.IGNORECASE)
    group_banner = ""
    entries: list[tuple[str, list[str]]] = []  # (row_code, lines)

    for r in enriched_rows[header_idx + 1 :]:
        non_empty = [c for c in r if c]
        if not non_empty:
            continue

        # Fila divisoria de grupo: ["M", "MUY GRAVES"], ["G.", "GRAVES"], ["L", "LEVES"]
        if len(non_empty) <= 2 and any(
            g in " ".join(non_empty).upper() for g in ("MUY GRAVES", "GRAVES", "LEVES")
        ):
            group_banner = " - ".join(non_empty)
            continue

        first = r[0].strip() if r else ""
        # Construir pares Campo: Valor
        parts: list[str] = []
        for ci, val in enumerate(r):
            if not val or val == "-":
                continue
            col_name = norm_headers[ci] if ci < len(norm_headers) else ""
            if col_name and col_name != "A":
                parts.append(f"{col_name}: {val}")
            else:
                parts.append(val)

        if not parts:
            continue

        line = " | ".join(parts)
        if first and code_pattern.match(first):
            norm_code = re.sub(r"\.\s*|\s+", "", first.upper())
            m_c = re.match(r"^([A-Z])(\d{1,2})$", norm_code)
            if m_c:
                norm_code = f"{m_c.group(1)}{int(m_c.group(2)):02d}"
            prefix_banner = f"[{group_banner}] " if group_banner else ""
            entries.append((norm_code, [f"{prefix_banner}{line}"]))
        elif entries:
            # Sub-fila de continuación (ej. supuestos b), c), d) de M20 o M.40)
            entries[-1][1].append(f"  - {line}")
        else:
            entries.append(("", [line]))

    segments: list[Segment] = []
    for code, lines in entries:
        segments.append(
            Segment(
                text="\n".join(lines),
                page=page_num,
                kind="table_row",
                row_code=code,
                table_section=table_section,
            )
        )
    return segments, lig_total


def _extract_spij_single(doc: pymupdf.Document) -> tuple[list[Segment], dict[str, Any]]:
    """Extrae páginas de una columna de SPIJ eliminando cabeceras y pies repetitivos."""
    segments: list[Segment] = []
    lig_total = 0
    headers_removed = 0

    for idx, page in enumerate(doc):
        page_num = idx + 1
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        blocks.sort(key=lambda b: (round(b[1], 1), b[0]))

        for b in blocks:
            raw_txt, lc = clean_ligatures_and_spaces(b[4])
            lig_total += lc

            # Filtrar líneas de cabecera/pie SPIJ
            kept_lines: list[str] = []
            for ln in raw_txt.split("\n"):
                s = ln.strip()
                if not s:
                    continue
                if RE_SPIJ_HEADER.search(s) or RE_ISOLATED_PAGE_NUM.match(s):
                    headers_removed += 1
                    continue
                kept_lines.append(s)

            if not kept_lines:
                continue

            cleaned = dehyphenate_and_unwrap("\n".join(kept_lines))
            if cleaned:
                segments.append(Segment(text=cleaned, page=page_num, kind="prose"))

    stats = {"ligaduras_normalizadas": lig_total, "cabeceras_pies_eliminados": headers_removed}
    return segments, stats


def _extract_el_peruano_2col(
    doc: pymupdf.Document,
    doc_id: str,
) -> tuple[list[Segment], dict[str, Any]]:
    """Extrae páginas de doble columna de *El Peruano* preservando orden de lectura y tablas."""
    segments: list[Segment] = []
    lig_total = 0
    headers_removed = 0
    blank_pages_skipped: list[int] = []
    tables_extracted: list[dict[str, Any]] = []
    current_table_section = "Anexo I - Cuadro de Infracciones"

    for idx, page in enumerate(doc):
        page_num = idx + 1
        pw = page.rect.width
        mid = pw / 2.0

        # 1. Detectar tablas reales en esta página
        found_tabs = page.find_tables()
        real_tables = [t for t in (found_tabs.tables if found_tabs else []) if _is_real_data_table(t)]
        real_tables.sort(key=lambda t: t.bbox[1])

        # 2. Filtrar bloques de texto (excluyendo cabeceras de diario, firma digital y celdas ya cubiertas por tablas)
        raw_blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        body_blocks: list[tuple[float, float, float, float, str]] = []

        for b in raw_blocks:
            x0, y0, x1, y1, raw_txt = b[0], b[1], b[2], b[3], b[4]
            # Cabecera de página El Peruano o sello de firma digital
            if (page_num >= 2 and y1 <= 76.0) or (y1 <= 50.0 and x0 > 350.0):
                headers_removed += 1
                continue
            if RE_PERUANO_HEADER.search(raw_txt) and y1 <= 78.0:
                headers_removed += 1
                continue
            if "Firmado Digitalmente por:" in raw_txt or "EDITORA PERU" in raw_txt:
                headers_removed += 1
                continue

            # Excluir bloques contenidos dentro de una tabla real (incluyendo columna izquierda de códigos si aplica)
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            in_table = False
            for t in real_tables:
                tx0, ty0, tx1, ty1 = t.bbox
                left_pad = 25.0 if 55.0 < tx0 < 90.0 else tx0 - 4.0
                if (left_pad <= cx <= tx1 + 4.0) and (ty0 - 4.0 <= cy <= ty1 + 4.0):
                    in_table = True
                    break
            if in_table:
                continue

            cleaned, lc = clean_ligatures_and_spaces(raw_txt)
            lig_total += lc
            cleaned = dehyphenate_and_unwrap(cleaned)
            if not cleaned or RE_ISOLATED_PAGE_NUM.match(cleaned):
                continue
            # Conservar código de publicación SOLO en ds_025_2021_mtc P10 para recorte preciso de norma posterior
            if RE_PUB_CODE.match(cleaned) and not (doc_id == "ds_025_2021_mtc" and page_num in (1, 10)):
                continue

            body_blocks.append((x0, y0, x1, y1, cleaned))

        if not body_blocks and not real_tables:
            blank_pages_skipped.append(page_num)
            continue

        # 3. Ordenar bloques y tablas en bandas verticales
        # Crear eventos de corte horizontal: tablas reales y bloques a ancho completo (banners/títulos)
        def emit_2col_band(band_blocks: list[tuple[float, float, float, float, str]]) -> None:
            nonlocal current_table_section
            if not band_blocks:
                return
            # Separar bloques a ancho completo de bloques en columna izquierda y derecha
            full_w = [b for b in band_blocks if b[0] < mid - 15.0 and b[2] > mid + 15.0]
            narrow = [b for b in band_blocks if not (b[0] < mid - 15.0 and b[2] > mid + 15.0)]
            full_w.sort(key=lambda b: b[1])

            # Emitir sub-bandas entre banners de ancho completo
            prev_y = -1.0
            for fw in full_w:
                sub = [b for b in narrow if prev_y <= b[1] < fw[1]]
                left_b = sorted([b for b in sub if (b[0] + b[2]) / 2.0 < mid], key=lambda b: b[1])
                right_b = sorted([b for b in sub if (b[0] + b[2]) / 2.0 >= mid], key=lambda b: b[1])
                for b in left_b + right_b:
                    segments.append(Segment(text=b[4], page=page_num, kind="prose"))
                if "ANEXO" in fw[4].upper():
                    current_table_section = fw[4].strip("“”\" ")
                segments.append(Segment(text=fw[4], page=page_num, kind="prose"))
                prev_y = fw[1]

            tail = [b for b in narrow if b[1] >= prev_y]
            left_b = sorted([b for b in tail if (b[0] + b[2]) / 2.0 < mid], key=lambda b: b[1])
            right_b = sorted([b for b in tail if (b[0] + b[2]) / 2.0 >= mid], key=lambda b: b[1])
            for b in left_b + right_b:
                if "ANEXO" in b[4].upper() and len(b[4]) < 160:
                    current_table_section = b[4].strip("“”\" ")
                segments.append(Segment(text=b[4], page=page_num, kind="prose"))

        cursor_y = -1.0
        for t in real_tables:
            ty0, ty1 = t.bbox[1], t.bbox[3]
            above = [b for b in body_blocks if cursor_y <= b[1] < ty0]
            emit_2col_band(above)

            # Detectar título de tabla cercano (Anexo I / Anexo II / M.40)
            if doc_id == "ds_007_2016_mtc" and page_num == 3:
                t_sec = "Modificación Anexo I RNT - Infracción M40"
            elif doc_id == "ds_007_2016_mtc" and page_num == 31 and ty0 <= 500:
                t_sec = "Anexo I - Infracciones y Sanciones de Certificados de Salud (ECSAL)"
            elif doc_id == "ds_007_2016_mtc" and page_num == 31 and ty0 > 500:
                t_sec = "Anexo II - Infracciones y Sanciones de Escuelas de Conductores"
            elif doc_id == "ds_007_2016_mtc" and page_num == 32:
                t_sec = "Anexo II - Infracciones y Sanciones de Escuelas de Conductores"
            elif doc_id == "ds_025_2021_mtc" and page_num in (4, 5):
                t_sec = "Anexo I - Cuadro de Tipificación de Infracciones y Control de Puntos"
            else:
                t_sec = current_table_section

            t_segs, t_lig = _format_table_segments(page, t, page_num, t_sec)
            lig_total += t_lig
            segments.extend(t_segs)
            tables_extracted.append(
                {"pagina": page_num, "seccion": t_sec, "filas_extraidas": len(t_segs)}
            )
            cursor_y = ty1

        remaining = [b for b in body_blocks if b[1] >= cursor_y]
        emit_2col_band(remaining)

    stats = {
        "ligaduras_normalizadas": lig_total,
        "cabeceras_pies_eliminados": headers_removed,
        "paginas_en_blanco_omitidas": blank_pages_skipped,
        "tablas_extraidas": tables_extracted,
    }
    return segments, stats


def trim_foreign_norms_ds025(
    segments: list[Segment],
) -> tuple[list[Segment], list[dict[str, Any]]]:
    """Recorta normas ajenas al inicio (P1: D.S. 039-2021-RE) y al final (P10: R.M. 692-2021-MTC/01.03)."""
    findings: list[dict[str, Any]] = []

    # 1. Recorte de prefijo: inicio exacto de D.S. N° 025-2021-MTC en página 1
    start_idx = 0
    for i, seg in enumerate(segments):
        if seg.page == 1 and re.search(r"025-2021-MTC", seg.text, re.IGNORECASE):
            # Retroceder hasta el encabezado "TRANSPORTES Y COMUNICACIONES" o sumilla del decreto
            start_idx = i
            for back in range(1, 5):
                if i - back >= 0 and segments[i - back].page == 1:
                    prev_txt = segments[i - back].text
                    if (
                        "TRANSPORTES Y COMUNICACIONES" in prev_txt.upper()
                        or "Sistema de Control de Licencias" in prev_txt
                        or "DECRETO SUPREMO" in prev_txt.upper()
                    ):
                        start_idx = i - back
                    else:
                        break
            break

    if start_idx > 0:
        discarded_prefix = segments[:start_idx]
        discarded_chars = sum(len(s.text) for s in discarded_prefix)
        prefix_joined = " ".join(s.text for s in discarded_prefix)
        has_039 = "039-2021-RE" in prefix_joined
        findings.append(
            {
                "doc_id": "ds_025_2021_mtc",
                "tipo": "recorte_norma_ajena_inicio",
                "pagina": 1,
                "norma_ajena_eliminada": "DECRETO SUPREMO Nº 039-2021-RE (Relaciones Exteriores / SENASA)"
                if has_039
                else "Texto previo ajeno en recorte de El Peruano",
                "segmentos_eliminados": len(discarded_prefix),
                "caracteres_eliminados": discarded_chars,
                "detalle": (
                    "La página 1 del recorte de El Peruano inicia con el D.S. N° 039-2021-RE "
                    "(pago de cuotas internacionales SENASA). Se detectó el encabezado oficial de "
                    "TRANSPORTES Y COMUNICACIONES / DECRETO SUPREMO Nº 025-2021-MTC y se recortó "
                    "el 100% del texto previo ajeno."
                ),
            }
        )
        segments = segments[start_idx:]

    # 2. Recorte de sufijo: norma ajena posterior en página 10 (R.M. Nº 692-2021-MTC/01.03)
    end_idx = len(segments)
    for i, seg in enumerate(segments):
        if seg.page == 10 and (
            RE_PUB_CODE.match(seg.text)
            or "692-2021-MTC/01.03" in seg.text
            or "TV CONECTANDO LOS PUEBLOS" in seg.text.upper()
        ):
            end_idx = i
            break

    if end_idx < len(segments):
        discarded_suffix = segments[end_idx:]
        discarded_chars = sum(len(s.text) for s in discarded_suffix)
        findings.append(
            {
                "doc_id": "ds_025_2021_mtc",
                "tipo": "recorte_norma_ajena_fin",
                "pagina": 10,
                "norma_ajena_eliminada": (
                    "RESOLUCIÓN MINISTERIAL Nº 692-2021-MTC/01.03 "
                    "(TV CONECTANDO LOS PUEBLOS E.I.R.L. - telecomunicaciones)"
                ),
                "segmentos_eliminados": len(discarded_suffix),
                "caracteres_eliminados": discarded_chars,
                "detalle": (
                    "La página 10 del recorte de El Peruano contiene, tras el cierre del "
                    "D.S. N° 025-2021-MTC (código de publicación 1974058-2), la Resolución "
                    "Ministerial Nº 692-2021-MTC/01.03 sobre concesión de telecomunicaciones. "
                    "Se recortó el 100% del texto posterior ajeno."
                ),
            }
        )
        segments = segments[:end_idx]

    # Limpiar posibles códigos de publicación residuales
    segments = [s for s in segments if not RE_PUB_CODE.match(s.text)]
    return segments, findings


# ---------------------------------------------------------------------------
# Segmentación estructural legal y chunking con solapamiento
# ---------------------------------------------------------------------------


def _format_section(titulo: str, capitulo: str, subseccion: str) -> str:
    parts = [p for p in (titulo, capitulo, subseccion) if p]
    return " | ".join(parts) if parts else "Parte Expositiva / Disposiciones Iniciales"


def _is_toc_like_block(text: str) -> bool:
    """Detecta bloques del índice general (múltiples 'Artículo N.-' sin cuerpo en un bloque)."""
    art_lines = [ln for ln in text.split("\n") if RE_ARTICULO.match(ln.strip())]
    if len(art_lines) >= 2:
        avg_len = sum(len(ln) for ln in art_lines) / len(art_lines)
        if avg_len < 110:
            return True
    return False


def build_legal_units(segments: list[Segment], doc_id: str) -> list[LegalUnit]:
    """Agrupa segmentos extraídos en unidades legales respetando la jerarquía normativa."""
    units: list[LegalUnit] = []
    cur_titulo = ""
    cur_capitulo = ""
    cur_subseccion = ""
    in_disposiciones = False
    in_index_zone = False

    current_unit: LegalUnit | None = None

    def flush_unit() -> None:
        nonlocal current_unit
        if current_unit and current_unit.paragraphs:
            units.append(current_unit)
        current_unit = None

    # Expandir segmentos de prosa multilínea solo cuando contienen encabezados internos claros
    expanded: list[Segment] = []
    for seg in segments:
        if seg.kind == "table_row":
            expanded.append(seg)
            continue
        if _is_toc_like_block(seg.text):
            expanded.append(Segment(text=seg.text, page=seg.page, kind="index_prose"))
            continue
        lines = seg.text.split("\n")
        buf: list[str] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            is_boundary = bool(
                RE_ARTICULO.match(s)
                or RE_TITULO.match(s)
                or RE_CAPITULO.match(s)
                or RE_SECCION.match(s)
                or RE_DISP_HEADER.match(s)
                or RE_ANEXO_HEADER.match(s)
            )
            if is_boundary and buf:
                expanded.append(Segment(text="\n".join(buf), page=seg.page, kind="prose"))
                buf = [s]
            else:
                buf.append(s)
        if buf:
            expanded.append(Segment(text="\n".join(buf), page=seg.page, kind="prose"))

    for i, seg in enumerate(expanded):
        txt = seg.text.strip()
        if not txt:
            continue

        # 1. Filas de tablas de infracciones (Anexos)
        if seg.kind == "table_row":
            sec = seg.table_section or "Anexo - Cuadro de Infracciones"
            if current_unit and current_unit.kind == "table" and current_unit.seccion == sec:
                current_unit.paragraphs.append((txt, seg.page))
                if seg.row_code:
                    current_unit.row_codes.append(seg.row_code)
            else:
                flush_unit()
                current_unit = LegalUnit(
                    seccion=sec,
                    articulo="Cuadro de Infracciones",
                    paragraphs=[(txt, seg.page)],
                    kind="table",
                    row_codes=[seg.row_code] if seg.row_code else [],
                )
            continue

        # 2. Bloques de Índice / Sumario
        if seg.kind == "index_prose":
            in_index_zone = True
            if current_unit and current_unit.kind == "index":
                current_unit.paragraphs.append((txt, seg.page))
            else:
                flush_unit()
                current_unit = LegalUnit(
                    seccion="Índice",
                    articulo="Índice General",
                    paragraphs=[(txt, seg.page)],
                    kind="index",
                )
            continue

        # Detectar fin de zona de índice cuando aparece un cuerpo de artículo real
        first_line = txt.split("\n")[0].strip()

        # 3. Encabezados de jerarquía (TÍTULO, CAPÍTULO, SECCIÓN, DISPOSICIONES, ANEXO)
        if len(txt) < 180 and RE_DISP_HEADER.match(first_line):
            in_index_zone = False
            in_disposiciones = True
            cur_titulo = re.sub(r"\s+", " ", first_line.strip("“”\" "))
            cur_capitulo = ""
            cur_subseccion = ""
            flush_unit()
            continue

        if len(txt) < 180 and RE_ANEXO_HEADER.match(first_line):
            in_index_zone = False
            in_disposiciones = False
            cur_titulo = re.sub(r"\s+", " ", first_line.strip("“”\" "))
            cur_capitulo = ""
            cur_subseccion = ""
            flush_unit()
            current_unit = LegalUnit(
                seccion=cur_titulo,
                articulo=cur_titulo[:80],
                paragraphs=[(txt, seg.page)],
                kind="prose",
            )
            continue

        # En el índice del RNT (págs. 5-7) o DS 007 (págs. 5-7), los títulos vienen seguidos sin artículos con cuerpo
        next_txt = expanded[i + 1].text.strip() if i + 1 < len(expanded) else ""
        if (
            doc_id in ("ds_016_2009_mtc", "ds_007_2016_mtc")
            and seg.page in (5, 6, 7)
            and len(txt) < 120
            and (
                RE_TITULO.match(first_line)
                or RE_CAPITULO.match(first_line)
                or RE_SECCION.match(first_line)
                or first_line.upper() in ("ÍNDICE", "INDICE", "ANEXOS", "DISPOSICIONES COMPLEMENTARIAS Y TRANSITORIAS")
            )
            and (
                RE_TITULO.match(next_txt.split("\n")[0].strip())
                or RE_CAPITULO.match(next_txt.split("\n")[0].strip())
                or RE_SECCION.match(next_txt.split("\n")[0].strip())
                or "Artículo 1.-" not in txt
            )
            and not (seg.page == 7 and "Objeto y ámbito" in next_txt)
        ):
            # Si todavía estamos antes del cuerpo del reglamento en págs. 5-7
            if seg.page < 7 or (seg.page == 7 and not RE_ARTICULO.match(next_txt)):
                if current_unit and current_unit.kind == "index":
                    current_unit.paragraphs.append((txt, seg.page))
                else:
                    flush_unit()
                    current_unit = LegalUnit(
                        seccion="Índice",
                        articulo="Índice General",
                        paragraphs=[(txt, seg.page)],
                        kind="index",
                    )
                continue

        if len(txt) < 180 and RE_TITULO.match(first_line):
            in_index_zone = False
            in_disposiciones = False
            cur_titulo = re.sub(r"\s+", " ", first_line.strip("“”\" "))
            cur_capitulo = ""
            cur_subseccion = ""
            flush_unit()
            continue

        if len(txt) < 180 and RE_CAPITULO.match(first_line):
            in_index_zone = False
            cur_capitulo = re.sub(r"\s+", " ", first_line.strip("“”\" "))
            cur_subseccion = ""
            flush_unit()
            continue

        if len(txt) < 180 and RE_SECCION.match(first_line):
            in_index_zone = False
            cur_subseccion = re.sub(r"\s+", " ", first_line.strip("“”\" "))
            flush_unit()
            continue

        # Subtítulos en mayúsculas que describen el TÍTULO/CAPÍTULO recién abierto (ej. "DE LA CIRCULACIÓN")
        if (
            current_unit is None
            and len(txt) < 110
            and txt.isupper()
            and not RE_ARTICULO.match(txt)
            and (cur_titulo or cur_capitulo or cur_subseccion)
            and txt not in ("CONSIDERANDO:", "DECRETA:", "EL PRESIDENTE DE LA REPÚBLICA")
        ):
            if cur_subseccion and ":" not in cur_subseccion and " - " not in cur_subseccion:
                cur_subseccion = f"{cur_subseccion} - {txt}"
            elif cur_capitulo and ":" not in cur_capitulo and " - " not in cur_capitulo:
                cur_capitulo = f"{cur_capitulo} - {txt}"
            elif cur_titulo and ":" not in cur_titulo and " - " not in cur_titulo:
                cur_titulo = f"{cur_titulo} - {txt}"
            continue

        # 4. Encabezado de Artículo
        m_art = RE_ARTICULO.match(first_line)
        if m_art:
            # Si estamos en zona de índice y el siguiente bloque también es índice/título sin cuerpo
            if (
                in_index_zone
                and len(txt) < 110
                and (
                    (i + 1 < len(expanded) and expanded[i + 1].kind == "index_prose")
                    or (i + 1 < len(expanded) and RE_ARTICULO.match(expanded[i + 1].text.strip()))
                )
            ):
                if current_unit and current_unit.kind == "index":
                    current_unit.paragraphs.append((txt, seg.page))
                else:
                    flush_unit()
                    current_unit = LegalUnit(
                        seccion="Índice",
                        articulo="Índice General",
                        paragraphs=[(txt, seg.page)],
                        kind="index",
                    )
                continue

            in_index_zone = False
            art_num = m_art.group(1)
            flush_unit()
            current_unit = LegalUnit(
                seccion=_format_section(cur_titulo, cur_capitulo, cur_subseccion),
                articulo=f"Artículo {art_num}",
                paragraphs=[(txt, seg.page)],
                kind="prose",
            )
            continue

        # 5. Disposición Complementaria / Transitoria / Final
        m_disp = RE_DISPOSICION_ITEM.match(first_line)
        if m_disp and (in_disposiciones or "DISPOSICI" in cur_titulo.upper()):
            disp_name = m_disp.group(1).rstrip(".- ").strip()
            flush_unit()
            current_unit = LegalUnit(
                seccion=_format_section(cur_titulo, cur_capitulo, cur_subseccion),
                articulo=f"Disposición {disp_name}",
                paragraphs=[(txt, seg.page)],
                kind="prose",
            )
            continue

        # 6. Párrafo de continuación del bloque actual (o preámbulo inicial)
        if current_unit is None:
            current_unit = LegalUnit(
                seccion=_format_section(cur_titulo, cur_capitulo, cur_subseccion),
                articulo="Preámbulo / Encabezado" if seg.page <= 3 else "Disposición",
                paragraphs=[(txt, seg.page)],
                kind="prose",
            )
        else:
            current_unit.paragraphs.append((txt, seg.page))

    flush_unit()
    return units


def _split_long_paragraph(text: str, max_chars: int, overlap: int) -> list[str]:
    """Divide un párrafo muy largo respetando límites de oración o palabra con solapamiento."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # Preferir corte en punto y espacio, luego punto y coma, luego espacio
            cut = text.rfind(". ", start + max_chars // 2, end)
            if cut != -1:
                end = cut + 1
            else:
                cut = text.rfind("; ", start + max_chars // 2, end)
                if cut != -1:
                    end = cut + 1
                else:
                    cut = text.rfind(" ", start + max_chars // 2, end)
                    if cut != -1:
                        end = cut
        chunk = text[start:end].strip()
        if chunk:
            pieces.append(chunk)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        # Alinear inicio de solapamiento a frontera de palabra
        if next_start > 0 and next_start < n and not text[next_start - 1].isspace():
            ws = text.find(" ", next_start, end)
            if ws != -1:
                next_start = ws + 1
        start = next_start
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Devuelve los últimos ~overlap caracteres alineados a frontera de palabra."""
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    ws = snippet.find(" ")
    if ws != -1 and len(snippet) - ws >= 40:
        return snippet[ws + 1 :].strip()
    return snippet.strip()


def _merge_small_adjacent_units(units: list[LegalUnit]) -> list[LegalUnit]:
    """Agrupa artículos muy cortos consecutivos (<250 chars) en la misma sección."""
    merged: list[LegalUnit] = []
    i = 0
    while i < len(units):
        u = units[i]
        if u.kind != "prose" or len(u.text) >= SMALL_UNIT_THRESHOLD:
            merged.append(u)
            i += 1
            continue

        # Intentar agrupar artículos consecutivos cortos de la misma sección
        group = [u]
        total_len = len(u.text)
        j = i + 1
        while j < len(units):
            nxt = units[j]
            if (
                nxt.kind == "prose"
                and nxt.seccion == u.seccion
                and len(nxt.text) < SMALL_UNIT_THRESHOLD + 120
                and total_len + len(nxt.text) + 2 <= 1050
            ):
                group.append(nxt)
                total_len += len(nxt.text) + 2
                j += 1
            else:
                break

        if len(group) == 1:
            merged.append(u)
        else:
            # Construir etiqueta de rango (ej. "Artículos 176–178")
            art_nums = []
            for g in group:
                m = re.match(r"^Artículo\s+(\d+(?:-[A-Za-z0-9]+)?)$", g.articulo)
                if m:
                    art_nums.append(m.group(1))
            if len(art_nums) == len(group):
                label = f"Artículos {art_nums[0]}–{art_nums[-1]}"
            else:
                label = f"{group[0].articulo} – {group[-1].articulo}"

            combined_paras: list[tuple[str, int]] = []
            for g in group:
                combined_paras.extend(g.paragraphs)
            merged.append(
                LegalUnit(
                    seccion=u.seccion,
                    articulo=label,
                    paragraphs=combined_paras,
                    kind="prose",
                )
            )
        i = j
    return merged


def chunk_legal_units(
    units: list[LegalUnit],
    spec: SourceSpec,
    max_page: int,
) -> list[dict[str, Any]]:
    """Convierte unidades legales en chunks finales con metadatos y rango de páginas."""
    units = _merge_small_adjacent_units(units)
    raw_chunks: list[dict[str, Any]] = []

    for u in units:
        if u.kind == "table":
            # Empaquetar filas completas del cuadro de infracciones en chunks de ~600-1400 chars
            buf_rows: list[tuple[str, int, str]] = []
            buf_len = 0

            def flush_table_buf() -> None:
                nonlocal buf_rows, buf_len
                if not buf_rows:
                    return
                txt = "\n\n".join(r[0] for r in buf_rows)
                codes_in_buf = [r[2] for r in buf_rows if r[2]]
                if codes_in_buf:
                    art_label = (
                        f"Cuadro de Infracciones ({codes_in_buf[0]}–{codes_in_buf[-1]})"
                        if codes_in_buf[0] != codes_in_buf[-1]
                        else f"Cuadro de Infracciones ({codes_in_buf[0]})"
                    )
                else:
                    art_label = "Cuadro de Infracciones"
                raw_chunks.append(
                    {
                        "seccion": u.seccion,
                        "articulo": art_label,
                        "pagina_inicio": min(r[1] for r in buf_rows),
                        "pagina_fin": max(r[1] for r in buf_rows),
                        "texto": txt,
                    }
                )
                buf_rows = []
                buf_len = 0

            for idx_r, (row_txt, pg) in enumerate(u.paragraphs):
                rcode = u.row_codes[idx_r] if idx_r < len(u.row_codes) else ""
                if buf_rows and buf_len + len(row_txt) + 2 > TARGET_MAX_CHARS:
                    flush_table_buf()
                buf_rows.append((row_txt, pg, rcode))
                buf_len += len(row_txt) + 2
            flush_table_buf()
            continue

        # Prosa o índice: subdividir si supera TARGET_MAX_CHARS respetando párrafos con solapamiento
        full_txt = u.text
        if len(full_txt) <= TARGET_MAX_CHARS:
            raw_chunks.append(
                {
                    "seccion": u.seccion,
                    "articulo": u.articulo,
                    "pagina_inicio": u.page_start,
                    "pagina_fin": u.page_end,
                    "texto": full_txt,
                }
            )
            continue

        # Subdivisión por párrafos con solapamiento de ~120 chars
        # Encabezado corto para contextualizar continuaciones si el artículo tiene título
        first_line = u.paragraphs[0][0].split("\n")[0].strip()
        art_header = (
            first_line
            if (len(first_line) <= 130 and RE_ARTICULO.match(first_line))
            else f"{u.articulo}."
        )

        # Expandir párrafos individuales que por sí solos excedan TARGET_MAX_CHARS
        norm_paras: list[tuple[str, int]] = []
        for ptxt, pg in u.paragraphs:
            if len(ptxt) > TARGET_MAX_CHARS - 140:
                for sub in _split_long_paragraph(ptxt, TARGET_MAX_CHARS - 160, OVERLAP_CHARS):
                    norm_paras.append((sub, pg))
            else:
                norm_paras.append((ptxt, pg))

        cur_parts: list[tuple[str, int]] = []
        cur_len = 0
        part_idx = 0

        for ptxt, pg in norm_paras:
            if cur_parts and cur_len + len(ptxt) + 2 > TARGET_MAX_CHARS:
                chunk_text = "\n\n".join(t for t, _ in cur_parts)
                raw_chunks.append(
                    {
                        "seccion": u.seccion,
                        "articulo": u.articulo,
                        "pagina_inicio": min(p for _, p in cur_parts),
                        "pagina_fin": max(p for _, p in cur_parts),
                        "texto": chunk_text,
                    }
                )
                part_idx += 1
                overlap_txt = _tail_overlap(chunk_text, OVERLAP_CHARS)
                prev_page = cur_parts[-1][1]
                prefix = f"[{art_header} (cont.)] ...{overlap_txt}"
                cur_parts = [(prefix, prev_page), (ptxt, pg)]
                cur_len = len(prefix) + len(ptxt) + 2
            else:
                cur_parts.append((ptxt, pg))
                cur_len += len(ptxt) + 2

        if cur_parts:
            chunk_text = "\n\n".join(t for t, _ in cur_parts)
            raw_chunks.append(
                {
                    "seccion": u.seccion,
                    "articulo": u.articulo,
                    "pagina_inicio": min(p for _, p in cur_parts),
                    "pagina_fin": max(p for _, p in cur_parts),
                    "texto": chunk_text,
                }
            )

    # Absorber cualquier fragmento residual muy pequeño (< HARD_MIN_CHARS)
    consolidated: list[dict[str, Any]] = []
    for ch in raw_chunks:
        txt = ch["texto"].strip()
        if not txt:
            continue
        if len(txt) < HARD_MIN_CHARS and consolidated:
            prev = consolidated[-1]
            prev["texto"] = f"{prev['texto']}\n\n{txt}"
            prev["pagina_fin"] = max(prev["pagina_fin"], ch["pagina_fin"])
            continue
        consolidated.append(ch)

    # Si el primer chunk quedó < HARD_MIN_CHARS y hay un segundo, fusionar hacia adelante
    if len(consolidated) >= 2 and len(consolidated[0]["texto"]) < HARD_MIN_CHARS:
        consolidated[1]["texto"] = f"{consolidated[0]['texto']}\n\n{consolidated[1]['texto']}"
        consolidated[1]["pagina_inicio"] = min(
            consolidated[0]["pagina_inicio"], consolidated[1]["pagina_inicio"]
        )
        consolidated.pop(0)

    # Construir registros finales con esquema completo y determinista
    records: list[dict[str, Any]] = []
    for idx, ch in enumerate(consolidated, start=1):
        txt = ch["texto"].strip()
        p_ini = max(1, min(int(ch["pagina_inicio"]), max_page))
        p_fin = max(p_ini, min(int(ch["pagina_fin"]), max_page))
        codes = extract_infraction_codes(txt)
        records.append(
            {
                "chunk_id": f"{spec.prefix}_{idx:04d}",
                "doc_id": spec.doc_id,
                "norma": spec.norma,
                "titulo_norma": spec.titulo_norma,
                "seccion": ch["seccion"],
                "articulo": ch["articulo"],
                "codigos_infraccion": codes,
                "pagina_inicio": p_ini,
                "pagina_fin": p_fin,
                "url_oficial": spec.url_oficial,
                "texto": txt,
                "char_len": len(txt),
            }
        )
    return records


# ---------------------------------------------------------------------------
# Orquestación principal del pipeline
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return int(sorted_vals[int(k)])
    return int(round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)))


def run_ingest(
    raw_dir: Path = DEFAULT_RAW_DIR,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    download: bool = False,
) -> dict[str, Any]:
    """Ejecuta la ingesta completa de los 4 PDFs oficiales y escribe chunks + manifest."""
    if download:
        download_official_pdfs(raw_dir)

    corpus_dir.mkdir(parents=True, exist_ok=True)
    all_chunks: list[dict[str, Any]] = []
    doc_manifests: list[dict[str, Any]] = []
    hallazgos: list[dict[str, Any]] = []
    total_pages = 0

    for spec in SOURCES:
        pdf_path = raw_dir / spec.archivo
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"No se encontró el PDF oficial requerido: {pdf_path}. "
                "Ejecuta con --download o verifica data/raw/."
            )

        sha256 = compute_sha256(pdf_path)
        size_bytes = pdf_path.stat().st_size

        with pymupdf.open(pdf_path) as doc:
            num_pages = len(doc)
            total_pages += num_pages
            if spec.layout == "spij_single":
                segments, ext_stats = _extract_spij_single(doc)
            else:
                segments, ext_stats = _extract_el_peruano_2col(doc, spec.doc_id)

        # Recorte crítico de normas ajenas en ds_025_2021_mtc_velocidades.pdf
        if spec.doc_id == "ds_025_2021_mtc":
            segments, trim_findings = trim_foreign_norms_ds025(segments)
            hallazgos.extend(trim_findings)

        # Documentar hallazgos relevantes de limpieza por fuente
        if spec.layout == "el_peruano_2col":
            hallazgos.append(
                {
                    "doc_id": spec.doc_id,
                    "tipo": "lectura_doble_columna_y_tablas_el_peruano",
                    "tablas_extraidas": ext_stats.get("tablas_extraidas", []),
                    "ligaduras_normalizadas": ext_stats.get("ligaduras_normalizadas", 0),
                    "paginas_en_blanco_omitidas": ext_stats.get("paginas_en_blanco_omitidas", []),
                    "cabeceras_pies_eliminados": ext_stats.get("cabeceras_pies_eliminados", 0),
                    "detalle": (
                        f"Extracción en orden de lectura por columnas (izquierda -> derecha, "
                        f"arriba -> abajo) con detección de tablas de ancho completo para {spec.archivo}."
                    ),
                }
            )
        else:
            hallazgos.append(
                {
                    "doc_id": spec.doc_id,
                    "tipo": "limpieza_cabeceras_spij",
                    "cabeceras_pies_eliminados": ext_stats.get("cabeceras_pies_eliminados", 0),
                    "detalle": (
                        f"Limpieza de cabeceras/pies repetitivos SPIJ y reconstrucción de "
                        f"párrafos/guiones de corte de palabra para {spec.archivo}."
                    ),
                }
            )

        units = build_legal_units(segments, spec.doc_id)
        doc_chunks = chunk_legal_units(units, spec, max_page=num_pages)
        all_chunks.extend(doc_chunks)

        doc_manifests.append(
            {
                "doc_id": spec.doc_id,
                "norma": spec.norma,
                "titulo_norma": spec.titulo_norma,
                "archivo": spec.archivo,
                "url_oficial": spec.url_oficial,
                "url_pdf": spec.url_pdf,
                "paginas": num_pages,
                "tamano_bytes": size_bytes,
                "sha256": sha256,
                "chunks": len(doc_chunks),
            }
        )

    # Nota informativa sobre la estructura de Anexos SPIJ vs El Peruano
    hallazgos.append(
        {
            "doc_id": "ds_016_2009_mtc",
            "tipo": "estructura_anexo_spij",
            "detalle": (
                "La edición SPIJ del D.S. N° 016-2009-MTC contiene el articulado completo del TUO "
                "del RNT y notas SPIJ con referencias a los códigos del Anexo I (en págs. 110–125 "
                "incluye el enlace web original del SPIJ a los Anexos PDF); los cuadros tabulares "
                "actualizados de infracciones y puntos (M07–L07, incluyendo M20) y M40 se extraen "
                "directamente desde las tablas de D.S. N° 025-2021-MTC y D.S. N° 007-2016-MTC."
            ),
        }
    )

    # Escribir chunks.jsonl
    chunks_path = corpus_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8", newline="\n") as out:
        for rec in all_chunks:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Estadísticas globales
    lengths = sorted(r["char_len"] for r in all_chunks)
    code_counter: Counter[str] = Counter()
    for r in all_chunks:
        for code in r["codigos_infraccion"]:
            code_counter[code] += 1

    sorted_codes = dict(
        sorted(code_counter.items(), key=lambda kv: ({"M": 0, "G": 1, "L": 2}[kv[0][0]], int(kv[0][1:])))
    )

    manifest: dict[str, Any] = {
        "proyecto": "NormaVial",
        "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_documentos": len(doc_manifests),
        "total_paginas": total_pages,
        "total_chunks": len(all_chunks),
        "estadisticas_longitud": {
            "min": lengths[0] if lengths else 0,
            "mediana": int(round(statistics.median(lengths))) if lengths else 0,
            "p95": _percentile(lengths, 95),
            "max": lengths[-1] if lengths else 0,
            "promedio": round(statistics.mean(lengths), 1) if lengths else 0.0,
        },
        "codigos_infraccion_unicos": len(sorted_codes),
        "codigos_infraccion_conteo": sorted_codes,
        "hallazgos_limpieza": hallazgos,
        "documentos": doc_manifests,
    }

    manifest_path = corpus_dir / "corpus_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
        out.write("\n")

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline reproducible de ingesta y chunking legal de NormaVial."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--use-local",
        action="store_true",
        default=True,
        help="Usa los PDFs oficiales ya descargados en data/raw/ (por defecto).",
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Descarga los 4 PDFs oficiales desde cdn.www.gob.pe antes de ingestar.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directorio con los PDFs oficiales en bruto.",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help="Directorio de salida para chunks.jsonl y corpus_manifest.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run_ingest(
        raw_dir=args.raw_dir,
        corpus_dir=args.corpus_dir,
        download=bool(args.download),
    )
    print("Ingesta NormaVial completada:")
    print(f"  Documentos : {manifest['total_documentos']}")
    print(f"  Páginas    : {manifest['total_paginas']}")
    print(f"  Chunks     : {manifest['total_chunks']}")
    stats = manifest["estadisticas_longitud"]
    print(
        f"  Longitudes : min={stats['min']} | mediana={stats['mediana']} | "
        f"p95={stats['p95']} | max={stats['max']}"
    )
    print(f"  Códigos M/G/L únicos: {manifest['codigos_infraccion_unicos']}")
    for d in manifest["documentos"]:
        print(f"    - {d['doc_id']:16s} | {d['paginas']:3d} págs | {d['chunks']:4d} chunks | sha256={d['sha256'][:12]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
