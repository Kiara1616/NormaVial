"""Recuperador híbrido legal para NormaVial (BM25 + LSA Vectorial + RRF).

Combina dos ramas complementarias sobre los chunks estructurales en
``data/corpus/chunks.jsonl``:

1. **Rama léxica (BM25 legal en español):**
   Tokenización con plegado de tildes, stopwords mínimas y normalización/expansión
   bidireccional de códigos legales (``M01`` <-> ``M1``, ``G05`` <-> ``G5``,
   ``A-IIa`` <-> ``A-II-a`` / ``Clase A Categoría II-a``, ``Art. 162`` <->
   ``articulo 162``, ``30 km/h``, ``0,50``), más boosts limpios cuando la consulta
   cita explícitamente un código de infracción, número de artículo o norma.

2. **Rama semántica vectorial (TF-IDF word+char_wb + TruncatedSVD 256d L2):**
   Captura paráfrasis ciudadanas y variaciones morfológicas en español en <15 ms
   en CPU sin descargar pesos pesados, complementada con un diccionario
   transparente de sinónimos del dominio vial peruano.

3. **Fusión Híbrida — Reciprocal Rank Fusion (RRF, ``k=60``):**
   Integra ambos rankings y permite ablación limpia entre ``mode="hybrid"``,
   ``mode="bm25"`` y ``mode="semantic"``, además de filtrado por ``doc_ids``.

Uso CLI:
    python -m rag.retriever --build
    python -m rag.retriever --query "¿Cuál es la multa M20?" --mode hybrid --top-k 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

# ---------------------------------------------------------------------------
# Rutas y constantes
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "corpus" / "chunks.jsonl"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"

SEMANTIC_INDEX_FILE = "semantic_index.npz"
MODEL_BUNDLE_FILE = "index_bundle.pkl"
INDEX_SCHEMA_VERSION = "1.1"

LSA_DIMENSIONS = 256
RRF_K = 60
RRF_POOL_SIZE = 20
BM25_K1 = 1.5
BM25_B = 0.75

RetrievalMode = Literal["hybrid", "bm25", "semantic"]

# Stopwords mínimas en español (preservando números y códigos legales)
SPANISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "acerca",
        "ahi",
        "al",
        "algo",
        "algun",
        "alguna",
        "algunas",
        "alguno",
        "algunos",
        "ante",
        "aqui",
        "asi",
        "aun",
        "bajo",
        "como",
        "con",
        "cual",
        "cuales",
        "cuando",
        "cuanto",
        "cuantos",
        "cuanta",
        "cuantas",
        "de",
        "del",
        "desde",
        "donde",
        "e",
        "el",
        "ella",
        "ellas",
        "ello",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esa",
        "esas",
        "ese",
        "eso",
        "esos",
        "esta",
        "estaba",
        "estan",
        "estar",
        "estas",
        "este",
        "esto",
        "estos",
        "fue",
        "ha",
        "han",
        "hacia",
        "hasta",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "mis",
        "muy",
        "ni",
        "nos",
        "o",
        "para",
        "pero",
        "por",
        "porque",
        "puede",
        "puedo",
        "pueden",
        "que",
        "quien",
        "quienes",
        "se",
        "sea",
        "segun",
        "ser",
        "si",
        "sin",
        "sobre",
        "son",
        "su",
        "sus",
        "tambien",
        "te",
        "tiene",
        "tienen",
        "todo",
        "todos",
        "tu",
        "u",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
        "ya",
        "yo",
    }
)

# Diccionario transparente de expansión de sinónimos del dominio vial peruano
# Mapea términos coloquiales ciudadanos hacia terminología oficial MTC/RNT.
DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "borracho": ("alcohol", "ebriedad", "alcoholemia", "bebidas", "alcoholicas", "grado", "alcoholico", "dosaje"),
    "ebrio": ("alcohol", "ebriedad", "alcoholemia", "bebidas", "alcoholicas", "grado", "alcoholico"),
    "ebriedad": ("alcohol", "alcoholemia", "bebidas", "alcoholicas", "grado", "alcoholico"),
    "alcohol": ("alcoholemia", "alcoholico", "bebidas", "alcoholicas", "dosaje"),
    "alcoholemia": ("alcohol", "grado", "alcoholico", "dosaje", "sangre", "0_5"),
    "dosaje": ("alcoholemia", "grado", "alcoholico", "sangre", "alcohol"),
    "tomado": ("alcohol", "ebriedad", "alcoholemia", "bebidas", "alcoholicas"),
    "brevete": ("licencia", "conducir"),
    "brevetes": ("licencias", "conducir"),
    "licencia": ("licencia", "conducir"),
    "deposito": ("internamiento", "vehiculo", "dmv", "medida", "preventiva"),
    "corralon": ("internamiento", "vehiculo", "dmv", "medida", "preventiva"),
    "dmv": ("internamiento", "vehiculo", "deposito", "municipal"),
    "colegio": ("zona", "escolar", "zonas", "escolares", "velocidad", "30_kmh"),
    "colegios": ("zona", "escolar", "zonas", "escolares", "velocidad", "30_kmh"),
    "escuela": ("zona", "escolar", "zonas", "escolares", "velocidad", "30_kmh"),
    "escuelas": ("zona", "escolar", "zonas", "escolares", "velocidad", "30_kmh"),
    "hospital": ("hospitales", "zonas", "escolares", "velocidad", "30_kmh"),
    "hospitales": ("hospitales", "zonas", "escolares", "velocidad", "30_kmh"),
    "papeleta": ("infraccion", "sancion", "multa", "uit", "procedimiento", "sancionador"),
    "papeletas": ("infraccion", "sancion", "multa", "uit", "procedimiento", "sancionador"),
    "multa": ("infraccion", "sancion", "uit", "papeleta"),
    "multas": ("infracciones", "sanciones", "uit", "papeleta"),
    "soat": ("seguro", "obligatorio", "accidentes", "transito", "poliza"),
    "cinturon": ("cinturon", "cinturones", "seguridad", "asientos"),
    "celular": ("telefono", "celular", "dispositivo", "movil", "portatil", "volante"),
    "telefono": ("celular", "dispositivo", "movil", "portatil", "volante"),
    "movil": ("dispositivo", "movil", "celular", "telefono", "portatil"),
    "casco": ("casco", "protector", "seguridad", "motocicleta", "ciclomotor"),
    "moto": ("motocicleta", "ciclomotor", "casco", "categoria"),
    "motocicleta": ("motocicleta", "ciclomotor", "casco", "protector"),
    "semaforo": ("semaforo", "luz", "roja", "interseccion", "luces", "semaforicas"),
    "roja": ("luz", "roja", "semaforo", "cruzar", "interseccion"),
    "peaton": ("peaton", "peatones", "derecho", "paso", "acera", "crucero", "peatonal"),
    "peatones": ("peaton", "peatones", "derecho", "paso", "acera", "crucero", "peatonal"),
    "renovar": ("revalidacion", "vigencia", "licencia", "conducir"),
    "renovacion": ("revalidacion", "vigencia", "licencia", "conducir"),
    "revalidar": ("revalidacion", "vigencia", "licencia", "conducir"),
    "vencida": ("vencida", "revalidacion", "vigencia", "m40"),
    "caducada": ("vencida", "revalidacion", "vigencia", "m40"),
    "sacar": ("obtencion", "otorgamiento", "directo", "requisitos"),
    "primera": ("otorgamiento", "directo", "primera", "licencia", "requisitos"),
    "manejar": ("conducir", "conduccion", "conductor", "vehiculo"),
    "manejando": ("conducir", "conduccion", "conductor", "vehiculo"),
    "carro": ("vehiculo", "automotor"),
    "auto": ("vehiculo", "automotor"),
    "velocidad": ("velocidad", "limites", "maximos", "kmh", "exceso"),
    "tolerancia": ("tolerancia", "margen", "velocidad", "medicion", "5_kmh"),
    "descuento": ("abonar", "reconocimiento", "voluntario", "diecisiete", "17", "dias", "habiles"),
    "rebaja": ("abonar", "reconocimiento", "voluntario", "diecisiete", "17", "dias", "habiles"),
    "puntos": ("puntos", "sistema", "control", "acumulacion", "reduccion"),
    "curso": ("curso", "seguridad", "vial", "reduccion", "puntos"),
    "municipalidad": ("municipalidades", "provinciales", "competencias", "transito"),
    "municipalidades": ("municipalidades", "provinciales", "competencias", "transito"),
    "mtc": ("ministerio", "transportes", "comunicaciones", "competencias", "organo", "rector"),
    "ciclovia": ("ciclovia", "bicicleta", "ciclista"),
    "ciclista": ("ciclista", "bicicleta", "ciclovia", "derecho", "paso"),
    "placa": ("placa", "placas", "rodaje"),
    "placas": ("placa", "placas", "rodaje"),
}

# Expresiones regulares legales compiladas
_RE_INFRACTION_CODE = re.compile(r"\b([MGL])\.?\s*0?(\d{1,2})\b", re.IGNORECASE)
_RE_ARTICLE_REF = re.compile(
    r"\b(?:art[ií]culo|art\.?|art[°º])\s*(\d+(?:\s*-\s*[a-z])?)\b",
    re.IGNORECASE,
)
_RE_SPEED = re.compile(r"\b(\d{1,3})\s*km\s*/\s*h\b", re.IGNORECASE)
_RE_LICENSE_CAT = re.compile(
    r"\b([ab])\s*-\s*(iii\s*-?\s*[abc]|ii\s*-?\s*[abc]|i)\b",
    re.IGNORECASE,
)
_RE_CLASE_CATEGORIA = re.compile(
    r"\bclase\s+([ab])\s*[-–—]?\s*categoria\s+(iii\s*-?\s*[abc]|ii\s*-?\s*[abc]|i)\b",
    re.IGNORECASE,
)
_RE_DECIMAL_ALCOHOL = re.compile(r"\b0[.,]50?\b")
_RE_NORM_CODE = re.compile(
    r"\b(?:27181|016-2009|007-2016|025-2021)\b",
    re.IGNORECASE,
)
_RE_WORD = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")

NORM_TO_DOC_ID: dict[str, str] = {
    "27181": "ley_27181",
    "016-2009": "ds_016_2009_mtc",
    "007-2016": "ds_007_2016_mtc",
    "025-2021": "ds_025_2021_mtc",
}


# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """Chunk recuperado con puntajes detallados de cada rama y cita formateada."""

    chunk: dict[str, Any]
    rrf_score: float
    bm25_score: float
    semantic_score: float
    rank: int
    citation_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.get("chunk_id", ""),
            "doc_id": self.chunk.get("doc_id", ""),
            "norma": self.chunk.get("norma", ""),
            "articulo": self.chunk.get("articulo", ""),
            "seccion": self.chunk.get("seccion", ""),
            "pagina_inicio": self.chunk.get("pagina_inicio"),
            "pagina_fin": self.chunk.get("pagina_fin"),
            "url_oficial": self.chunk.get("url_oficial", ""),
            "codigos_infraccion": self.chunk.get("codigos_infraccion", []),
            "rrf_score": round(float(self.rrf_score), 6),
            "bm25_score": round(float(self.bm25_score), 6),
            "semantic_score": round(float(self.semantic_score), 6),
            "rank": self.rank,
            "citation_label": self.citation_label,
            "texto": self.chunk.get("texto", ""),
        }


# ---------------------------------------------------------------------------
# Normalización y tokenización legal en español
# ---------------------------------------------------------------------------


def strip_accents(text: str) -> str:
    """Elimina tildes y diacríticos manteniendo ASCII minúsculo limpio."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()


def canonicalize_infraction_code(letter: str, number: str) -> str:
    """Normaliza ``M1`` / ``M.01`` / ``M01`` a forma canónica ``M01``."""
    return f"{letter.upper()}{int(number):02d}"


def extract_query_infraction_codes(text: str) -> list[str]:
    """Extrae códigos de infracción citados en la consulta (ej. M20, G28, M01).

    Evita falsos positivos con categorías vehiculares (M1, M2, M3, L5) cuando
    aparecen precedidas por la palabra 'categoría(s)' o 'vehículo(s)'.
    """
    folded = strip_accents(text)
    codes: list[str] = []
    for match in _RE_INFRACTION_CODE.finditer(folded):
        letter = match.group(1).upper()
        num = int(match.group(2))
        if num == 0 or num > 80:
            continue
        # Contexto inmediato anterior para descartar categorías vehiculares (ej. "categoria M1", "categoria L5")
        prefix = folded[max(0, match.start() - 25) : match.start()]
        if re.search(r"categori[as]\s*$|clase\s*$", prefix.strip()):
            continue
        code = canonicalize_infraction_code(letter, str(num))
        if code not in codes:
            codes.append(code)
    return codes


def extract_query_articles(text: str) -> list[str]:
    """Extrae números de artículos citados explícitamente (ej. '162', '168-a')."""
    folded = strip_accents(text)
    articles: list[str] = []
    for match in _RE_ARTICLE_REF.finditer(folded):
        art = re.sub(r"\s+", "", match.group(1).lower())
        if art not in articles:
            articles.append(art)
    return articles


def extract_query_norm_docs(text: str) -> list[str]:
    """Identifica si la consulta menciona explícitamente una de las 4 normas."""
    folded = strip_accents(text)
    doc_ids: list[str] = []
    for match in _RE_NORM_CODE.finditer(folded):
        doc_id = NORM_TO_DOC_ID.get(match.group(0).lower())
        if doc_id and doc_id not in doc_ids:
            doc_ids.append(doc_id)
    return doc_ids


def normalize_legal_text(text: str) -> str:
    """Normaliza texto legal español inyectando formas canónicas de códigos y categorías."""
    folded = strip_accents(text)
    extras: list[str] = []

    # 1. Velocidades: "30 km/h" -> "30_kmh kmh"
    for match in _RE_SPEED.finditer(folded):
        extras.append(f"{match.group(1)}_kmh")
        extras.append("kmh")

    # 2. Artículos: "Art. 162" / "Artículo 168-A" -> "articulo 162 art_162"
    for match in _RE_ARTICLE_REF.finditer(folded):
        art = re.sub(r"\s+", "", match.group(1).lower()).replace("-", "_")
        extras.append("articulo")
        extras.append(f"art_{art}")

    # 3. Categorías de licencia: "A-IIa" <-> "A-II-a" <-> "Clase A Categoría II-a"
    for match in _RE_LICENSE_CAT.finditer(folded):
        cls = match.group(1).lower()
        cat_clean = re.sub(r"[\s-]+", "", match.group(2).lower())
        extras.append(f"lic_{cls}_{cat_clean}")
        extras.append(f"clase {cls} categoria {cat_clean}")
    for match in _RE_CLASE_CATEGORIA.finditer(folded):
        cls = match.group(1).lower()
        cat_clean = re.sub(r"[\s-]+", "", match.group(2).lower())
        extras.append(f"lic_{cls}_{cat_clean}")

    # 4. Códigos de infracción: "M.1" / "M1" / "M01" -> "m01 m1"
    for match in _RE_INFRACTION_CODE.finditer(folded):
        letter = match.group(1).lower()
        num = int(match.group(2))
        if 1 <= num <= 80:
            extras.append(f"{letter}{num:02d}")
            extras.append(f"{letter}{num}")

    # 5. Grado alcohólico 0,50 / 0.5
    if _RE_DECIMAL_ALCOHOL.search(folded):
        extras.append("0_5")
        extras.append("alcoholemia")

    if extras:
        return f"{folded} {' '.join(extras)}"
    return folded


def _spanish_singularize(token: str) -> str:
    """Normalización ligera de plurales en español para mejorar recall léxico legal."""
    if len(token) < 5 or not token.isalpha():
        return token
    if token.endswith("ces"):
        return token[:-3] + "z"
    if token.endswith(("iones", "ores", "ares", "ales", "ades", "ones", "enes", "ules")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("is", "us", "ss")):
        return token[:-1]
    return token


def tokenize_legal(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenizador legal español determinista con plegado de tildes, códigos y plurales."""
    normalized = normalize_legal_text(text)
    raw_tokens = _RE_WORD.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in SPANISH_STOPWORDS:
            continue
        if len(tok) > 1 or tok.isdigit():
            tokens.append(_spanish_singularize(tok))
    return tokens


def expand_query_synonyms(text: str) -> str:
    """Expande consultas ciudadanas con sinónimos de dominio vial peruano."""
    normalized = normalize_legal_text(text)
    base_tokens = _RE_WORD.findall(normalized)
    expansions: list[str] = []
    seen: set[str] = set(base_tokens)

    # Reglas de frase corta frecuentes en consultas ciudadanas
    if "luz roja" in normalized:
        for term in ("semaforo", "luz", "roja", "m17", "cruzar", "interseccion"):
            if term not in seen:
                expansions.append(term)
                seen.add(term)
    if "primera vez" in normalized or "primer brevete" in normalized:
        for term in ("otorgamiento", "directo", "requisitos", "edad", "minima", "primera", "licencia"):
            if term not in seen:
                expansions.append(term)
                seen.add(term)
    if "pronto pago" in normalized or "cinco dias" in normalized or "5 dias" in normalized:
        for term in ("reconocimiento", "voluntario", "abonar", "diecisiete", "17", "papeleta"):
            if term not in seen:
                expansions.append(term)
                seen.add(term)

    for tok in base_tokens:
        if tok in DOMAIN_SYNONYMS:
            for syn in DOMAIN_SYNONYMS[tok]:
                if syn not in seen:
                    expansions.append(syn)
                    seen.add(syn)

    if expansions:
        return f"{normalized} {' '.join(expansions)}"
    return normalized


def format_citation_label(chunk: dict[str, Any]) -> str:
    """Construye una etiqueta de cita limpia ``Norma · Artículo · Pág. X``."""
    norma = str(chunk.get("norma", "")).strip() or str(chunk.get("doc_id", ""))
    articulo = str(chunk.get("articulo", "")).strip() or "Sección General"
    p_ini = chunk.get("pagina_inicio")
    p_fin = chunk.get("pagina_fin")
    if p_ini is not None and p_fin is not None and p_ini != p_fin:
        page_str = f"Págs. {p_ini}–{p_fin}"
    elif p_ini is not None:
        page_str = f"Pág. {p_ini}"
    else:
        page_str = "Pág. s/n"
    return f"{norma} · {articulo} · {page_str}"


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _normalize_article_field(articulo: str) -> str:
    """Extrae el identificador numérico/alfanumérico del campo ``articulo``."""
    match = _RE_ARTICLE_REF.search(strip_accents(articulo))
    if match:
        return re.sub(r"\s+", "", match.group(1).lower())
    return ""


# ---------------------------------------------------------------------------
# Motor BM25 Léxico Legal (Python + NumPy, sin dependencias externas extra)
# ---------------------------------------------------------------------------


class LegalBM25Index:
    """Implementación Okapi BM25 ligera con postings invertidos en memoria."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs: int = 0
        self.avgdl: float = 0.0
        self.doc_lens: np.ndarray = np.zeros(0, dtype=np.float32)
        self.idf: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, tokenized_docs: list[list[str]]) -> "LegalBM25Index":
        self.num_docs = len(tokenized_docs)
        lens = np.array([len(doc) for doc in tokenized_docs], dtype=np.float32)
        self.doc_lens = lens
        self.avgdl = float(lens.mean()) if self.num_docs > 0 else 1.0

        term_docs: dict[str, list[int]] = {}
        term_tfs: dict[str, list[int]] = {}
        for doc_idx, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, tf in counts.items():
                term_docs.setdefault(term, []).append(doc_idx)
                term_tfs.setdefault(term, []).append(tf)

        self.idf = {}
        self.postings = {}
        for term, doc_indices in term_docs.items():
            df = len(doc_indices)
            # Fórmula Lucene/Okapi estable (siempre positiva)
            self.idf[term] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            self.postings[term] = (
                np.asarray(doc_indices, dtype=np.int32),
                np.asarray(term_tfs[term], dtype=np.float32),
            )
        return self

    def score_tokens(self, query_tokens: list[str], weights: dict[str, float] | None = None) -> np.ndarray:
        """Calcula puntajes BM25 para todos los documentos sobre los tokens dados."""
        scores = np.zeros(self.num_docs, dtype=np.float64)
        if not query_tokens or self.num_docs == 0:
            return scores

        q_counts = Counter(query_tokens)
        k1 = self.k1
        b = self.b
        avgdl = max(self.avgdl, 1e-6)

        for term, q_tf in q_counts.items():
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, tfs = posting
            idf = self.idf[term]
            w = weights.get(term, 1.0) if weights else 1.0
            q_mult = 1.0 + 0.25 * math.log1p(q_tf - 1) if q_tf > 1 else 1.0
            denom = tfs + k1 * (1.0 - b + b * (self.doc_lens[doc_ids] / avgdl))
            scores[doc_ids] += w * q_mult * idf * (tfs * (k1 + 1.0)) / denom

        return scores


# ---------------------------------------------------------------------------
# Recuperador Híbrido Principal
# ---------------------------------------------------------------------------


class HybridLegalRetriever:
    """Recuperador híbrido BM25 + LSA Vectorial (256d L2) + RRF para NormaVial."""

    def __init__(
        self,
        chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        auto_build: bool = True,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.index_dir = Path(index_dir)

        self.chunks: list[dict[str, Any]] = []
        self.doc_ids_arr: list[str] = []
        self.chunk_article_ids: list[str] = []
        self.chunk_codes_sets: list[frozenset[str]] = []
        self.chunk_is_cuadro: list[bool] = []
        self.chunk_token_sets: list[frozenset[str]] = []

        self.bm25: LegalBM25Index | None = None
        self.vectorizer: FeatureUnion | None = None
        self.svd_components: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.embeddings: np.ndarray = np.zeros((0, LSA_DIMENSIONS), dtype=np.float32)
        self.chunk_id_to_idx: dict[str, int] = {}
        self.corpus_sha256: str = ""
        self.build_time_ms: float = 0.0

        self._load_chunks()
        if auto_build:
            self.load_or_build()

    # ------------------------------------------------------------------
    # Carga de chunks y construcción/persistencia de índices
    # ------------------------------------------------------------------

    def _load_chunks(self) -> None:
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"No se encontró el corpus de chunks en: {self.chunks_path}")
        self.corpus_sha256 = _compute_file_sha256(self.chunks_path)
        chunks: list[dict[str, Any]] = []
        with self.chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        if not chunks:
            raise ValueError(f"El archivo de chunks está vacío: {self.chunks_path}")

        self.chunks = chunks
        self.chunk_id_to_idx = {str(c.get("chunk_id", "")): i for i, c in enumerate(chunks)}
        self.doc_ids_arr = [str(c.get("doc_id", "")) for c in chunks]
        self.chunk_article_ids = [_normalize_article_field(str(c.get("articulo", ""))) for c in chunks]
        self.chunk_codes_sets = [
            frozenset(str(code).upper() for code in c.get("codigos_infraccion", [])) for c in chunks
        ]
        self.chunk_is_cuadro = ["cuadro" in strip_accents(str(c.get("articulo", ""))) for c in chunks]

    def _compose_index_text(self, chunk: dict[str, Any]) -> str:
        """Compone la representación textual indexada (metadatos estructurales + texto)."""
        norma = str(chunk.get("norma", ""))
        seccion = str(chunk.get("seccion", ""))
        articulo = str(chunk.get("articulo", ""))
        codes = " ".join(chunk.get("codigos_infraccion", []))
        texto = str(chunk.get("texto", ""))
        # Repetir artículo y códigos (si el chunk tiene <= 6 códigos) refuerza relevancia estructural
        code_boost_str = codes if len(chunk.get("codigos_infraccion", [])) <= 6 else ""
        return f"{norma} {seccion} {articulo} {articulo} {code_boost_str} {texto}"

    def build_index(self, save: bool = True) -> dict[str, Any]:
        """Construye desde cero los índices BM25 y LSA 256d y los persiste en ``data/index/``."""
        t0 = time.perf_counter()

        composed_texts = [self._compose_index_text(c) for c in self.chunks]
        normalized_texts = [normalize_legal_text(t) for t in composed_texts]
        tokenized_docs = [tokenize_legal(t, remove_stopwords=True) for t in composed_texts]
        self.chunk_token_sets = [frozenset(toks) for toks in tokenized_docs]

        # Rama 1: BM25 Léxico Legal
        bm25 = LegalBM25Index(k1=BM25_K1, b=BM25_B)
        bm25.fit(tokenized_docs)
        self.bm25 = bm25

        # Rama 2: TF-IDF (word + char_wb) + TruncatedSVD 256d + Normalización L2
        word_tfidf = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"[a-z0-9]+(?:_[a-z0-9]+)*",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_df=0.95,
            max_features=7000,
            dtype=np.float32,
        )
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3,
            max_df=0.95,
            max_features=5000,
            dtype=np.float32,
        )
        vectorizer = FeatureUnion(
            [
                ("word", word_tfidf),
                ("char", char_tfidf),
            ],
            transformer_weights={"word": 1.0, "char": 0.65},
        )
        tfidf_matrix = vectorizer.fit_transform(normalized_texts)

        n_features = tfidf_matrix.shape[1]
        n_samples = tfidf_matrix.shape[0]
        n_components = min(LSA_DIMENSIONS, max(2, min(n_samples, n_features) - 1))
        svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=42)
        dense = svd.fit_transform(tfidf_matrix).astype(np.float32)

        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        embeddings = (dense / norms).astype(np.float32)

        self.vectorizer = vectorizer
        self.svd_components = svd.components_.astype(np.float32)
        self.embeddings = embeddings
        self.build_time_ms = (time.perf_counter() - t0) * 1000.0

        if save:
            self.save_index()

        return {
            "total_chunks": len(self.chunks),
            "lsa_dimensions": int(self.embeddings.shape[1]),
            "bm25_vocab_size": len(self.bm25.idf),
            "corpus_sha256": self.corpus_sha256,
            "build_time_ms": round(self.build_time_ms, 2),
            "index_dir": str(self.index_dir),
        }

    def save_index(self) -> None:
        """Persiste embeddings y proyección SVD en ``semantic_index.npz`` y BM25/TF-IDF en ``index_bundle.pkl``."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.index_dir / SEMANTIC_INDEX_FILE
        bundle_path = self.index_dir / MODEL_BUNDLE_FILE

        np.savez_compressed(
            npz_path,
            embeddings=self.embeddings,
            svd_components=self.svd_components,
            corpus_sha256=np.array(self.corpus_sha256),
            schema_version=np.array(INDEX_SCHEMA_VERSION),
        )
        bundle = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "corpus_sha256": self.corpus_sha256,
            "bm25": self.bm25,
            "vectorizer": self.vectorizer,
            "chunk_token_sets": self.chunk_token_sets,
        }
        with bundle_path.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def load_index(self) -> bool:
        """Carga índice persistido si existe y coincide con el SHA-256 del corpus."""
        npz_path = self.index_dir / SEMANTIC_INDEX_FILE
        bundle_path = self.index_dir / MODEL_BUNDLE_FILE
        if not npz_path.exists() or not bundle_path.exists():
            return False
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                stored_sha = str(data["corpus_sha256"].item())
                stored_ver = str(data["schema_version"].item())
                if stored_sha != self.corpus_sha256 or stored_ver != INDEX_SCHEMA_VERSION:
                    return False
                if "svd_components" not in data:
                    return False
                embeddings = data["embeddings"].astype(np.float32)
                svd_components = data["svd_components"].astype(np.float32)

            with bundle_path.open("rb") as fh:
                bundle = pickle.load(fh)
            if (
                bundle.get("corpus_sha256") != self.corpus_sha256
                or bundle.get("schema_version") != INDEX_SCHEMA_VERSION
            ):
                return False
            if embeddings.shape[0] != len(self.chunks):
                return False

            self.embeddings = embeddings
            self.svd_components = svd_components
            self.bm25 = bundle["bm25"]
            self.vectorizer = bundle["vectorizer"]
            self.chunk_token_sets = bundle["chunk_token_sets"]
            return True
        except Exception:
            return False

    def load_or_build(self) -> None:
        """Carga el índice existente o lo construye automáticamente si falta o cambió el corpus."""
        if not self.load_index():
            self.build_index(save=True)

    # ------------------------------------------------------------------
    # Scoring de cada rama y Fusión RRF
    # ------------------------------------------------------------------

    def _compute_bm25_scores(self, query: str) -> np.ndarray:
        assert self.bm25 is not None
        base_tokens = tokenize_legal(query, remove_stopwords=True)
        scores = self.bm25.score_tokens(base_tokens)

        # Boosts limpios por señales legales explícitas en la consulta
        query_codes = extract_query_infraction_codes(query)
        query_articles = extract_query_articles(query)
        query_norms = extract_query_norm_docs(query)

        if query_codes:
            for idx, chunk_codes in enumerate(self.chunk_codes_sets):
                matched = [c for c in query_codes if c in chunk_codes]
                if not matched:
                    continue
                ratio = len(matched) / len(query_codes)
                # Los cuadros de infracción definen tipificación, sanción y puntos directamente
                if self.chunk_is_cuadro[idx]:
                    scores[idx] = scores[idx] * (1.75 + 0.5 * ratio) + 10.0 * ratio
                else:
                    # Escala inversamente con cantidad de códigos listados (evita inflar notas con 30 códigos)
                    specificity = 1.0 / math.sqrt(max(1, len(chunk_codes)))
                    scores[idx] = scores[idx] * (1.15 + 0.35 * specificity) + 2.5 * specificity * ratio

        if query_articles:
            for idx, art_id in enumerate(self.chunk_article_ids):
                if art_id and art_id in query_articles:
                    scores[idx] = scores[idx] * 1.6 + 6.0

        if query_norms:
            for idx, doc_id in enumerate(self.doc_ids_arr):
                if doc_id in query_norms and scores[idx] > 0:
                    scores[idx] *= 1.25

        return scores

    def _compute_semantic_scores(self, query: str) -> np.ndarray:
        assert self.vectorizer is not None and self.svd_components.size > 0
        expanded = expand_query_synonyms(query)
        q_tfidf = self.vectorizer.transform([expanded])
        if q_tfidf.nnz == 0:
            return np.zeros(len(self.chunks), dtype=np.float64)
        q_vec = np.asarray(q_tfidf.dot(self.svd_components.T), dtype=np.float32).ravel()
        norm = float(np.linalg.norm(q_vec))
        if norm <= 1e-12:
            return np.zeros(len(self.chunks), dtype=np.float64)
        q_vec = q_vec / norm
        # Similitud coseno exacta (embeddings ya normalizados L2)
        cos_scores = np.dot(self.embeddings, q_vec).astype(np.float64)
        return np.clip(cos_scores, 0.0, 1.0)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Recupera los ``top_k`` chunks más relevantes según ``mode`` y filtro ``doc_ids``."""
        if mode not in ("hybrid", "bm25", "semantic"):
            raise ValueError(f"Modo de recuperación inválido: {mode!r}. Use 'hybrid', 'bm25' o 'semantic'.")
        if not query or not query.strip():
            return []
        if top_k <= 0:
            return []

        bm25_scores = self._compute_bm25_scores(query)
        sem_scores = self._compute_semantic_scores(query)

        # Máscara de documentos elegibles
        if doc_ids is not None:
            allowed = set(doc_ids)
            eligible = np.array([i for i, d in enumerate(self.doc_ids_arr) if d in allowed], dtype=np.int32)
        else:
            eligible = np.arange(len(self.chunks), dtype=np.int32)

        if eligible.size == 0:
            return []

        # Reciprocal Rank Fusion (RRF, k=60) sobre el pool top-K de cada rama
        # (evita que colas largas con baja relevancia diluyan un Top-1/Top-2 de la otra rama)
        rrf_scores = np.zeros(len(self.chunks), dtype=np.float64)
        pool_k = max(RRF_POOL_SIZE, top_k * 2)

        bm25_eligible = eligible[bm25_scores[eligible] > 0.0]
        if bm25_eligible.size > 0:
            bm25_order = bm25_eligible[np.argsort(-bm25_scores[bm25_eligible], kind="mergesort")][:pool_k]
            for rank_pos, doc_idx in enumerate(bm25_order, start=1):
                rrf_scores[doc_idx] += 1.0 / (RRF_K + rank_pos)

        sem_eligible = eligible[sem_scores[eligible] > 0.05]
        if sem_eligible.size > 0:
            sem_order = sem_eligible[np.argsort(-sem_scores[sem_eligible], kind="mergesort")][:pool_k]
            for rank_pos, doc_idx in enumerate(sem_order, start=1):
                rrf_scores[doc_idx] += 1.0 / (RRF_K + rank_pos)

        # Ordenar según el modo seleccionado (desempate determinista por índice)
        if mode == "hybrid":
            primary = rrf_scores[eligible]
            secondary = bm25_scores[eligible]
        elif mode == "bm25":
            primary = bm25_scores[eligible]
            secondary = sem_scores[eligible]
        else:
            primary = sem_scores[eligible]
            secondary = bm25_scores[eligible]

        # Orden lexicográfico descendente (primary, secondary) estable
        order_local = np.lexsort((-secondary, -primary))
        ranked_indices = eligible[order_local][:top_k]

        results: list[RetrievedChunk] = []
        for rank_num, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    rrf_score=float(rrf_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    semantic_score=float(sem_scores[idx]),
                    rank=rank_num,
                    citation_label=format_citation_label(chunk),
                )
            )
        return results

    def query_coverage_in_chunks(self, query: str, retrieved: list[RetrievedChunk], top_n: int = 3) -> float:
        """Fracción de tokens informativos de la consulta presentes en los top_n chunks."""
        base_tokens = tokenize_legal(query, remove_stopwords=True)
        if not base_tokens or not retrieved:
            return 0.0

        # Unir tokens de los top_n chunks
        union_tokens: set[str] = set()
        for rc in retrieved[:top_n]:
            idx = self.chunk_id_to_idx.get(str(rc.chunk.get("chunk_id", "")))
            if idx is not None and idx < len(self.chunk_token_sets):
                union_tokens.update(self.chunk_token_sets[idx])
            else:
                union_tokens.update(tokenize_legal(rc.chunk.get("texto", ""), remove_stopwords=True))

        matched = 0
        for tok in base_tokens:
            if tok in union_tokens:
                matched += 1
                continue
            syns = DOMAIN_SYNONYMS.get(tok, ())
            if any(_spanish_singularize(s) in union_tokens for s in syns):
                matched += 1
        return matched / len(base_tokens)


# ---------------------------------------------------------------------------
# Interfaz CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construcción y prueba del índice híbrido NormaVial.")
    parser.add_argument("--build", action="store_true", help="Reconstruye y guarda el índice en data/index/.")
    parser.add_argument("--query", type=str, default=None, help="Consulta de prueba.")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "bm25", "semantic"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--doc-id", action="append", default=None, help="Filtro opcional por doc_id.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.build:
        retriever = HybridLegalRetriever(auto_build=False)
        stats = retriever.build_index(save=True)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        retriever = HybridLegalRetriever(auto_build=True)

    if args.query:
        t0 = time.perf_counter()
        results = retriever.retrieve(args.query, top_k=args.top_k, mode=args.mode, doc_ids=args.doc_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\nConsulta: {args.query} | Modo: {args.mode} | Latencia: {elapsed_ms:.2f} ms")
        for r in results:
            print(
                f"  #{r.rank} [{r.citation_label}] "
                f"rrf={r.rrf_score:.4f} bm25={r.bm25_score:.2f} sem={r.semantic_score:.3f} "
                f"({r.chunk['chunk_id']})"
            )
            snippet = r.chunk["texto"].replace("\n", " ")[:180]
            print(f"      {snippet}...")


if __name__ == "__main__":
    main()
