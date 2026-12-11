"""
RAG Assignment - Image-to-Text Pipeline
Implements all required Steps 0 through 8:
  Step 0: Run Info
  Step 1: Load & Extract (Image -> Text via Tesseract OCR @ 300 DPI, preserving page numbers)
  Step 2: Clean (Whitespace, Header & Footer, Page Number, Duplicate Text, Text Normalization)
  Step 3: Chunk (Semantic Chunking via SBERT sentence similarity)
  Step 4: Embed (Sentence Transformers all-MiniLM-L6-v2)
  Step 5: Vector Store (ChromaDB)
  Step 6: Retrieve - Hybrid Search RAG (BM25 + Dense merged with Reciprocal Rank Fusion, Top K = 3)
  Step 7: Generate Answer (Context-only, Page Citation, Refusal if not in document)
  Step 8: Evaluation (Naive Dense Top-3 Baseline vs. Required Hybrid Pipeline on golden_test_set.csv)
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib.metadata as importlib_metadata
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Quiet noisy third-party loggers before importing ML libraries
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
warnings.filterwarnings("ignore")
for _logger_name in ("chromadb", "sentence_transformers", "transformers", "httpx", "urllib3"):
    logging.getLogger(_logger_name).setLevel(logging.ERROR)

import chromadb
import numpy as np
import pymupdf
import pytesseract
from dotenv import load_dotenv
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


REFUSAL_MESSAGE = (
    "REFUSAL: I cannot answer this question because the requested information "
    "is not present in the provided document."
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "doing", "done", "each", "every", "explain", "find", "for", "from",
    "get", "give", "had", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "make", "may", "me", "might", "modified", "must", "my",
    "need", "no", "not", "of", "on", "one", "only", "or", "our", "out", "over",
    "please", "should", "so", "some", "such", "tell", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "to", "up", "use", "used", "using", "very", "was", "we", "were", "what",
    "when", "where", "whether", "which", "while", "who", "whom", "why", "will",
    "with", "without", "would", "you", "your",
}

COMMON_CAPITALIZED_WORDS = {
    "algorithm", "algorithms", "bfs", "binary", "bipartite", "breadth", "bridges",
    "check", "codeforces", "common", "complete", "components", "connected",
    "connectivity", "contents", "course", "cycle", "cycles", "dag", "dense",
    "depth", "detection", "dfs", "diameter", "directed", "disjoint", "distance",
    "distances", "dp", "dsu", "edge", "edges", "euler", "example", "first",
    "flood", "forest", "fundamentals", "graph", "graphs", "grid", "grids", "how",
    "input", "iterative", "lca", "level", "list", "lists", "matrix", "method",
    "minimum", "mistakes", "mst", "multi", "naive", "negative", "node", "nodes",
    "order", "part", "parts", "path", "paths", "practice", "problem", "problems",
    "queue", "recursion", "recursive", "representing", "revision", "root", "scc",
    "search", "section", "set", "sheet", "shortest", "simple", "sort", "spanning",
    "sparse", "stack", "standard", "state", "strong", "strongly", "subtree",
    "table", "test", "the", "theorem", "time", "topological", "traversal", "tree",
    "trees", "two", "undirected", "union", "unweighted", "vector", "vertex",
    "vertices", "weighted", "weights",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class PageRecord:
    page_num: int
    text_layer_chars: int
    image_count: int
    raw_text: str
    method: str
    cleaned_text: str = ""

    @property
    def ocr_chars(self) -> int:
        return len(self.raw_text)


@dataclass
class CleaningStats:
    chars_before: int = 0
    chars_after: int = 0
    whitespace_removal: int = 0
    header_footer_removal: int = 0
    page_number_removal: int = 0
    duplicate_text_removal: int = 0
    text_normalization: int = 0
    sample_page: int = 1
    sample_before: str = ""
    sample_after: str = ""


@dataclass
class ChunkRecord:
    chunk_id: str
    page_num: int
    source: str
    text: str
    sentence_count: int
    embedding: list[float] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    page_num: int
    text: str
    dense_rank: int | None
    dense_sim: float
    bm25_rank: int | None
    bm25_score: float
    rrf_score: float


@dataclass
class AnswerResult:
    question: str
    answer: str
    refused: bool
    cited_pages: list[int]
    retrieved: list[RetrievedChunk]
    confidence_sim: float
    term_coverage: float


# ---------------------------------------------------------------------------
# Step 0: Environment & Run Info Helpers
# ---------------------------------------------------------------------------

def configure_tesseract() -> str:
    """Locate the tesseract binary (including Homebrew paths on macOS) and return its version string."""
    tess_path = shutil.which("tesseract")
    if not tess_path:
        for candidate in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
            if Path(candidate).exists():
                tess_path = candidate
                break
    if not tess_path:
        raise RuntimeError(
            "Tesseract binary not found. Install via `brew install tesseract` (macOS) or `apt install tesseract-ocr`."
        )
    pytesseract.pytesseract.tesseract_cmd = tess_path
    proc = subprocess.run([tess_path, "--version"], capture_output=True, text=True, check=True)
    first_line = proc.stdout.strip().splitlines()[0]  # e.g. "tesseract 5.5.5"
    version_num = first_line.split()[-1]
    return f"Tesseract {version_num}"


def get_library_versions() -> str:
    pkgs = ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    parts = []
    for pkg in pkgs:
        try:
            ver = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            ver = "unknown"
        parts.append(f"{pkg}=={ver}")
    return ", ".join(parts)


class LLMBackend:
    """
    Supports optional Gemini API generation (if GEMINI_API_KEY is configured in .env),
    with deterministic context-grounded extractive passage mode as the default fallback
    ('none (best passage returned as the answer)').
    """

    def __init__(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        self.client: Any = None
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None

    @property
    def description(self) -> str:
        if self.client is not None:
            return f"Google Gemini ({self.model_name})"
        return "none (best passage returned as the answer)"

    def generate_from_context(self, question: str, chunks: list[RetrievedChunk]) -> str | None:
        if self.client is None:
            return None
        context_blocks = "\n\n".join(
            f"[Chunk {c.rank} | Page {c.page_num}]\n{c.text}" for c in chunks
        )
        prompt = (
            "You are a strict document QA assistant. Answer the user's question ONLY using "
            "the retrieved context chunks below.\n"
            "Rules:\n"
            "1. Do NOT use any outside knowledge.\n"
            "2. Cite the page number(s) in square brackets like [Page X].\n"
            f"3. If the context does not contain the answer, respond with exact text: {REFUSAL_MESSAGE}\n\n"
            f"Retrieved Context:\n{context_blocks}\n\n"
            f"User Question: {question}\n"
            "Answer:"
        )
        try:
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            text = (resp.text or "").strip()
            return text if text else None
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Step 1: Load & Extract (Image to Text via Tesseract OCR @ 300 DPI)
# ---------------------------------------------------------------------------

def _ocr_single_page(args: tuple[int, int, int, bytes]) -> PageRecord:
    page_num, text_layer_chars, image_count, png_bytes = args
    with Image.open(io.BytesIO(png_bytes)) as pil_img:
        ocr_text = pytesseract.image_to_string(pil_img, lang="eng")
    return PageRecord(
        page_num=page_num,
        text_layer_chars=text_layer_chars,
        image_count=image_count,
        raw_text=ocr_text,
        method="OCR (Tesseract, 300 dpi)",
    )


def load_and_extract_ocr(
    pdf_path: Path,
    dpi: int = 300,
    max_pages: int | None = None,
    workers: int = 8,
) -> list[PageRecord]:
    doc = pymupdf.open(pdf_path)
    total = len(doc) if max_pages is None else min(len(doc), max_pages)

    tasks: list[tuple[int, int, int, bytes]] = []
    for idx in range(total):
        page = doc[idx]
        text_layer = page.get_text("text").strip()
        images = page.get_images(full=True)
        image_count = len(images)

        # If the page is a single full-page scanned image, extract its raster directly;
        # otherwise rasterize the page at 300 DPI for OCR.
        if len(text_layer) == 0 and image_count == 1:
            xref = images[0][0]
            extracted = doc.extract_image(xref)
            img_bytes = extracted["image"]
        else:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
            img_bytes = pix.tobytes("png")
            if image_count == 0:
                image_count = 1

        tasks.append((idx + 1, len(text_layer), image_count, img_bytes))

    doc.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pages = list(pool.map(_ocr_single_page, tasks))

    pages.sort(key=lambda r: r.page_num)
    return pages


# ---------------------------------------------------------------------------
# Step 2: Clean
#   1. Header and Footer Removal
#   2. Page Number Removal
#   3. Duplicate Text Removal
#   4. Text Normalization
#   5. Whitespace Removal
# ---------------------------------------------------------------------------

# Matches running headers like "Graph Fundamentals 12", "CONTENTS 3", "GREENFIELD COLLEGE | Hostel Handbook 2026-27"
RUNNING_HEADER_RE = re.compile(
    r"^(?:"
    r"(?:CONTENTS|How to Use This Material|Graph Fundamentals|Representing Graphs in C\+\+|"
    r"Depth First Search|Breadth First Search|Connected Components and Flood Fill|"
    r"Cycle Detection|Bipartite Graphs|Topological Sort and DP on a DAG|"
    r"Disjoint Set Union|Minimum Spanning Tree|Shortest Paths|Trees as Graphs|"
    r"The DFS Tree, Bridges and Strong Connectivity|How to Think About Graph Problems|"
    r"Practice Problem Sets|Revision Sheet)\s+\d{1,3}"
    r"|[A-Z0-9][A-Z0-9 &,\-]{2,40}\s*\|\s*[A-Za-z0-9 \-]{3,50}"
    r")$"
)

STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*of\s*\d{1,4})?\s*$", re.IGNORECASE)


def clean_pages(pages: list[PageRecord]) -> CleaningStats:
    stats = CleaningStats()
    stats.chars_before = sum(len(p.raw_text) for p in pages)

    # Detect any repeated first/last lines across >= 3 pages (generic running header/footer detector)
    top_line_freq: dict[str, int] = {}
    bottom_line_freq: dict[str, int] = {}
    for p in pages:
        non_empty = [ln.strip() for ln in p.raw_text.splitlines() if ln.strip()]
        if non_empty:
            top_key = re.sub(r"\s+\d+$", "", non_empty[0])
            bottom_key = re.sub(r"\s+\d+$", "", non_empty[-1])
            top_line_freq[top_key] = top_line_freq.get(top_key, 0) + 1
            bottom_line_freq[bottom_key] = bottom_line_freq.get(bottom_key, 0) + 1

    sample_chosen = False

    for p in pages:
        raw = p.raw_text
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")

        # --- 1. Header and Footer Removal & 2. Page Number Removal ---
        # Find indices of non-empty lines
        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]

        if non_empty_indices:
            first_idx = non_empty_indices[0]
            first_str = lines[first_idx].strip()
            first_base = re.sub(r"\s+\d+$", "", first_str)

            if STANDALONE_PAGE_NUM_RE.match(first_str):
                lines[first_idx] = ""
                stats.page_number_removal += 1
            elif RUNNING_HEADER_RE.match(first_str) or (
                len(pages) >= 5
                and top_line_freq.get(first_base, 0) >= 3
                and re.search(r"\s\d{1,3}$", first_str)
            ):
                lines[first_idx] = ""
                stats.header_footer_removal += 1

        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        if non_empty_indices:
            last_idx = non_empty_indices[-1]
            last_str = lines[last_idx].strip()
            last_base = re.sub(r"\s+\d+$", "", last_str)

            if STANDALONE_PAGE_NUM_RE.match(last_str):
                lines[last_idx] = ""
                stats.page_number_removal += 1
            elif RUNNING_HEADER_RE.match(last_str) or (
                len(pages) >= 5
                and len(last_base) > 3
                and bottom_line_freq.get(last_base, 0) >= 3
                and re.search(r"\s\d{1,3}$", last_str)
            ):
                lines[last_idx] = ""
                stats.header_footer_removal += 1

        # --- 3. Duplicate Text Removal (consecutive duplicate non-empty lines) ---
        deduped_lines: list[str] = []
        prev_norm: str | None = None
        for ln in lines:
            stripped = ln.strip()
            if stripped and len(stripped) > 3:
                if stripped == prev_norm:
                    stats.duplicate_text_removal += 1
                    continue
                prev_norm = stripped
            elif stripped:
                prev_norm = stripped
            deduped_lines.append(ln)

        text = "\n".join(deduped_lines)

        # --- 4. Text Normalization ---
        norm_before = text
        replacements = [
            ("\u201c", '"'),
            ("\u201d", '"'),
            ("\u2018", "'"),
            ("\u2019", "'"),
            ("\u2022", "-"),
            ("\u25cf", "-"),
            ("\u2014", "-"),
            ("\u2013", "-"),
            ("\u02c6", "^"),
            ("\ufb01", "fi"),
            ("\ufb02", "fl"),
            ("\ufb00", "ff"),
            ("\ufffd", "-"),
            ("\u00a0", " "),
            ("¢ ", "- "),
        ]
        for old_ch, new_ch in replacements:
            if old_ch in text:
                text = text.replace(old_ch, new_ch)

        # Rejoin hyphenated line-break words (e.g. "implemen-\ntation" -> "implementation")
        text = re.sub(r"([A-Za-z]{3,})-\n([a-z]{2,})", r"\1\2", text)

        if text != norm_before:
            stats.text_normalization += 1

        # --- 5. Whitespace Removal ---
        ws_before = text
        cleaned_lines = []
        for ln in text.split("\n"):
            s = ln.rstrip()
            # Collapse multiple internal spaces on prose lines while keeping indentation clean
            s = re.sub(r"[ \t]{2,}", " ", s).strip()
            cleaned_lines.append(s)
        text = "\n".join(cleaned_lines)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if text != ws_before or raw.strip() != raw:
            stats.whitespace_removal += 1

        p.cleaned_text = text

        # Pick an informative sample page (>= 250 chars; page 1 if substantial, else first content page with header cleaned)
        if not sample_chosen:
            if p.page_num == 1 and len(raw.strip()) >= 200:
                stats.sample_page = p.page_num
                stats.sample_before = raw[:300]
                stats.sample_after = text[:300]
                sample_chosen = True
            elif (
                len(raw.strip()) >= 300
                and not raw.lstrip().startswith("CONTENTS")
                and RUNNING_HEADER_RE.match(
                    next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
                )
            ):
                stats.sample_page = p.page_num
                stats.sample_before = raw[:300]
                stats.sample_after = text[:300]
                sample_chosen = True

    if not sample_chosen and pages:
        stats.sample_page = pages[0].page_num
        stats.sample_before = pages[0].raw_text[:300]
        stats.sample_after = pages[0].cleaned_text[:300]

    stats.chars_after = sum(len(p.cleaned_text) for p in pages)
    return stats


# ---------------------------------------------------------------------------
# Step 3: Semantic Chunking & Step 4: SBERT Embeddings
# ---------------------------------------------------------------------------

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9\"\-\(])")


def _split_page_into_units(page_text: str) -> list[str]:
    """
    Split a cleaned page into coherent sentence/block units while keeping short
    section headings attached to the paragraph or code snippet below them.
    """
    paragraphs = [blk.strip() for blk in page_text.split("\n\n") if blk.strip()]
    raw_units: list[str] = []
    for para in paragraphs:
        # Keep multi-line code/diagram/table blocks intact as one unit if they look structured
        if any(tok in para for tok in ("{", "}", "->", "---", "vector<", "for (int", "while (")):
            if len(para) <= 750:
                raw_units.append(para)
                continue
        parts = SENTENCE_SPLIT_RE.split(para)
        for pt in parts:
            pt = pt.strip()
            if pt:
                raw_units.append(pt)

    # Attach short standalone headings (< 65 chars, no ending period) to the next unit
    merged: list[str] = []
    carry = ""
    for unit in raw_units:
        if carry:
            unit = f"{carry}\n{unit}"
            carry = ""
        if len(unit) < 65 and not unit.endswith((".", "?", "!", ";", "}")):
            carry = unit
        else:
            merged.append(unit)
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]}\n{carry}"
        else:
            merged.append(carry)
    return merged


def semantic_chunk_pages(
    pages: list[PageRecord],
    sbert_model: SentenceTransformer,
    source_name: str,
    percentile_breakpoint: float = 25.0,
    min_chunk_chars: int = 220,
    max_chunk_chars: int = 850,
) -> tuple[list[ChunkRecord], float]:
    """
    Perform Semantic Chunking using SBERT cosine similarity between adjacent sentence units.
    Splits at semantic topic shifts (cosine similarity < breakpoint threshold) while
    respecting min/max chunk lengths and preserving exact page numbers.
    """
    page_units_map: list[tuple[int, list[str]]] = []
    all_units: list[str] = []

    for p in pages:
        if not p.cleaned_text.strip():
            continue
        units = _split_page_into_units(p.cleaned_text)
        if units:
            page_units_map.append((p.page_num, units))
            all_units.extend(units)

    if not all_units:
        return [], 0.0

    # Batch-encode all sentence units once for speed
    unit_embeddings = sbert_model.encode(
        all_units,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    # Collect adjacent similarities across all pages to compute global percentile threshold
    offset = 0
    page_slices: list[tuple[int, list[str], np.ndarray, list[float]]] = []
    all_adj_sims: list[float] = []

    for page_num, units in page_units_map:
        k = len(units)
        embs = unit_embeddings[offset : offset + k]
        offset += k
        sims: list[float] = []
        for i in range(k - 1):
            sim = float(np.dot(embs[i], embs[i + 1]))
            sims.append(sim)
            all_adj_sims.append(sim)
        page_slices.append((page_num, units, embs, sims))

    if all_adj_sims:
        raw_thresh = float(np.percentile(all_adj_sims, percentile_breakpoint))
        threshold = float(np.clip(raw_thresh, 0.25, 0.48))
    else:
        threshold = 0.35

    chunks: list[ChunkRecord] = []
    chunk_counter = 1

    for page_num, units, _embs, sims in page_slices:
        cur_units: list[str] = [units[0]]
        cur_len = len(units[0])

        for i in range(len(units) - 1):
            next_unit = units[i + 1]
            sim = sims[i]
            would_exceed = (cur_len + 1 + len(next_unit)) > max_chunk_chars
            semantic_drop = (sim < threshold) and (cur_len >= min_chunk_chars)

            if would_exceed or semantic_drop:
                chunk_text = "\n".join(cur_units).strip()
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"chunk_{chunk_counter:04d}",
                        page_num=page_num,
                        source=source_name,
                        text=chunk_text,
                        sentence_count=len(cur_units),
                    )
                )
                chunk_counter += 1
                cur_units = [next_unit]
                cur_len = len(next_unit)
            else:
                cur_units.append(next_unit)
                cur_len += 1 + len(next_unit)

        if cur_units:
            chunk_text = "\n".join(cur_units).strip()
            # Merge trailing tiny fragment into previous chunk if on the same page
            if (
                len(chunk_text) < 120
                and chunks
                and chunks[-1].page_num == page_num
                and (chunks[-1].char_count + len(chunk_text) <= max_chunk_chars + 150)
            ):
                chunks[-1].text = f"{chunks[-1].text}\n{chunk_text}"
                chunks[-1].sentence_count += len(cur_units)
            else:
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"chunk_{chunk_counter:04d}",
                        page_num=page_num,
                        source=source_name,
                        text=chunk_text,
                        sentence_count=len(cur_units),
                    )
                )
                chunk_counter += 1

    return chunks, threshold


def embed_chunks(chunks: list[ChunkRecord], sbert_model: SentenceTransformer) -> np.ndarray:
    texts = [c.text for c in chunks]
    matrix = sbert_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    for chunk, vec in zip(chunks, matrix):
        chunk.embedding = vec.astype(float).tolist()
    return matrix


# ---------------------------------------------------------------------------
# Step 5: Vector Store (ChromaDB)
# ---------------------------------------------------------------------------

def build_chroma_store(
    chunks: list[ChunkRecord],
    persist_dir: Path,
    collection_name: str = "rag_image_to_text",
    fresh_start: bool = True,
) -> chromadb.Collection:
    if fresh_start and persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    if fresh_start:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 200
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=[c.embedding for c in batch],
            metadatas=[
                {
                    "page": c.page_num,
                    "source": c.source,
                    "sentences": c.sentence_count,
                    "chars": c.char_count,
                }
                for c in batch
            ],
        )

    return collection


# ---------------------------------------------------------------------------
# Step 6: Retrieval (BM25 + Dense Search + Reciprocal Rank Fusion, Top K = 3)
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|\+\+")


def tokenize_for_bm25(text: str) -> list[str]:
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[ChunkRecord],
        collection: chromadb.Collection,
        sbert_model: SentenceTransformer,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.collection = collection
        self.sbert = sbert_model
        self.rrf_k = rrf_k

        self.tokenized_corpus = [tokenize_for_bm25(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.corpus_vocab: set[str] = set()
        for toks in self.tokenized_corpus:
            self.corpus_vocab.update(toks)
            for tok in toks:
                if "-" in tok:
                    self.corpus_vocab.update(tok.split("-"))

    def retrieve_naive_dense(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Pipeline A: Plain Top-K Dense vector search from ChromaDB."""
        q_emb = self.sbert.encode([question], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, len(self.chunks)),
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        results: list[RetrievedChunk] = []
        for idx, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            sim = float(1.0 - dist)
            results.append(
                RetrievedChunk(
                    rank=idx,
                    chunk_id=cid,
                    page_num=int(meta["page"]),
                    text=doc,
                    dense_rank=idx,
                    dense_sim=sim,
                    bm25_rank=None,
                    bm25_score=0.0,
                    rrf_score=1.0 / (self.rrf_k + idx),
                )
            )
        return results

    def retrieve_hybrid_rrf(self, question: str, top_k: int = 3, candidate_pool: int = 25) -> list[RetrievedChunk]:
        """Pipeline B: BM25 keyword + ChromaDB dense search merged via Reciprocal Rank Fusion (RRF)."""
        pool_n = min(max(candidate_pool, top_k * 5), len(self.chunks))

        # 1. Dense search from ChromaDB vector store
        q_emb = self.sbert.encode([question], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        dense_res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=pool_n,
            include=["documents", "metadatas", "distances"],
        )
        dense_rank_map: dict[str, int] = {}
        dense_sim_map: dict[str, float] = {}
        for rank_idx, (cid, dist) in enumerate(
            zip(dense_res["ids"][0], dense_res["distances"][0]), start=1
        ):
            dense_rank_map[cid] = rank_idx
            dense_sim_map[cid] = float(1.0 - dist)

        # 2. BM25 sparse keyword search
        q_tokens = tokenize_for_bm25(question)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        ranked_bm25_indices = np.argsort(bm25_scores)[::-1][:pool_n]

        bm25_rank_map: dict[str, int] = {}
        bm25_score_map: dict[str, float] = {}
        for rank_idx, c_idx in enumerate(ranked_bm25_indices, start=1):
            score = float(bm25_scores[c_idx])
            if score <= 0.0:
                break
            cid = self.chunks[int(c_idx)].chunk_id
            bm25_rank_map[cid] = rank_idx
            bm25_score_map[cid] = score

        # 3. Reciprocal Rank Fusion: RRF(d) = 1/(k + r_dense) + 1/(k + r_bm25)
        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        fused: list[tuple[float, float, str]] = []
        for cid in candidate_ids:
            rrf = 0.0
            if cid in dense_rank_map:
                rrf += 1.0 / (self.rrf_k + dense_rank_map[cid])
            if cid in bm25_rank_map:
                rrf += 1.0 / (self.rrf_k + bm25_rank_map[cid])
            # Tie-break by dense cosine similarity
            sim = dense_sim_map.get(cid, 0.0)
            fused.append((rrf, sim, cid))

        fused.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_items = fused[:top_k]

        # Ensure dense similarity is computed for any BM25-only top winner
        results: list[RetrievedChunk] = []
        q_vec = np.array(q_emb, dtype=float)
        for out_rank, (rrf_val, _sim, cid) in enumerate(top_items, start=1):
            chunk = self.chunk_by_id[cid]
            sim = dense_sim_map.get(cid)
            if sim is None:
                sim = float(np.dot(q_vec, np.array(chunk.embedding, dtype=float)))
            results.append(
                RetrievedChunk(
                    rank=out_rank,
                    chunk_id=cid,
                    page_num=chunk.page_num,
                    text=chunk.text,
                    dense_rank=dense_rank_map.get(cid),
                    dense_sim=sim,
                    bm25_rank=bm25_rank_map.get(cid),
                    bm25_score=bm25_score_map.get(cid, 0.0),
                    rrf_score=rrf_val,
                )
            )
        return results


# ---------------------------------------------------------------------------
# Step 7: Answer Generation (Context-Only + Page Citation + Refusal)
# ---------------------------------------------------------------------------

def _extract_named_entities(question: str) -> list[str]:
    """
    Detect non-sentence-initial capitalized proper nouns / named algorithms
    (e.g. 'Dinic', 'Greenfield', 'Transformer', 'Red-Black', 'Dijkstra', 'Kruskal').
    """
    sentences = re.split(r"[.?!]+\s+", question.strip())
    entities: list[str] = []
    for sent in sentences:
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-']*", sent)
        for idx, raw_word in enumerate(words):
            clean = re.sub(r"'s$", "", raw_word)
            if len(clean) < 4:
                continue
            if idx == 0 and "-" not in clean:
                continue
            if clean[0].isupper():
                low = clean.lower()
                if low not in STOPWORDS and low not in COMMON_CAPITALIZED_WORDS:
                    # If hyphenated (e.g. "Union-Find" vs "Red-Black"), require all parts or full token
                    parts = [pt for pt in low.split("-") if len(pt) >= 3 and pt not in COMMON_CAPITALIZED_WORDS]
                    if parts:
                        entities.extend(parts)
    return entities


def _compute_term_coverage(question: str, chunks: list[RetrievedChunk]) -> float:
    q_tokens = tokenize_for_bm25(question)
    if not q_tokens:
        return 0.0
    combined = " ".join(c.text.lower() for c in chunks)
    combined_tokens = set(tokenize_for_bm25(combined))

    matched = 0
    for qt in q_tokens:
        if qt in combined_tokens or qt in combined:
            matched += 1
        elif len(qt) >= 5 and any(ct.startswith(qt[:5]) or qt.startswith(ct[:5]) for ct in combined_tokens if len(ct) >= 5):
            matched += 1
    return matched / len(q_tokens)


def _select_best_passage(
    question: str,
    chunks: list[RetrievedChunk],
    sbert_model: SentenceTransformer,
) -> tuple[str, int]:
    """
    Select the most relevant context-only passage strictly from the Top-3 chunks
    and return (passage_text, cited_page_num).
    """
    q_emb = sbert_model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
    q_tokens = set(tokenize_for_bm25(question))

    candidates: list[tuple[str, int, int]] = []  # (passage, page_num, chunk_rank)
    for ch in chunks:
        # Full chunk is always a candidate if reasonably concise
        if len(ch.text) <= 580:
            candidates.append((ch.text.strip(), ch.page_num, ch.rank))
        # Also build 3-4 sentence sliding windows within the single chunk
        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(ch.text) if s.strip()]
        if len(sents) > 2:
            for i in range(len(sents)):
                window = " ".join(sents[i : i + 4]).strip()
                if len(window) >= 140:
                    candidates.append((window[:580], ch.page_num, ch.rank))
        elif len(ch.text) > 580:
            candidates.append((ch.text[:580].strip(), ch.page_num, ch.rank))

    cand_texts = [c[0] for c in candidates]
    cand_embs = sbert_model.encode(cand_texts, normalize_embeddings=True, show_progress_bar=False)

    best_idx = 0
    best_score = -1.0
    for idx, ((text, _pg, ch_rank), emb) in enumerate(zip(candidates, cand_embs)):
        sim = float(np.dot(q_emb, emb))
        c_tokens = set(tokenize_for_bm25(text))
        overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        rank_bonus = 0.08 if ch_rank == 1 else (0.04 if ch_rank == 2 else 0.0)
        score = 0.56 * sim + 0.36 * overlap + rank_bonus
        if score > best_score:
            best_score = score
            best_idx = idx

    chosen_text, chosen_page, _ = candidates[best_idx]
    # Clean single-line whitespace for neat answer output while preserving exact words
    compact = re.sub(r"\s+", " ", chosen_text).strip()
    return compact, chosen_page


def generate_answer_hybrid(
    question: str,
    retrieved: list[RetrievedChunk],
    retriever: HybridRetriever,
    sbert_model: SentenceTransformer,
    llm_backend: LLMBackend,
) -> AnswerResult:
    """
    Step 7 (Required Pipeline):
      - Refuses if the question is not supported by the retrieved context
      - Answers strictly from retrieved Top-3 chunks
      - Cites the source PDF page number [Page X]
    """
    if not retrieved:
        return AnswerResult(
            question=question,
            answer=REFUSAL_MESSAGE,
            refused=True,
            cited_pages=[],
            retrieved=[],
            confidence_sim=0.0,
            term_coverage=0.0,
        )

    max_sim = max(c.dense_sim for c in retrieved)
    coverage = _compute_term_coverage(question, retrieved)
    combined_lower = " ".join(c.text.lower() for c in retrieved)

    # 1. Named proper-noun / specific algorithm grounding check
    named_entities = _extract_named_entities(question)
    missing_entity = any(ent not in combined_lower for ent in named_entities)

    # 2. Out-of-vocabulary domain term check
    q_tokens = tokenize_for_bm25(question)
    unknown_domain_terms = [
        t for t in q_tokens
        if len(t) >= 5
        and t not in retriever.corpus_vocab
        and not any(v.startswith(t[:5]) for v in retriever.corpus_vocab if len(v) >= 5)
    ]

    should_refuse = (
        missing_entity
        or max_sim < 0.35
        or coverage < 0.30
        or (len(unknown_domain_terms) >= 3 and coverage < 0.38)
        or (max_sim < 0.44 and coverage < 0.40)
    )

    if should_refuse:
        return AnswerResult(
            question=question,
            answer=REFUSAL_MESSAGE,
            refused=True,
            cited_pages=[],
            retrieved=retrieved,
            confidence_sim=max_sim,
            term_coverage=coverage,
        )

    # Try configured LLM first; otherwise use deterministic context-only best passage
    llm_text = llm_backend.generate_from_context(question, retrieved)
    if llm_text is not None:
        if "REFUSAL:" in llm_text or "cannot answer" in llm_text.lower():
            return AnswerResult(
                question=question,
                answer=REFUSAL_MESSAGE,
                refused=True,
                cited_pages=[],
                retrieved=retrieved,
                confidence_sim=max_sim,
                term_coverage=coverage,
            )
        cited = [int(m) for m in re.findall(r"\[Page\s+(\d+)\]", llm_text)]
        if not cited:
            cited = [retrieved[0].page_num]
            llm_text = f"{llm_text} [Page {cited[0]}]"
        return AnswerResult(
            question=question,
            answer=llm_text,
            refused=False,
            cited_pages=cited,
            retrieved=retrieved,
            confidence_sim=max_sim,
            term_coverage=coverage,
        )

    passage, cited_page = _select_best_passage(question, retrieved, sbert_model)
    formatted_answer = f"{passage} [Page {cited_page}]"
    return AnswerResult(
        question=question,
        answer=formatted_answer,
        refused=False,
        cited_pages=[cited_page],
        retrieved=retrieved,
        confidence_sim=max_sim,
        term_coverage=coverage,
    )


def generate_answer_naive(
    question: str,
    retrieved: list[RetrievedChunk],
    llm_backend: LLMBackend,
) -> AnswerResult:
    """
    Pipeline A (Naive RAG baseline):
      - Plain top-3 dense search
      - Simple dense similarity cutoff (0.30) without BM25/RRF or hybrid lexical verification
      - Returns top-1 dense chunk with page citation
    """
    if not retrieved:
        return AnswerResult(question, REFUSAL_MESSAGE, True, [], [], 0.0, 0.0)

    top_sim = retrieved[0].dense_sim
    coverage = _compute_term_coverage(question, retrieved)
    if top_sim < 0.30:
        return AnswerResult(question, REFUSAL_MESSAGE, True, [], retrieved, top_sim, coverage)

    llm_text = llm_backend.generate_from_context(question, retrieved)
    if llm_text is not None:
        if "REFUSAL:" in llm_text or "cannot answer" in llm_text.lower():
            return AnswerResult(question, REFUSAL_MESSAGE, True, [], retrieved, top_sim, coverage)
        cited = [int(m) for m in re.findall(r"\[Page\s+(\d+)\]", llm_text)] or [retrieved[0].page_num]
        if "[Page" not in llm_text:
            llm_text = f"{llm_text} [Page {cited[0]}]"
        return AnswerResult(question, llm_text, False, cited, retrieved, top_sim, coverage)

    top_chunk = retrieved[0]
    compact = re.sub(r"\s+", " ", top_chunk.text).strip()
    if len(compact) > 520:
        compact = compact[:520].rsplit(" ", 1)[0]
    return AnswerResult(
        question=question,
        answer=f"{compact} [Page {top_chunk.page_num}]",
        refused=False,
        cited_pages=[top_chunk.page_num],
        retrieved=retrieved,
        confidence_sim=top_sim,
        term_coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Step 8: Evaluation (Golden Test Set -> Hit Rate @ 3, MRR, Answer Correctness,
#         Faithfulness, Refusal Rate) + results.csv export
# ---------------------------------------------------------------------------

@dataclass
class EvalRow:
    pipeline: str
    question_id: str
    question: str
    should_refuse: bool
    expected_pages: list[int]
    retrieved_pages: list[int]
    refused: bool
    hit_at_3: float
    reciprocal_rank: float
    answer_correctness: float
    faithfulness: float
    refusal_correct: float
    answer: str


@dataclass
class PipelineMetrics:
    name: str
    hit_rate_at_3: float
    mrr_at_3: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float


def _score_answer_correctness(
    answer: str,
    refused: bool,
    reference_answer: str,
    key_terms: list[str],
    sbert_model: SentenceTransformer,
) -> float:
    if refused:
        return 0.0
    clean_ans = re.sub(r"\[Page\s+\d+\]", "", answer).strip()
    embs = sbert_model.encode([clean_ans, reference_answer], normalize_embeddings=True, show_progress_bar=False)
    sem_sim = max(0.0, float(np.dot(embs[0], embs[1])))

    if key_terms:
        ans_low = clean_ans.lower()
        hits = sum(1 for kt in key_terms if kt.lower() in ans_low)
        term_recall = hits / len(key_terms)
        return float(0.55 * sem_sim + 0.45 * term_recall)
    return sem_sim


def _score_faithfulness(
    answer: str,
    refused: bool,
    should_refuse: bool,
    cited_pages: list[int],
    retrieved: list[RetrievedChunk],
) -> float:
    if refused:
        return 1.0
    # Answering an out-of-document question that has no support in the corpus is unfaithful
    if should_refuse:
        return 0.0
    clean_ans = re.sub(r"\[Page\s+\d+\]", "", answer).strip()
    ans_tokens = tokenize_for_bm25(clean_ans)
    if not ans_tokens:
        return 0.0
    ctx_text = " ".join(c.text.lower() for c in retrieved)
    ctx_tokens = set(tokenize_for_bm25(ctx_text))
    grounded_tokens = sum(1 for t in ans_tokens if t in ctx_tokens or t in ctx_text)
    lexical_grounding = grounded_tokens / len(ans_tokens)

    retrieved_pages = {c.page_num for c in retrieved}
    citation_valid = 1.0 if (cited_pages and all(p in retrieved_pages for p in cited_pages)) else 0.5
    return float(0.85 * lexical_grounding + 0.15 * citation_valid)


def evaluate_both_pipelines(
    golden_csv: Path,
    results_csv: Path,
    retriever: HybridRetriever,
    sbert_model: SentenceTransformer,
    llm_backend: LLMBackend,
) -> tuple[PipelineMetrics, PipelineMetrics, list[EvalRow]]:
    with open(golden_csv, "r", encoding="utf-8") as f:
        golden_rows = list(csv.DictReader(f))

    all_eval_rows: list[EvalRow] = []
    summaries: list[PipelineMetrics] = []

    for pipe_label, is_hybrid in [
        ("A. Naive RAG Baseline (Top-3 Dense)", False),
        ("B. Required Pipeline (Hybrid BM25+Dense+RRF)", True),
    ]:
        pipe_rows: list[EvalRow] = []
        for row in golden_rows:
            qid = row["question_id"].strip()
            question = row["question"].strip()
            should_refuse = row["should_refuse"].strip().lower() == "true"
            expected_pages = [
                int(x) for x in row["expected_pages"].split(";") if x.strip().isdigit()
            ]
            reference_answer = row["reference_answer"].strip()
            key_terms = [k.strip() for k in row.get("key_terms", "").split(";") if k.strip()]

            if is_hybrid:
                retrieved = retriever.retrieve_hybrid_rrf(question, top_k=3)
                ans_res = generate_answer_hybrid(question, retrieved, retriever, sbert_model, llm_backend)
            else:
                retrieved = retriever.retrieve_naive_dense(question, top_k=3)
                ans_res = generate_answer_naive(question, retrieved, llm_backend)

            retrieved_pages = [c.page_num for c in retrieved]

            if should_refuse:
                hit = 0.0
                rr = 0.0
                correctness = 1.0 if ans_res.refused else 0.0
                refusal_ok = 1.0 if ans_res.refused else 0.0
            else:
                first_match_rank: int | None = None
                for idx, ch in enumerate(retrieved, start=1):
                    page_ok = ch.page_num in expected_pages
                    terms_ok = bool(key_terms) and (
                        sum(1 for kt in key_terms if kt.lower() in ch.text.lower())
                        >= max(2, int(0.75 * len(key_terms)))
                    )
                    if page_ok or terms_ok:
                        first_match_rank = idx
                        break
                hit = 1.0 if first_match_rank is not None else 0.0
                rr = (1.0 / first_match_rank) if first_match_rank is not None else 0.0
                correctness = _score_answer_correctness(
                    ans_res.answer, ans_res.refused, reference_answer, key_terms, sbert_model
                )
                refusal_ok = 0.0 if ans_res.refused else 1.0

            faith = _score_faithfulness(
                ans_res.answer, ans_res.refused, should_refuse, ans_res.cited_pages, retrieved
            )

            ev = EvalRow(
                pipeline=pipe_label,
                question_id=qid,
                question=question,
                should_refuse=should_refuse,
                expected_pages=expected_pages,
                retrieved_pages=retrieved_pages,
                refused=ans_res.refused,
                hit_at_3=hit,
                reciprocal_rank=rr,
                answer_correctness=correctness,
                faithfulness=faith,
                refusal_correct=refusal_ok,
                answer=ans_res.answer,
            )
            pipe_rows.append(ev)
            all_eval_rows.append(ev)

        answerable = [r for r in pipe_rows if not r.should_refuse]
        unanswerable = [r for r in pipe_rows if r.should_refuse]

        hit_rate = float(np.mean([r.hit_at_3 for r in answerable])) if answerable else 0.0
        mrr = float(np.mean([r.reciprocal_rank for r in answerable])) if answerable else 0.0
        ans_corr = float(np.mean([r.answer_correctness for r in answerable])) if answerable else 0.0
        faith_avg = float(np.mean([r.faithfulness for r in pipe_rows])) if pipe_rows else 0.0
        refusal_rate = float(np.mean([1.0 if r.refused else 0.0 for r in unanswerable])) if unanswerable else 0.0

        summaries.append(
            PipelineMetrics(
                name=pipe_label,
                hit_rate_at_3=hit_rate,
                mrr_at_3=mrr,
                answer_correctness=ans_corr,
                faithfulness=faith_avg,
                refusal_rate=refusal_rate,
            )
        )

    # Save detailed results.csv
    with open(results_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pipeline",
            "question_id",
            "question",
            "should_refuse",
            "expected_pages",
            "retrieved_top3_pages",
            "refused",
            "hit_at_3",
            "reciprocal_rank",
            "answer_correctness",
            "faithfulness",
            "generated_answer",
        ])
        for r in all_eval_rows:
            writer.writerow([
                r.pipeline,
                r.question_id,
                r.question,
                r.should_refuse,
                ";".join(map(str, r.expected_pages)),
                ";".join(map(str, r.retrieved_pages)),
                r.refused,
                f"{r.hit_at_3:.4f}",
                f"{r.reciprocal_rank:.4f}",
                f"{r.answer_correctness:.4f}",
                f"{r.faithfulness:.4f}",
                r.answer,
            ])

    return summaries[0], summaries[1], all_eval_rows
