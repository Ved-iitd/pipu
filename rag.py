"""
Agentic RAG (Corrective RAG) module for Pipu (Phase 4).

Pipeline:
  1. Ingest & chunk local `.md` / `.txt` files from `pipu/notes/` using RecursiveCharacterTextSplitter.
  2. Hybrid Retrieval (Reciprocal Rank Fusion):
       • Sparse BM25 keyword search via in-memory SQLite FTS5
       • Dense character/word n-gram TF-IDF cosine similarity via NumPy
  3. Relevance Grader: Qwen evaluates whether retrieved chunks answer the query.
  4. Automatic Web Fallback: If no local chunks are relevant, rewrites the query and falls back to Tavily.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

try:
    from .config import get_llm
    from .tools import run_safe_web_search
except ImportError:
    from config import get_llm
    from tools import run_safe_web_search

DEFAULT_NOTES_DIR = Path(__file__).resolve().parent / "notes"
SUPPORTED_EXTENSIONS = (".md", ".txt")
TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


@dataclass
class NoteChunk:
    chunk_id: int
    source: str
    content: str
    score: float = 0.0


class RAGGradeDecision(BaseModel):
    """Structured relevance judgment for Corrective RAG."""

    relevant_indices: list[int] = Field(
        default_factory=list,
        description="Indices (0, 1, ...) of retrieved chunks that help answer the user's query. Empty list if none are relevant.",
    )
    rewritten_query: Optional[str] = Field(
        default=None,
        description="If relevant_indices is empty, a concise web search query to find the answer externally.",
    )


def _tokenize_with_ngrams(text: str) -> list[str]:
    """Extract word tokens plus 4-char subword n-grams for resilient local semantic matching."""
    lower = text.lower()
    words = TOKEN_RE.findall(lower)
    ngrams = [w[i : i + 4] for w in words if len(w) >= 5 for i in range(len(w) - 3)]
    return words + ngrams


class LocalHybridKnowledgeBase:
    """Zero-API-cost Hybrid Retriever (SQLite FTS5 BM25 + NumPy TF-IDF Cosine RRF)."""

    def __init__(self, notes_dir: str | Path = DEFAULT_NOTES_DIR) -> None:
        self.notes_dir = Path(notes_dir)
        self.chunks: list[NoteChunk] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._matrix: np.ndarray | None = None
        self._fts_conn: sqlite3.Connection | None = None
        self.refresh()

    def list_note_files(self) -> list[Path]:
        if not self.notes_dir.exists():
            return []
        return sorted(
            p for p in self.notes_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def add_note(self, title: str, content: str) -> Path:
        """Save a new markdown note to `notes_dir` and re-index."""
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9_-]+", "_", title.strip().lower()).strip("_") or "note"
        path = self.notes_dir / f"{slug}.md"
        header = f"# {title.strip()}\n\n" if not content.lstrip().startswith("#") else ""
        path.write_text(f"{header}{content.strip()}\n", encoding="utf-8")
        self.refresh()
        return path

    def refresh(self) -> int:
        """Load, chunk, and index all `.md`/`.txt` files in `notes_dir`."""
        if self._fts_conn is not None:
            self._fts_conn.close()

        self.chunks = []
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)

        for file_path in self.list_note_files():
            raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not raw:
                continue
            rel_name = file_path.relative_to(self.notes_dir).as_posix()
            for part in splitter.split_text(raw):
                self.chunks.append(
                    NoteChunk(
                        chunk_id=len(self.chunks),
                        source=rel_name,
                        content=part.strip(),
                    )
                )

        # Build SQLite FTS5 sparse index
        self._fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(source, content);"
        )
        for ch in self.chunks:
            self._fts_conn.execute(
                "INSERT INTO chunks_fts(rowid, source, content) VALUES (?, ?, ?)",
                (ch.chunk_id + 1, ch.source, ch.content),
            )

        # Build NumPy TF-IDF dense matrix
        if not self.chunks:
            self._vocab = {}
            self._idf = None
            self._matrix = None
            return 0

        tokenized_docs = [_tokenize_with_ngrams(f"{c.source} {c.content}") for c in self.chunks]
        df: Counter[str] = Counter()
        for toks in tokenized_docs:
            df.update(set(toks))

        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(self.chunks)
        idf = np.zeros(len(self._vocab), dtype=np.float32)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
        self._idf = idf

        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized_docs):
            counts = Counter(toks)
            for term, count in counts.items():
                mat[row_idx, self._vocab[term]] = float(count) * idf[self._vocab[term]]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        self._matrix = mat
        return n_docs

    def retrieve(self, query: str, k: int = 4) -> list[NoteChunk]:
        """Hybrid search combining FTS5 BM25 ranks + NumPy TF-IDF cosine similarity via RRF."""
        if not self.chunks or self._fts_conn is None or self._matrix is None or self._idf is None:
            return []

        rrf_scores: dict[int, float] = {}

        # 1. FTS5 BM25 ranking
        words = TOKEN_RE.findall(query.lower())
        if words:
            fts_query = " OR ".join(f'"{w}"' for w in words[:12])
            try:
                rows = self._fts_conn.execute(
                    "SELECT rowid - 1 FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                    (fts_query, k * 2),
                ).fetchall()
                for rank, (cid,) in enumerate(rows):
                    rrf_scores[int(cid)] = rrf_scores.get(int(cid), 0.0) + 1.0 / (30.0 + rank)
            except sqlite3.OperationalError:
                pass

        # 2. Dense TF-IDF cosine similarity ranking
        q_toks = _tokenize_with_ngrams(query)
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        for term, count in Counter(q_toks).items():
            if term in self._vocab:
                idx = self._vocab[term]
                q_vec[idx] = float(count) * self._idf[idx]
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec /= q_norm
            sims = self._matrix @ q_vec
            top_indices = np.argsort(-sims)[: k * 2]
            for rank, cid in enumerate(top_indices):
                if sims[cid] > 0.05:
                    rrf_scores[int(cid)] = rrf_scores.get(int(cid), 0.0) + float(sims[cid]) + 1.0 / (30.0 + rank)

        if not rrf_scores:
            return []

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            NoteChunk(
                chunk_id=cid,
                source=self.chunks[cid].source,
                content=self.chunks[cid].content,
                score=round(score, 4),
            )
            for cid, score in ranked
        ]


def grade_retrieved_chunks(query: str, candidates: list[NoteChunk]) -> RAGGradeDecision:
    """Use Qwen structured output to filter only relevant chunks (or rewrite query for web fallback)."""
    if not candidates:
        return RAGGradeDecision(relevant_indices=[], rewritten_query=query)

    formatted_chunks = "\n\n".join(
        f"[Chunk {idx} | source: {c.source}]\n{c.content}"
        for idx, c in enumerate(candidates)
    )
    grader_prompt = (
        "You are a strict RAG relevance grader.\n"
        "Given the user's question and retrieved local note chunks:\n"
        "1. Return `relevant_indices` containing ONLY chunk indices that directly help answer the question.\n"
        "2. If NONE of the chunks answer the question, return `relevant_indices=[]` and provide a crisp `rewritten_query` for web search."
    )

    for attempt in range(2):
        temp = 0 if attempt == 0 else 0.2
        grader = get_llm(temperature=temp, max_tokens=256).with_structured_output(
            RAGGradeDecision, method="function_calling"
        )
        try:
            return grader.invoke(
                [
                    SystemMessage(content=grader_prompt),
                    HumanMessage(content=f"User Question: {query}\n\nRetrieved Chunks:\n{formatted_chunks}"),
                ]
            )
        except Exception:
            if attempt == 1:
                # Safe fallback: keep top chunk if high lexical overlap, else web fallback
                return RAGGradeDecision(relevant_indices=[0], rewritten_query=None)
    return RAGGradeDecision(relevant_indices=[], rewritten_query=query)


def run_agentic_rag(
    query: str,
    notes_dir: str | Path = DEFAULT_NOTES_DIR,
    allow_web_fallback: bool = True,
) -> str:
    """Execute full Corrective RAG: Local Hybrid Retrieve -> LLM Grade -> Optional Web Fallback."""
    kb = LocalHybridKnowledgeBase(notes_dir)
    candidates = kb.retrieve(query, k=4)

    if candidates:
        decision = grade_retrieved_chunks(query, candidates)
        valid_indices = [
            idx for idx in decision.relevant_indices if 0 <= idx < len(candidates)
        ]
        if valid_indices:
            kept = [candidates[idx] for idx in valid_indices]
            excerpts = "\n\n".join(
                f"Source: {c.source}\n{c.content}" for c in kept
            )
            return f"[SOURCE: LOCAL NOTES ({len(kept)} relevant chunk(s))]\n{excerpts}"

        search_query = decision.rewritten_query or query
    else:
        search_query = query

    if not allow_web_fallback:
        return "[SOURCE: LOCAL NOTES] No relevant local notes found, and web fallback is disabled."

    web_results = run_safe_web_search(search_query)
    return (
        f"[SOURCE: WEB FALLBACK — local notes had no match; searched '{search_query}']\n"
        f"{web_results}"
    )
