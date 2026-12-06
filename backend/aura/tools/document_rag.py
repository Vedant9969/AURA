"""Lightweight local Document RAG retriever over data/docs/ with graceful empty fallback."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "docs"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "which",
        "with",
    }
)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    chunk_index: int
    text: str


class DocumentMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    chunk_index: int
    score: float
    text: str


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def _chunk_text(source: str, content: str, *, max_words: int = 120) -> list[DocumentChunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[DocumentChunk] = []
    buffer: list[str] = []
    word_count = 0

    for para in paragraphs:
        words = para.split()
        if buffer and word_count + len(words) > max_words:
            chunks.append(
                DocumentChunk(
                    source=source,
                    chunk_index=len(chunks),
                    text="\n\n".join(buffer),
                )
            )
            buffer = [para]
            word_count = len(words)
        else:
            buffer.append(para)
            word_count += len(words)

    if buffer:
        chunks.append(
            DocumentChunk(
                source=source,
                chunk_index=len(chunks),
                text="\n\n".join(buffer),
            )
        )
    return chunks


class DocumentRAGTool:
    """Deterministic lexical/TF-IDF retriever over local markdown and text documents."""

    def __init__(
        self,
        docs_dir: Path | None = None,
        documents: Mapping[str, str] | None = None,
    ) -> None:
        self._docs_dir = docs_dir or DEFAULT_DOCS_DIR
        self._inline_documents = dict(documents) if documents is not None else None

    def load_chunks(self) -> list[DocumentChunk]:
        """Load and chunk documents from in-memory dict or docs_dir."""
        chunks: list[DocumentChunk] = []
        if self._inline_documents is not None:
            for name, text in sorted(self._inline_documents.items()):
                chunks.extend(_chunk_text(name, text))
            return chunks

        if not self._docs_dir.exists() or not self._docs_dir.is_dir():
            return []

        paths = sorted(
            [
                path
                for path in self._docs_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in {".md", ".txt"}
            ]
        )
        for path in paths:
            content = path.read_text(encoding="utf-8")
            rel = path.relative_to(self._docs_dir).as_posix()
            chunks.extend(_chunk_text(rel, content))
        return chunks

    def retrieve(self, query: str, *, top_k: int = 3) -> list[DocumentMatch]:
        """Return top_k matching chunks; returns [] cleanly if the corpus is empty."""
        query_tokens = _tokenize(query)
        if not query_tokens or top_k <= 0:
            return []

        chunks = self.load_chunks()
        if not chunks:
            return []

        doc_tokens = [_tokenize(chunk.text) for chunk in chunks]
        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))

        num_docs = len(chunks)
        idf = {
            term: math.log((num_docs + 1) / (freq + 1)) + 1.0
            for term, freq in doc_freq.items()
        }
        q_counts = Counter(query_tokens)

        scored: list[DocumentMatch] = []
        for chunk, tokens in zip(chunks, doc_tokens):
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            overlap = set(q_counts) & set(tf_counts)
            if not overlap:
                continue

            dot = sum((q_counts[t] * idf.get(t, 1.0)) * (tf_counts[t] * idf.get(t, 1.0)) for t in overlap)
            q_norm = math.sqrt(sum((q_counts[t] * idf.get(t, 1.0)) ** 2 for t in q_counts))
            d_norm = math.sqrt(sum((tf_counts[t] * idf.get(t, 1.0)) ** 2 for t in tf_counts))
            score = dot / (q_norm * d_norm) if q_norm > 0 and d_norm > 0 else 0.0
            if score > 0:
                scored.append(
                    DocumentMatch(
                        source=chunk.source,
                        chunk_index=chunk.chunk_index,
                        score=round(score, 4),
                        text=chunk.text,
                    )
                )

        scored.sort(key=lambda match: (-match.score, match.source, match.chunk_index))
        return scored[:top_k]
