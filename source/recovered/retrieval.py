"""In-memory ETL, passage search and comparison of ranked retrieval results."""
from collections import Counter
from dataclasses import dataclass
from math import sqrt
from statistics import fmean
import re


@dataclass(frozen=True)
class TextChunk:
    text: str
    message_id: str
    source_channel: str
    chunk_index: int
    timestamp: str
    metadata: dict


@dataclass(frozen=True)
class Hit:
    item: str
    score: float
    passage: str = ""


def embedding_input(title, body):
    """Reproduce the archived title preference and text budget."""
    headline = (title or "").strip()
    detail = (body or "").strip()
    if len(detail) < 500 and len(headline) >= 20:
        return headline[:20000]
    combined = (headline + "\n" + detail).strip()
    return combined[:20000] if len(combined) >= 10 else None


def counts(text):
    return Counter(re.findall(r"\w+", text.casefold()))


def cosine(left, right):
    norm = sqrt(sum(x*x for x in left.values()) * sum(y*y for y in right.values()))
    return sum(v * right.get(k, 0) for k, v in left.items()) / norm if norm else 0.0


class PassageIndex:
    """Use token counts by default. An injected encoder must return a sparse vector."""

    def __init__(self, size=64, overlap=12, encode=counts):
        if not 0 <= overlap < size:
            raise ValueError("Overlap must be smaller than the chunk size")
        self.chunk_size = size
        self.chunk_overlap = overlap
        self.encode = encode
        self.rows = {}

    def load(self, records):
        """Validate a batch before replacing any existing item."""
        pending = {}
        for record in records:
            key = record["id"]
            text = record["text"].strip()
            if not key or not text or key in pending:
                raise ValueError("Expected a unique ID and nonempty text")
            chunks = self._chunk_text(text, key, record["desk"], record.get("timestamp", ""))
            pending[key] = [(chunk, self.encode(chunk.text)) for chunk in chunks]
        self.rows.update(pending)

    def search(self, query, k=5, desk=None, threshold=0.0):
        if k < 1:
            raise ValueError("k must be positive")
        terms = self.encode(query)
        hits = []
        for key, entries in self.rows.items():
            candidates = [(cosine(terms, vector), chunk) for chunk, vector in entries
                          if desk is None or desk == chunk.source_channel]
            if candidates:
                score, best = max(candidates, key=lambda pair: pair[0])
                if score > 0 and score >= threshold:
                    hits.append(Hit(key, score, best.text))
        return sorted(hits, key=lambda hit: (-hit.score, hit.item))[:k]

    def _chunk_text(self, text: str, message_id: str, source_channel: str, timestamp: str) -> list[TextChunk]:
        """Chunk text into smaller pieces for embedding"""
        if not text.strip():
            return []
        words = text.split()
        chunks = []
        chunk_index = 0
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            if chunk_text.strip():
                chunk = TextChunk(text=chunk_text, message_id=message_id, source_channel=source_channel, chunk_index=chunk_index, timestamp=timestamp, metadata={'word_count': len(chunk_words), 'start_word': i, 'end_word': min(i + self.chunk_size, len(words))})
                chunks.append(chunk)
                chunk_index += 1
        return chunks


def compare_rankings(left, right, k, required=0.8):
    """Compare unique result IDs, their ordering and scores at the same cutoff."""
    if k < 1 or not 0 <= required <= 1:
        raise ValueError("Invalid evaluation settings")
    a, b = ({hit.item: hit.score for hit in hits[:k]} for hits in (left, right))
    shared = a.keys() & b.keys()
    union = a.keys() | b.keys()
    return dict(overlap=len(shared), jaccard=len(shared) / len(union) if union else 1.0,
                same_lead=bool(shared) and next(iter(a)) == next(iter(b)),
                drift=fmean(abs(a[i] - b[i]) for i in shared) if shared else None,
                passed=bool(shared) and len(shared) / k >= required)


def evaluate(queries, baseline, candidate, k=3):
    """Compare two local encoders against the same queries and retrieval depth."""
    rows = [compare_rankings(baseline.search(q, k), candidate.search(q, k), k) for q in queries]
    if not rows:
        raise ValueError("No evaluation queries")
    return {"queries": rows, **{field: fmean(r[field] for r in rows)
                               for field in ("jaccard", "same_lead", "passed")}}
