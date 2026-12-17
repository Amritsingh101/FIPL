"""Build, persist and load the knowledge-base index (FAISS + BM25 + metadata).

Files written to INDEX_DIR (default storage/indexes):
  meta.json        sources (ids, kinds, modules), source file hashes, model name, build settings
  embeddings.npy   normalised document embeddings (float32)
  faiss.index      FAISS inner-product index over those embeddings
  bm25_tokens.json tokenised corpus used to rebuild BM25 without re-tokenising

Running `index` twice on the same data gives the same files, because everything is deterministic.
Developer-only text is never written to the index: only `Source.dense_text` and `answer_text`
(both free of developer sentences) are embedded or tokenised.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from ..config import DEFAULT_MODULES_DIR, DEFAULT_TICKETS, Settings, resolve
from ..ingestion.loader import Source, load_knowledge_base
from ..utils.text import tokenize
from .bm25 import BM25Index, source_tokens
from .embeddings import Embedder

log = logging.getLogger(__name__)
INDEX_VERSION = 4


class IndexStaleError(RuntimeError):
    """The saved index does not match the knowledge base files or the configured model."""


@dataclass
class KnowledgeIndex:
    sources: list[Source]
    embeddings: np.ndarray
    faiss_index: "faiss.Index"
    bm25: BM25Index
    hashes: dict
    embedding_model: str

    def __post_init__(self):
        self.by_id = {s.id: s for s in self.sources}
        self.position = {s.id: i for i, s in enumerate(self.sources)}
        self.ticket_ids = {s.id for s in self.sources if s.source_type == "ticket"}
        self.note_ids = {s.parent_id for s in self.sources if s.source_type == "module_note"}

    def valid_citation_ids(self) -> set[str]:
        return self.ticket_ids | self.note_ids

    def vector_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.sources))
        if k <= 0:
            return []
        scores, ids = self.faiss_index.search(query_vec.reshape(1, -1), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def _paths(index_dir: Path) -> dict[str, Path]:
    return {name: index_dir / name for name in ("meta.json", "embeddings.npy", "faiss.index", "bm25_tokens.json")}


def _resolve_kb_paths(tickets_path: str | Path, modules_dir: str | Path | None) -> tuple[Path, Path]:
    tickets = resolve(tickets_path)
    mdir = resolve(modules_dir) if modules_dir else resolve(tickets.parent.parent / "modules")
    if not mdir.is_dir():
        mdir = resolve(DEFAULT_MODULES_DIR)
    return tickets, mdir


def build_index(settings: Settings, embedder: Embedder, tickets_path: str | Path = DEFAULT_TICKETS,
                modules_dir: str | Path | None = None, save: bool = True) -> KnowledgeIndex:
    tickets, mdir = _resolve_kb_paths(tickets_path, modules_dir)
    sources, hashes = load_knowledge_base(tickets, mdir)
    vectors = embedder.encode_documents([s.dense_text for s in sources])
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    corpus = [source_tokens(s) for s in sources]
    bm25 = BM25Index.from_sources(sources)
    index = KnowledgeIndex(sources, vectors, faiss_index, bm25, hashes, embedder.model_name)
    if save:
        out = settings.index_path
        out.mkdir(parents=True, exist_ok=True)
        p = _paths(out)
        meta = {
            "version": INDEX_VERSION,
            "embedding_model": embedder.model_name,
            "tickets_path": str(tickets),
            "modules_dir": str(mdir),
            "hashes": hashes,
            "sources": [s.to_meta() for s in sources],
        }
        p["meta.json"].write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
        np.save(p["embeddings.npy"], vectors)
        faiss.write_index(faiss_index, str(p["faiss.index"]))
        p["bm25_tokens.json"].write_text(json.dumps(corpus), encoding="utf-8")
    return index


def load_index(settings: Settings, tickets_path: str | Path | None = None,
               modules_dir: str | Path | None = None) -> KnowledgeIndex:
    """Load the saved index. Raises IndexStaleError (or FileNotFoundError) if it cannot be trusted."""
    p = _paths(settings.index_path)
    if not all(path.exists() for path in p.values()):
        raise FileNotFoundError(f"No index found in {settings.index_path}. Run: python -m solution index")
    meta = json.loads(p["meta.json"].read_text(encoding="utf-8"))
    if meta.get("version") != INDEX_VERSION:
        raise IndexStaleError("index format changed; rebuild with `python -m solution index`")
    if meta.get("embedding_model") != settings.embedding_model:
        raise IndexStaleError("embedding model changed; rebuild the index")
    tickets, mdir = _resolve_kb_paths(tickets_path or meta["tickets_path"], modules_dir or meta["modules_dir"])
    sources, hashes = load_knowledge_base(tickets, mdir)
    if hashes != meta["hashes"] or [s.id for s in sources] != [m["id"] for m in meta["sources"]]:
        raise IndexStaleError("knowledge base files changed since the index was built")
    vectors = np.load(p["embeddings.npy"])
    faiss_index = faiss.read_index(str(p["faiss.index"]))
    corpus = json.loads(p["bm25_tokens.json"].read_text(encoding="utf-8"))
    symptoms = [set(tokenize(s.symptom_text + " " + " ".join(s.error_codes))) for s in sources]
    bm25 = BM25Index(corpus, symptoms)
    return KnowledgeIndex(sources, vectors, faiss_index, bm25, hashes, meta["embedding_model"])
