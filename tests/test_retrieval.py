"""Retrieval tests use queries derived from the knowledge base itself, never from practice tickets."""
from __future__ import annotations

import json

import numpy as np
import pytest

from solution.config import resolve
from solution.retrieval import BM25Index, build_index, load_index, rrf_fuse
from solution.retrieval.indexer import IndexStaleError


def test_rrf_fusion_merges_duplicates_and_rewards_agreement():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    assert set(fused) == {1, 2, 3, 4}
    assert fused[1] > fused[2] and fused[3] > fused[4]
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_constant_is_configurable():
    assert rrf_fuse([[7]], k=10)[7] == pytest.approx(1 / 11)


def test_embeddings_are_normalised(embedder):
    v = embedder.encode_documents(["stock value run is blocked", "bank upload heading"])
    assert v.shape == (2, embedder.dim)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)


def test_bm25_matches_error_codes_exactly(knowledge_index):
    hits = knowledge_index.bm25.search("INV-VAL-900", 5)
    ids = {knowledge_index.sources[i].id for i, _ in hits}
    assert {"T-10002", "T-10015"} <= ids


def test_faiss_returns_semantically_close_ticket(knowledge_index, embedder):
    q = embedder.encode_queries(["purchase order is stuck because the approver left the company"])[0]
    top = [knowledge_index.sources[i].id for i, _ in knowledge_index.vector_search(q, 5)]
    assert "T-10005" in top


def _ticket_queries(knowledge_index):
    raw = {r["ticket_id"]: r for r in json.loads(resolve("data/tickets/past_tickets.json").read_text(encoding="utf-8"))}
    return raw


def test_every_past_ticket_retrieves_itself_in_top_five(retriever, knowledge_index):
    raw = _ticket_queries(knowledge_index)
    misses = []
    for tid, r in raw.items():
        cands = retriever.search(f"{r['subject']}. {r['description']}")
        if tid not in [c.source.id for c in cands]:
            misses.append(tid)
    assert len(misses) <= 3, f"self-retrieval misses: {misses}"


def test_leave_one_out_finds_a_ticket_with_the_same_error_code(retriever, knowledge_index):
    raw = _ticket_queries(knowledge_index)
    by_code: dict[str, list[str]] = {}
    for tid, r in raw.items():
        for c in r.get("error_codes") or []:
            by_code.setdefault(c, []).append(tid)
    checked, hit = 0, 0
    for code, tids in by_code.items():
        if len(tids) < 2:
            continue
        for tid in tids:
            r = raw[tid]
            cands = retriever.search(f"{r['subject']}. {r['description']}", exclude_ids={tid})
            checked += 1
            hit += any(c.source.id in tids for c in cands)
    assert checked == 4          # INV-VAL-900 and SAL-EINV-401 each appear in two past tickets
    assert hit == checked


def test_note_bullets_retrieve_their_own_module_note(retriever, knowledge_index):
    bullets = [s for s in knowledge_index.sources if s.source_type == "module_note" and ":" in s.symptom_text]
    assert len(bullets) > 20
    ok = 0
    for b in bullets:
        problem = b.symptom_text.split(":", 1)[0]
        cands = retriever.search(problem)
        ok += any(c.source.id == b.id for c in cands)
    assert ok / len(bullets) >= 0.9


def test_candidates_keep_source_metadata_and_scores(retriever):
    cands = retriever.search("stock value run stopped INV-VAL-900")
    assert 0 < len(cands) <= retriever.settings.final_top_k
    top = cands[0]
    assert top.source.source_file and top.source.chunk_id and top.rerank_logit >= cands[-1].rerank_logit
    assert top.source.kind != "note" or top.source.module


def test_final_top_k_is_configurable(retriever):
    assert len(retriever.search("bank upload", top_k=2)) == 2


def test_ticket_retrieval_splits_multi_problem_text(retriever):
    r = retriever.retrieve_ticket("Two things", "Cash book misses cancelled payments. Item is past its use-by date.")
    assert r.segments, "a two-sentence ticket should also be searched sentence by sentence"


def test_index_is_repeatable_and_loadable(settings, embedder, tmp_path):
    s = type(settings)()
    s.index_dir = str(tmp_path / "idx")
    a = build_index(s, embedder)
    first = (tmp_path / "idx" / "meta.json").read_text(encoding="utf-8")
    b = build_index(s, embedder)
    assert first == (tmp_path / "idx" / "meta.json").read_text(encoding="utf-8")
    assert np.allclose(a.embeddings, b.embeddings, atol=1e-5)
    loaded = load_index(s)
    assert [x.id for x in loaded.sources] == [x.id for x in a.sources]
    assert loaded.faiss_index.ntotal == len(a.sources)


def test_stale_index_is_rejected(settings, embedder, tmp_path):
    s = type(settings)()
    s.index_dir = str(tmp_path / "idx")
    build_index(s, embedder)
    meta_path = tmp_path / "idx" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["hashes"]["past_tickets.json"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IndexStaleError):
        load_index(s)


def test_missing_index_is_reported(settings, tmp_path):
    s = type(settings)()
    s.index_dir = str(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        load_index(s)


def test_developer_text_is_not_in_the_search_corpus(knowledge_index):
    for src in knowledge_index.sources:
        for d in src.dev_sentences:
            assert d not in src.dense_text
    assert not any("VAL_LOCK" in " ".join(t) for t in knowledge_index.bm25.corpus_tokens)
    assert isinstance(knowledge_index.bm25, BM25Index)
