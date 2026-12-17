"""Shared fixtures. Heavy models are created once per test session."""
from __future__ import annotations

import pytest

from tests.helpers import FakeSDK

from solution.config import Settings
from solution.retrieval import Embedder, HybridRetriever, Reranker, build_index


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    s = Settings()
    s.index_dir = str(tmp_path_factory.mktemp("index"))      # tests never touch storage/indexes
    s.llm_enabled = "false"                                 # tests never call a paid API
    s.llm_tpm_limit = 0                                     # no throttle unless a test asks for it
    return s


@pytest.fixture(scope="session")
def embedder(settings):
    return Embedder(settings.embedding_model)


@pytest.fixture(scope="session")
def reranker(settings):
    return Reranker(settings.rerank_model)


@pytest.fixture(scope="session")
def knowledge_index(settings, embedder):
    return build_index(settings, embedder)


@pytest.fixture(scope="session")
def retriever(knowledge_index, embedder, reranker, settings):
    return HybridRetriever(knowledge_index, embedder, reranker, settings)


@pytest.fixture(scope="session")
def assistant(settings, knowledge_index, embedder, reranker):
    """Deterministic pipeline (no LLM) sharing the session's models and index."""
    from solution.pipeline.predictor import TicketAssistant

    return TicketAssistant(settings, index=knowledge_index, embedder=embedder, reranker=reranker, warm_up=False)


@pytest.fixture()
def make_llm_assistant(settings, knowledge_index, embedder, reranker):
    import dataclasses

    from solution.pipeline.llm_client import LLMClient
    from solution.pipeline.predictor import TicketAssistant

    def _make(script, **overrides):
        s = dataclasses.replace(settings, llm_enabled="true", llm_api_key="test-key", llm_price_in_per_1m=1.0,
                                llm_price_out_per_1m=2.0, **overrides)
        sdk = FakeSDK(script)
        a = TicketAssistant(s, index=knowledge_index, embedder=embedder, reranker=reranker,
                            llm_client=LLMClient(s, client=sdk), warm_up=False)
        return a, sdk

    return _make
