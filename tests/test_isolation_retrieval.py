"""Tests for Intern 5 authorization and retrieval."""
from app.retrieval.citations import (
    CitationAuthorizationError,
    CitationResolver,
    stable_evidence_id,
)
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.retrieval.authorization import (
    AuthorizationError,
    AuthorizedContext,
    AuthorizationScope,
)
from app.retrieval.search import (
    EvidenceStatus,
    HYBRID_SEARCH_SQL,
    MANIFEST_SQL,
    RetrievalHit,
    RetrievalRequest,
    RetrievalService,
    Subquestion,
)


MODEL_ID = UUID(
    "11111111-1111-1111-1111-111111111111"
)


class FakeRepository:
    """Fake authorization and retrieval repository."""

    def __init__(
        self,
        *,
        authorized_ids=(),
        search_results=None,
    ):
        self.authorized_ids = frozenset(
            authorized_ids
        )

        self.search_results = (
            search_results
            if search_results is not None
            else [()]
        )

        self.search_calls = []
        self.manifest_calls = []

    async def find_authorized_manifest_ids(
        self,
        context: AuthorizedContext,
    ):
        self.manifest_calls.append(context)

        return self.authorized_ids

    async def hybrid_search(
        self,
        **kwargs,
    ):
        self.search_calls.append(kwargs)

        result_index = min(
            len(self.search_calls) - 1,
            len(self.search_results) - 1,
        )

        return self.search_results[result_index]


class FakeEmbedder:
    """Fake deterministic query embedder."""

    model_id = MODEL_ID

    def __init__(self):
        self.calls = []

    async def embed_query(
        self,
        text: str,
    ):
        self.calls.append(text)

        return [0.1, 0.2, 0.3]


class FakeReformulator:
    """Fake bounded query reformulator."""

    def __init__(self):
        self.calls = []

    async def reformulate(
        self,
        *,
        original: str,
        previous_query: str,
        attempt: int,
    ):
        self.calls.append(attempt)

        return f"{original} reformulated-{attempt}"


def make_context(
    *manifest_ids,
) -> AuthorizedContext:
    return AuthorizedContext(
        active_user_id=uuid4(),
        active_session_id=uuid4(),
        authorized_manifest_user_file_ids=tuple(
            manifest_ids
        ),
    )


def make_request(
    context: AuthorizedContext,
    *,
    minimum_score: float = 0.25,
) -> RetrievalRequest:
    return RetrievalRequest(
        request_id=uuid4(),
        context=context,
        subquestions=(
            Subquestion(
                task_id="task-1",
                subquestion_id="sq-1",
                text="What is the reported value?",
            ),
        ),
        minimum_score=minimum_score,
    )


def make_hit(
    context: AuthorizedContext,
    *,
    score: float = 0.80,
    conflict_key: str | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        evidence_id=uuid4(),
        task_id="task-1",
        subquestion_id="sq-1",
        user_file_id=(
            context
            .authorized_manifest_user_file_ids[0]
        ),
        document_id=uuid4(),
        source_unit_id=uuid4(),
        chunk_id=uuid4(),
        embedding_model_id=MODEL_ID,
        content=(
            "The reported reservoir pressure "
            "was 3000 psi."
        ),
        citation_locator={
            "page": 4,
        },
        keyword_score=0.60,
        vector_score=0.90,
        hybrid_score=score,
        conflict_key=conflict_key,
    )


@pytest.mark.asyncio
async def test_I5_U01_unauthorized_file_is_rejected():
    unauthorized_file_id = uuid4()
    context = make_context(
        unauthorized_file_id
    )

    repository = FakeRepository(
        authorized_ids=(),
    )

    scope = AuthorizationScope(repository)

    with pytest.raises(AuthorizationError):
        await scope.validate(context)


@pytest.mark.asyncio
async def test_I5_U03_authorized_manifest_is_accepted():
    authorized_file_id = uuid4()
    context = make_context(
        authorized_file_id
    )

    repository = FakeRepository(
        authorized_ids=(authorized_file_id,),
    )

    scope = AuthorizationScope(repository)

    result = await scope.validate(context)

    assert result == frozenset(
        [authorized_file_id]
    )


def test_duplicate_manifest_ids_are_rejected():
    file_id = uuid4()

    with pytest.raises(ValidationError):
        make_context(
            file_id,
            file_id,
        )


def test_authorized_context_is_immutable():
    context = make_context(
        uuid4()
    )

    with pytest.raises(ValidationError):
        context.active_user_id = uuid4()


@pytest.mark.asyncio
async def test_authorization_fails_before_search():
    unauthorized_file_id = uuid4()
    context = make_context(
        unauthorized_file_id
    )

    repository = FakeRepository(
        authorized_ids=(),
    )

    embedder = FakeEmbedder()
    reformulator = FakeReformulator()

    service = RetrievalService(
        authorization_scope=(
            AuthorizationScope(repository)
        ),
        repository=repository,
        embedder=embedder,
        reformulator=reformulator,
    )

    with pytest.raises(AuthorizationError):
        await service.retrieve(
            make_request(context)
        )

    assert repository.search_calls == []
    assert embedder.calls == []
    assert reformulator.calls == []


@pytest.mark.asyncio
async def test_strong_hit_returns_sufficient():
    authorized_file_id = uuid4()
    context = make_context(
        authorized_file_id
    )

    evidence = make_hit(
        context,
        score=0.80,
    )

    repository = FakeRepository(
        authorized_ids=(authorized_file_id,),
        search_results=[
            (evidence,),
        ],
    )

    embedder = FakeEmbedder()
    reformulator = FakeReformulator()

    service = RetrievalService(
        authorization_scope=(
            AuthorizationScope(repository)
        ),
        repository=repository,
        embedder=embedder,
        reformulator=reformulator,
    )

    results = await service.retrieve(
        make_request(context)
    )

    result = results[0]

    assert result.status == (
        EvidenceStatus.SUFFICIENT
    )

    assert result.hits == (evidence,)
    assert result.retrieval_attempts == 1
    assert len(repository.search_calls) == 1
    assert len(embedder.calls) == 1
    assert reformulator.calls == []


@pytest.mark.asyncio
async def test_I5_U04_reformulation_is_limited_to_two():
    authorized_file_id = uuid4()
    context = make_context(
        authorized_file_id
    )

    repository = FakeRepository(
        authorized_ids=(authorized_file_id,),
        search_results=[
            (),
            (),
            (),
        ],
    )

    embedder = FakeEmbedder()
    reformulator = FakeReformulator()

    service = RetrievalService(
        authorization_scope=(
            AuthorizationScope(repository)
        ),
        repository=repository,
        embedder=embedder,
        reformulator=reformulator,
    )

    results = await service.retrieve(
        make_request(context)
    )

    result = results[0]

    assert result.status == (
        EvidenceStatus.MISSING
    )

    assert result.retrieval_attempts == 3
    assert len(repository.search_calls) == 3
    assert len(embedder.calls) == 3

    assert reformulator.calls == [
        1,
        2,
    ]

    for search_call in (
        repository.search_calls
    ):
        assert search_call["context"] == context


@pytest.mark.asyncio
async def test_I5_U05_conflicting_evidence_is_preserved():
    authorized_file_id = uuid4()
    context = make_context(
        authorized_file_id
    )

    first = make_hit(
        context,
        score=0.80,
        conflict_key="reservoir-pressure",
    )

    second = make_hit(
        context,
        score=0.75,
        conflict_key="reservoir-pressure",
    )

    repository = FakeRepository(
        authorized_ids=(authorized_file_id,),
        search_results=[
            (first, second),
        ],
    )

    service = RetrievalService(
        authorization_scope=(
            AuthorizationScope(repository)
        ),
        repository=repository,
        embedder=FakeEmbedder(),
        reformulator=FakeReformulator(),
    )

    results = await service.retrieve(
        make_request(context)
    )

    result = results[0]

    assert result.status == (
        EvidenceStatus.CONFLICT
    )

    assert set(
        result.conflicting_evidence_ids
    ) == {
        first.evidence_id,
        second.evidence_id,
    }


def test_search_sql_authorizes_before_scoring():
    normalized = " ".join(
        HYBRID_SEARCH_SQL.lower().split()
    )

    assert (
        "authorized_chunks as materialized"
        in normalized
    )

    assert (
        "from session_manifest_entries"
        in normalized
    )

    assert "join user_files as uf" in normalized
    assert "uf.status = 'ready'" in normalized

    authorization_position = normalized.index(
        "authorized_chunks as materialized"
    )

    scoring_position = normalized.index(
        "scored as"
    )

    assert (
        authorization_position
        < scoring_position
    )


def test_manifest_sql_uses_private_user_file_ids():
    normalized = " ".join(
        MANIFEST_SQL.lower().split()
    )

    assert "sme.user_file_id" in normalized

    assert (
        "uf.user_file_id = sme.user_file_id"
        in normalized
    )
class FakeCitationRepository:
    """Fake database repository for citation checks."""

    def __init__(
        self,
        authorized_evidence_ids,
    ):
        self.authorized_evidence_ids = frozenset(
            authorized_evidence_ids
        )

        self.calls = []

    async def reauthorize_evidence(
        self,
        *,
        context,
        evidence_ids,
    ):
        self.calls.append(
            {
                "context": context,
                "evidence_ids": tuple(
                    evidence_ids
                ),
            }
        )

        return self.authorized_evidence_ids


def test_stable_evidence_id_is_deterministic():
    document_id = uuid4()
    source_unit_id = uuid4()
    chunk_id = uuid4()

    first = stable_evidence_id(
        document_id=document_id,
        source_unit_id=source_unit_id,
        chunk_id=chunk_id,
        embedding_model_id=MODEL_ID,
    )

    second = stable_evidence_id(
        document_id=document_id,
        source_unit_id=source_unit_id,
        chunk_id=chunk_id,
        embedding_model_id=MODEL_ID,
    )

    assert first == second


def test_evidence_id_changes_for_different_chunk():
    document_id = uuid4()
    source_unit_id = uuid4()

    first = stable_evidence_id(
        document_id=document_id,
        source_unit_id=source_unit_id,
        chunk_id=uuid4(),
        embedding_model_id=MODEL_ID,
    )

    second = stable_evidence_id(
        document_id=document_id,
        source_unit_id=source_unit_id,
        chunk_id=uuid4(),
        embedding_model_id=MODEL_ID,
    )

    assert first != second


@pytest.mark.asyncio
async def test_I5_INT01_authorized_citation_resolves():
    user_file_id = uuid4()
    context = make_context(
        user_file_id
    )

    hit = make_hit(
        context,
        score=0.80,
    )

    repository = FakeCitationRepository(
        [hit.evidence_id]
    )

    resolver = CitationResolver(
        repository
    )

    citations = await resolver.resolve(
        context=context,
        hits=(hit,),
    )

    assert len(citations) == 1

    citation = citations[0]

    assert (
        citation.evidence_id
        == hit.evidence_id
    )

    assert (
        citation.user_file_id
        == hit.user_file_id
    )

    assert (
        citation.locator
        == hit.citation_locator
    )

    assert len(repository.calls) == 1


@pytest.mark.asyncio
async def test_unauthorized_citation_is_rejected():
    user_file_id = uuid4()
    context = make_context(
        user_file_id
    )

    hit = make_hit(
        context,
        score=0.80,
    )

    repository = FakeCitationRepository(
        []
    )

    resolver = CitationResolver(
        repository
    )

    with pytest.raises(
        CitationAuthorizationError
    ):
        await resolver.resolve(
            context=context,
            hits=(hit,),
        )


@pytest.mark.asyncio
async def test_empty_hits_return_no_citations():
    context = make_context(
        uuid4()
    )

    repository = FakeCitationRepository(
        []
    )

    resolver = CitationResolver(
        repository
    )

    citations = await resolver.resolve(
        context=context,
        hits=(),
    )

    assert citations == ()
    assert repository.calls == []


@pytest.mark.parametrize(
    "locator_text",
    [
        "Section: Financial Summary",
        "Table 1 in Section: Sales Breakdown",
        "Element: /report[1]/section[1]/metric[3]",
    ],
)
@pytest.mark.asyncio
async def test_citation_resolver_preserves_parser_locator_formats(
    locator_text,
):
    user_file_id = uuid4()
    context = make_context(user_file_id)

    locator = {
        "citation": locator_text,
        "metadata": {},
    }

    hit = make_hit(
        context,
        score=0.80,
    ).model_copy(
        update={
            "citation_locator": locator,
        }
    )

    repository = FakeCitationRepository(
        [hit.evidence_id]
    )

    resolver = CitationResolver(repository)

    citations = await resolver.resolve(
        context=context,
        hits=(hit,),
    )

    assert len(citations) == 1
    assert citations[0].locator == locator
    assert citations[0].locator["citation"] == locator_text