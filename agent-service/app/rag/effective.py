"""Read the published clause version consistently across one answer."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from time import perf_counter_ns
from uuid import UUID

from langchain_ollama import OllamaEmbeddings
from pymilvus import AsyncMilvusClient
from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.clause_vectors import CLAUSE_VERSION_COLLECTION, clause_version_search_requests
from app.infra.database import AsyncSessionFactory
from app.rag.models import ClauseActiveVersion, ParentChunk
from app.rag.retriever import RetrievalTiming, _measure, create_cross_encoder_ranker
from app.rag.versioned_build import create_clause_embeddings


logger = get_logger(__name__)


class ClauseRetrievalError(RuntimeError):
    """The selected version could not be safely queried."""


@dataclass(frozen=True, slots=True)
class ActiveClauseVersion:
    version_id: UUID | None
    release_revision: int


@dataclass(frozen=True, slots=True)
class _VersionSnapshot:
    versions: dict[int, ActiveClauseVersion] | None
    elapsed_ms: float | None = None


_pinned_versions: ContextVar[_VersionSnapshot | None] = ContextVar("pinned_clause_versions", default=None)
_version_index: AsyncMilvusClient | None = None


async def snapshot_active_clause_versions() -> dict[int, ActiveClauseVersion]:
    async with AsyncSessionFactory() as session:
        rows = await session.execute(select(
            ClauseActiveVersion.product_id,
            ClauseActiveVersion.version_id,
            ClauseActiveVersion.release_revision,
        ))
        return {
            row.product_id: ActiveClauseVersion(row.version_id, row.release_revision)
            for row in rows
        }


async def _load_snapshot() -> _VersionSnapshot:
    if not settings.rag.clause_version_milvus_database:
        return _VersionSnapshot({})

    started = perf_counter_ns()
    try:
        versions = await snapshot_active_clause_versions()
    except Exception as exc:
        # Only clause retrieval abstains. A catalog-only answer can still run.
        logger.warning("读取生效条款版本失败", error_type=type(exc).__name__)
        versions = None
    return _VersionSnapshot(versions, (perf_counter_ns() - started) / 1_000_000)


@asynccontextmanager
async def pin_clause_versions() -> AsyncIterator[None]:
    if _pinned_versions.get() is not None:
        yield
        return

    token = _pinned_versions.set(await _load_snapshot())
    try:
        yield
    finally:
        _pinned_versions.reset(token)


def _effective_index() -> AsyncMilvusClient:
    global _version_index
    if _version_index is None:
        _version_index = AsyncMilvusClient(
            uri=settings.rag.milvus_url,
            db_name=settings.rag.clause_version_milvus_database,
            timeout=10,
        )
    return _version_index


@cache
def _effective_embeddings() -> OllamaEmbeddings:
    return create_clause_embeddings()


async def close_effective_clause_index() -> None:
    global _version_index
    index, _version_index = _version_index, None
    _effective_embeddings.cache_clear()
    if index is not None:
        await index.close()


async def _retrieve_legacy(
    query: str, k: int, product_id: int, *, timing: RetrievalTiming | None,
) -> list[ParentChunk | None]:
    from app.rag.legacy import retriever

    return await retriever.retrieve(query, k, product_id, timing=timing)


async def _retrieve_version(
    query: str, k: int, product_id: int, version_id: UUID, *, timing: RetrievalTiming | None,
) -> list[ParentChunk]:
    with _measure(timing, "milvus_recall_rerank"):
        dense = await _effective_embeddings().aembed_query(query)
        requests = clause_version_search_requests(query, dense, product_id, version_id, fetch_k=max(10, k))
        batches = await _effective_index().hybrid_search(
            CLAUSE_VERSION_COLLECTION,
            requests,
            ranker=create_cross_encoder_ranker(query),
            limit=k,
            output_fields=["product_id", "version_id", "parent_id"],
            consistency_level="Strong",
            timeout=30,
        )
        hits = batches[0] if len(batches) else []
        if not hits:
            raise ClauseRetrievalError("No chunks were returned for the active clause version.")

        ranked_ids = []
        for hit in hits:
            product = hit.entity.get("product_id")
            version = hit.entity.get("version_id")
            parent_id = hit.entity.get("parent_id")
            if product != product_id or version != str(version_id) or not isinstance(parent_id, str):
                raise ClauseRetrievalError("The clause index returned a chunk outside the selected version.")
            try:
                ranked_ids.append(UUID(parent_id))
            except ValueError as exc:
                raise ClauseRetrievalError("The clause index returned an invalid parent ID.") from exc

    parent_ids = list(dict.fromkeys(ranked_ids))
    if timing is not None:
        timing.ranked_child_parent_ids = tuple(map(str, ranked_ids))
        timing.child_count = len(ranked_ids)
        timing.unique_parent_count = len(parent_ids)

    with _measure(timing, "postgres_parent_lookup"):
        async with AsyncSessionFactory() as session:
            parents = await session.scalars(select(ParentChunk).where(
                ParentChunk.product_id == product_id,
                ParentChunk.version_id == version_id,
                ParentChunk.id.in_(parent_ids),
            ))
            by_id = {parent.id: parent for parent in parents}
        if timing is not None:
            timing.parent_count = len(by_id)
        if len(by_id) != len(parent_ids):
            raise ClauseRetrievalError("The selected version has missing parent chunks.")

    return [by_id[parent_id] for parent_id in parent_ids]


async def retrieve_effective(
    query: str, k: int, product_id: int, *, timing: RetrievalTiming | None = None,
) -> list[ParentChunk | None]:
    with _measure(timing, "total"):
        snapshot = _pinned_versions.get() or await _load_snapshot()
        if timing is not None:
            timing.effective_version_ms = snapshot.elapsed_ms
        if snapshot.versions is None:
            if timing is not None:
                timing.error_stage = "effective_version"
            raise ClauseRetrievalError("The active clause version could not be read.")

        active = snapshot.versions.get(product_id)
        if timing is not None:
            timing.version_id = str(active.version_id) if active and active.version_id is not None else None
            timing.release_revision = active.release_revision if active else None
        if active is None or active.version_id is None:
            return await _retrieve_legacy(query, k, product_id, timing=timing)

        return await _retrieve_version(query, k, product_id, active.version_id, timing=timing)
