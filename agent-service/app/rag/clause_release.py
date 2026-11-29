"""Inspect and atomically change the active clause version for one product."""

from asyncio import to_thread
from collections.abc import Awaitable, Callable
from contextlib import closing
from typing import Literal
from uuid import UUID

from pymilvus import MilvusClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import LEGACY_CLAUSE_COLLECTION
from app.infra.clause_artifacts import ClauseArtifactStore
from app.modules.product.models import Product
from app.rag.legacy_lock import acquire_legacy_clause_lock
from app.rag.models import ClauseActiveVersion, ClauseReleaseEvent, ClauseVersion, ParentChunk
from app.rag.versioned_verify import check_candidate_archive, check_candidate_inventory


ReleaseAction = Literal["publish", "rollback", "restore_legacy"]


class ClauseReleaseError(RuntimeError):
    """A release command failed its state or target checks."""


class ReleaseRevisionConflict(ClauseReleaseError):
    """The product's release pointer has changed since it was read."""


async def _require_product(session: AsyncSession, product_id: int, *, lock: bool = False) -> None:
    statement = select(Product.id).where(Product.id == product_id)
    if lock:
        statement = statement.with_for_update()
    if await session.scalar(statement) is None:
        raise ClauseReleaseError(f"Unknown product: {product_id}.")


async def _require_ready_version(session: AsyncSession, product_id: int, version_id: UUID) -> ClauseVersion:
    candidate = await session.scalar(select(ClauseVersion).where(
        ClauseVersion.id == version_id, ClauseVersion.product_id == product_id,
    ))
    if candidate is None:
        raise ClauseReleaseError("The requested clause version does not belong to this product.")
    if candidate.status != "ready":
        raise ClauseReleaseError(f"Clause version {version_id} is {candidate.status}; verify it first.")
    return candidate


def _event_data(event: ClauseReleaseEvent) -> dict:
    return {
        "product_id": event.product_id,
        "release_revision": event.release_revision,
        "action": event.action,
        "from_version_id": event.from_version_id,
        "to_version_id": event.to_version_id,
        "operator": event.operator,
        "reason": event.reason,
        "created_at": event.created_at,
    }


async def release_status(sessions: async_sessionmaker[AsyncSession], *, product_id: int) -> dict:
    async with sessions() as session:
        await _require_product(session, product_id)
        pointer = await session.get(ClauseActiveVersion, product_id)
        versions = (await session.scalars(select(ClauseVersion).where(
            ClauseVersion.product_id == product_id,
        ).order_by(ClauseVersion.created_at, ClauseVersion.id))).all()
        return {
            "product_id": product_id,
            "release_revision": pointer.release_revision if pointer else 0,
            "active_version_id": pointer.version_id if pointer else None,
            "versions": [
                {"version_id": version.id, "status": version.status,
                 "created_at": version.created_at, "updated_at": version.updated_at}
                for version in versions
            ],
        }


async def release_history(sessions: async_sessionmaker[AsyncSession], *, product_id: int) -> list[dict]:
    async with sessions() as session:
        await _require_product(session, product_id)
        events = (await session.scalars(select(ClauseReleaseEvent).where(
            ClauseReleaseEvent.product_id == product_id,
        ).order_by(ClauseReleaseEvent.release_revision))).all()
        return [_event_data(event) for event in events]


async def check_versioned_release_target(
    sessions: async_sessionmaker[AsyncSession],
    artifacts: ClauseArtifactStore,
    vectors: MilvusClient,
    *,
    product_id: int,
    version_id: UUID,
) -> None:
    """Recheck the frozen inputs and searchable chunks of a verified version before a release."""
    async with sessions() as session:
        candidate = await _require_ready_version(session, product_id, version_id)
        report = {}
        _, markdown = await check_candidate_archive(artifacts, candidate, report)
        await check_candidate_inventory(session, vectors, candidate, markdown, report)


def _legacy_child_parents(vectors: MilvusClient, product_id: int) -> set[str]:
    with closing(vectors.query_iterator(
        LEGACY_CLAUSE_COLLECTION,
        filter=f"product_id == {product_id}",
        output_fields=["product_id", "parent_id"],
        consistency_level="Strong",
        batch_size=256,
        timeout=30,
    )) as iterator:
        parent_ids = set()
        while batch := iterator.next():
            for child in batch:
                if child.get("product_id") != product_id or not child.get("parent_id"):
                    raise ClauseReleaseError("Legacy vector search returned an invalid parent reference.")
                parent_ids.add(child["parent_id"])
        return parent_ids


async def check_legacy_release_target(
    session: AsyncSession, vectors: MilvusClient, *, product_id: int,
) -> None:
    parents = set(map(str, (await session.scalars(select(ParentChunk.id).where(
        ParentChunk.product_id == product_id, ParentChunk.version_id.is_(None),
    ))).all()))
    children = await to_thread(_legacy_child_parents, vectors, product_id)
    if not parents or parents != children:
        raise ClauseReleaseError("Legacy vector and PostgreSQL parents are absent or inconsistent for this product.")


async def apply_release(
    sessions: async_sessionmaker[AsyncSession],
    *,
    product_id: int,
    action: ReleaseAction,
    expected_revision: int,
    version_id: UUID | None,
    operator: str,
    reason: str,
    verify_legacy: Callable[[AsyncSession], Awaitable[None]] | None = None,
) -> dict:
    """Commit the pointer and audit entry in one transaction after the caller's storage checks."""
    if expected_revision < 0:
        raise ClauseReleaseError("The expected release revision must be nonnegative.")
    if action not in {"publish", "rollback", "restore_legacy"}:
        raise ClauseReleaseError(f"Unknown clause release action: {action}.")
    if (action == "restore_legacy") != (version_id is None):
        raise ClauseReleaseError("Publish and rollback require a version; restore-legacy selects the legacy index.")
    operator, reason = operator.strip(), reason.strip()
    if not operator or not reason:
        raise ClauseReleaseError("A release requires an operator and a reason.")

    async with sessions.begin() as session:
        if action == "restore_legacy":
            # Keep legacy ingestion out until both stores are checked and the pointer commits.
            await acquire_legacy_clause_lock(session, product_id)
            if verify_legacy is not None:
                await verify_legacy(session)
        # The product always exists, even before the first release creates its pointer row.
        await _require_product(session, product_id, lock=True)
        pointer = await session.get(ClauseActiveVersion, product_id)
        revision = pointer.release_revision if pointer else 0
        previous = pointer.version_id if pointer else None
        if revision != expected_revision:
            raise ReleaseRevisionConflict(f"Expected release revision {expected_revision}, but current revision is {revision}.")
        if previous == version_id:
            raise ClauseReleaseError("The requested clause target is already active.")
        if version_id is not None:
            await _require_ready_version(session, product_id, version_id)
        if action == "rollback":
            if previous is None:
                raise ClauseReleaseError("Rollback requires an active version. Use publish to leave legacy retrieval.")
            prior_release = await session.scalar(select(ClauseReleaseEvent.release_revision).where(
                ClauseReleaseEvent.product_id == product_id, ClauseReleaseEvent.to_version_id == version_id,
            ).limit(1))
            if prior_release is None:
                raise ClauseReleaseError("Rollback target has never been released for this product.")

        revision += 1
        if pointer is None:
            pointer = ClauseActiveVersion(product_id=product_id)
            session.add(pointer)
        pointer.version_id = version_id
        pointer.release_revision = revision
        event = ClauseReleaseEvent(
            product_id=product_id, release_revision=revision, action=action,
            from_version_id=previous, to_version_id=version_id, operator=operator, reason=reason,
        )
        session.add(event)
        await session.flush()
        return _event_data(event)
