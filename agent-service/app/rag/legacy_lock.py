"""Serialize legacy index writes and legacy restoration for one product."""

from hashlib import sha256

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession


class LegacyClauseOperationBusy(RuntimeError):
    """Another writer is using the product's legacy index."""


async def acquire_legacy_clause_lock(session: AsyncSession, product_id: int) -> None:
    digest = sha256(f"clause-legacy:{product_id}".encode()).digest()
    lock_id = int.from_bytes(digest[:8], byteorder="big", signed=True)
    if not await session.scalar(select(func.pg_try_advisory_xact_lock(lock_id))):
        raise LegacyClauseOperationBusy(f"Product {product_id} already has a legacy clause write in progress.")
