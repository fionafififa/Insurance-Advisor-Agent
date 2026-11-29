from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import delete, select
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import defer
from app.rag.models import ParentChunk


class ParentChunkRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def ensure_legacy_write_schema(self) -> None:
        try:
            await self.session.execute(select(ParentChunk.version_id).limit(0))
        except ProgrammingError as exc:
            if getattr(exc.orig, "sqlstate", None) != "42703":
                raise
            raise RuntimeError("Run 'alembic upgrade head' before rebuilding legacy clauses.") from exc

    async def delete_legacy_by_product(self, product_id: int) -> None:
        await self.session.execute(
            delete(ParentChunk).where(
                ParentChunk.product_id == product_id,
                ParentChunk.version_id.is_(None),
            )
        )

    def add_all(self, parent_chunks: list[ParentChunk]):
        self.session.add_all(parent_chunks)

    async def query_by_ids(self, ids: list[str]):
        # Legacy vectors resolve parent IDs while the database upgrade is staged.
        result = await self.session.scalars(
            select(ParentChunk)
            .options(defer(ParentChunk.version_id, raiseload=True))
            .where(ParentChunk.id.in_(ids))
        )
        return result.all()
