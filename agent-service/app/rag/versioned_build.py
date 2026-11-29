"""Build immutable source artifacts and retryable chunks for a candidate version."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from io import BytesIO
from itertools import batched
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pymilvus import MilvusClient
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.logging import get_logger
from app.infra.clause_artifacts import ClauseArtifactStore
from app.infra.clause_vectors import CLAUSE_VERSION_COLLECTION, ensure_clause_collection
from app.modules.product.models import Product
from app.rag.chunking import split_clause_markdown
from app.rag.models import ClauseVersion, ParentChunk


logger = get_logger(__name__)
_CHILD_BATCH_SIZE = 32
_EMBEDDING_DIMENSIONS = 1024


class CandidateBuildError(RuntimeError):
    """A candidate could not be built with these inputs."""


def create_clause_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model="qwen3-embedding:0.6b", dimensions=_EMBEDDING_DIMENSIONS,
        client_kwargs={"timeout": 60.0},
    )


@asynccontextmanager
async def locked_candidate_session(
    sessions: async_sessionmaker[AsyncSession], version_id: UUID,
) -> AsyncIterator[AsyncSession]:
    # Hold a separate transaction so candidate progress can commit without releasing the lock.
    digest = sha256(b"clause-version:" + version_id.bytes).digest()
    lock_id = int.from_bytes(digest[:8], byteorder="big", signed=True)
    async with sessions.begin() as lock_session:
        if not await lock_session.scalar(select(func.pg_try_advisory_xact_lock(lock_id))):
            raise CandidateBuildError(f"Clause version {version_id} is already being built or verified.")
        async with sessions() as session:
            yield session


async def _write_parent_chunks(session: AsyncSession, parents: list[ParentChunk]) -> None:
    statement = insert(ParentChunk).values([
        {
            "id": parent.id,
            "product_id": parent.product_id,
            "version_id": parent.version_id,
            "clause_name": parent.clause_name,
            "section_path": parent.section_path,
            "content": parent.content,
        }
        for parent in parents
    ])
    scoped_upsert = statement.on_conflict_do_update(
        index_elements=[ParentChunk.id],
        set_={
            "clause_name": statement.excluded.clause_name,
            "section_path": statement.excluded.section_path,
            "content": statement.excluded.content,
        },
        where=(ParentChunk.product_id == statement.excluded.product_id)
        & (ParentChunk.version_id == statement.excluded.version_id),
    ).returning(ParentChunk.id)
    written = (await session.scalars(scoped_upsert)).all()
    if len(written) != len(parents):
        raise CandidateBuildError("A deterministic parent ID is already assigned outside this version.")
    await session.commit()


def write_child_batches(
    index: MilvusClient, embeddings: Embeddings, children: list[Document],
) -> int:
    written = 0
    for batch in batched(children, _CHILD_BATCH_SIZE):
        vectors = embeddings.embed_documents([child.page_content for child in batch])
        if len(vectors) != len(batch) or any(len(vector) != _EMBEDDING_DIMENSIONS for vector in vectors):
            raise CandidateBuildError("Embedding output does not match the clause collection schema.")
        rows = [
            {**child.metadata, "text": child.page_content, "dense": vector}
            for child, vector in zip(batch, vectors, strict=True)
        ]
        result = index.upsert(CLAUSE_VERSION_COLLECTION, data=rows, timeout=60)
        if result.get("upsert_count") != len(rows):
            raise CandidateBuildError("Milvus did not acknowledge the entire child batch.")
        written += len(rows)
    return written


async def build_candidate(
    *,
    sessions: async_sessionmaker[AsyncSession],
    store: ClauseArtifactStore,
    index: MilvusClient,
    embeddings: Embeddings,
    product_id: int,
    version_id: UUID,
    pdf: bytes,
    markdown: bytes,
) -> dict:
    try:
        if not pdf.startswith(b"%PDF-") or not PdfReader(BytesIO(pdf)).pages:
            raise CandidateBuildError("The source PDF must contain at least one page.")
    except PdfReadError as exc:
        raise CandidateBuildError("The source PDF could not be read.") from exc
    markdown_text = markdown.decode("utf-8-sig")
    pdf_hash, markdown_hash = sha256(pdf).hexdigest(), sha256(markdown).hexdigest()
    prefix = f"clauses/{product_id}/{version_id}"
    pdf_key, markdown_key = f"{prefix}/source.pdf", f"{prefix}/source.md"

    async with locked_candidate_session(sessions, version_id) as session:
        version = await session.get(ClauseVersion, version_id)
        resumed = version is not None
        if version is not None and (
            (version.product_id, version.pdf_object_key, version.pdf_sha256) != (product_id, pdf_key, pdf_hash)
            or (version.markdown_object_key, version.markdown_sha256) not in {(None, None), (markdown_key, markdown_hash)}
        ):
            raise CandidateBuildError("This version is bound to a different product or source file hash.")

        clause_name = await session.scalar(select(Product.clause_name).where(Product.id == product_id))
        if clause_name is None:
            raise CandidateBuildError(f"Unknown product: {product_id}.")
        parents, children = split_clause_markdown(markdown_text, product_id, clause_name, version_id=version_id)
        if not parents or not children:
            raise CandidateBuildError("The source Markdown does not contain clause text to index.")

        report = {
            "product_id": product_id,
            "version_id": str(version_id),
            "resumed": resumed,
            "pdf_object_key": pdf_key,
            "pdf_sha256": pdf_hash,
            "markdown_object_key": markdown_key,
            "markdown_sha256": markdown_hash,
            "parent_count": len(parents),
            "child_count": len(children),
        }
        if version is not None and version.status == "ready":
            return {**report, "status": "ready", "children_written": 0}

        if version is None:
            version = ClauseVersion(id=version_id, product_id=product_id, pdf_object_key=pdf_key, pdf_sha256=pdf_hash)
            session.add(version)
        version.markdown_object_key = markdown_key
        version.markdown_sha256 = markdown_hash
        version.status = "building"
        await session.commit()

        try:
            store.put_immutable(pdf_key, pdf, "application/pdf")
            store.put_immutable(markdown_key, markdown, "text/markdown; charset=utf-8")
            await _write_parent_chunks(session, parents)
            ensure_clause_collection(index)
            written = write_child_batches(index, embeddings, children)
        except BaseException:
            try:
                await session.rollback()
                await session.execute(update(ClauseVersion).where(ClauseVersion.id == version_id).values(status="failed"))
                await session.commit()
            except Exception:
                logger.exception("Could not persist candidate failure", version_id=str(version_id))
            raise

        return {**report, "status": "building", "children_written": written}
