"""Archive and index a clause candidate. The result is eligible for verification."""

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path
from uuid import UUID

from pymilvus import MilvusClient

from app.core.config import settings
from app.infra.clause_artifacts import create_artifact_store
from app.infra.database import AsyncSessionFactory, engine
from app.rag.versioned_build import CandidateBuildError, build_candidate, create_clause_embeddings


async def run(args: argparse.Namespace) -> dict:
    pdf, markdown = args.pdf.read_bytes(), args.markdown.read_bytes()
    store = create_artifact_store(args.minio_bucket)
    try:
        with closing(store.client), closing(
            MilvusClient(uri=settings.rag.milvus_url, db_name=args.milvus_database, timeout=10),
        ) as index:
            return await build_candidate(
                sessions=AsyncSessionFactory,
                store=store,
                index=index,
                embeddings=create_clause_embeddings(),
                product_id=args.product_id,
                version_id=args.version_id,
                pdf=pdf,
                markdown=markdown,
            )
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", required=True, type=int)
    parser.add_argument("--version-id", required=True, type=UUID, help="Reuse the same UUID for a retry.")
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path, help="Reviewed UTF-8 clause text.")
    parser.add_argument("--milvus-database", required=True)
    parser.add_argument("--minio-bucket", required=True)
    args = parser.parse_args()
    if args.product_id <= 0:
        parser.error("--product-id must be positive")
    try:
        report = asyncio.run(run(args))
    except (CandidateBuildError, OSError, UnicodeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
