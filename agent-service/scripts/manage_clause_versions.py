"""Inspect, publish, roll back, or restore a product's clause version."""

import argparse
import asyncio
import getpass
import json
import os
from contextlib import closing
from uuid import UUID

from pymilvus import MilvusClient

from app.core.config import settings
from app.infra.clause_artifacts import create_artifact_store
from app.infra.database import AsyncSessionFactory, engine
from app.rag.clause_release import (
    ClauseReleaseError,
    apply_release,
    check_legacy_release_target,
    check_versioned_release_target,
    release_history,
    release_status,
)
from app.rag.legacy_lock import LegacyClauseOperationBusy
from app.rag.versioned_verify import CandidateVerificationError


def _local_operator() -> str:
    try:
        return os.getlogin()
    except OSError:
        return getpass.getuser()


async def run(args: argparse.Namespace) -> dict | list[dict]:
    try:
        if args.command == "status":
            return await release_status(AsyncSessionFactory, product_id=args.product_id)
        if args.command == "history":
            return await release_history(AsyncSessionFactory, product_id=args.product_id)

        release = {
            "product_id": args.product_id,
            "expected_revision": args.expected_revision,
            "operator": _local_operator(),
            "reason": args.reason,
        }
        if args.command == "restore-legacy":
            with closing(MilvusClient(uri=settings.rag.milvus_url, timeout=10)) as vectors:
                async def verify_legacy(session):
                    await check_legacy_release_target(session, vectors, product_id=args.product_id)

                return await apply_release(
                    AsyncSessionFactory, **release, action="restore_legacy", version_id=None,
                    verify_legacy=verify_legacy,
                )

        configured_db = settings.rag.clause_version_milvus_database
        if configured_db and configured_db != args.milvus_database:
            raise ClauseReleaseError("--milvus-database must match the configured CLAUSE_VERSION_MILVUS_DATABASE.")
        artifacts = create_artifact_store(args.minio_bucket)
        with closing(artifacts.client), closing(
            MilvusClient(uri=settings.rag.milvus_url, db_name=args.milvus_database, timeout=10),
        ) as vectors:
            await check_versioned_release_target(
                AsyncSessionFactory, artifacts, vectors, product_id=args.product_id, version_id=args.version_id,
            )
        return await apply_release(
            AsyncSessionFactory, **release, action=args.command, version_id=args.version_id,
        )
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "history", "publish", "rollback", "restore-legacy"):
        command = commands.add_parser(name)
        command.add_argument("--product-id", required=True, type=int)
        if name in {"publish", "rollback", "restore-legacy"}:
            command.add_argument("--expected-revision", required=True, type=int)
            command.add_argument("--reason", required=True)
        if name in {"publish", "rollback"}:
            command.add_argument("--version-id", required=True, type=UUID)
            command.add_argument("--milvus-database", required=True)
            command.add_argument("--minio-bucket", required=True)

    args = parser.parse_args()
    if args.product_id <= 0:
        parser.error("--product-id must be positive")
    if hasattr(args, "expected_revision"):
        if args.expected_revision < 0:
            parser.error("--expected-revision must be nonnegative")
        if not args.reason.strip():
            parser.error("--reason must contain text")

    try:
        result = asyncio.run(run(args))
    except (ClauseReleaseError, CandidateVerificationError, LegacyClauseOperationBusy) as exc:
        parser.exit(1, f"{exc}\n")
    except Exception as exc:
        parser.exit(1, f"Clause release failed ({type(exc).__name__}).\n")
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
