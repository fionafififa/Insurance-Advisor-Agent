"""Read back an archived candidate, save evidence, and mark a passing build ready."""

import argparse
import asyncio
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError
from pymilvus import MilvusClient

from app.core.config import settings
from app.infra.clause_artifacts import create_artifact_store
from app.infra.database import AsyncSessionFactory, engine
from app.rag.versioned_build import CandidateBuildError, create_clause_embeddings
from app.rag.versioned_verify import CandidateVerificationError, ClauseVerificationFixture, verify_candidate


async def run(args: argparse.Namespace, report: dict) -> None:
    raw = args.cases.read_bytes()
    fixture = ClauseVerificationFixture.model_validate_json(raw)
    report["fixture_sha256"] = sha256(raw).hexdigest()
    report["stage"] = "connections"
    store = create_artifact_store(args.minio_bucket)
    try:
        with closing(store.client), closing(
            MilvusClient(uri=settings.rag.milvus_url, db_name=args.milvus_database, timeout=10),
        ) as index:
            await verify_candidate(
                AsyncSessionFactory, store, index, create_clause_embeddings(),
                product_id=args.product_id, version_id=args.version_id, fixture=fixture, report=report,
            )
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", required=True, type=int)
    parser.add_argument("--version-id", required=True, type=UUID)
    parser.add_argument("--milvus-database", required=True)
    parser.add_argument("--minio-bucket", required=True)
    parser.add_argument("--cases", required=True, type=Path, help="Product-specific acceptance case fixture.")
    parser.add_argument("--output", required=True, type=Path, help="JSON report written for passing and failed runs.")
    args = parser.parse_args()
    if args.product_id <= 0:
        parser.error("--product-id must be positive")

    report = {
        "schema_version": 1,
        "product_id": args.product_id,
        "version_id": str(args.version_id),
        "milvus_database": args.milvus_database,
        "minio_bucket": args.minio_bucket,
        "passed": False,
        "stage": "fixture",
    }
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.resolve() == args.cases.resolve():
            parser.error("--output must differ from --cases")
        asyncio.run(run(args, report))
        report["passed"] = True
    except (CandidateVerificationError, CandidateBuildError) as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    except ValidationError as exc:
        report["error"] = {
            "type": type(exc).__name__,
            "fields": [".".join(map(str, item["loc"])) for item in exc.errors(include_input=False)],
        }
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__}

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outcome = "Verified" if report["passed"] else "Verification failed"
    print(f"{outcome} {args.version_id}. Report {args.output}")
    if not report["passed"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
