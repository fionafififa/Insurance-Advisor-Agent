"""Provision the versioned clause collection in an existing Milvus database."""

import argparse
from contextlib import closing

from pymilvus import MilvusClient

from app.infra.clause_vectors import (
    CLAUSE_VERSION_COLLECTION,
    ClauseCollectionSchemaError,
    ensure_clause_collection,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Existing Milvus database name")
    parser.add_argument("--uri", help="Milvus URI, defaulting to the app configuration")
    args = parser.parse_args()

    uri = args.uri
    if uri is None:
        from app.core.config import settings

        uri = settings.rag.milvus_url

    try:
        with closing(MilvusClient(uri=uri, db_name=args.database, timeout=10)) as client:
            created = ensure_clause_collection(client)
    except ClauseCollectionSchemaError as exc:
        parser.exit(1, f"{args.database}/{CLAUSE_VERSION_COLLECTION}: {exc}\n")

    result = "Created" if created else "Verified"
    print(f"{result} {args.database}/{CLAUSE_VERSION_COLLECTION}")


if __name__ == "__main__":
    main()
