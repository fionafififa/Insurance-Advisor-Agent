"""Inventory the databases and source PDFs used by a RAG evaluation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import ProxyHandler, build_opener

import asyncpg
from pydantic import ValidationError
from pymilvus import MilvusClient

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

if TYPE_CHECKING:
    from app.core.config import DatabaseSettings

COLLECTION_NAME = "insurance_collection"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


async def inspect_postgres(cfg: DatabaseSettings) -> tuple[dict, dict[str, int]]:
    connection = await asyncpg.connect(
        host=cfg.host,
        port=cfg.port,
        database=cfg.name,
        user=cfg.user,
        password=cfg.password,
        timeout=5,
        server_settings={"default_transaction_read_only": "on", "statement_timeout": "7000"},
    )
    try:
        async with connection.transaction(readonly=True, isolation="repeatable_read"):
            products = await connection.fetch("""
                SELECT p.id, p.name, p.category, p.clause_name,
                       COUNT(c.id) AS parent_chunks,
                       MIN(char_length(c.content)) AS min_parent_chars,
                       MAX(char_length(c.content)) AS max_parent_chars,
                       COUNT(c.id) FILTER (WHERE p.clause_name <> c.clause_name) AS clause_name_mismatches
                FROM products p LEFT JOIN parent_chunks c ON c.product_id = p.id
                GROUP BY p.id, p.name, p.category, p.clause_name ORDER BY p.id
            """)
            parent_rows = await connection.fetch("SELECT id, product_id FROM parent_chunks ORDER BY id")
            parent_stats = await connection.fetchrow("""
                SELECT md5(string_agg(md5(concat_ws(chr(31), id, product_id, clause_name,
                                section_path::text, content)), '' ORDER BY id)) AS fingerprint,
                       percentile_cont(0.95) WITHIN GROUP (ORDER BY char_length(content)) AS p95_chars
                FROM parent_chunks
            """)
            schema = await connection.fetch("""
                SELECT table_name, column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND (table_name LIKE '%rag%' OR table_name LIKE '%clause%'
                       OR table_name LIKE '%knowledge%' OR table_name LIKE '%chunk%')
                ORDER BY table_name, ordinal_position
            """)
            product_ids = {row["id"] for row in products}
            parents = {str(row["id"]): row["product_id"] for row in parent_rows}
            return {
                "server_version": await connection.fetchval("SHOW server_version"),
                "products": [dict(row) for row in products],
                "parent_chunks_total": len(parents),
                "parent_snapshot_md5": parent_stats["fingerprint"],
                "parent_p95_chars": parent_stats["p95_chars"],
                "parents_missing_product": sum(product_id not in product_ids for product_id in parents.values()),
                "rag_table_columns": [dict(row) for row in schema],
            }, parents
    finally:
        await connection.close()


def inspect_milvus(milvus_uri: str, parents: dict[str, int] | None) -> dict:
    client = MilvusClient(uri=milvus_uri, timeout=8)
    try:
        collections = client.list_collections(timeout=8)
        result = {
            "server_version": client.get_server_version(timeout=8),
            "collection_present": COLLECTION_NAME in collections,
        }
        if not result["collection_present"]:
            return result

        description = client.describe_collection(collection_name=COLLECTION_NAME, timeout=8)
        result.update({
            "collection": COLLECTION_NAME,
            "description_fields": [field["name"] for field in description["fields"]],
            "collection_stats": client.get_collection_stats(collection_name=COLLECTION_NAME, timeout=8),
            "indexes": client.list_indexes(collection_name=COLLECTION_NAME, timeout=8),
        })
        children_per_product: dict[int, int] = {}
        child_parent_ids: set[str] = set()
        orphan_rows = 0
        product_mismatches = 0
        iterator = client.query_iterator(
            collection_name=COLLECTION_NAME,
            output_fields=["parent_id", "product_id"],
            batch_size=500,
            consistency_level="Strong",
            timeout=10,
        )
        try:
            while rows := iterator.next():
                for row in rows:
                    product_id = int(row["product_id"])
                    parent_id = str(row["parent_id"])
                    children_per_product[product_id] = children_per_product.get(product_id, 0) + 1
                    child_parent_ids.add(parent_id)
                    if parents is not None:
                        linked_product_id = parents.get(parent_id)
                        orphan_rows += linked_product_id is None
                        product_mismatches += linked_product_id is not None and linked_product_id != product_id
        finally:
            iterator.close()
        result.update({
            "visible_children": sum(children_per_product.values()),
            "children_per_product": dict(sorted(children_per_product.items())),
            "distinct_parent_ids": len(child_parent_ids),
            "children_missing_parent": orphan_rows if parents is not None else None,
            "children_parent_product_mismatches": product_mismatches if parents is not None else None,
            "parents_without_visible_children": len(parents.keys() - child_parent_ids) if parents is not None else None,
        })
        return result
    finally:
        client.close()


def inspect_ollama() -> dict:
    opener = build_opener(ProxyHandler({}))
    with opener.open("http://127.0.0.1:11434/api/tags", timeout=5) as response:
        models = json.load(response)["models"]
    embedding_model = next((model for model in models if model["name"] == EMBEDDING_MODEL), None)
    return {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_model_present": embedding_model is not None,
        "embedding_digest": embedding_model["digest"] if embedding_model else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the inventory JSON to this file")
    args = parser.parse_args()
    try:
        from app.core.config import settings
    except ValidationError:
        raise SystemExit("The application configuration could not be validated.") from None

    result = {}
    parents = None
    try:
        result["postgres"], parents = asyncio.run(inspect_postgres(settings.db))
    except Exception as exc:
        result["postgres_error_type"] = type(exc).__name__
    try:
        result["milvus"] = inspect_milvus(settings.rag.milvus_url, parents)
    except Exception as exc:
        result["milvus_error_type"] = type(exc).__name__
        result["milvus_error_code"] = getattr(exc, "code", None)
    try:
        result["ollama"] = inspect_ollama()
    except Exception as exc:
        result["ollama_error_type"] = type(exc).__name__
    result["source_pdfs"] = {
        pdf.name: hashlib.sha256(pdf.read_bytes()).hexdigest()
        for pdf in sorted((APP_ROOT / "data" / "raw" / "kb").glob("*.pdf"))
    }
    inventory_json = json.dumps(result, ensure_ascii=args.output is None, indent=2, default=str)
    if args.output is None:
        print(inventory_json)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(inventory_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
