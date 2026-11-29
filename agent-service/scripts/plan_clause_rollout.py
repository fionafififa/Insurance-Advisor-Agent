"""Inventory active products, local clause PDFs, and release state without changing the catalog."""

import argparse
import asyncio
import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import asyncpg
from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.database_config import DatabaseSettings


async def _catalog_snapshot(cfg: DatabaseSettings) -> tuple[list, list, list, bool]:
    connection = await asyncpg.connect(
        host=cfg.host, port=cfg.port, database=cfg.name, user=cfg.user, password=cfg.password,
        timeout=5, server_settings={"statement_timeout": "10000"},
    )
    try:
        async with connection.transaction(readonly=True, isolation="repeatable_read"):
            products = await connection.fetch("""
                SELECT id AS product_id, name AS product_name, category, clause_name
                FROM products WHERE status = 'active' ORDER BY id
            """)
            schema_ready = await connection.fetchval("""
                SELECT to_regclass('clause_versions') IS NOT NULL
                   AND to_regclass('clause_active_versions') IS NOT NULL
                   AND to_regclass('clause_release_events') IS NOT NULL
            """)
            if not schema_ready:
                return products, [], [], False
            pointers = await connection.fetch("""
                SELECT a.product_id, a.version_id AS active_version_id, a.release_revision
                FROM clause_active_versions a JOIN products p ON p.id = a.product_id
                WHERE p.status = 'active'
            """)
            candidates = await connection.fetch("""
                SELECT v.product_id, v.id AS version_id, v.status, v.pdf_sha256,
                       v.markdown_sha256, v.created_at, v.updated_at
                FROM clause_versions v JOIN products p ON p.id = v.product_id
                WHERE p.status = 'active' ORDER BY v.product_id, v.created_at, v.id
            """)
            return products, pointers, candidates, True
    finally:
        await connection.close()


def _pdf_details(path: Path) -> dict:
    try:
        data = path.read_bytes()
    except OSError:
        return {"status": "unreadable", "reason": "read_error"}
    try:
        if not data.startswith(b"%PDF-"):
            return {"status": "invalid", "reason": "invalid_pdf_header"}
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted:
            return {"status": "invalid", "reason": "encrypted_pdf"}
        pages = len(pdf.pages)
        if not pages:
            return {"status": "invalid", "reason": "empty_pdf"}
    except (PdfReadError, ValueError, KeyError):
        return {"status": "invalid", "reason": "invalid_pdf"}
    return {"status": "available", "sha256": sha256(data).hexdigest(), "pages": pages}


def _source_for_product(pdf_root: Path, clause_name: str, cache: dict[Path, dict]) -> dict:
    name = Path(clause_name)
    if name.name != clause_name or name.suffix.casefold() != ".pdf":
        return {"path": None, "status": "invalid", "reason": "invalid_catalog_filename"}
    path = pdf_root / name
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError:
        return {"path": str(path), "status": "missing", "reason": "file_not_found"}
    except OSError:
        return {"path": str(path), "status": "unreadable", "reason": "path_error"}
    if not resolved.is_relative_to(pdf_root) or not resolved.is_file():
        return {"path": str(path), "status": "invalid", "reason": "invalid_source_path"}
    if resolved not in cache:
        cache[resolved] = _pdf_details(resolved)
    return {"path": str(path), **cache[resolved]}


def _assemble_plan(products: list, pointers: list, candidates: list, schema_ready: bool, pdf_root: Path) -> dict:
    pointers_by_product = {row["product_id"]: row for row in pointers}
    candidates_by_product = defaultdict(list)
    for row in candidates:
        candidates_by_product[row["product_id"]].append(dict(row))

    sources_by_path: dict[Path, dict] = {}
    grouped_by_sha = defaultdict(list)
    rows = []
    for product in products:
        product_id = product["product_id"]
        pointer = pointers_by_product.get(product_id)
        active = pointer["active_version_id"] if pointer else None
        revision = pointer["release_revision"] if pointer else 0
        versions = candidates_by_product[product_id]
        source = _source_for_product(pdf_root, product["clause_name"], sources_by_path)
        digest = source.get("sha256")
        matching = [item["version_id"] for item in versions
                    if item["status"] == "ready" and item["pdf_sha256"] == digest]
        blockers = []
        if not schema_ready:
            blockers.append("version_schema_unavailable")
        if source["status"] != "available":
            blockers.append(f"source_{source['status']}")
        if blockers:
            rollout_state = "blocked"
        elif active in matching:
            rollout_state = "published_current_source"
        elif matching:
            rollout_state = "ready_to_publish"
        else:
            rollout_state = "needs_build"
        rows.append({
            **product, "source": source, "active_version_id": active, "release_revision": revision,
            "candidates": versions, "ready_version_ids_matching_source": matching,
            "rollout_state": rollout_state, "blockers": blockers,
        })
        if digest:
            grouped_by_sha[digest].append((product_id, source["path"]))

    shared = [
        {"sha256": digest, "product_ids": sorted(product for product, _ in members),
         "paths": sorted({path for _, path in members})}
        for digest, members in grouped_by_sha.items() if len(members) > 1
    ]
    return {
        "summary": {
            "active_products": len(rows),
            "available_sources": sum(row["source"]["status"] == "available" for row in rows),
            "distinct_pdf_hashes": len(grouped_by_sha),
            "versioned_products": sum(row["active_version_id"] is not None for row in rows),
            "published_current_source": sum(row["rollout_state"] == "published_current_source" for row in rows),
            "ready_to_publish": sum(row["rollout_state"] == "ready_to_publish" for row in rows),
            "needs_build": sum(row["rollout_state"] == "needs_build" for row in rows),
            "blocked": sum(bool(row["blockers"]) for row in rows),
        },
        "products": rows,
        "shared_sources": sorted(shared, key=lambda group: group["product_ids"]),
    }


async def run(pdf_dir: Path) -> dict:
    cfg = DatabaseSettings()
    products, pointers, candidates, schema_ready = await _catalog_snapshot(cfg)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "database": cfg.name,
        "pdf_dir": str(pdf_dir),
        "version_schema_ready": schema_ready,
        **_assemble_plan(products, pointers, candidates, schema_ready, pdf_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write the inventory JSON to this file.")
    args = parser.parse_args()
    pdf_dir = args.pdf_dir.resolve()
    if not pdf_dir.is_dir():
        parser.error("--pdf-dir must be an existing directory")
    try:
        plan = asyncio.run(run(pdf_dir))
    except (asyncpg.PostgresError, OSError, ValidationError) as exc:
        parser.exit(1, f"Cannot read clause rollout inventory ({type(exc).__name__}).\n")
    report = json.dumps(plan, ensure_ascii=args.output is None, indent=2, default=str)
    if args.output is None:
        print(report)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
