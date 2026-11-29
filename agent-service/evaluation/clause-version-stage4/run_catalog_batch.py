"""Build, verify, and optionally publish a catalog batch in an explicit environment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import NAMESPACE_URL, uuid5

import psycopg

APP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP_ROOT))

from app.core.database_config import DatabaseSettings

EVIDENCE = Path(__file__).resolve().parent


class BatchStepError(RuntimeError):
    pass


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(module: str, arguments: list[str], *, json_output: bool = True) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", module, *arguments], cwd=APP_ROOT,
        env={**os.environ, "DB_ECHO": "false", "PYTHONIOENCODING": "utf-8"},
        text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=360,
    )
    if result.returncode:
        message = (result.stderr or result.stdout).strip().splitlines()[-4:]
        raise BatchStepError(" ".join(message) or f"Process returned {result.returncode}")
    return json.loads(result.stdout) if json_output else {}


def product_catalog(settings: DatabaseSettings) -> dict[int, tuple[str, str]]:
    with psycopg.connect(settings.checkpoint_url, options="-c default_transaction_read_only=on") as connection:
        return {
            product_id: (name, clause_name) for product_id, name, clause_name in connection.execute(
                "SELECT id, name, clause_name FROM products WHERE status='active' ORDER BY id",
            )
        }


def run_product(args: argparse.Namespace, product: dict, environment: dict) -> None:
    product_id = product["product_id"]
    product_args = ["--product-id", str(product_id)]
    storage_args = ["--milvus-database", environment["milvus_database"], "--minio-bucket", environment["minio_bucket"]]
    manage = "scripts.manage_clause_versions"
    material = APP_ROOT / "data" / "clause-version-stage4"
    pdf_root = APP_ROOT / "data" / "raw" / "kb"
    markdown = material / f"product-{product_id}.md"
    cases = EVIDENCE / "cases" / f"product-{product_id}.json"
    verification = args.output.parent / f"{args.output.stem}-product-{product_id}-verification.json"

    product["step"] = "status"
    before = command(manage, ["status", *product_args])
    product["before"] = {key: before[key] for key in ("release_revision", "active_version_id")}
    product["after"] = product["before"].copy()
    product["step"] = "materials"
    pdf = (pdf_root / product["clause_name"]).resolve()
    if not pdf.is_relative_to(pdf_root) or not pdf.is_file() or not markdown.is_file() or not cases.is_file():
        raise BatchStepError("Source PDF, prepared Markdown, or verification cases are missing.")
    pdf_hash, markdown_hash = digest(pdf), digest(markdown)
    if read_json(cases)["provenance"]["pdf_sha256"] != pdf_hash:
        raise BatchStepError("Verification cases do not match the catalog PDF hash.")
    candidate = str(uuid5(NAMESPACE_URL, f"clause-catalog:{product_id}:{pdf_hash}:{markdown_hash}"))
    product.update(pdf_sha256=pdf_hash, markdown_sha256=markdown_hash, candidate_version_id=candidate)
    if before["active_version_id"] not in {None, candidate}:
        raise BatchStepError("A different version is already active; use the individual release command to replace it.")

    target_args = [*product_args, *storage_args, "--version-id", candidate]
    product["step"] = "build"
    build = command("scripts.build_clause_version", [*target_args, "--pdf", str(pdf), "--markdown", str(markdown)])
    product["parent_count"], product["child_count"] = build["parent_count"], build["child_count"]
    product["step"] = "verify"
    product["verification_report"] = verification.name
    command("scripts.verify_clause_version", [
        *target_args, "--cases", str(cases), "--output", str(verification),
    ], json_output=False)
    verified = read_json(verification)
    if not verified["passed"] or verified["status_after"] != "ready":
        raise BatchStepError("Verification did not produce a ready candidate.")
    product["verified_cases"] = [case["case_id"] for case in verified["search"]["cases"] if case["passed"]]
    product["step"] = "ready"
    if not args.publish:
        return
    if before["active_version_id"] != candidate:
        product["step"] = "publish"
        product["published_event"] = command(manage, [
            "publish", *target_args, "--expected-revision", str(before["release_revision"]), "--reason", args.publish,
        ])
    after = command(manage, ["status", *product_args])
    product["after"] = {key: after[key] for key in ("release_revision", "active_version_id")}
    if after["active_version_id"] != candidate:
        raise BatchStepError("Status did not show the verified candidate as active.")
    product["step"] = "active"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--postgres-database", required=True, help="Confirm the PostgreSQL database selected by DB_NAME.")
    parser.add_argument("--milvus-database", required=True)
    parser.add_argument("--minio-bucket", required=True)
    parser.add_argument("--publish", metavar="REASON", help="Publish each passing candidate; omit to prepare only.")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.publish is not None and not args.publish.strip():
        parser.error("--publish requires a reason")
    settings = DatabaseSettings()
    if settings.name != args.postgres_database:
        parser.error("--postgres-database must match the database selected by DB_NAME.")
    environment = {
        "postgres_database": settings.name,
        "milvus_database": args.milvus_database,
        "minio_bucket": args.minio_bucket,
    }
    catalog = product_catalog(settings)
    if unknown := set(args.products) - catalog.keys():
        parser.error(f"Not active in the current catalog: {sorted(unknown)}")
    report = {"environment": environment, "publish": args.publish is not None, "products": []}
    for product_id in dict.fromkeys(args.products):
        name, clause_name = catalog[product_id]
        product = {"product_id": product_id, "name": name, "clause_name": clause_name}
        report["products"].append(product)
        print(f"Product {product_id}: preparing {name}", flush=True)
        try:
            run_product(args, product, environment)
        except (BatchStepError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            product["blocker"] = str(exc)
        write_report(args.output, report)
        print(f"Product {product_id}: {product['step']}{' (blocked)' if 'blocker' in product else ''}", flush=True)
    return int(any("blocker" in product for product in report["products"]))


if __name__ == "__main__":
    sys.exit(main())
