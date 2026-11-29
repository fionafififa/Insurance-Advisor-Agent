import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from pypdf import PdfWriter

from scripts import plan_clause_rollout


def _product(product_id: int, clause_name: str) -> dict:
    return {"product_id": product_id, "product_name": f"产品 {product_id}", "clause_name": clause_name}


class ClauseRolloutInventoryTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()

    def _sample_pdf(self, name: str) -> None:
        writer = PdfWriter()
        writer.add_blank_page(72, 72)
        writer.write(self.root / name)

    def test_shared_pdf_matching_source_and_active_pointer_are_independent(self):
        self._sample_pdf("共享条款.pdf")
        products = [_product(4, "共享条款.pdf"), _product(5, "共享条款.pdf")]
        version_4, version_5, test_version_4 = uuid4(), uuid4(), uuid4()
        digest = plan_clause_rollout._pdf_details(self.root / "共享条款.pdf")["sha256"]
        pointers = [{"product_id": 4, "active_version_id": version_4, "release_revision": 1}]
        candidates = [
            {"product_id": 4, "version_id": version_4, "status": "ready", "pdf_sha256": digest},
            {"product_id": 4, "version_id": test_version_4, "status": "ready", "pdf_sha256": "0" * 64},
            {"product_id": 5, "version_id": version_5, "status": "ready", "pdf_sha256": digest},
        ]
        with patch.object(plan_clause_rollout, "_pdf_details", wraps=plan_clause_rollout._pdf_details) as inspect:
            plan = plan_clause_rollout._assemble_plan(products, pointers, candidates, True, self.root)
        inspect.assert_called_once()
        self.assertEqual(plan["summary"]["distinct_pdf_hashes"], 1)
        self.assertEqual(plan["shared_sources"][0]["product_ids"], [4, 5])
        first, second = plan["products"]
        self.assertEqual(first["rollout_state"], "published_current_source")
        self.assertEqual(first["ready_version_ids_matching_source"], [version_4])
        self.assertEqual(second["rollout_state"], "ready_to_publish")
        self.assertEqual(second["ready_version_ids_matching_source"], [version_5])
        self.assertIsNone(second["active_version_id"])

    def test_invalid_paths_and_pdfs_are_reported_per_product(self):
        (self.root / "broken.pdf").write_bytes(b"wrong format")
        products = [_product(1, "missing.pdf"), _product(2, "broken.pdf"), _product(3, "../escape.pdf")]
        plan = plan_clause_rollout._assemble_plan(products, [], [], True, self.root)
        self.assertEqual(plan["summary"]["blocked"], 3)
        self.assertEqual(
            [row["source"]["reason"] for row in plan["products"]],
            ["file_not_found", "invalid_pdf_header", "invalid_catalog_filename"],
        )

    def test_unmigrated_catalog_still_reports_pdf_branches(self):
        self._sample_pdf("条款.pdf")
        plan = plan_clause_rollout._assemble_plan([_product(1, "条款.pdf")], [], [], False, self.root)
        self.assertEqual(plan["summary"]["available_sources"], 1)
        self.assertEqual(plan["products"][0]["blockers"], ["version_schema_unavailable"])


if __name__ == "__main__":
    unittest.main()
