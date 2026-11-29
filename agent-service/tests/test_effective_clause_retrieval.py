"""Verify that version routing stays scoped to the current answer."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch
from uuid import uuid4


class EffectiveClauseRetrievalTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.dict(os.environ, {
            "APP_NAME": "clause-read-test",
            "DB_PASSWORD": "unused",
            "AUTH_JWT_SECRET": "test-secret-not-used-for-signing-00000000",
            "DEEPSEEK_API_KEY": "unused",
            "DASHSCOPE_API_KEY": "unused",
            "DASHSCOPE_BASE_URL": "https://example.invalid",
            "MINERU_TOKEN": "unused",
        }):
            from app.rag import effective

        self.read = effective
        self.read_version = effective._retrieve_version
        self.enterContext(patch.object(effective.settings.rag, "clause_version_milvus_database", "test_db"))
        self.legacy = self.enterContext(patch.object(effective, "_retrieve_legacy", new_callable=AsyncMock))
        self.versioned = self.enterContext(patch.object(effective, "_retrieve_version", new_callable=AsyncMock))
        self.snapshot = self.enterContext(patch.object(
            effective, "snapshot_active_clause_versions", new_callable=AsyncMock,
        ))

    async def test_snapshot_applies_to_every_query_in_one_turn(self):
        old_version, new_version = uuid4(), uuid4()
        active = self.read.ActiveClauseVersion
        self.snapshot.side_effect = [
            {6: active(version_id=old_version, release_revision=1)},
            {6: active(version_id=new_version, release_revision=2)},
        ]

        async with self.read.pin_clause_versions():
            await asyncio.gather(
                self.read.retrieve_effective("第一条款查询", 3, 6),
                self.read.retrieve_effective("第二条款查询", 3, 6),
            )
            await self.read.retrieve_effective("另一产品", 3, 5)
        self.snapshot.assert_awaited_once()

        async with self.read.pin_clause_versions():
            await self.read.retrieve_effective("下一轮查询", 3, 6)
        self.assertEqual(self.snapshot.await_count, 2)
        self.versioned.assert_has_awaits([
            call("第一条款查询", 3, 6, old_version, timing=None),
            call("第二条款查询", 3, 6, old_version, timing=None),
            call("下一轮查询", 3, 6, new_version, timing=None),
        ])
        self.legacy.assert_awaited_once_with("另一产品", 3, 5, timing=None)

    async def test_active_version_failure_does_not_fall_back(self):
        self.snapshot.return_value = {
            6: self.read.ActiveClauseVersion(version_id=uuid4(), release_revision=1),
        }
        self.versioned.side_effect = self.read.ClauseRetrievalError("unavailable candidate index")

        with self.assertRaises(self.read.ClauseRetrievalError):
            async with self.read.pin_clause_versions():
                await self.read.retrieve_effective("查询当前条款", 3, 6)

        self.versioned.assert_awaited_once()
        self.legacy.assert_not_awaited()

    async def test_restored_product_uses_legacy_with_its_revision(self):
        self.snapshot.return_value = {
            6: self.read.ActiveClauseVersion(version_id=None, release_revision=4),
        }
        timing = self.read.RetrievalTiming()
        async with self.read.pin_clause_versions():
            await self.read.retrieve_effective("撤回后再查询", 3, 6, timing=timing)

        self.legacy.assert_awaited_once_with("撤回后再查询", 3, 6, timing=timing)
        self.assertEqual((timing.version_id, timing.release_revision), (None, 4))
        self.versioned.assert_not_awaited()

    async def test_pointer_lookup_failure_does_not_fall_back(self):
        self.snapshot.side_effect = RuntimeError("database unavailable")
        timing = self.read.RetrievalTiming()

        async with self.read.pin_clause_versions():
            with self.assertRaises(self.read.ClauseRetrievalError):
                await self.read.retrieve_effective("查询当前条款", 3, 6, timing=timing)

        self.assertEqual(timing.error_stage, "effective_version")
        self.legacy.assert_not_awaited()
        self.versioned.assert_not_awaited()

    async def test_vector_branches_scope_the_query_and_reject_a_foreign_hit(self):
        active_id, foreign_id = uuid4(), uuid4()
        self.snapshot.return_value = {
            6: self.read.ActiveClauseVersion(version_id=active_id, release_revision=1),
        }
        self.versioned.side_effect = self.read_version
        hit = SimpleNamespace(entity={"product_id": 6, "version_id": str(foreign_id), "parent_id": str(uuid4())})
        search = AsyncMock(return_value=[[hit]])
        embeddings = SimpleNamespace(aembed_query=AsyncMock(return_value=[1.0]))

        with (
            patch.object(self.read, "_effective_index", return_value=SimpleNamespace(hybrid_search=search)),
            patch.object(self.read, "create_clause_embeddings", return_value=embeddings),
            patch.object(self.read, "AsyncSessionFactory") as sessions,
        ):
            with self.assertRaisesRegex(self.read.ClauseRetrievalError, "outside the selected version"):
                await self.read.retrieve_effective("查询当前条款", 3, 6)

        requests = search.await_args.args[1]
        self.assertEqual([request.anns_field for request in requests], ["dense", "sparse"])
        self.assertEqual([request.expr for request in requests], [f'product_id == 6 and version_id == "{active_id}"'] * 2)
        self.assertEqual(search.await_args.kwargs["consistency_level"], "Strong")
        self.legacy.assert_not_awaited()
        sessions.assert_not_called()

    async def test_disabled_version_routing_skips_pointer_query(self):
        with patch.object(self.read.settings.rag, "clause_version_milvus_database", None):
            async with self.read.pin_clause_versions():
                await self.read.retrieve_effective("兼容旧库", 3, 6)

        self.legacy.assert_awaited_once_with("兼容旧库", 3, 6, timing=None)
        self.versioned.assert_not_awaited()
        self.snapshot.assert_not_awaited()
