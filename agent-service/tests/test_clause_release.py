"""Exercise clause release transactions in disposable PostgreSQL schemas."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema


APP_ROOT = Path(__file__).resolve().parents[1]
INIT_SQL = APP_ROOT.parent / "deploy" / "postgres" / "init"


@unittest.skipUnless(os.getenv("TEST_POSTGRES_DSN"), "set TEST_POSTGRES_DSN to a test database")
class ClauseReleaseTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.dict(os.environ, {
            "APP_NAME": "clause-release-test",
            "DB_PASSWORD": "unused",
            "AUTH_JWT_SECRET": "test-secret-not-used-for-signing-00000000",
            "DEEPSEEK_API_KEY": "unused",
            "DASHSCOPE_API_KEY": "unused",
            "DASHSCOPE_BASE_URL": "https://example.invalid",
            "MINERU_TOKEN": "unused",
        }):
            from app.rag import clause_release

        self.release = clause_release
        self.url = make_url(os.environ["TEST_POSTGRES_DSN"])
        self.schema = "clause_release_test_" + uuid4().hex
        admin = create_engine(self.url.set(drivername="postgresql+psycopg"), hide_parameters=True)
        self.addCleanup(admin.dispose)
        with admin.begin() as connection:
            connection.execute(CreateSchema(self.schema))

        def drop_schema():
            with admin.begin() as connection:
                connection.execute(DropSchema(self.schema, cascade=True))

        self.addCleanup(drop_schema)
        self.sync_engine = create_engine(
            self.url.set(drivername="postgresql+psycopg"),
            connect_args={"options": f"-c search_path={self.schema}"},
            hide_parameters=True,
        )
        self.addCleanup(self.sync_engine.dispose)
        self.v1, self.v2, self.unready, self.other_product = (uuid4() for _ in range(4))
        with self.sync_engine.begin() as connection:
            for script in sorted(INIT_SQL.glob("*.sql")):
                connection.exec_driver_sql(script.read_text(encoding="utf-8"))
            config = Config(str(APP_ROOT / "alembic.ini"))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            connection.execute(text("""
                INSERT INTO clause_versions(id, product_id, status, pdf_object_key, pdf_sha256,
                                            markdown_object_key, markdown_sha256)
                VALUES (:id, :product, :status, :pdf, :sha256, :markdown, :sha256)
            """), [
                {"id": id, "product": product, "status": status,
                 "pdf": f"{id}/source.pdf", "markdown": f"{id}/source.md", "sha256": "a" * 64}
                for id, product, status in (
                    (self.v1, 6, "ready"), (self.v2, 6, "ready"),
                    (self.unready, 6, "failed"), (self.other_product, 5, "ready"),
                )
            ])

    async def asyncSetUp(self):
        engine = create_async_engine(
            self.url.set(drivername="postgresql+asyncpg"),
            connect_args={"server_settings": {"search_path": self.schema}},
            hide_parameters=True,
        )
        self.addAsyncCleanup(engine.dispose)
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def transition(self, action, revision, version_id=None, *, reason="Release test", verify_legacy=None):
        return await self.release.apply_release(
            self.sessions, product_id=6, action=action, expected_revision=revision,
            version_id=version_id, operator="operator-test", reason=reason, verify_legacy=verify_legacy,
        )

    async def test_only_one_initial_publish_at_the_same_revision_wins(self):
        before = await self.release.release_status(self.sessions, product_id=6)
        self.assertEqual((before["release_revision"], before["active_version_id"]), (0, None))
        outcomes = await asyncio.gather(
            self.transition("publish", 0, self.v1),
            self.transition("publish", 0, self.v2),
            return_exceptions=True,
        )

        [event] = [outcome for outcome in outcomes if isinstance(outcome, dict)]
        [conflict] = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
        self.assertIsInstance(conflict, self.release.ReleaseRevisionConflict)
        self.assertEqual(event["release_revision"], 1)
        self.assertIsNone(event["from_version_id"])
        self.assertIn(event["to_version_id"], (self.v1, self.v2))
        after = await self.release.release_status(self.sessions, product_id=6)
        self.assertEqual((after["release_revision"], after["active_version_id"]), (1, event["to_version_id"]))
        self.assertEqual(await self.release.release_history(self.sessions, product_id=6), [event])

    async def test_rollback_restores_previous_version_and_stale_revision_still_conflicts(self):
        await self.transition("publish", 0, self.v1)
        await self.transition("publish", 1, self.v2)
        await self.transition("rollback", 2, self.v1)

        with self.assertRaises(self.release.ReleaseRevisionConflict):
            await self.transition("publish", 1, self.v2)
        await self.transition("restore_legacy", 3, reason="Withdraw pilot")

        status = await self.release.release_status(self.sessions, product_id=6)
        self.assertEqual((status["release_revision"], status["active_version_id"]), (4, None))
        history = await self.release.release_history(self.sessions, product_id=6)
        self.assertEqual([
            (event["release_revision"], event["action"], event["from_version_id"], event["to_version_id"])
            for event in history
        ], [
            (1, "publish", None, self.v1),
            (2, "publish", self.v1, self.v2),
            (3, "rollback", self.v2, self.v1),
            (4, "restore_legacy", self.v1, None),
        ])
        self.assertEqual(history[-1]["operator"], "operator-test")
        self.assertEqual(history[-1]["reason"], "Withdraw pilot")

    async def test_rejects_invalid_product_readiness_and_unpublished_rollback_target(self):
        first = await self.transition("publish", 0, self.v1)
        for action, target in (
            ("publish", self.other_product), ("publish", self.unready), ("rollback", self.v2),
        ):
            with self.subTest(action=action, target=target):
                with self.assertRaises(self.release.ClauseReleaseError):
                    await self.transition(action, 1, target)

        status = await self.release.release_status(self.sessions, product_id=6)
        self.assertEqual((status["release_revision"], status["active_version_id"]), (1, self.v1))
        self.assertEqual(await self.release.release_history(self.sessions, product_id=6), [first])

    async def test_audit_write_failure_rolls_back_the_pointer_change(self):
        first = await self.transition("publish", 0, self.v1)
        with self.sync_engine.begin() as connection:
            connection.exec_driver_sql("""
                ALTER TABLE clause_release_events
                ADD CONSTRAINT test_audit_failure CHECK (reason <> 'injected-audit-failure')
            """)

        with self.assertRaises(IntegrityError) as failure:
            await self.transition("publish", 1, self.v2, reason="injected-audit-failure")
        self.assertEqual(failure.exception.orig.sqlstate, "23514")
        status = await self.release.release_status(self.sessions, product_id=6)
        self.assertEqual((status["release_revision"], status["active_version_id"]), (1, self.v1))
        self.assertEqual(await self.release.release_history(self.sessions, product_id=6), [first])

    async def test_restore_respects_the_legacy_ingestion_lock(self):
        from app.rag.legacy_lock import LegacyClauseOperationBusy, acquire_legacy_clause_lock

        first = await self.transition("publish", 0, self.v1)
        verify_legacy = AsyncMock()
        async with self.sessions.begin() as ingestion:
            await acquire_legacy_clause_lock(ingestion, 6)
            with self.assertRaises(LegacyClauseOperationBusy):
                await self.transition("restore_legacy", 1, verify_legacy=verify_legacy)
            verify_legacy.assert_not_awaited()
            self.assertEqual(await self.release.release_history(self.sessions, product_id=6), [first])

        restore = await self.transition("restore_legacy", 1, verify_legacy=verify_legacy)
        verify_legacy.assert_awaited_once()
        self.assertEqual((restore["release_revision"], restore["to_version_id"]), (2, None))
