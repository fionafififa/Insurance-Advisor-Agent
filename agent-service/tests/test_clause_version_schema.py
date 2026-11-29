"""Verify the clause migration and legacy ingestion in disposable PostgreSQL schemas."""

import asyncio
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema


APP_ROOT = Path(__file__).resolve().parents[1]
INIT_SQL = APP_ROOT.parent / "deploy" / "postgres" / "init"


@unittest.skipUnless(os.getenv("TEST_POSTGRES_DSN"), "set TEST_POSTGRES_DSN to a test database")
class ClauseVersionSchemaTest(unittest.TestCase):
    def setUp(self):
        self.url = make_url(os.environ["TEST_POSTGRES_DSN"])
        self.schema = "clause_test_" + uuid4().hex
        admin = create_engine(self.url.set(drivername="postgresql+psycopg"), hide_parameters=True)
        self.addCleanup(admin.dispose)
        with admin.begin() as connection:
            connection.execute(CreateSchema(self.schema))

        def drop_test_schema():
            with admin.begin() as connection:
                connection.execute(DropSchema(self.schema, cascade=True))

        self.addCleanup(drop_test_schema)
        self.engine = create_engine(
            self.url.set(drivername="postgresql+psycopg"),
            connect_args={"options": f"-c search_path={self.schema}"},
            hide_parameters=True,
        )
        self.addCleanup(self.engine.dispose)
        with self.engine.begin() as connection:
            for script in sorted(INIT_SQL.glob("*.sql")):
                connection.exec_driver_sql(script.read_text(encoding="utf-8"))

    def upgrade(self):
        config = Config(str(APP_ROOT / "alembic.ini"))
        with self.engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        return ScriptDirectory.from_config(config).get_current_head()

    def test_fresh_initialization_and_repeat_upgrade(self):
        head = self.upgrade()
        self.assertEqual(self.upgrade(), head)
        with self.engine.connect() as connection:
            self.assertEqual(connection.scalar(text("SELECT version_num FROM alembic_version")), head)
            self.assertEqual(
                connection.execute(text("SELECT id FROM products WHERE id IN (5, 6) ORDER BY id")).scalars().all(),
                [5, 6],
            )
            for table in ("clause_versions", "clause_active_versions", "clause_release_events"):
                self.assertEqual(connection.scalar(text(f"SELECT count(*) FROM {table}")), 0)
            self.assertEqual(connection.scalar(text("SELECT count(*) FROM parent_chunks")), 0)

    def test_existing_rows_and_versioned_rows_survive_legacy_ingestion(self):
        legacy_pilot, other_product = uuid4(), uuid4()
        with self.engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO parent_chunks(id, product_id, clause_name, content)
                VALUES (:pilot, 6, 'pilot.pdf', 'old pilot'), (:other, 5, 'other.pdf', 'old other')
            """), {"pilot": legacy_pilot, "other": other_product})

        asyncio.run(self.check_legacy_access(other_product, migrated=False))
        self.upgrade()

        version_id, versioned_parent = uuid4(), uuid4()
        with self.engine.begin() as connection:
            self.assertEqual(connection.execute(text("""
                SELECT product_id, content, version_id FROM parent_chunks ORDER BY product_id
            """)).all(), [(5, "old other", None), (6, "old pilot", None)])

            connection.execute(text("""
                INSERT INTO clause_versions(id, product_id, pdf_object_key, pdf_sha256)
                VALUES (:version, 6, 'clauses/6/source.pdf', :sha256)
            """), {"version": version_id, "sha256": "a" * 64})
            connection.execute(text("""
                INSERT INTO parent_chunks(id, product_id, version_id, clause_name, content)
                VALUES (:id, 6, :version, 'pilot.pdf', 'versioned pilot')
            """), {"id": versioned_parent, "version": version_id})

            wrong_product_statements = (
                """INSERT INTO parent_chunks(id, product_id, version_id, clause_name, content)
                   VALUES (:id, 5, :version, 'other.pdf', 'cross product')""",
                """INSERT INTO clause_active_versions(product_id, version_id, release_revision)
                   VALUES (5, :version, 1)""",
                """INSERT INTO clause_release_events(product_id, release_revision, to_version_id,
                          action, operator, reason) VALUES (5, 1, :version, 'publish', 'test', 'test')""",
            )
            for statement in wrong_product_statements:
                with self.subTest(statement=statement):
                    with self.assertRaises(IntegrityError) as rejected, connection.begin_nested():
                        connection.execute(text(statement), {"id": uuid4(), "version": version_id})
                    self.assertEqual(rejected.exception.orig.sqlstate, "23503")

        replacement = asyncio.run(self.check_legacy_access(other_product, migrated=True))
        with self.engine.connect() as connection:
            actual = {
                row.id: (row.content, row.version_id)
                for row in connection.execute(text("SELECT id, content, version_id FROM parent_chunks"))
            }
        self.assertEqual(actual, {
            other_product: ("old other", None),
            replacement: ("new legacy pilot", None),
            versioned_parent: ("versioned pilot", version_id),
        })

    async def check_legacy_access(self, other_product, *, migrated):
        import_settings = {
            "APP_NAME": "clause-schema-test", "DB_PASSWORD": "unused",
            "AUTH_JWT_SECRET": "test-secret-not-used-for-signing-00000000",
            "DEEPSEEK_API_KEY": "unused", "DASHSCOPE_API_KEY": "unused",
            "DASHSCOPE_BASE_URL": "https://example.invalid", "MINERU_TOKEN": "unused",
        }
        with (
            patch.dict(os.environ, import_settings),
            patch("langchain_milvus.Milvus"),
            patch("mineru.MinerU"),
            patch("langchain.chat_models.init_chat_model"),
        ):
            from app.core.config import LEGACY_CLAUSE_COLLECTION
            from app.infra.clause_vectors import CLAUSE_VERSION_COLLECTION
            from app.rag import pipeline
            from app.rag.models import ParentChunk
            from app.rag.repository import ParentChunkRepository

        engine = create_async_engine(
            self.url.set(drivername="postgresql+asyncpg"),
            connect_args={"server_settings": {"search_path": self.schema}},
            hide_parameters=True,
        )
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        replacement = ParentChunk(id=uuid4(), product_id=6, clause_name="pilot.pdf", content="new legacy pilot")
        legacy_pipeline = object.__new__(pipeline.RAGPipeline)
        legacy_pipeline._parse_and_optimize = Mock(return_value="new legacy pilot")
        child_chunks = []
        legacy_pipeline._chunk = Mock(return_value=([replacement], child_chunks))
        legacy_pipeline._vector_store = Mock(collection_name=LEGACY_CLAUSE_COLLECTION)
        product = SimpleNamespace(id=6, clause_name="pilot.pdf")
        try:
            async with sessions() as session:
                parents = await ParentChunkRepository(session).query_by_ids([str(other_product)])
                self.assertEqual([(parent.product_id, parent.content) for parent in parents], [(5, "old other")])
            with patch.object(pipeline, "AsyncSessionFactory", sessions):
                if migrated:
                    with patch.object(legacy_pipeline._vector_store, "collection_name", CLAUSE_VERSION_COLLECTION):
                        with self.assertRaisesRegex(ValueError, "legacy clause collection"):
                            await legacy_pipeline.ingest(product)
                    legacy_pipeline._parse_and_optimize.assert_not_called()
                    legacy_pipeline._vector_store.delete.assert_not_called()
                    await legacy_pipeline.ingest(product)
                    legacy_pipeline._vector_store.delete.assert_called_once_with(expr="product_id == 6")
                    legacy_pipeline._vector_store.add_documents.assert_called_once_with(child_chunks)
                else:
                    with self.assertRaisesRegex(RuntimeError, "alembic upgrade head"):
                        await legacy_pipeline.ingest(product)
                    legacy_pipeline._parse_and_optimize.assert_not_called()
                    legacy_pipeline._vector_store.delete.assert_not_called()
            return replacement.id
        finally:
            await engine.dispose()
