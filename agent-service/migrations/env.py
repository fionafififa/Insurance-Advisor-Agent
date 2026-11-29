"""Run additive migrations against the PostgreSQL schema from deploy/postgres/init."""

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection, URL, make_url
from sqlalchemy.pool import NullPool


config = context.config
if config.config_file_name and config.get_section("loggers"):
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def database_url() -> URL:
    configured = (
        config.attributes.get("database_url")
        or os.environ.get("ALEMBIC_DATABASE_URL")
        or config.get_main_option("sqlalchemy.url")
    )
    if not configured:
        from app.core.database_config import DatabaseSettings

        configured = DatabaseSettings().build_url("postgresql+psycopg")
    url = make_url(configured)
    if url.get_backend_name() != "postgresql":
        raise ValueError("Clause migrations require PostgreSQL")
    return url.set(drivername="postgresql+psycopg")


def run_on_connection(connection: Connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(url=database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()
else:
    connection = config.attributes.get("connection")
    if connection is not None:
        run_on_connection(connection)
    else:
        engine = create_engine(database_url(), poolclass=NullPool, hide_parameters=True)
        try:
            with engine.connect() as connection:
                run_on_connection(connection)
        finally:
            engine.dispose()
