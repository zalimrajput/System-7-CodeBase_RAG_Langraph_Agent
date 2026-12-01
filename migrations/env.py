"""Alembic environment.

Reads the database URL from ``DATABASE_URL`` or backend/.env. Credentials are
never stored in alembic.ini.
"""

import os
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool
from dotenv import load_dotenv

config = context.config
# env.py lives in migrations/; revision files live in migrations/versions/.
# Keep those paths aligned with alembic.ini so Alembic can load the environment
# and discover the revision graph.
config.set_main_option(
    "version_locations", str(Path(__file__).resolve().parent / "versions")
)
load_dotenv(Path(__file__).resolve().parents[1] / "backend" / ".env")

if config.config_file_name is not None:
    try:
        fileConfig(config.config_file_name, disable_existing_loggers=False)
    except Exception:
        pass

# Allow DATABASE_URL to override alembic.ini (e.g. `set -a; source backend/.env`).
env_url = os.getenv("DATABASE_URL")
if not env_url:
    raise RuntimeError("DATABASE_URL must be set or configured in backend/.env")
# SQLAlchemy 2.1 resolves bare ``postgresql://`` to psycopg 3, but this project
# (and its requirements) uses psycopg2. Pin the dialect so migrations run with
# the installed driver instead of failing on a missing psycopg module.
if env_url.startswith("postgresql://"):
    env_url = "postgresql+psycopg2://" + env_url[len("postgresql://") :]
else:
    env_url = env_url.replace("postgresql+psycopg://", "postgresql+psycopg2://")
config.set_main_option("sqlalchemy.url", env_url.replace("%", "%%"))

target_metadata = None


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect and run migrations."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
