"""row level security policies for user-owned tables

Row Level Security is enabled on these tables, but without policies they are
closed to Supabase's ``anon`` and ``authenticated`` roles: only the backend's
database-owner connection (which bypasses RLS) can read them. This migration adds
the missing policies, using the ``*_own`` naming already used by the tables that
had policies (``agent_runs``, ``messages``, ``repository_branches``, ...).

Child rows are owned through their parent: ``code_chunks`` and ``ingestion_jobs``
through ``repositories.user_id``, ``conversations`` and ``profiles`` directly by
``user_id`` / ``id``.

The tables are created by these migrations rather than through Supabase's dashboard,
so they do not inherit its default grants. The migration also grants the DML
privileges the policies cover to Supabase's ``authenticated`` role.

Revision ID: 20240103_rls_policies
Revises: 20240102_profiles_fk
Create Date: 2024-01-03 00:00:00.000000
"""

from alembic import op

revision = "20240103_rls_policies"
down_revision = "20240102_profiles_fk"
branch_labels = None
depends_on = None

TABLES = ("profiles", "repositories", "code_chunks", "ingestion_jobs", "conversations")

OWNER = "auth.uid() = {column}"
REPO_OWNER = "repo_id IN (SELECT id FROM repositories WHERE user_id = auth.uid())"

# (table, policy name, command, USING expression, WITH CHECK expression)
POLICIES = [
    ("profiles", "profiles_select_own", "SELECT", OWNER.format(column="id"), None),
    ("profiles", "profiles_insert_own", "INSERT", None, OWNER.format(column="id")),
    (
        "profiles",
        "profiles_update_own",
        "UPDATE",
        OWNER.format(column="id"),
        OWNER.format(column="id"),
    ),
    ("repositories", "repositories_select_own", "SELECT", OWNER.format(column="user_id"), None),
    ("repositories", "repositories_insert_own", "INSERT", None, OWNER.format(column="user_id")),
    (
        "repositories",
        "repositories_update_own",
        "UPDATE",
        OWNER.format(column="user_id"),
        OWNER.format(column="user_id"),
    ),
    ("repositories", "repositories_delete_own", "DELETE", OWNER.format(column="user_id"), None),
    ("code_chunks", "code_chunks_select_own", "SELECT", REPO_OWNER, None),
    ("code_chunks", "code_chunks_insert_own", "INSERT", None, REPO_OWNER),
    ("code_chunks", "code_chunks_delete_own", "DELETE", REPO_OWNER, None),
    ("ingestion_jobs", "ingestion_jobs_select_own", "SELECT", REPO_OWNER, None),
    ("ingestion_jobs", "ingestion_jobs_insert_own", "INSERT", None, REPO_OWNER),
    ("ingestion_jobs", "ingestion_jobs_update_own", "UPDATE", REPO_OWNER, REPO_OWNER),
    ("conversations", "conversations_select_own", "SELECT", OWNER.format(column="user_id"), None),
    ("conversations", "conversations_insert_own", "INSERT", None, OWNER.format(column="user_id")),
    (
        "conversations",
        "conversations_update_own",
        "UPDATE",
        OWNER.format(column="user_id"),
        OWNER.format(column="user_id"),
    ),
    (
        "conversations",
        "conversations_delete_own",
        "DELETE",
        OWNER.format(column="user_id"),
        None,
    ),
]


def _policy_sql(table: str, name: str, command: str, using, check) -> str:
    statement = f"CREATE POLICY {name} ON {table} FOR {command}"
    if using:
        statement += f" USING ({using})"
    if check:
        statement += f" WITH CHECK ({check})"
    return statement


def upgrade() -> None:
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")

    # Tables created by this project's migrations do not inherit Supabase's default
    # grants, so the policies below would be unreachable for authenticated clients.
    op.execute(
        f"""
        DO $do$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                EXECUTE $grant$GRANT SELECT, INSERT, UPDATE, DELETE
                    ON {', '.join(TABLES)} TO authenticated$grant$;
            END IF;
        END
        $do$;
        """
    )

    statements = []
    for table, name, command, using, check in POLICIES:
        statements.append(f"DROP POLICY IF EXISTS {name} ON {table}")
        statements.append(_policy_sql(table, name, command, using, check))

    body = "\n    ".join(f"EXECUTE $policy${s}$policy$;" for s in statements)

    # Policies reference auth.uid(), which only exists on Supabase. Skip them on a
    # vanilla PostgreSQL instance instead of failing the whole migration.
    op.execute(
        f"""
        DO $do$
        BEGIN
            IF to_regprocedure('auth.uid()') IS NULL THEN
                RAISE NOTICE 'auth.uid() not found - skipping RLS policies (not a Supabase database)';
                RETURN;
            END IF;

            {body}
        END
        $do$;
        """
    )


def downgrade() -> None:
    for table, name, _command, _using, _check in reversed(POLICIES):
        op.execute(f"DROP POLICY IF EXISTS {name} ON {table}")

    # RLS and the table grants stay in place: hosted Supabase enables RLS and grants
    # access for new tables anyway, so leaving them is the safer state for user data.
    # (Without policies the tables are simply closed to the ``authenticated`` role.)
