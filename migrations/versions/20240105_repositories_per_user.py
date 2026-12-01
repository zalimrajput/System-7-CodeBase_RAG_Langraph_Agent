"""scope repository uniqueness to each user

``repositories.github_repo_id`` was globally unique, so the first account to sync
a repository owned it: a second user syncing the same repository hit the unique
constraint and the upsert left the row assigned to the first user. Indexing is
per-user, so uniqueness must be ``(user_id, github_repo_id)`` and the same
GitHub repository can be indexed independently by each account.

Revision ID: 20240105_repos_per_user
Revises: 20240104_code_structure
Create Date: 2024-01-05 00:00:00.000000
"""

from alembic import op

revision = "20240105_repos_per_user"
down_revision = "20240104_code_structure"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Drop whatever unique constraint/index currently covers github_repo_id alone.
    op.execute(
        """
        DO $do$
        DECLARE
            constraint_name text;
        BEGIN
            FOR constraint_name IN
                SELECT conname
                FROM pg_constraint
                WHERE conrelid = 'repositories'::regclass
                  AND contype = 'u'
                  AND pg_get_constraintdef(oid) = 'UNIQUE (github_repo_id)'
            LOOP
                EXECUTE format(
                    'ALTER TABLE repositories DROP CONSTRAINT %I', constraint_name
                );
            END LOOP;
        END
        $do$;
        """
    )
    op.execute("DROP INDEX IF EXISTS repositories_github_repo_id_key")
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_repositories_user_github_repo
        ON repositories (user_id, github_repo_id)
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_repositories_user_github_repo")
    # Restoring a global unique index fails if two users now share a repository,
    # which is expected after this migration; leave the index off in that case.
    op.execute(
        """
        DO $do$
        BEGIN
            IF NOT EXISTS (
                SELECT 1
                FROM repositories
                GROUP BY github_repo_id
                HAVING COUNT(*) > 1
            ) THEN
                CREATE UNIQUE INDEX repositories_github_repo_id_key
                ON repositories (github_repo_id);
            END IF;
        END
        $do$;
        """
    )
