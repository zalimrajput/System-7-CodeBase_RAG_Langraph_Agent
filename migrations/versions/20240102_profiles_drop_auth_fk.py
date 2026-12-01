"""drop profiles -> auth.users foreign key

The backend authenticates users through GitHub OAuth and creates its own
``profiles`` rows, so requiring a matching row in Supabase's ``auth.users``
table makes every first-time login fail. Supabase's hosted projects add that
constraint implicitly; this migration removes it so the schema matches
``20240101_initial_tables`` (profiles.id is a standalone UUID primary key).

Revision ID: 20240102_profiles_fk
Revises: 20240101_initial
Create Date: 2024-01-02 00:00:00.000000
"""

from alembic import op

revision = "20240102_profiles_fk"
down_revision = "20240101_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE profiles DROP CONSTRAINT IF EXISTS profiles_id_fkey")


def downgrade() -> None:
    # Only restore when Supabase's auth schema is present.
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = 'auth')
               AND NOT EXISTS (
                   SELECT 1 FROM pg_constraint WHERE conname = 'profiles_id_fkey'
               )
            THEN
                ALTER TABLE profiles
                    ADD CONSTRAINT profiles_id_fkey
                    FOREIGN KEY (id) REFERENCES auth.users(id) ON DELETE CASCADE;
            END IF;
        END $$;
        """
    )
