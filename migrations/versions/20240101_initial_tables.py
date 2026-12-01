"""initial tables

Revision ID: 20240101_initial
Revises: 
Create Date: 2024-01-01 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
import pgvector.sqlalchemy

# revision identifiers, used by Alembic.
revision = '20240101_initial'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create pgvector extension
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')

    # 1. profiles table
    op.create_table(
        'profiles',
        sa.Column('id', sa.UUID(), primary_key=True),
        sa.Column('username', sa.String(255), nullable=True),
        sa.Column('full_name', sa.String(255), nullable=True),
        sa.Column('role', sa.String(50), server_default='user', nullable=True),
        sa.Column('avatar_url', sa.String(500), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.Column('updated_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 2. github_accounts table
    op.create_table(
        'github_accounts',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('user_id', sa.UUID(), sa.ForeignKey('profiles.id', ondelete='CASCADE'), nullable=False),
        sa.Column('github_user_id', sa.BigInteger(), unique=True, nullable=True),
        sa.Column('github_username', sa.String(255), nullable=True),
        # This is the legacy schema; revision 20240106 encrypts these values
        # into dedicated columns and removes the plaintext columns.
        sa.Column('access_token', sa.Text(), nullable=True),
        sa.Column('refresh_token', sa.Text(), nullable=True),
        sa.Column('expires_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('connected_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 3. repositories table
    op.create_table(
        'repositories',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('user_id', sa.UUID(), sa.ForeignKey('profiles.id', ondelete='CASCADE'), nullable=False),
        sa.Column('github_repo_id', sa.BigInteger(), unique=True, nullable=True),
        sa.Column('name', sa.String(255), nullable=True),
        sa.Column('owner', sa.String(255), nullable=True),
        sa.Column('url', sa.Text(), nullable=True),
        sa.Column('default_branch', sa.String(100), server_default='main', nullable=True),
        sa.Column('indexed_commit_sha', sa.String(255), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.Column('updated_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 4. repository_files table
    op.create_table(
        'repository_files',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id', ondelete='CASCADE'), nullable=False),
        sa.Column('file_path', sa.Text(), nullable=False),
        sa.Column('language', sa.String(100), nullable=True),
        sa.Column('file_size', sa.BigInteger(), nullable=True),
        sa.Column('last_commit_sha', sa.String(255), nullable=True),
        sa.Column('last_checked_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 5. code_chunks table with pgvector embedding
    op.create_table(
        'code_chunks',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id', ondelete='CASCADE'), nullable=False),
        sa.Column('file_id', sa.UUID(), sa.ForeignKey('repository_files.id'), nullable=True),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('line_number', sa.Integer(), nullable=True),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('embedding', pgvector.sqlalchemy.Vector(768), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # Create IVF index for similarity search on code_chunks embedding
    op.execute('''
        CREATE INDEX IF NOT EXISTS code_chunks_embedding_idx_ivf
        ON code_chunks USING ivfflat (embedding vector_l2_ops)
        WITH (m = 16, nlists = 100)
    ''')

    # 6. ingestion_jobs table
    op.create_table(
        'ingestion_jobs',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id', ondelete='CASCADE'), nullable=False),
        sa.Column('status', sa.String(50), server_default='pending', nullable=True),
        sa.Column('progress', sa.Integer(), server_default='0', nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('completed_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('finished_at', sa.TIMESTAMP(timezone=True), nullable=True),
    )

    # 7. conversations table
    op.create_table(
        'conversations',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('user_id', sa.UUID(), sa.ForeignKey('profiles.id', ondelete='CASCADE'), nullable=True),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id'), nullable=True),
        sa.Column('title', sa.String(255), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.Column('updated_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 8. messages table
    op.create_table(
        'messages',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('conversation_id', sa.UUID(), sa.ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False),
        sa.Column('user_id', sa.UUID(), sa.ForeignKey('profiles.id'), nullable=True),
        sa.Column('role', sa.String(50), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('retrieved_chunks', sa.JSON(), server_default='[]', nullable=True),
        sa.Column('token_usage', sa.JSON(), server_default='{}', nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 9. agent_checkpoints table
    op.create_table(
        'agent_checkpoints',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('run_id', sa.UUID(), nullable=True),
        sa.Column('agent_name', sa.String(255), nullable=True),
        sa.Column('graph_state', sa.JSON(), server_default='{}', nullable=True),
        sa.Column('checkpoint_data', sa.JSON(), server_default='{}', nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
    )

    # 10. agent_runs table
    op.create_table(
        'agent_runs',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('agent_name', sa.String(255), nullable=False),
        sa.Column('user_id', sa.UUID(), sa.ForeignKey('profiles.id'), nullable=True),
        sa.Column('query', sa.Text(), nullable=True),
        sa.Column('retrieval_count', sa.Integer(), server_default='0', nullable=True),
        sa.Column('tokens_used', sa.Integer(), server_default='0', nullable=True),
        sa.Column('started_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.Column('completed_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('status', sa.String(50), server_default='running', nullable=True),
        sa.Column('metadata', sa.JSON(), server_default='{}', nullable=True),
    )

    # 11. repository_branches table
    op.create_table(
        'repository_branches',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id', ondelete='CASCADE'), nullable=False),
        sa.Column('branch_name', sa.String(255), nullable=False),
        sa.Column('commit_sha', sa.String(255), nullable=True),
        sa.Column('is_default', sa.Boolean(), server_default='False', nullable=True),
        sa.Column('last_checked_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.UniqueConstraint('repo_id', 'branch_name', name='uq_repo_branch'),
    )

    # 12. repository_commits table
    op.create_table(
        'repository_commits',
        sa.Column('id', sa.UUID(), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('repo_id', sa.UUID(), sa.ForeignKey('repositories.id', ondelete='CASCADE'), nullable=False),
        sa.Column('commit_sha', sa.String(255), nullable=False),
        sa.Column('commit_message', sa.Text(), nullable=True),
        sa.Column('author', sa.String(255), nullable=True),
        sa.Column('committed_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('is_indexed', sa.Boolean(), server_default='False', nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('NOW()'), nullable=True),
        sa.UniqueConstraint('repo_id', 'commit_sha', name='uq_repo_commit'),
    )


def downgrade() -> None:
    # Drop tables in reverse order (to respect foreign key constraints)
    op.drop_table('repository_commits')
    op.drop_table('repository_branches')
    op.drop_table('agent_runs')
    op.drop_table('agent_checkpoints')
    op.drop_table('messages')
    op.drop_table('conversations')
    op.drop_table('ingestion_jobs')
    op.drop_table('code_chunks')
    op.drop_index('code_chunks_embedding_idx_ivf', table_name='code_chunks')
    op.drop_table('repository_files')
    op.drop_table('repositories')
    op.drop_table('github_accounts')
    op.drop_table('profiles')

    # Drop pgvector extension (optional - might break other things)
    # op.execute('DROP EXTENSION IF EXISTS vector')