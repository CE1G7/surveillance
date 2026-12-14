"""Initialize the singleton edge configuration without overwriting existing settings."""

from alembic import op

revision = "0002_initialize_edge_config"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        INSERT INTO edge_config (id, version, detection, retention_days, updated_at)
        VALUES (1, 1, '{"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3}', 90, now())
        ON CONFLICT (id) DO NOTHING
    """)


def downgrade() -> None:
    # The initial schema allows this row; removing it could discard configured settings.
    pass
