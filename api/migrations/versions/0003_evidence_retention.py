"""Index shared media references without changing the retention policy."""

from alembic import op

revision = "0003_evidence_retention"
down_revision = "0002_initialize_edge_config"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for column in ("snapshot_path", "clip_path"):
        op.create_index(f"ix_events_{column}", "events", [column])


def downgrade() -> None:
    for column in ("snapshot_path", "clip_path"):
        op.drop_index(f"ix_events_{column}", table_name="events")
