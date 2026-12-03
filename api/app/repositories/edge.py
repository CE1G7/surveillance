"""Edge device state: its configuration and its latest heartbeat. Both tables hold a single row (id = 1)."""
from sqlalchemy import update

from app.models import EdgeConfigRecord, EdgeHeartbeat
from app.repositories.base import Repository
from app.util import utcnow

DEFAULT_DETECTION = {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3}
DEFAULT_RETENTION_DAYS = 30  # placeholder, decide the real retention period


class EdgeRepository(Repository[EdgeConfigRecord]):
    model = EdgeConfigRecord

    # ---- config
    def get_config(self) -> EdgeConfigRecord:
        """The edge configuration row, created with defaults on first use."""
        config = self.get(1)
        if config is None:
            config = self.add(
                EdgeConfigRecord(id=1, version=1, detection=dict(DEFAULT_DETECTION), retention_days=DEFAULT_RETENTION_DAYS)
            )
        return config

    def bump_config_version(self) -> int:
        """Call after any change the edge device must pick up (camera added/edited/removed, settings
        changed). Atomic, so two concurrent changes never get the same version. Returns the new version."""
        self.get_config()  # make sure the row exists
        new_version = self.session.execute(
            update(EdgeConfigRecord)
            .where(EdgeConfigRecord.id == 1)
            .values(version=EdgeConfigRecord.version + 1)
            .returning(EdgeConfigRecord.version)
            .execution_options(synchronize_session="fetch")
        ).scalar_one()
        return new_version

    # ---- heartbeat
    def get_heartbeat(self) -> EdgeHeartbeat | None:
        return self.session.get(EdgeHeartbeat, 1)

    def record_heartbeat(self, config_version: int | None, uptime_seconds: int | None, cameras: list[dict]) -> EdgeHeartbeat:
        """Overwrite the single heartbeat row (there is one edge device)."""
        heartbeat = self.get_heartbeat()
        if heartbeat is None:
            heartbeat = EdgeHeartbeat(id=1)
            self.session.add(heartbeat)
        heartbeat.received_at = utcnow()
        heartbeat.config_version = config_version
        heartbeat.uptime_seconds = uptime_seconds
        heartbeat.cameras = cameras
        self.session.flush()
        return heartbeat
