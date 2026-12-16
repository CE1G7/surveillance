from typing import Literal

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert

from app.models import EdgeConfigRecord, EdgeHeartbeat
from app.repositories.base import Repository
from app.schemas import DetectionPatch, DetectionSettings
from app.util import utcnow


class EdgeRepository(Repository[EdgeConfigRecord]):
    model = EdgeConfigRecord

    def get_config(self, *, lock: Literal["read", "write"] | None = None) -> EdgeConfigRecord:
        config = self.session.get(EdgeConfigRecord, 1, with_for_update={"read": lock == "read"} if lock else None)
        if config is None:
            raise RuntimeError("The edge configuration row is missing; check the database migrations.")
        return config

    def update_detection(self, patch: DetectionPatch) -> tuple[EdgeConfigRecord, list[str]]:
        config = self.get_config(lock="write")
        previous = DetectionSettings.model_validate(config.detection).model_dump()
        changed = [key for key, value in patch.items() if previous[key] != value]
        if changed:
            config.detection = config.detection | patch
            config.version += 1
            self.session.flush()
        return config, changed

    def bump_config_version(self) -> int:
        # Call after any change the edge device must pick up (camera added/edited/removed, settings changed).
        new_version = self.session.execute(
            update(EdgeConfigRecord)
            .where(EdgeConfigRecord.id == 1)
            .values(version=EdgeConfigRecord.version + 1)
            .returning(EdgeConfigRecord.version)
            .execution_options(synchronize_session="fetch")
        ).scalar_one()
        return new_version

    def get_heartbeat(self) -> EdgeHeartbeat | None:
        return self.session.get(EdgeHeartbeat, 1)

    def record_heartbeat(self, config_version: int | None, uptime_seconds: int | None, cameras: list[dict]) -> EdgeHeartbeat:
        values = {
            "received_at": utcnow(),
            "config_version": config_version,
            "uptime_seconds": uptime_seconds,
            "cameras": cameras,
        }
        stmt = insert(EdgeHeartbeat).values(id=1, **values)
        return self.session.scalars(
            stmt.on_conflict_do_update(index_elements=[EdgeHeartbeat.id], set_=values).returning(EdgeHeartbeat),
            execution_options={"populate_existing": True},
        ).one()
