from datetime import datetime
from math import fsum
from typing import Annotated, Generic, Literal, TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, EmailStr, Field, StringConstraints, field_validator, model_validator
from typing_extensions import TypedDict

from app.enums import CameraKind, Role

T = TypeVar("T")
EntityName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
ZoneId = Annotated[str, StringConstraints(min_length=1, max_length=64)]
FrameCoordinate = Annotated[float, Field(ge=0, le=1)]
NonNegativeDbInteger = Annotated[int, Field(ge=0, le=2_147_483_647)]


class ORMOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    limit: int


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(ORMOut):
    id: int
    email: str
    name: str
    role: Role
    area_ids: list[int]
    created_at: datetime


class UserCreate(BaseModel):
    email: EmailStr
    name: EntityName
    password: str = Field(min_length=8)
    role: Role = Role.operator
    area_ids: list[int] = Field(default_factory=list)


class UserUpdate(BaseModel):
    email: EmailStr
    name: EntityName
    role: Role
    area_ids: list[int]
    password: str | None = Field(default=None, min_length=8)


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8)


class AreaIn(BaseModel):
    name: EntityName
    description: str | None = None


class AreaOut(ORMOut):
    id: int
    name: str
    description: str | None
    camera_ids: list[int]


class AreaCameraStatus(BaseModel):
    camera_id: int
    name: str
    streaming: bool | None  # null when the edge device is offline


class AreaStatus(BaseModel):
    area_id: int
    edge_online: bool
    last_heartbeat: datetime | None
    cameras: list[AreaCameraStatus]


class AuditLogOut(ORMOut):
    id: int
    timestamp: datetime
    user_id: int | None
    action: str
    area_id: int | None
    detail: str | None


class Zone(BaseModel):
    # Restricted-area polygon, coordinates normalised to 0..1.
    id: str | None = None
    name: str
    polygon: list[tuple[float, float]]


class ZoneIn(Zone):
    id: ZoneId | None = None
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    polygon: list[tuple[FrameCoordinate, FrameCoordinate]] = Field(min_length=3)

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, points):
        if len(set(points)) != len(points):
            raise ValueError("polygon vertices must be distinct")
        edges = zip(points, points[1:] + points[:1])
        area = fsum(x * next_y - next_x * y for (x, y), (next_x, next_y) in edges)
        if abs(area) <= 1e-10:
            raise ValueError("polygon must have a nonzero area")
        return points


class CameraIn(BaseModel):
    name: EntityName
    kind: CameraKind = CameraKind.fixed
    area_id: int
    rtsp_url: str | None = None  # required for fixed cameras; the drone pushes its stream instead
    enabled: bool = True
    zones: list[ZoneIn] = Field(default_factory=list)

    @field_validator("rtsp_url")
    @classmethod
    def validate_rtsp_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            url = urlsplit(value)
            if url.scheme in {"rtsp", "rtsps"} and url.hostname and not any(c.isspace() for c in value):
                # Accessing port also rejects malformed or out-of-range values.
                if url.port is None or url.port > 0:
                    return value
        except ValueError:
            pass
        raise ValueError("must be an RTSP or RTSPS URL with a host")

    @model_validator(mode="after")
    def validate_camera(self):
        if self.kind == CameraKind.fixed and not self.rtsp_url:
            raise ValueError("rtsp_url is required for fixed cameras")
        ids = [zone.id for zone in self.zones if zone.id is not None]
        if len(set(ids)) != len(ids):
            raise ValueError("zone IDs must be unique within a camera")
        return self


class CameraOut(ORMOut):
    id: int
    name: str
    kind: CameraKind
    area_id: int
    enabled: bool
    stream_path: str
    zones: list[Zone]
    rtsp_url: str | None  # would only be returned to admins
    created_at: datetime


class BBox(BaseModel):
    x: float
    y: float
    w: float
    h: float


class BBoxIn(BBox):
    x: FrameCoordinate
    y: FrameCoordinate
    w: FrameCoordinate
    h: FrameCoordinate

    @model_validator(mode="after")
    def within_frame(self):
        if self.x + self.w > 1 + 1e-9 or self.y + self.h > 1 + 1e-9:
            raise ValueError("bounding box must fit inside the frame")
        return self


class EventOut(BaseModel):
    id: UUID
    seq: int
    camera_id: int
    area_id: int
    detected_at: datetime
    received_at: datetime
    confidence: float
    bbox: BBox | None
    zone_id: str | None
    config_version: int
    starred: bool
    has_clip: bool
    snapshot_url: str | None
    clip_url: str | None


class StreamEndpoint(BaseModel):
    whep_url: str
    hls_url: str
    token: str
    expires_at: datetime
    ready: bool = True


class StreamAccess(BaseModel):
    stream_id: int
    camera_name: str
    kind: CameraKind
    local: StreamEndpoint  # direct to the edge media server (same LAN)
    remote: StreamEndpoint  # via the cloud media server (public network)


class EdgeEventCreate(BaseModel):
    camera_id: int
    detected_at: AwareDatetime
    confidence: float = Field(ge=0, le=1)
    bbox: BBoxIn | None = None
    zone_id: ZoneId | None = None
    config_version: NonNegativeDbInteger
    snapshot_base64: str | None = None


class EdgeEventAck(BaseModel):
    id: UUID
    created: bool
    has_snapshot: bool
    has_clip: bool
    clip_upload_url: str


class ClipAck(BaseModel):
    id: UUID
    size_bytes: int


DetectionConfidence = Annotated[float, Field(ge=0, le=1, strict=True)]
CooldownSeconds = Annotated[int, Field(ge=0, le=2_147_483_647, strict=True)]
MinimumFrames = Annotated[int, Field(ge=1, le=2_147_483_647, strict=True)]


class DetectionSettings(BaseModel):
    confidence_threshold: DetectionConfidence = 0.5
    cooldown_seconds: CooldownSeconds = 20
    min_frames: MinimumFrames = 3


class DetectionPatch(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="forbid")

    confidence_threshold: DetectionConfidence
    cooldown_seconds: CooldownSeconds
    min_frames: MinimumFrames


class RetentionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)

    retention_days: int = Field(strict=True, ge=1, le=365)


class EdgeConfigPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detection: DetectionPatch = Field(default_factory=dict)


class AdminEdgeConfig(ORMOut):
    version: int
    detection: DetectionSettings
    updated_at: datetime


class EdgeCameraStatus(AreaCameraStatus):
    area_id: int


class EdgeConfigStatus(BaseModel):
    server_version: int
    device_version: int | None
    updated_at: datetime
    sync_status: Literal["in_sync", "pending", "offline", "unknown"]


class EdgeStatus(BaseModel):
    online: bool
    last_heartbeat: datetime | None
    uptime_seconds: int | None
    cameras: list[EdgeCameraStatus]
    configuration: EdgeConfigStatus | None = None


class EdgeCameraConfig(BaseModel):
    id: int
    name: str
    kind: CameraKind
    area_id: int
    enabled: bool
    rtsp_url: str | None  # None for the drone, which pushes to stream_path
    stream_path: str
    zones: list[Zone]


class EdgeConfig(BaseModel):
    version: int
    cameras: list[EdgeCameraConfig]
    detection: DetectionSettings
    retention_days: int


class HeartbeatCamera(BaseModel):
    camera_id: int
    streaming: bool


class HeartbeatIn(BaseModel):
    config_version: NonNegativeDbInteger | None = None
    uptime_seconds: NonNegativeDbInteger | None = None
    cameras: list[HeartbeatCamera] = Field(default_factory=list)


class HeartbeatOut(BaseModel):
    server_time: datetime
    latest_config_version: int
    config_changed: bool
