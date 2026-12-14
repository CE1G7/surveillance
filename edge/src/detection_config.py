from dataclasses import dataclass, field


@dataclass(frozen=True)
class DetectionSettings:
    # Before the first successful fetch, preserve the edge's original behavior.
    confidence_threshold: float | None = None
    cooldown_seconds: int = 0
    min_frames: int = 1


@dataclass(frozen=True)
class AppliedConfig:
    version: int = 0
    detection: DetectionSettings = field(default_factory=DetectionSettings)

    @classmethod
    def from_response(cls, body: dict):
        version = body["version"]
        detection = body["detection"]
        confidence = detection["confidence_threshold"]
        cooldown = detection["cooldown_seconds"]
        min_frames = detection["min_frames"]
        if type(version) is not int or version < 1:
            raise ValueError("invalid edge config version")
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError("invalid detection confidence threshold")
        if type(cooldown) is not int or cooldown < 0:
            raise ValueError("invalid detection cooldown")
        if type(min_frames) is not int or min_frames < 1:
            raise ValueError("invalid detection minimum frames")
        return cls(version, DetectionSettings(confidence, cooldown, min_frames))
