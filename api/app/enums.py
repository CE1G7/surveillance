from enum import Enum


class Role(str, Enum):
    operator = "operator"
    admin = "admin"


class CameraKind(str, Enum):
    fixed = "fixed"
    drone = "drone"
