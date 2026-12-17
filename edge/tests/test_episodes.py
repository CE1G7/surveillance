"""Unit tests for the N-of-M temporal EpisodeMachine (per track_key and zone_id)."""
import pytest

from data import Frame, FrameMeta, Obj
from episodes import EpisodeMachine, Params
from tracking import Tracked
from zones import ZoneMap, validate_zones

SIZE = (1000, 1000)
LEFT = {"id": "left", "name": "L", "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
RIGHT = {"id": "right", "name": "R", "polygon": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}


def P(key, x=0.5, y=0.6, conf=0.9, gen=1, w=0.04, h=0.12):
    return ((gen, key), (1000 * (x - w / 2), 1000 * (y - h), 1000 * (x + w / 2), 1000 * y), conf)


class Cam:
    def __init__(self, kind="drone", zones=(), version=1, **params):
        self.zonemap = ZoneMap(kind, validate_zones(list(zones)))
        self.machine = EpisodeMachine(1, self.zonemap, Params(**params), version)
        self.t, self.fid = 100.0, 0
        self.alerts, self.extends, self.exits = [], [], []

    def _rec(self, decisions):
        for d in decisions:
            {"confirm": self.alerts, "extend": self.extends, "exit": self.exits}[d.kind].append(d)
        return decisions

    def frame(self, *people, dt=0.2, frame=None):
        if frame is None:
            meta = FrameMeta(1, 0, self.fid, self.t, 1.7e9 + self.t, *SIZE)
            frame = Frame(self.fid, None, ts=1.7e9 + self.t, meta=meta)
            self.fid += 1
        tracked = [Tracked(k, i, Obj(*b, 0, c), True) for i, (k, b, c) in enumerate(people)]
        out = self._rec(self.machine.observe(frame, SIZE, tracked, frame.meta.captured_mono))
        self.t += dt
        return out, frame

    def frames(self, n, *people, dt=0.2):
        for _ in range(n):
            self.frame(*people, dt=dt)

    def wait(self, seconds, step=1.0):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t = min(end, self.t + step)
            self._rec(self.machine.tick(self.t))


def test_params_and_n_of_m_with_interleaved_misses():
    assert [Params(min_frames=n).window for n in (1, 3, 4)] == [5, 5, 6]
    with pytest.raises(ValueError):
        Params(min_frames=0)

    cam = Cam(min_frames=3)
    _, first = cam.frame(P(1))
    cam.frame()
    cam.frame(P(1))
    cam.frame()
    assert cam.alerts == []
    cam.frame(P(1))
    (alert,) = cam.alerts
    assert [f.id for f in alert.frames] == [0, 2, 4] and alert.frames[0].ts == first.ts


def test_vote_expiry_repeated_frame_and_weak_grace():
    cam = Cam(min_frames=3)
    _, f0 = cam.frame(P(1))
    cam.frame(P(1), frame=f0)  # repeated ignored
    assert cam.machine.stats["repeated"] == 1 and cam.machine.stats["steps"] == 1
    cam.frames(15)             # > candidate_s -> expires
    cam.frames(2, P(1))
    assert cam.alerts == [] and cam.machine.stats["expired"] >= 1

    # Weak sightings keep candidate alive without voting
    weak = Cam(min_frames=2, candidate_s=5, weak_grace_s=1.0)
    weak.frame(P(1), dt=0.5)
    for _ in range(3):
        weak.frame(P(1, conf=0.3), dt=0.5)
    weak.frame(P(1), dt=0.5)
    assert len(weak.alerts) == 1 and [f.id for f in weak.alerts[0].frames] == [0, 4]


def test_episode_lifecycle_timer_exit_and_cooldown():
    cam = Cam(min_frames=2, cooldown_s=20)
    cam.frames(4, P(1))
    assert len(cam.alerts) == 1 and len(cam.extends) == 2 and cam.exits == []
    cam.wait(2.0)
    cam.frames(2, P(1))  # brief drop < exit_s keeps same episode
    assert len(cam.alerts) == 1 and len(cam.extends) == 4
    cam.wait(3.2, step=0.2)
    assert len(cam.exits) == 1

    # Return within cooldown is silenced; after exit + cooldown it re-arms
    cam.frames(3, P(1))
    assert len(cam.alerts) == 1 and cam.machine.stats["suppressed_cooldown"] == 1
    cam.wait(4)
    cam.wait(21)
    cam.frames(2, P(1))
    assert len(cam.alerts) == 2


def test_zone_separation_optional_zone_cooldown_and_reconfigure():
    cam = Cam(kind="fixed", zones=[LEFT, RIGHT], min_frames=2)
    cam.frames(2, P(1, x=0.3))
    cam.frames(2, P(1, x=0.8))
    assert [a.episode.zone_id for a in cam.alerts] == ["left", "right"]

    # Reconfigure keeps unchanged left, exits changed right, clears candidates
    moved_right = dict(RIGHT, polygon=[[0.6, 0], [1, 0], [1, 1], [0.6, 1]])
    zm2 = ZoneMap("fixed", validate_zones([LEFT, moved_right]))
    out = cam.machine.reconfigure(zm2, Params(min_frames=2), 2, cam.t)
    assert [(d.kind, d.episode.zone_id) for d in out] == [("exit", "right")]
    assert len(cam.machine.close(cam.t)) == 1 and cam.machine.episodes == {}

    quiet = Cam(min_frames=2, zone_cooldown_s=30)
    quiet.frames(2, P(1, x=0.2))
    quiet.frames(2, P(1, x=0.2), P(2, x=0.8))
    assert len(quiet.alerts) == 1 and quiet.machine.stats["suppressed_zone"] == 1
