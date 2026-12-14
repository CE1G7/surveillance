"""P1-04 / P1-05 / P1-07 / P1-12: the temporal state machine, fed with synthetic
tracks on a fake monotonic timeline (the tracker itself is covered in test_tracking)."""
import pytest

from data import Frame, FrameMeta, Obj
from episodes import EpisodeMachine, Params
from tracking import Tracked
from zones import ZoneMap, validate_zones

SIZE = (1000, 1000)
LEFT = {"id": "left", "name": "L", "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
RIGHT = {"id": "right", "name": "R", "polygon": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}


def P(key, x=0.5, y=0.6, conf=0.9, gen=1, w=0.04, h=0.12):
    """A person: track ``key`` with bottom centre at (x, y), normalised."""
    return ((gen, key), (1000 * (x - w / 2), 1000 * (y - h), 1000 * (x + w / 2), 1000 * y), conf)


class Cam:
    def __init__(self, kind="drone", zones=(), version=1, **params):
        self.zonemap = ZoneMap(kind, validate_zones(list(zones)))
        self.machine = EpisodeMachine(1, self.zonemap, Params(**params), version)
        self.t, self.fid, self.epoch = 100.0, 0, 0
        self.alerts = []      # confirm decisions
        self.extends = []
        self.exits = []

    def _record(self, decisions):
        for d in decisions:
            {"confirm": self.alerts, "extend": self.extends, "exit": self.exits}[d.kind].append(d)
        return decisions

    def frame(self, *people, dt=0.2, frame=None):
        if frame is None:
            meta = FrameMeta(1, self.epoch, self.fid, self.t, 1.7e9 + self.t, *SIZE)
            frame = Frame(self.fid, None, ts=1.7e9 + self.t, meta=meta)
            self.fid += 1
        tracked = [Tracked(key, i, Obj(*box, 0, conf), True) for i, (key, box, conf) in enumerate(people)]
        out = self._record(self.machine.observe(frame, SIZE, tracked, frame.meta.captured_mono))
        self.t += dt
        return out, frame

    def frames(self, n, *people, dt=0.2):
        for _ in range(n):
            self.frame(*people, dt=dt)

    def wait(self, seconds, step=1.0):
        """Time passes without frames: only the timers run."""
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t = min(end, self.t + step)
            self._record(self.machine.tick(self.t))

    @property
    def stats(self):
        return self.machine.stats


def test_params_validation_and_window():
    assert [Params(min_frames=n).window for n in (1, 3, 4)] == [5, 5, 6]
    for bad in (dict(min_frames=0), dict(confidence_threshold=1.5), dict(cooldown_s=-1)):
        with pytest.raises(ValueError):
            Params(**bad)


def test_n_of_m_with_interleaved_misses_and_first_hit_time():
    cam = Cam(min_frames=3)
    _, first = cam.frame(P(1))
    cam.frame()
    cam.frame(P(1))
    cam.frame()
    assert cam.alerts == []
    cam.frame(P(1))
    (alert,) = cam.alerts
    assert [f.id for f in alert.frames] == [0, 2, 4]
    assert alert.frames[0].ts == first.ts and alert.episode.version == 1 and alert.episode.zone_id is None


def test_votes_expire_by_time_and_a_pause_never_joins_hits():
    cam = Cam(min_frames=3)
    cam.frames(2, P(1))
    cam.frames(15)            # 3 s without the person
    cam.frame(P(1))
    assert cam.alerts == [] and cam.stats["expired"] >= 1
    cam.frames(2, P(1))
    assert [f.id for f in cam.alerts[0].frames] == [17, 18, 19]


def test_slow_cadence_records_the_expiry_instead_of_confirming():
    cam = Cam(min_frames=3)
    cam.frames(5, P(1), dt=1.5)  # hits 1.5 s apart: never 3 within 2 s
    assert cam.alerts == [] and cam.stats["expired_votes"] >= 1


def test_repeated_frame_adds_no_vote():
    cam = Cam(min_frames=2)
    _, frame = cam.frame(P(1))
    cam.frame(P(1), frame=frame)
    cam.frame(P(1), frame=frame)
    assert cam.alerts == [] and cam.stats["repeated"] == 2 and cam.stats["steps"] == 1
    cam.frame(P(1))
    assert len(cam.alerts) == 1


def test_p1_04_alert_threshold_boundary_and_weak_band():
    cam = Cam(min_frames=2)
    cam.frames(10, P(1, conf=0.49))         # tracked but below the alert threshold
    assert cam.alerts == [] and cam.machine.candidates == {}
    cam.frames(2, P(1, conf=0.50))          # exactly the threshold votes
    assert len(cam.alerts) == 1


def test_p1_04_weak_sightings_sustain_a_candidate_but_never_vote():
    weak = Cam(min_frames=2, candidate_s=5, weak_grace_s=1.0)
    weak.frame(P(1), dt=0.5)
    for _ in range(3):
        weak.frame(P(1, conf=0.3), dt=0.5)  # second-association band: kept, no vote
    weak.frame(P(1), dt=0.5)
    assert len(weak.alerts) == 1 and [f.id for f in weak.alerts[0].frames] == [0, 4]

    lost = Cam(min_frames=2, candidate_s=5, weak_grace_s=1.0)
    lost.frame(P(1), dt=0.5)
    lost.frames(3, dt=0.5)                   # not seen at all for 1.5 s > grace
    lost.frame(P(1), dt=0.5)
    assert lost.alerts == [] and lost.stats["expired"] == 1


def test_p1_04_confirmation_is_lost_when_only_weak_evidence_follows():
    cam = Cam(min_frames=3)
    cam.frames(2, P(1))
    cam.frames(12, P(1, conf=0.3))           # 2.4 s weak: the two votes expire
    cam.frame(P(1))
    assert cam.alerts == []


def test_one_alert_presence_through_short_drops_and_exit_on_the_timer():
    cam = Cam(min_frames=3)
    cam.frames(3, P(1))
    cam.frames(5, P(1))
    cam.wait(2.0)                            # a 2 s drop without frames
    cam.frames(3, P(1))
    assert len(cam.alerts) == 1 and len(cam.extends) == 8 and cam.exits == []
    cam.wait(2.7, step=0.1)                  # 2.9 s since the last valid hit
    assert cam.exits == []
    cam.wait(0.4, step=0.1)                  # 3 s without valid evidence, no frame needed
    assert len(cam.exits) == 1 and cam.exits[0].episode is cam.alerts[0].episode


def test_p1_05_rearm_only_after_stable_exit_and_cooldown():
    cam = Cam(min_frames=2, cooldown_s=20)
    cam.frames(3, P(1))
    cam.wait(4)                              # stable exit
    cam.frames(3, P(1))                      # back within the cooldown: followed silently
    assert len(cam.alerts) == 1 and cam.stats["suppressed_cooldown"] == 1
    cam.wait(4)                              # exits again: the cooldown restarts here
    cam.wait(18)
    cam.frames(3, P(1))
    assert len(cam.alerts) == 1
    cam.wait(4)
    cam.wait(21)
    cam.frames(2, P(1))
    assert len(cam.alerts) == 2


def test_p1_05_zone_change_is_its_own_episode():
    cam = Cam(kind="fixed", zones=[LEFT, RIGHT], min_frames=2, static=False)
    cam.frames(3, P(1, x=0.3))
    cam.frames(3, P(1, x=0.8))
    assert [a.episode.zone_id for a in cam.alerts] == ["left", "right"]
    cam.wait(3.5, step=0.5)
    assert {e.episode.zone_id for e in cam.exits} == {"left", "right"}


def test_p1_05_outside_every_zone_counts_as_a_miss():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=3, static=False)
    cam.frame(P(1, x=0.3))
    cam.frame(P(1, x=0.7))
    cam.frame(P(1, x=0.3))
    cam.frame(P(1, x=0.7))
    assert cam.alerts == []
    cam.frame(P(1, x=0.3))
    assert len(cam.alerts) == 1 and cam.alerts[0].episode.zone_id == "left"


def test_p1_05_id_change_after_occlusion_is_reassociated():
    cam = Cam(min_frames=2)
    cam.frames(3, P(1, x=0.40))
    cam.frames(2)                            # occlusion: 0.4 s
    cam.frames(4, P(7, x=0.42))              # the tracker issues a new id nearby
    assert len(cam.alerts) == 1 and cam.stats["reassociated"] == 1
    assert len(cam.extends) == 1 + 4         # the new id extends the same episode


def test_p1_05_two_people_crossing_are_never_merged():
    cam = Cam(min_frames=2)
    for k in range(10):                      # walking towards each other and crossing
        a, b = 0.3 + 0.04 * k, 0.7 - 0.04 * k
        cam.frame(P(1, x=a), P(2, x=b))
    assert len(cam.alerts) == 2
    assert cam.alerts[0].episode.identity is not cam.alerts[1].episode.identity
    cam.frames(3, P(2, x=0.66), P(1, x=0.34))  # the tracker swaps their ids: no new alert
    assert len(cam.alerts) == 2 and cam.stats["reassociated"] == 0


def test_p1_05_ambiguous_reappearance_is_not_merged():
    cam = Cam(min_frames=2)
    cam.frames(3, P(1, x=0.48), P(2, x=0.52))
    cam.frame()                               # both lost
    cam.frames(3, P(9, x=0.50))               # one new id, compatible with both
    assert cam.stats["reassociated"] == 0 and cam.stats["ambiguous"] >= 1
    assert len(cam.alerts) == 3               # an extra alert rather than a wrong merge


def test_p1_05_brief_reconnection_restarts_ids_without_a_new_alert():
    cam = Cam(min_frames=2)
    cam.frames(3, P(1, x=0.5))
    cam.epoch += 1
    cam.fid = 0
    cam.frames(3, P(1, x=0.51, gen=2))        # ids restart at 1 in a new generation
    assert len(cam.alerts) == 1 and cam.stats["reassociated"] == 1
    cam.frames(3, P(2, x=0.1, gen=2))         # someone far away is someone else
    assert len(cam.alerts) == 2


def test_zone_cooldown_is_off_by_default_and_optional():
    cam = Cam(min_frames=2)
    cam.frames(2, P(1, x=0.2))
    cam.frames(2, P(1, x=0.2), P(2, x=0.8))
    assert len(cam.alerts) == 2
    quiet = Cam(min_frames=2, zone_cooldown_s=30)
    quiet.frames(2, P(1, x=0.2))
    quiet.frames(2, P(1, x=0.2), P(2, x=0.8))
    assert len(quiet.alerts) == 1 and quiet.stats["suppressed_zone"] == 1


def test_p1_07_static_person_then_another_person_in_the_same_place():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=3, cooldown_s=20, static=True, static_s=60)
    spot = dict(x=0.3, y=0.7)
    cam.frames(71, P(1, **spot), dt=1.0)      # motionless for 70 s: one alert
    assert len(cam.alerts) == 1
    cam.frames(25, dt=1.0)                    # detector loses it: exit and cooldown pass
    assert len(cam.exits) == 1
    cam.frames(5, P(2, **spot), dt=1.0)       # same box again, no motion: a repetition
    assert len(cam.alerts) == 1 and cam.stats["suppressed_static"] == 1
    cam.frames(8, dt=1.0)                     # leaves
    for k in range(6):                        # another person walks in...
        cam.frame(P(3, x=0.05 + 0.05 * k, y=0.7), dt=1.0)
    cam.frames(5, P(3, **spot), dt=1.0)       # ...and stands on the same spot
    assert len(cam.alerts) == 2               # the first alert stays, the new person alerts
    assert cam.alerts[0].episode.notified and cam.alerts[1].episode.identity is not cam.alerts[0].episode.identity


def test_p1_07_first_alert_of_a_motionless_person_is_never_suppressed_nor_forever():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=2, cooldown_s=5, static=True, static_s=60)
    spot = dict(x=0.3, y=0.7)
    cam.frames(3, P(1, **spot), dt=1.0)
    assert len(cam.alerts) == 1                # immobile from the first frame: still alerted
    cam.frames(65, P(1, **spot), dt=1.0)
    cam.frames(70, dt=1.0)                     # the place stays empty for longer than 60 s
    cam.frames(3, P(5, **spot), dt=1.0)        # the record is forgotten: a new alert
    assert len(cam.alerts) == 2 and cam.stats["suppressed_static"] == 0


def test_p1_07_short_stillness_is_not_a_static_repetition():
    cam = Cam(kind="fixed", zones=[LEFT], min_frames=2, cooldown_s=5, static=True, static_s=60)
    cam.frames(10, P(1, x=0.3, y=0.7), dt=1.0)
    cam.frames(10, dt=1.0)
    cam.frames(3, P(2, x=0.3, y=0.7), dt=1.0)
    assert len(cam.alerts) == 2


def test_p1_08_reconfiguration_never_mixes_votes_between_versions():
    cam = Cam(min_frames=3)
    cam.frames(2, P(1))
    zm = ZoneMap("drone", ())
    assert cam.machine.reconfigure(zm, Params(min_frames=3), 2, cam.t) == []
    cam.frame(P(1))
    assert cam.alerts == []
    cam.frames(2, P(1))
    assert len(cam.alerts) == 1 and cam.alerts[0].episode.version == 2


def test_p1_08_reconfiguration_keeps_unchanged_zones_and_ends_changed_ones():
    cam = Cam(kind="fixed", zones=[LEFT, RIGHT], min_frames=2, static=False)
    cam.frames(2, P(1, x=0.3), P(2, x=0.8))
    assert len(cam.alerts) == 2
    moved_right = dict(RIGHT, polygon=[[0.6, 0], [1, 0], [1, 1], [0.6, 1]])
    renamed_left = dict(LEFT, name="Renamed")
    zm = ZoneMap("fixed", validate_zones([renamed_left, moved_right]))
    out = cam.machine.reconfigure(zm, Params(min_frames=2, static=False), 2, cam.t)
    assert [(d.kind, d.episode.zone_id) for d in out] == [("exit", "right")]
    cam.frames(2, P(1, x=0.3), P(2, x=0.8))
    assert len(cam.alerts) == 3                # right re-alerts under v2, left continues
    assert cam.alerts[-1].episode.version == 2 and cam.alerts[-1].episode.zone_id == "right"
    suspended = ZoneMap("fixed", ())
    out = cam.machine.reconfigure(suspended, Params(min_frames=2), 3, cam.t)
    assert {d.episode.zone_id for d in out} == {"left", "right"} and cam.machine.episodes == {}


def test_timers_expire_candidates_and_purge_identities_without_frames():
    cam = Cam(min_frames=3)
    cam.frame(P(1))
    assert cam.machine.candidates
    cam.wait(3)
    assert cam.machine.candidates == {} and cam.machine.identities == {}
    assert cam.machine.close(cam.t) == []


def test_close_ends_episodes_and_drops_candidates():
    cam = Cam(min_frames=2)
    cam.frames(2, P(1, x=0.2))
    cam.frame(P(2, x=0.8))
    out = cam.machine.close(cam.t)
    assert [d.kind for d in out] == ["exit"] and cam.machine.candidates == {}
