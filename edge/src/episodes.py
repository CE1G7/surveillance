"""Temporal episode state machine: N-of-M confirmation per (track_key, zone_id) and cooldown."""
import math
import os
from collections import deque
from dataclasses import dataclass, field

from data import Frame

CANDIDATE_SECONDS = float(os.environ.get("CANDIDATE_SECONDS", "2"))
POST_EMPTY_SECONDS = float(os.environ.get("POST_EMPTY_SECONDS", "3"))
WEAK_GRACE_SECONDS = float(os.environ.get("WEAK_GRACE_SECONDS", "1.5"))
ZONE_COOLDOWN = float(os.environ.get("ZONE_COOLDOWN", "0"))
EPS = 1e-6


@dataclass(frozen=True)
class Params:
    confidence_threshold: float = 0.5
    min_frames: int = 3
    cooldown_s: float = 20.0
    candidate_s: float = CANDIDATE_SECONDS
    exit_s: float = POST_EMPTY_SECONDS
    weak_grace_s: float = WEAK_GRACE_SECONDS
    zone_cooldown_s: float = ZONE_COOLDOWN

    def __post_init__(self):
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold outside [0, 1]")
        if int(self.min_frames) != self.min_frames or self.min_frames < 1:
            raise ValueError("min_frames must be an integer >= 1")
        if self.cooldown_s < 0 or self.zone_cooldown_s < 0:
            raise ValueError("cooldown must be >= 0")
        if self.candidate_s <= 0 or self.exit_s <= 0 or self.weak_grace_s <= 0:
            raise ValueError("candidate, exit and grace windows must be > 0")

    @property
    def window(self) -> int:
        return max(self.min_frames + 2, 5)

    @classmethod
    def for_camera(cls, detection, kind: str = "drone", **overrides):
        values = dict(confidence_threshold=float(detection.confidence_threshold),
                      min_frames=int(detection.min_frames), cooldown_s=float(detection.cooldown_seconds))
        values.update(overrides)
        return cls(**values)


@dataclass(eq=False)
class Episode:
    track_key: tuple
    zone_id: str | None
    version: int | None
    first_hit: Frame
    confirmed_at: float
    last_valid: float
    notified: bool
    reason: str | None = None
    session: object = None
    hits: int = 0
    exited_at: float | None = None

    @property
    def target(self) -> tuple:
        return (self.track_key, self.zone_id)


@dataclass(frozen=True)
class Decision:
    kind: str            # "confirm" | "extend" | "exit"
    episode: Episode
    frames: tuple = ()   # confirm: contributing hits oldest-first; extend: (hit,)


@dataclass(eq=False)
class _Candidate:
    track_key: tuple
    zone_id: str | None
    votes: deque = field(default_factory=deque)  # (mono, Frame | None)

    def count(self) -> int:
        return sum(1 for _, hit in self.votes if hit is not None)


class EpisodeMachine:
    """Confirms intrusions with N-of-M votes per ``(track_key, zone_id)`` and enforces cooldowns."""

    def __init__(self, camera_id: int, zonemap, params: Params, version: int | None):
        self.camera_id = camera_id
        self.zonemap = zonemap
        self.params = params
        self.version = version
        self.last_seen: dict[tuple, float] = {}     # track_key -> last seen monotonic time
        self.track_zone: dict[tuple, str | None] = {}
        self.candidates: dict[tuple, _Candidate] = {}
        self.episodes: dict[tuple, Episode] = {}
        self.cooldowns: dict[tuple, float] = {}
        self.zone_alerts: dict[str | None, float] = {}
        self.last_step: tuple[int, int] | None = None
        self.stats = dict(steps=0, repeated=0, candidates=0, expired=0, expired_votes=0,
                          confirmed=0, notified=0, suppressed_cooldown=0, suppressed_zone=0,
                          exits=0, suspended=0, zone_changes=0)

    def reconfigure(self, zonemap, params: Params, version: int | None, now: float) -> list[Decision]:
        """Apply a new configuration between frames: clear candidates, exit changed zones."""
        out: list[Decision] = []
        self.candidates.clear()

        def same(z):
            if z is None:
                return zonemap.whole_frame and self.zonemap.whole_frame
            old, new = self.zonemap.zone(z), zonemap.zone(z)
            return old is not None and new is not None and old.polygon == new.polygon

        for ep in list(self.episodes.values()):
            if not zonemap.active or not same(ep.zone_id):
                out.append(self._exit(ep, now))
        self.cooldowns = {t: v for t, v in self.cooldowns.items() if zonemap.active and same(t[1])}
        self.zone_alerts = {z: v for z, v in self.zone_alerts.items() if zonemap.active and same(z)}
        self.track_zone = {k: z for k, z in self.track_zone.items() if z is not None and zonemap.zone(z) is not None}
        self.zonemap, self.params, self.version = zonemap, params, version
        return out

    def observe(self, frame: Frame, size, tracked, now: float) -> list[Decision]:
        meta = frame.meta
        step = (meta.stream_epoch, meta.frame_id) if meta is not None else None
        if step is not None and self.last_step is not None and step <= self.last_step:
            self.stats["repeated"] += 1
            return []
        if step is not None:
            self.last_step = step
        self.stats["steps"] += 1
        p, zm = self.params, self.zonemap
        if not zm.active:
            self.stats["suspended"] += 1

        # 1. Best box per track_key in this frame
        best = {}
        for t in tracked:
            if t.key is None:
                continue
            box, _ = zm.box(t.obj, size)
            if box is not None and (t.key not in best or (t.obj.conf or 0) > (best[t.key][0].obj.conf or 0)):
                best[t.key] = (t, box)

        seen, hits, zones_now = set(), {}, {}
        for key, (t, box) in best.items():
            self.last_seen[key] = now
            seen.add(key)
            inside, zone_id = zm.assign(box, size, self.track_zone.get(key))
            self.track_zone[key] = zone_id if inside else None
            if inside:
                zones_now.setdefault(key, set()).add(zone_id)
            if inside and (t.obj.conf or 0) >= p.confidence_threshold - EPS:
                target = (key, zone_id)
                hits[target] = Frame(frame.id, None, [t.obj], frame.ts, meta=meta)

        out: list[Decision] = []
        # 2. Extend active episodes
        for target, ep in list(self.episodes.items()):
            hit = hits.pop(target, None)
            if hit is not None:
                ep.last_valid = now
                ep.hits += 1
                if ep.notified:
                    out.append(Decision("extend", ep, (hit,)))

        # 3. Advance existing candidates (1 vote per step, drop on zone change or expiry)
        for target, cand in list(self.candidates.items()):
            now_in = zones_now.get(cand.track_key)
            if now_in and cand.zone_id not in now_in:
                del self.candidates[target]
                self.stats["zone_changes"] += 1
                continue
            cand.votes.append((now, hits.get(target)))
            while len(cand.votes) > p.window or (cand.votes and now - cand.votes[0][0] > p.candidate_s + EPS):
                if cand.votes.popleft()[1] is not None:
                    self.stats["expired_votes"] += 1
            if cand.count() == 0 or (cand.track_key not in seen and now - self.last_seen.get(cand.track_key, now) > p.weak_grace_s):
                del self.candidates[target]
                self.stats["expired"] += 1

        # 4. Open new candidates and confirm any reaching N votes
        for target, hit in hits.items():
            if target not in self.candidates:
                self.candidates[target] = _Candidate(target[0], target[1], deque([(now, hit)]))
                self.stats["candidates"] += 1
        for target in list(hits):
            cand = self.candidates.get(target)
            if cand is not None and cand.count() >= p.min_frames:
                del self.candidates[target]
                out += self._confirm(cand, now)

        return out + self._expire(now)

    def tick(self, now: float) -> list[Decision]:
        out = self._expire(now)
        for target, cand in list(self.candidates.items()):
            while cand.votes and now - cand.votes[0][0] > self.params.candidate_s + EPS:
                if cand.votes.popleft()[1] is not None:
                    self.stats["expired_votes"] += 1
            if cand.count() == 0:
                del self.candidates[target]
                self.stats["expired"] += 1
        return out

    def close(self, now: float) -> list[Decision]:
        self.candidates.clear()
        return [self._exit(ep, now) for ep in list(self.episodes.values())]

    def _confirm(self, cand: _Candidate, now: float) -> list[Decision]:
        p = self.params
        frames = tuple(hit for _, hit in cand.votes if hit is not None)
        target = (cand.track_key, cand.zone_id)
        reason = None
        if (exited := self.cooldowns.get(target)) is not None and now - exited < p.cooldown_s:
            reason = "cooldown"
        elif p.zone_cooldown_s > 0 and now - self.zone_alerts.get(cand.zone_id, -math.inf) < p.zone_cooldown_s:
            reason = "zone"
        ep = Episode(cand.track_key, cand.zone_id, self.version, frames[0], now, now,
                     notified=(reason is None), reason=reason, hits=len(frames))
        self.episodes[target] = ep
        self.cooldowns.pop(target, None)
        self.stats["confirmed"] += 1
        if reason is not None:
            self.stats["suppressed_" + reason] += 1
            return []
        self.stats["notified"] += 1
        self.zone_alerts[cand.zone_id] = now
        return [Decision("confirm", ep, frames)]

    def _exit(self, ep: Episode, now: float) -> Decision:
        self.episodes.pop(ep.target, None)
        ep.exited_at = now
        self.cooldowns[ep.target] = now
        self.stats["exits"] += 1
        return Decision("exit", ep)

    def _expire(self, now: float) -> list[Decision]:
        p = self.params
        out = [self._exit(ep, now) for ep in list(self.episodes.values()) if now - ep.last_valid >= p.exit_s - EPS]
        self.cooldowns = {t: v for t, v in self.cooldowns.items() if now - v < max(p.cooldown_s, EPS)}
        if p.zone_cooldown_s > 0:
            self.zone_alerts = {z: v for z, v in self.zone_alerts.items() if now - v < p.zone_cooldown_s}
        keep = max(p.weak_grace_s, p.candidate_s)
        live = {ep.track_key for ep in self.episodes.values()} | {t[0] for t in self.cooldowns} | {c.track_key for c in self.candidates.values()}
        for key, ts in list(self.last_seen.items()):
            if key not in live and now - ts > keep:
                del self.last_seen[key]
                self.track_zone.pop(key, None)
        return out

    def metrics(self) -> dict:
        return dict(self.stats, candidates_open=len(self.candidates),
                    episodes_open=len(self.episodes), cooldowns=len(self.cooldowns))
