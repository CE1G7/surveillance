"""Temporal episode state machine: N-of-M confirmation per (track_key, zone_id) and cooldown."""
import os
from collections import deque
from dataclasses import dataclass

from data import Frame

CANDIDATE_SECONDS = float(os.environ.get("CANDIDATE_SECONDS", "2"))
POST_EMPTY_SECONDS = float(os.environ.get("POST_EMPTY_SECONDS", "3"))
EPS = 1e-6


@dataclass(frozen=True)
class Params:
    confidence_threshold: float = 0.5
    min_frames: int = 3
    cooldown_s: float = 20.0
    candidate_s: float = CANDIDATE_SECONDS
    exit_s: float = POST_EMPTY_SECONDS

    def __post_init__(self):
        if not (0.0 <= self.confidence_threshold <= 1.0) or self.min_frames < 1 or int(self.min_frames) != self.min_frames:
            raise ValueError("invalid confidence_threshold or min_frames")
        if self.cooldown_s < 0 or self.candidate_s <= 0 or self.exit_s <= 0:
            raise ValueError("invalid cooldown, candidate or exit window")

    @property
    def window(self) -> int:
        return max(self.min_frames + 2, 5)

    @classmethod
    def for_camera(cls, detection, kind: str = "drone", **overrides):
        return cls(confidence_threshold=float(detection.confidence_threshold),
                   min_frames=int(detection.min_frames), cooldown_s=float(detection.cooldown_seconds), **overrides)


@dataclass(eq=False)
class Episode:
    track_key: tuple
    zone_id: str | None
    version: int | None
    last_valid: float
    notified: bool
    session: object = None

    @property
    def target(self) -> tuple:
        return (self.track_key, self.zone_id)


@dataclass(frozen=True)
class Decision:
    kind: str            # "confirm" | "extend" | "exit"
    episode: Episode
    frames: tuple = ()


class EpisodeMachine:
    """Confirms intrusions with N-of-M votes per ``(track_key, zone_id)`` and enforces cooldowns."""

    def __init__(self, camera_id: int, zonemap, params: Params, version: int | None):
        self.camera_id, self.zonemap, self.params, self.version = camera_id, zonemap, params, version
        self.candidates: dict[tuple, deque] = {}     # (track_key, zone_id) -> deque[(mono, Frame | None)]
        self.episodes: dict[tuple, Episode] = {}
        self.cooldowns: dict[tuple, float] = {}
        self.stats = dict(steps=0, expired=0, confirmed=0, notified=0, suppressed_cooldown=0, exits=0)

    def reconfigure(self, zonemap, params: Params, version: int | None, now: float) -> list[Decision]:
        out = self.close(now)
        self.cooldowns.clear()
        self.zonemap, self.params, self.version = zonemap, params, version
        return out

    def _trim_candidate(self, target: tuple, votes: deque, now: float) -> None:
        while len(votes) > self.params.window or (votes and now - votes[0][0] > self.params.candidate_s + EPS):
            votes.popleft()
        if not any(hit is not None for _, hit in votes):
            del self.candidates[target]
            self.stats["expired"] += 1

    def observe(self, frame: Frame, size, tracked, now: float) -> list[Decision]:
        self.stats["steps"] += 1
        p, zm, meta = self.params, self.zonemap, frame.meta

        # 1. Best box per track_key in this frame
        best = {}
        for t in tracked:
            if t.key is None:
                continue
            box, _ = zm.box(t.obj, size)
            if box is not None and (t.key not in best or (t.obj.conf or 0) > (best[t.key][0].obj.conf or 0)):
                best[t.key] = (t, box)

        hits, zones_now = {}, {}
        for key, (t, box) in best.items():
            inside, zone_id = zm.assign(box, size)
            if inside:
                zones_now.setdefault(key, set()).add(zone_id)
                if (t.obj.conf or 0) >= p.confidence_threshold - EPS:
                    hits[(key, zone_id)] = Frame(frame.id, None, [t.obj], frame.ts, meta=meta)

        out: list[Decision] = []
        # 2. Extend active episodes
        for target, ep in list(self.episodes.items()):
            if (hit := hits.pop(target, None)) is not None:
                ep.last_valid = now
                if ep.notified:
                    out.append(Decision("extend", ep, (hit,)))

        # 3. Advance existing candidates (drop on zone change or expiry)
        for target, votes in list(self.candidates.items()):
            track_key, zone_id = target
            if (now_in := zones_now.get(track_key)) and zone_id not in now_in:
                del self.candidates[target]
                continue
            votes.append((now, hits.get(target)))
            self._trim_candidate(target, votes, now)

        # 4. Open new candidates and confirm any reaching N votes
        for target, hit in hits.items():
            if target not in self.candidates:
                self.candidates[target] = deque([(now, hit)])
        for target in list(hits):
            if (votes := self.candidates.get(target)) is not None and sum(1 for _, h in votes if h is not None) >= p.min_frames:
                del self.candidates[target]
                out += self._confirm(target, votes, now)

        return out + self._expire(now)

    def tick(self, now: float) -> list[Decision]:
        out = self._expire(now)
        for target, votes in list(self.candidates.items()):
            self._trim_candidate(target, votes, now)
        return out

    def close(self, now: float) -> list[Decision]:
        self.candidates.clear()
        return [self._exit(ep, now) for ep in list(self.episodes.values())]

    def _confirm(self, target: tuple, votes: deque, now: float) -> list[Decision]:
        frames = tuple(hit for _, hit in votes if hit is not None)
        exited = self.cooldowns.get(target)
        in_cooldown = exited is not None and now - exited < self.params.cooldown_s
        ep = Episode(target[0], target[1], self.version, now, notified=not in_cooldown)
        self.episodes[target] = ep
        self.cooldowns.pop(target, None)
        self.stats["confirmed"] += 1
        if in_cooldown:
            self.stats["suppressed_cooldown"] += 1
            return []
        self.stats["notified"] += 1
        return [Decision("confirm", ep, frames)]

    def _exit(self, ep: Episode, now: float) -> Decision:
        self.episodes.pop(ep.target, None)
        self.cooldowns[ep.target] = now
        self.stats["exits"] += 1
        return Decision("exit", ep)

    def _expire(self, now: float) -> list[Decision]:
        p = self.params
        out = [self._exit(ep, now) for ep in list(self.episodes.values()) if now - ep.last_valid >= p.exit_s - EPS]
        self.cooldowns = {t: v for t, v in self.cooldowns.items() if now - v < max(p.cooldown_s, EPS)}
        return out
