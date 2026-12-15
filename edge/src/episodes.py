"""Temporal decision of one camera: N-of-M confirmation per identity and zone,
one alert per episode, stable exit, cooldown and conservative re-association.

Vocabulary
    *track key*   ``(generation, track_id)`` from :mod:`tracking`; ids restart after
                  a reconnection, so keys never compare across generations.
    *identity*    one person as far as the edge can tell: one or more track keys
                  joined by a strict one-to-one re-association.
    *target*      ``(identity, zone_id)``; ``zone_id`` is None for a drone watching
                  the whole frame.

Rules (``N = min_frames``, ``M = max(N + 2, 5)``):

1. Every *new* analysed frame is one step. A target gets at most one vote per
   step: 1 when its identity is in that zone with ``conf >= confidence_threshold``,
   0 otherwise (miss, weak detection, outside). Repeated frames add nothing.
2. Votes older than ``candidate_s`` (monotonic) are dropped with the M-window, so a
   long pause or a zone change never joins unrelated hits. An identity not seen at
   all for ``weak_grace_s`` loses its candidacy; weak detections keep it alive but
   never vote. Confirmation needs N votes *and* a valid hit in the current frame.
3. Confirmation emits one alert (one UUID). ``detected_at`` is the first valid hit
   that contributed. The episode lasts while valid evidence keeps arriving and
   exits after ``exit_s`` without it, evaluated on a monotonic timer even without
   frames. Exit, end of the clip (EventManager) and cooldown are separate.
4. After a stable exit the target re-arms only once ``cooldown_s`` has passed. A
   return within it is followed silently and restarts the cooldown at its exit.
5. A new track key is joined to a recent identity only when time, position and
   movement are compatible and the match is unique on both sides; an identity
   still visible in the same frame is never a candidate, so two people are never
   merged. An identity has exactly one active track key: the key it replaced is
   retired, so if it shows up again next to the new one it is someone else, and
   the key map stays bounded however many times the tracker renumbers a person.
   ``zone_cooldown_s`` (0 by default) silences a whole zone after an alert.
6. :class:`StaticSuppressor` (fixed cameras) only silences the *repetition* of an
   already notified, motionless episode (immobile for ``static_s`` since its last
   movement). An identity seen moving is never suppressed, and a record not seen
   for ``static_s`` is forgotten, so a place is never silenced for good. A
   suppressed episode whose subject then moves away from the suppressed position
   is promoted: it raises its alert, stamped with the configuration version in
   force when the promotion is decided (not the one it was suppressed under).
7. Votes never add up across zones: an identity seen unambiguously inside another
   zone (after border hysteresis) drops its candidacy in the previous one. Being
   outside every zone is only a miss.
"""
import math
import os
from collections import deque
from dataclasses import dataclass, field

from data import Frame

CANDIDATE_SECONDS = float(os.environ.get("CANDIDATE_SECONDS", "2"))
POST_EMPTY_SECONDS = float(os.environ.get("POST_EMPTY_SECONDS", "3"))
WEAK_GRACE_SECONDS = float(os.environ.get("WEAK_GRACE_SECONDS", "1.5"))
REASSOC_SECONDS = float(os.environ.get("REASSOC_SECONDS", "3"))
REASSOC_DISTANCE = float(os.environ.get("REASSOC_DISTANCE", "0.05"))
REASSOC_SPEED = float(os.environ.get("REASSOC_SPEED", "0.15"))   # frame widths per second
REASSOC_MAX_EXTRA = 0.10   # cap of the speed allowance, so a long gap never matches anyone
ZONE_COOLDOWN = float(os.environ.get("ZONE_COOLDOWN", "0"))
STATIC_FP_SECONDS = float(os.environ.get("STATIC_FP_SECONDS", "60"))
STATIC_IOU = float(os.environ.get("STATIC_IOU", "0.85"))
STATIC_SHIFT = float(os.environ.get("STATIC_SHIFT", "0.02"))
EPS = 1e-6


@dataclass(frozen=True)
class Params:
    confidence_threshold: float = 0.5
    min_frames: int = 3
    cooldown_s: float = 20.0
    candidate_s: float = CANDIDATE_SECONDS
    exit_s: float = POST_EMPTY_SECONDS
    weak_grace_s: float = WEAK_GRACE_SECONDS
    reassoc_s: float = REASSOC_SECONDS
    reassoc_distance: float = REASSOC_DISTANCE
    reassoc_speed: float = REASSOC_SPEED
    zone_cooldown_s: float = ZONE_COOLDOWN
    static: bool = False
    static_s: float = STATIC_FP_SECONDS
    static_iou: float = STATIC_IOU
    static_shift: float = STATIC_SHIFT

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
    def for_camera(cls, detection, kind: str, **overrides):
        """From the applied configuration's ``detection`` block."""
        values = dict(confidence_threshold=float(detection.confidence_threshold),
                      min_frames=int(detection.min_frames), cooldown_s=float(detection.cooldown_seconds),
                      static=kind == "fixed")
        values.update(overrides)
        return cls(**values)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _moved(anchor, box, min_iou, shift) -> bool:
    (ax, ay), (bx, by) = _centre(anchor), _centre(box)
    return iou(anchor, box) < min_iou or math.hypot(bx - ax, by - ay) > shift


class Identity:
    _ids = 0

    def __init__(self, now, point, box):
        Identity._ids += 1
        self.id = Identity._ids
        self.keys = set()
        self.first_seen = now
        self.last_seen = now
        self.point = point
        self.velocity = (0.0, 0.0)
        self.anchor = box          # normalised box at the last movement
        self.box = box
        self.still_since = now     # monotonic time of the last movement
        self.moved = False         # ever moved beyond the static tolerance

    def see(self, now, point, box, params: Params):
        dt = now - self.last_seen
        if dt > EPS and self.point is not None:
            v = ((point[0] - self.point[0]) / dt, (point[1] - self.point[1]) / dt)
            self.velocity = (0.5 * self.velocity[0] + 0.5 * v[0], 0.5 * self.velocity[1] + 0.5 * v[1])
        if _moved(self.anchor, box, params.static_iou, params.static_shift):
            self.anchor, self.still_since, self.moved = box, now, True
        self.last_seen, self.point, self.box = now, point, box

    def predicted(self, now):
        dt = max(0.0, now - self.last_seen)
        return (self.point[0] + self.velocity[0] * dt, self.point[1] + self.velocity[1] * dt)


@dataclass(eq=False)
class Episode:
    identity: Identity
    zone_id: str | None
    version: int | None
    first_hit: Frame
    confirmed_at: float
    last_valid: float
    notified: bool                 # False: followed silently (cooldown or static repetition)
    reason: str | None = None      # why it was not notified
    session: object = None         # EventManager session, set by the worker
    hits: int = 0
    exited_at: float | None = None
    suppressed_box: tuple | None = None  # static suppression: where its subject stood

    @property
    def target(self):
        return (self.identity, self.zone_id)


@dataclass(frozen=True)
class Decision:
    kind: str                      # "confirm" | "extend" | "exit"
    episode: Episode
    frames: tuple = ()             # confirm: contributing hits, oldest first; extend: the hit


@dataclass(eq=False)
class _Candidate:
    identity: Identity
    zone_id: str | None
    votes: deque = field(default_factory=deque)   # (mono, Frame | None), oldest first
    boxes: list = field(default_factory=list)

    def count(self):
        return sum(1 for _, hit in self.votes if hit is not None)


@dataclass(eq=False)
class _StaticRecord:
    zone_id: str | None
    box: tuple
    still_since: float
    last_seen: float


class StaticSuppressor:
    """Repetitions of already notified, motionless episodes (fixed CCTV)."""

    def __init__(self, seconds=STATIC_FP_SECONDS, min_iou=STATIC_IOU, shift=STATIC_SHIFT):
        self.seconds = float(seconds)
        self.min_iou = float(min_iou)
        self.shift = float(shift)
        self.records = []

    def notified(self, zone_id, identity: Identity, now):
        """An alert was sent: remember where and since when its subject is still."""
        self.records.append(_StaticRecord(zone_id, identity.box, identity.still_since, now))

    def observe(self, zone_id, box, now):
        """A valid sighting: refreshes records it still matches, or marks movement."""
        for rec in self.records:
            if rec.zone_id != zone_id:
                continue
            if iou(rec.box, box) >= self.min_iou:
                if _moved(rec.box, box, self.min_iou, self.shift):
                    rec.box, rec.still_since = box, now
                rec.last_seen = now

    def suppress(self, zone_id, identity: Identity, now) -> bool:
        if identity.moved:
            return False  # someone who walked in is a new person, never a repetition
        for rec in self.records:
            if (rec.zone_id == zone_id and iou(rec.box, identity.box) >= self.min_iou
                    and now - rec.still_since >= self.seconds):
                return True
        return False

    def purge(self, now):
        self.records = [r for r in self.records if now - r.last_seen <= self.seconds]


class EpisodeMachine:
    def __init__(self, camera_id, zonemap, params: Params, version: int | None):
        self.camera_id = camera_id
        self.zonemap = zonemap
        self.params = params
        self.version = version
        self.identities = {}       # track key -> Identity
        self.track_zone = {}       # track key -> zone id of the previous frame (hysteresis)
        self.candidates = {}       # target -> _Candidate
        self.episodes = {}         # target -> Episode (active)
        self.cooldowns = {}        # target -> monotonic time of the stable exit
        self.zone_alerts = {}      # zone id -> monotonic time of the last alert
        self.static = StaticSuppressor(params.static_s, params.static_iou, params.static_shift)
        self.last_step = None      # (epoch, frame_id) of the newest analysed frame
        self.stats = dict(steps=0, repeated=0, candidates=0, expired=0, expired_votes=0, confirmed=0, notified=0,
                          suppressed_cooldown=0, suppressed_zone=0, suppressed_static=0, promoted_static=0,
                          exits=0, reassociated=0, retired_keys=0, ambiguous=0, suspended=0, zone_changes=0)

    # --- configuration -----------------------------------------------------------

    def reconfigure(self, zonemap, params: Params, version, now) -> list:
        """A new applied configuration, between frames. Candidates never mix
        configurations; an episode survives only if its zone is unchanged.

        Transactional: if it raises, the machine is exactly as before (same
        configuration, candidates, episodes, cooldowns) and nothing was decided."""
        saved = self._snapshot()
        try:
            return self._reconfigure(zonemap, params, version, now)
        except BaseException:
            self._rollback(saved)
            raise

    def _snapshot(self):
        return dict(zonemap=self.zonemap, params=self.params, version=self.version,
                    candidates=dict(self.candidates), episodes=dict(self.episodes),
                    exited={ep: ep.exited_at for ep in self.episodes.values()}, cooldowns=dict(self.cooldowns),
                    zone_alerts=dict(self.zone_alerts), track_zone=dict(self.track_zone), static=self.static,
                    static_records=list(self.static.records), stats=dict(self.stats))

    def _rollback(self, saved):
        self.zonemap, self.params, self.version = saved["zonemap"], saved["params"], saved["version"]
        self.candidates, self.episodes = saved["candidates"], saved["episodes"]
        for ep, exited_at in saved["exited"].items():
            ep.exited_at = exited_at
        self.cooldowns, self.zone_alerts = saved["cooldowns"], saved["zone_alerts"]
        self.track_zone = saved["track_zone"]
        self.static = saved["static"]
        self.static.records = saved["static_records"]
        self.stats = saved["stats"]

    def _reconfigure(self, zonemap, params: Params, version, now) -> list:
        out = []
        self.candidates.clear()
        def same(z):
            if z is None:
                return zonemap.whole_frame and self.zonemap.whole_frame
            old, new = self.zonemap.zone(z), zonemap.zone(z)
            return old is not None and new is not None and old.polygon == new.polygon

        for target, ep in list(self.episodes.items()):
            if not zonemap.active or not same(ep.zone_id):
                out.append(self._exit(ep, now))
        self.cooldowns = {t: v for t, v in self.cooldowns.items() if zonemap.active and same(t[1])}
        self.zone_alerts = {z: v for z, v in self.zone_alerts.items() if zonemap.active and same(z)}
        self.track_zone = {k: z for k, z in self.track_zone.items() if z is not None and zonemap.zone(z) is not None}
        old_static = self.static.records
        self.static = StaticSuppressor(params.static_s, params.static_iou, params.static_shift)
        self.static.records = [r for r in old_static if zonemap.active and same(r.zone_id)]
        self.zonemap, self.params, self.version = zonemap, params, version
        return out

    # --- steps ------------------------------------------------------------------------

    def observe(self, frame: Frame, size, tracked, now) -> list:
        """One analysed frame: ``tracked`` from :mod:`tracking`. Returns decisions."""
        meta = frame.meta
        step = (meta.stream_epoch, meta.frame_id) if meta is not None else None
        if step is not None and self.last_step is not None and step <= self.last_step:
            self.stats["repeated"] += 1
            return []
        self.last_step = step if step is not None else self.last_step
        self.stats["steps"] += 1
        p = self.params
        zm = self.zonemap
        if not zm.active:
            self.stats["suspended"] += 1
        # 1. identities and zones of this frame (one observation per track key)
        best = {}
        for t in tracked:
            if t.key is None:
                continue
            box, _ = zm.box(t.obj, size)
            if box is None:
                continue
            if t.key not in best or (t.obj.conf or 0) > (best[t.key][0].obj.conf or 0):
                best[t.key] = (t, box)
        self._reassociate(best, size, now)
        seen, hits, zones_now = set(), {}, {}
        for key, (t, box) in best.items():
            nbox = (box[0] / size[0], box[1] / size[1], box[2] / size[0], box[3] / size[1])
            point = zm.point(box, size)
            ident = self.identities.get(key)
            if ident is None:
                ident = self.identities[key] = Identity(now, point, nbox)
                ident.keys.add(key)
            ident.see(now, point, nbox, p)
            seen.add(ident)
            inside, zone_id = zm.assign(box, size, self.track_zone.get(key))
            self.track_zone[key] = zone_id if inside else None
            if inside:
                zones_now.setdefault(ident, set()).add(zone_id)
            if inside and (t.obj.conf or 0) >= p.confidence_threshold - EPS:
                target = (ident, zone_id)
                hit = Frame(frame.id, None, [t.obj], frame.ts, meta=meta)
                if target not in hits or (t.obj.conf or 0) > (hits[target].objs[0].conf or 0):
                    hits[target] = hit
                if p.static:
                    self.static.observe(zone_id, nbox, now)
        out = []
        # 2. active episodes take their evidence first
        for target, ep in list(self.episodes.items()):
            hit = hits.pop(target, None)
            if hit is not None:
                ep.last_valid = now
                ep.hits += 1
                if ep.notified:
                    out.append(Decision("extend", ep, (hit,)))
                elif ep.reason == "deferred_deadline":
                    ep.notified, ep.reason, ep.version = True, None, self.version
                    self.stats["notified"] += 1
                    self.zone_alerts[ep.zone_id] = now
                    if p.static:
                        self.static.notified(ep.zone_id, ep.identity, now)
                    out.append(Decision("confirm", ep, (hit,)))
                elif (ep.reason == "static" and ep.suppressed_box is not None
                      and _moved(ep.suppressed_box, ep.identity.box, p.static_iou, p.static_shift)):
                    out += self._promote(ep, hit, now)
        # 3. one vote per candidate and step, then expiry by time and by absence
        for target, cand in list(self.candidates.items()):
            now_in = zones_now.get(cand.identity)
            if now_in and cand.zone_id not in now_in:
                # Inside another zone (hysteresis already applied): votes never add up
                # across zones. Outside every zone is only a miss (no entry here).
                del self.candidates[target]
                self.stats["zone_changes"] += 1
                continue
            cand.votes.append((now, hits.get(target)))
            while len(cand.votes) > p.window or (cand.votes and now - cand.votes[0][0] > p.candidate_s + EPS):
                if cand.votes.popleft()[1] is not None:
                    self.stats["expired_votes"] += 1  # a hit that aged out before N were reached
            if cand.count() == 0 or (cand.identity not in seen and now - cand.identity.last_seen > p.weak_grace_s):
                del self.candidates[target]
                self.stats["expired"] += 1
        for target, hit in hits.items():
            if target not in self.candidates:
                self.candidates[target] = _Candidate(target[0], target[1], deque([(now, hit)]))
                self.stats["candidates"] += 1
        # 4. confirmations: N votes in the window and valid evidence now
        for target, hit in hits.items():
            cand = self.candidates.get(target)
            if cand is None or cand.count() < p.min_frames:
                continue
            del self.candidates[target]
            out += self._confirm(cand, now)
        out += self._expire(now)
        return out

    def tick(self, now) -> list:
        """Timers without a new frame: stable exits and purges."""
        out = self._expire(now)
        for target, cand in list(self.candidates.items()):
            while cand.votes and now - cand.votes[0][0] > self.params.candidate_s + EPS:
                if cand.votes.popleft()[1] is not None:
                    self.stats["expired_votes"] += 1
            if cand.count() == 0:
                del self.candidates[target]
                self.stats["expired"] += 1
        return out

    def close(self, now) -> list:
        """Shutdown or camera removed: end every episode, never promote candidates."""
        self.candidates.clear()
        return [self._exit(ep, now) for ep in list(self.episodes.values())]

    # --- internals ---------------------------------------------------------------------

    def _confirm(self, cand: _Candidate, now) -> list:
        p = self.params
        frames = tuple(hit for _, hit in cand.votes if hit is not None)
        target = (cand.identity, cand.zone_id)
        reason = None
        exited = self.cooldowns.get(target)
        if exited is not None and now - exited < p.cooldown_s:
            reason = "cooldown"
        elif p.zone_cooldown_s > 0 and now - self.zone_alerts.get(cand.zone_id, -math.inf) < p.zone_cooldown_s:
            reason = "zone"
        elif p.static and self.static.suppress(cand.zone_id, cand.identity, now):
            reason = "static"
        ep = Episode(cand.identity, cand.zone_id, self.version, frames[0], now, now, reason is None, reason,
                     hits=len(frames), suppressed_box=cand.identity.box if reason == "static" else None)
        self.episodes[target] = ep
        self.cooldowns.pop(target, None)
        self.stats["confirmed"] += 1
        if reason is not None:
            self.stats["suppressed_" + reason] += 1
            return []
        self.stats["notified"] += 1
        self.zone_alerts[cand.zone_id] = now
        if p.static:
            self.static.notified(cand.zone_id, cand.identity, now)
        return [Decision("confirm", ep, frames)]

    def _promote(self, ep: Episode, hit, now) -> list:
        """A statically suppressed episode whose subject moved: it is not a repetition.
        Its alert is decided now, so it carries the configuration applied now."""
        ep.notified, ep.reason, ep.suppressed_box = True, None, None
        ep.version = self.version
        self.stats["promoted_static"] += 1
        self.stats["notified"] += 1
        self.zone_alerts[ep.zone_id] = now
        if self.params.static:
            self.static.notified(ep.zone_id, ep.identity, now)
        return [Decision("confirm", ep, (hit,))]

    def defer_confirm(self, ep: Episode) -> None:
        """Roll back a confirmation rejected solely due to deadline expiry so the next
        fresh detection of the same active episode can still confirm an alert."""
        if self.episodes.get(ep.target) is not ep:
            return
        if ep.notified:
            ep.notified = False
            self.stats["notified"] = max(0, self.stats["notified"] - 1)
        ep.reason = "deferred_deadline"
        ep.session = None
        if self.zone_alerts.get(ep.zone_id) == ep.confirmed_at:
            self.zone_alerts.pop(ep.zone_id, None)

    def _exit(self, ep: Episode, now) -> Decision:
        self.episodes.pop(ep.target, None)
        ep.exited_at = now
        if ep.reason != "deferred_deadline":
            self.cooldowns[ep.target] = now
        self.stats["exits"] += 1
        return Decision("exit", ep)

    def _expire(self, now) -> list:
        p = self.params
        out = [self._exit(ep, now) for ep in list(self.episodes.values()) if now - ep.last_valid >= p.exit_s - EPS]
        self.cooldowns = {t: v for t, v in self.cooldowns.items() if now - v < max(p.cooldown_s, EPS)}
        if p.zone_cooldown_s > 0:
            self.zone_alerts = {z: v for z, v in self.zone_alerts.items() if now - v < p.zone_cooldown_s}
        self.static.purge(now)
        keep = max(p.reassoc_s, p.weak_grace_s, p.candidate_s)
        live = ({ep.identity for ep in self.episodes.values()} | {t[0] for t in self.cooldowns}
                | {c.identity for c in self.candidates.values()})
        for key, ident in list(self.identities.items()):
            if ident not in live and now - ident.last_seen > keep:
                del self.identities[key]
                self.track_zone.pop(key, None)
        return out

    def _reassociate(self, best, size, now):
        """Join new track keys to recent identities, only one-to-one and unambiguous."""
        p = self.params
        new = [k for k in best if k not in self.identities]
        if not new:
            return
        present = {self.identities[k] for k in best if k in self.identities}
        interesting = ({ep.identity for ep in self.episodes.values()} | {t[0] for t in self.cooldowns}
                       | {c.identity for c in self.candidates.values()})
        orphans = [i for i in interesting if i not in present and now - i.last_seen <= p.reassoc_s]
        if not orphans:
            return
        points = {}
        for k in new:
            t, box = best[k]
            points[k] = self.zonemap.point(box, size)
        compatible = {k: [] for k in new}
        partners = {i: [] for i in orphans}
        for k in new:
            for ident in orphans:
                dt = max(0.0, now - ident.last_seen)
                px, py = ident.predicted(now)
                limit = p.reassoc_distance + min(p.reassoc_speed * dt, REASSOC_MAX_EXTRA)
                if math.hypot(points[k][0] - px, points[k][1] - py) <= limit:
                    compatible[k].append(ident)
                    partners[ident].append(k)
        for k, idents in compatible.items():
            if len(idents) == 1 and len(partners[idents[0]]) == 1:
                ident = idents[0]
                # One active key per identity: the replaced key is retired. If it
                # reappears (next to ``k``) it is a different person, never merged.
                for old in ident.keys:
                    if self.identities.get(old) is ident:
                        del self.identities[old]
                        self.track_zone.pop(old, None)
                        self.stats["retired_keys"] += 1
                ident.keys = {k}
                self.identities[k] = ident
                self.stats["reassociated"] += 1
            elif idents:
                self.stats["ambiguous"] += 1

    def metrics(self) -> dict:
        return dict(self.stats, identities=len(set(self.identities.values())), candidates_open=len(self.candidates),
                    episodes_open=len(self.episodes), cooldowns=len(self.cooldowns),
                    static_records=len(self.static.records))
