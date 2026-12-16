import asyncio
from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.util import page_of, scope_area_ids, utcnow
from app.db import SessionLocal
from app.deps import AreasDep, AuditDep, CurrentUser, EventsDep, LimitQ, PageQ, SessionDep, StreamUser, ensure_area_access
from app.models import Event
from app.repositories import AreaRepository, EventRepository, UserRepository
from app.schemas import EventOut, Page
from app.serializers import event_out

router = APIRouter(prefix="/events", tags=["events"])

STREAM_POLL_SECONDS = 2
STREAM_KEEPALIVE_SECONDS = 15


def _get_visible_event(event_id: UUID, user, events: EventsDep) -> Event:
    event = events.get(event_id)
    if event is None:
        raise HTTPException(404, "Event not found")
    ensure_area_access(user, event.area_id)
    return event


@router.get("", response_model=Page[EventOut])
def list_events(
    user: CurrentUser,
    areas: AreasDep,
    events: EventsDep,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: datetime | None = None,
    area_id: int | None = None,
    camera_id: int | None = None,
    min_confidence: Annotated[float | None, Query(ge=0, le=1)] = None,
    starred: bool | None = None,
    has_clip: bool | None = None,
    page: PageQ = 1,
    limit: LimitQ = 50,
):
    items, total = events.list_page(
        page, limit,
        area_ids=scope_area_ids(areas.accessible_ids(user), area_id),
        camera_id=camera_id, min_confidence=min_confidence, starred=starred, has_clip=has_clip,
        since=from_, until=to,
    )
    return page_of(EventOut, [event_out(e, user.id) for e in items], total, page, limit)


def _poll(after: int, user_id: int) -> list[tuple[int, str]] | None:
    # Events changed after `after`, as (seq, JSON). Uses a short session of its own.
    with SessionLocal() as session:
        user = UserRepository(session).get(user_id)
        if user is None:
            return None
        rows = EventRepository(session).list_since(after, area_ids=AreaRepository(session).accessible_ids(user), limit=100)
        return [(e.seq, event_out(e, user_id).model_dump_json()) for e in rows]


def _latest_seq() -> int:
    with SessionLocal() as session:
        return EventRepository(session).latest_seq()


@router.get("/stream", response_class=StreamingResponse)
async def stream_events(request: Request, identity: StreamUser, last_event_id: Annotated[int | None, Header(ge=0)] = None):
    """Server-Sent Events: new events, and changes to existing ones (starred, clip uploaded), as they happen.
    Each message's `id` is the event's seq. After a dropped connection the browser sends it back as
    Last-Event-ID and the stream continues from there; without it, only new changes are sent.

    No database session or thread is held while waiting: every poll takes a short session in the thread pool.
    Authentication is the Authorization header, which the browser's built-in EventSource can't send; use a
    fetch-based SSE client."""
    start = last_event_id if last_event_id is not None else await run_in_threadpool(_latest_seq)

    async def generate():
        yield "retry: 3000\n\n"
        last, quiet = start, 0
        while utcnow().timestamp() < identity.expires_at and not await request.is_disconnected():
            batch = await run_in_threadpool(_poll, last, identity.user_id)
            if batch is None:
                return
            for seq, data in batch:
                yield f"id: {seq}\nevent: event\ndata: {data}\n\n"
                last = seq
            if batch:
                quiet = 0
                continue
            await asyncio.sleep(STREAM_POLL_SECONDS)
            quiet += STREAM_POLL_SECONDS
            if quiet >= STREAM_KEEPALIVE_SECONDS:
                yield ": keep-alive\n\n"  # keeps proxies from closing an idle connection
                quiet = 0

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.get("/latest-per-camera", response_model=list[EventOut])
def latest_per_camera(user: CurrentUser, areas: AreasDep, events: EventsDep):
    return [event_out(event, user.id) for event in events.latest_per_camera(areas.accessible_ids(user))]


@router.get("/{event_id}", response_model=EventOut)
def get_event(event_id: UUID, user: CurrentUser, events: EventsDep):
    return event_out(_get_visible_event(event_id, user, events), user.id)


def _set_starred(event_id: UUID, value: bool, user, session, events, audit) -> EventOut:
    event = events.get_for_update(event_id)
    if event is None:
        raise HTTPException(404, "Event not found")
    ensure_area_access(user, event.area_id)
    if event.starred != value:  # no change, no new seq
        events.set_starred(event, value)
        audit.record(
            "event_acknowledged" if value else "event_unacknowledged",
            user_id=user.id,
            area_id=event.area_id,
            detail=f"event {event.id}, camera {event.camera_id}",
        )
        session.commit()
    return event_out(event, user.id)


@router.put("/{event_id}/star", response_model=EventOut)
def star_event(event_id: UUID, user: CurrentUser, session: SessionDep, events: EventsDep, audit: AuditDep):
    return _set_starred(event_id, True, user, session, events, audit)


@router.delete("/{event_id}/star", response_model=EventOut)
def unstar_event(event_id: UUID, user: CurrentUser, session: SessionDep, events: EventsDep, audit: AuditDep):
    return _set_starred(event_id, False, user, session, events, audit)
