# FastAPI service for video analysis and live soccer events
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional
from uuid import uuid4

import cv2
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import and_
from sqlalchemy.orm import Session, defer
from starlette.middleware.trustedhost import TrustedHostMiddleware

from events.api_client import FEED_ID_PREFIX, SoccerAPIClient, match_events, match_state
from events.classifier import MAX_DESCRIPTION_LEN, MAX_MINUTE, MIN_MINUTE, EventClassifier
from events.database import SessionLocal, get_db, init_db
from events.game_state import LIVE_STATUSES, build_game_state
from events.models import Event, MatchState

API_HOST = "127.0.0.1"
API_PORT = 8000
DEFAULT_CORS_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
ALLOWED_HOSTS = ("localhost", "127.0.0.1", "testserver")
ALLOWED_API_ORIGINS = (f"http://localhost:{API_PORT}", f"http://127.0.0.1:{API_PORT}")

ROOT = Path(__file__).resolve().parent
VIDEO_UPLOAD_DIR = ROOT / "uploads"
MODEL_PATHS = {
    "players": ROOT / "models/football-player-detection.pt",
    "ball": ROOT / "models/football-ball-detection.pt",
    "field": ROOT / "models/football-pitch-detection.pt",
}
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
UPLOAD_MULTIPART_ALLOWANCE_BYTES = 1 * 1024 * 1024
MAX_UPLOAD_DIR_BYTES = 5 * 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
MAX_VIDEO_WIDTH = 3840
MAX_VIDEO_HEIGHT = 2160
MAX_VIDEO_FRAMES = 200_000
MAX_EVENTS_PER_REQUEST = 500
MAX_EVENT_ID_LEN = 255
MAX_NAME_LEN = 255
DEFAULT_EVENTS_LIMIT = 100
MAX_EVENTS_LIMIT = 500
MAX_DB_INT = 2**31 - 1
POLL_SECONDS = 15  # At most two requests a poll, and the free football-data.org plan allows 10 a minute

MatchId = Annotated[int, Field(ge=1, le=MAX_DB_INT)]


class _BodyTooLarge(Exception):
    pass


async def _send_json_error(send, status_code: int, detail: str):
    payload = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("latin-1")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class RequestGuardMiddleware:
    """Enforce Origin checks on state-changing routes and byte limits before body parsing"""

    def __init__(self, app, allowed_origins):
        self.app = app
        self.allowed_origins = set(allowed_origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "")

        if method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = headers.get("origin")
            if origin and origin not in self.allowed_origins:
                await _send_json_error(send, 403, "origin not allowed")
                return

        limit = MAX_UPLOAD_BYTES + UPLOAD_MULTIPART_ALLOWANCE_BYTES if path == "/upload_video" else MAX_JSON_BODY_BYTES
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > limit:
                    await _send_json_error(send, 413, "request body too large")
                    return
            except ValueError:
                await _send_json_error(send, 400, "invalid content-length")
                return

        received = 0
        body_too_large = False
        response_started = False

        async def guarded_receive():
            nonlocal received, body_too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    body_too_large = True
                    raise _BodyTooLarge
            return message

        async def tracked_send(message):
            nonlocal response_started
            if body_too_large:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, guarded_receive, tracked_send)
        except _BodyTooLarge:
            pass
        if body_too_large and not response_started:
            await _send_json_error(send, 413, "request body too large")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(VIDEO_UPLOAD_DIR, exist_ok=True)
    init_db()
    print("database initialized")
    yield


app = FastAPI(
    title="Soccer analytics API",
    description="Combines video detection with live event interpretation",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",") if o.strip()]

# Allow the browser-based fan app to request game state from its Vite origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET"],
    allow_headers=["*"],
)
app.add_middleware(RequestGuardMiddleware, allowed_origins=[*cors_origins, *ALLOWED_API_ORIGINS])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))

api_client = SoccerAPIClient()
classifier = EventClassifier()
polling_active = False
polling_thread = None
polling_stop_event = None
polling_error = None
_polling_lock = threading.Lock()
_analysis_lock = threading.Lock()
_quota_lock = threading.Lock()
_reserved_upload_bytes = 0


class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    match_id: int
    event_id: str
    event_type: str
    player_name: Optional[str]
    team_name: Optional[str]
    minute: Optional[int]
    description: Optional[str]
    created_at: datetime


class PollingStatus(BaseModel):
    active: bool
    message: str


class VideoAnalysisResult(BaseModel):
    filename: str
    positions_csv: str
    video: str


class MatchEventRequest(BaseModel):
    match_id: MatchId
    events: List[Dict[str, Any]] = Field(max_length=MAX_EVENTS_PER_REQUEST)


class TestEventRequest(BaseModel):
    match_id: MatchId
    event_id: str = Field(min_length=1, max_length=MAX_EVENT_ID_LEN)
    description: Optional[str] = Field(default=None, max_length=MAX_DESCRIPTION_LEN)
    player_name: Optional[str] = Field(default=None, max_length=MAX_NAME_LEN)
    team_name: Optional[str] = Field(default=None, max_length=MAX_NAME_LEN)
    minute: Optional[int] = Field(default=None, ge=MIN_MINUTE, le=MAX_MINUTE)

    @field_validator("minute", mode="before")
    @classmethod
    def reject_bool_minute(cls, value):
        if isinstance(value, bool):
            raise ValueError("minute must be an integer")
        return value


def _dir_size_bytes(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    total = 0
    for entry in os.scandir(directory):
        if entry.is_file(follow_symlinks=False):
            total += entry.stat(follow_symlinks=False).st_size
    return total


def _reserve_upload_space(directory: str, amount: int) -> bool:
    global _reserved_upload_bytes
    with _quota_lock:
        if _dir_size_bytes(directory) + _reserved_upload_bytes + amount > MAX_UPLOAD_DIR_BYTES:
            return False
        _reserved_upload_bytes += amount
        return True


def _release_upload_space(amount: int):
    global _reserved_upload_bytes
    with _quota_lock:
        _reserved_upload_bytes = max(0, _reserved_upload_bytes - amount)


def _reject_feed_id(event_id: str):
    if event_id.lower().startswith(FEED_ID_PREFIX):
        raise HTTPException(status_code=422, detail=f"event ids starting with {FEED_ID_PREFIX} are reserved")


def _build_event(db: Session, match_id: int, event_data: Dict[str, Any], raw_id: Any):
    event_type = classifier.classify(event_data)
    if event_type is None:
        return None, "unclassified"
    event_id = str(raw_id)[:MAX_EVENT_ID_LEN]
    if not event_id:
        return None, "missing_id"
    if db.query(Event).filter(and_(Event.match_id == match_id, Event.event_id == event_id)).first():
        return None, "duplicate"
    details = classifier.extract_event_details(event_data)
    player_name = details.get("player_name")
    team_name = details.get("team_name")
    return (
        Event(
            match_id=match_id,
            event_id=event_id,
            event_type=event_type,
            player_name=str(player_name)[:MAX_NAME_LEN] if player_name is not None else None,
            team_name=str(team_name)[:MAX_NAME_LEN] if team_name is not None else None,
            minute=details.get("minute"),
            description=details.get("description"),
            raw_data=details.get("raw_data"),
        ),
        "ok",
    )


@app.get("/")
async def root():
    return {
        "message": "Soccer analytics API",
        "features": {
            "video_upload": "/upload_video",
            "video_analysis": "/analyze_video/{filename}",
            "event_api": "/matches/{match_id}/events",
            "game_state": "/game-state?match_id=&home_team=",
            "event_polling": "/polling/start",
            "add_events": "/add_events",
        },
    }


@app.post("/upload_video")
async def upload_video(request: Request, file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="missing filename")

    # Prevent ../ paths from escaping the upload directory
    base_name = os.path.basename(file.filename)
    if os.path.splitext(base_name)[1].lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="invalid file type")

    os.makedirs(VIDEO_UPLOAD_DIR, exist_ok=True)
    # Unique prefix prevents same-name uploads from overwriting each other
    stored_name = f"{uuid4().hex}_{base_name}"
    file_location = os.path.join(VIDEO_UPLOAD_DIR, stored_name)

    raw_len = request.headers.get("content-length")
    reserve_amount = MAX_UPLOAD_BYTES
    if raw_len is not None:
        try:
            reserve_amount = max(0, min(int(raw_len), MAX_UPLOAD_BYTES))
        except ValueError:
            pass
    if not _reserve_upload_space(VIDEO_UPLOAD_DIR, reserve_amount):
        raise HTTPException(status_code=507, detail="upload storage limit exceeded")

    total_bytes = 0
    completed = False
    try:
        with open(file_location, "wb") as buffer:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="file exceeds 500 MB limit")
                if total_bytes > reserve_amount:
                    with _quota_lock:
                        extra = total_bytes - reserve_amount
                        if _dir_size_bytes(VIDEO_UPLOAD_DIR) + _reserved_upload_bytes + extra > MAX_UPLOAD_DIR_BYTES:
                            raise HTTPException(status_code=507, detail="upload storage limit exceeded")
                buffer.write(chunk)
        completed = True
    finally:
        if not completed and os.path.exists(file_location):
            os.remove(file_location)
        _release_upload_space(reserve_amount)

    return {
        "status": "success",
        "message": "video uploaded",
        "filename": stored_name,
        "next_step": f"use /analyze_video/{stored_name} to process",
    }


@app.post("/analyze_video/{filename}", response_model=VideoAnalysisResult)
def analyze_video(filename: str):
    # Windows accepts ..\ in a URL segment, so keep only the file name
    base_name = os.path.basename(filename)
    video_path = os.path.join(VIDEO_UPLOAD_DIR, base_name)
    if not os.path.isfile(video_path):
        raise HTTPException(status_code=404, detail="video file not found")

    missing = [path for path in MODEL_PATHS.values() if not os.path.isfile(path)]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"missing required model file(s): {', '.join(map(str, missing))}",
        )

    # Import lazily so event-only use does not load the vision stack at startup
    import vision

    if not _analysis_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="video analysis already in progress")

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"could not open video: {video_path}")
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()

        if width > MAX_VIDEO_WIDTH or height > MAX_VIDEO_HEIGHT or total_frames > MAX_VIDEO_FRAMES:
            raise vision.VideoLimitError(
                f"video exceeds limits ({MAX_VIDEO_WIDTH}x{MAX_VIDEO_HEIGHT}, {MAX_VIDEO_FRAMES} frames)"
            )

        csv_path = Path(vision.run_video(video_path, max_frames=MAX_VIDEO_FRAMES))
        return VideoAnalysisResult(
            filename=base_name,
            positions_csv=str(csv_path),
            video=str(csv_path.with_name(f"{Path(video_path).stem}_phase2.mp4")),
        )
    except vision.VideoLimitError as e:
        raise HTTPException(status_code=413, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"video analysis failed: {str(e)}")
    finally:
        _analysis_lock.release()


@app.get("/matches/{match_id}/events", response_model=List[EventResponse])
def get_match_events(
    match_id: MatchId,
    limit: int = Query(DEFAULT_EVENTS_LIMIT, ge=1, le=MAX_EVENTS_LIMIT),
    offset: int = Query(0, ge=0, le=MAX_DB_INT),
    db: Session = Depends(get_db, scope="function"),
):
    events = (
        db.query(Event)
        .options(defer(Event.raw_data))
        .filter(Event.match_id == match_id)
        .order_by(Event.minute, Event.created_at, Event.id)
        .offset(offset)
        .limit(limit)
        .all()
    )

    if not events:
        raise HTTPException(status_code=404, detail=f"no events found for match {match_id}")

    return events


@app.get("/game-state")
def get_game_state(match_id: MatchId, home_team: str, db: Session = Depends(get_db, scope="function")):
    events = (
        db.query(Event)
        .options(defer(Event.raw_data))
        .filter(Event.match_id == match_id)
        .order_by(Event.minute, Event.created_at, Event.id)
        .all()
    )
    return build_game_state(events, home_team, db.get(MatchState, match_id))


@app.post("/add_events")
def add_events_from_video(request: MatchEventRequest, db: Session = Depends(get_db, scope="function")):
    added_events = []
    seen_ids = set()

    for event_data in request.events:
        if not isinstance(event_data, dict):
            continue
        raw_id = event_data.get("event_id")
        if raw_id is None or raw_id == "":
            raw_id = f"video_{uuid4().hex}"
        event_id = str(raw_id)[:MAX_EVENT_ID_LEN]
        _reject_feed_id(event_id)
        if event_id in seen_ids:
            continue

        new_event, _ = _build_event(db, request.match_id, event_data, event_id)
        if new_event is None:
            continue

        db.add(new_event)
        added_events.append(new_event)
        seen_ids.add(new_event.event_id)

    db.commit()

    return {
        "message": f"added {len(added_events)} events to match {request.match_id}",
        "events_added": len(added_events),
    }


@app.post("/events/test", response_model=EventResponse)
def test_event(body: TestEventRequest, db: Session = Depends(get_db, scope="function")):
    _reject_feed_id(body.event_id)
    event_data = {
        "id": body.event_id,
        "eventId": body.event_id,
        "comment": body.description or "",
        "description": body.description or "",
        "player": {"name": body.player_name} if body.player_name else {},
        "playerName": body.player_name,
        "team": {"name": body.team_name} if body.team_name else {},
        "teamName": body.team_name,
        "minute": body.minute,
    }
    new_event, status = _build_event(db, body.match_id, event_data, body.event_id)
    if status == "unclassified":
        raise HTTPException(
            status_code=422,
            detail="Event could not be classified as goal, shot_on_target, yellow_card, or substitution",
        )
    if status == "duplicate":
        raise HTTPException(
            status_code=409,
            detail=f"Event {body.event_id} for match {body.match_id} already exists",
        )
    db.add(new_event)
    db.commit()
    db.refresh(new_event)
    return new_event


@app.post("/polling/start")
async def start_polling(match_id: Optional[MatchId] = None):
    global polling_active, polling_thread, polling_stop_event, polling_error

    with _polling_lock:
        if polling_thread is not None and polling_thread.is_alive():
            if polling_active:
                return {"message": "polling is already active", "active": True}
            raise HTTPException(status_code=409, detail="previous poller is still stopping; retry shortly")

        stop_event = threading.Event()
        polling_stop_event = stop_event
        polling_active = True
        polling_error = None

        def poll_loop():
            global polling_active, polling_error
            try:
                while not stop_event.is_set():
                    error = poll_once(match_id)
                    if not stop_event.is_set():
                        polling_error = error
                    stop_event.wait(POLL_SECONDS)
            finally:
                with _polling_lock:
                    if polling_stop_event is stop_event:
                        polling_active = False

        polling_thread = threading.Thread(target=poll_loop, daemon=True)
        polling_thread.start()

    return {
        "message": f"polling started for {'match ' + str(match_id) if match_id else 'all live matches'}",
        "active": True,
    }


@app.post("/polling/stop")
async def stop_polling():
    global polling_active
    with _polling_lock:
        polling_active = False
        if polling_stop_event is not None:
            polling_stop_event.set()
    return {"message": "polling stopped", "active": False}


@app.get("/polling/status", response_model=PollingStatus)
async def get_polling_status():
    message = "polling is active" if polling_active else "polling is stopped"
    if polling_error:
        message += f"; last error: {polling_error}"
    return {"active": polling_active, "message": message}


def poll_once(match_id: Optional[int]) -> Optional[str]:
    """Store the feed's current view of one match or every live match, and return the last error"""
    error = None
    try:
        if match_id:
            matches = [api_client.get_match(match_id)]
        else:
            matches = api_client.get_matches(status="LIVE")
    except Exception as e:
        print(f"error fetching matches: {e}")
        return str(e)
    if not match_id:
        try:
            with SessionLocal() as db:
                stored = {row[0] for row in db.query(MatchState.match_id).filter(MatchState.status.in_(LIVE_STATUSES))}
            # A match leaves the live list when it ends, so ask for its final result
            ended = stored - {match["id"] for match in matches}
            if ended:
                matches += api_client.get_matches(ids=",".join(map(str, sorted(ended))))
        except Exception as e:
            error = f"final results: {e}"
            print(f"error fetching {error}")
    for match in matches:
        try:
            store_match(match)
        except Exception as e:
            error = f"match {match.get('id')}: {e}"
            print(f"error storing {error}")
    return error


def store_match(match: Dict[str, Any]):
    """Replace a match's feed events in one transaction, so corrected or cancelled events do not linger"""
    match_id = match["id"]
    with SessionLocal() as db:
        db.query(Event).filter(Event.match_id == match_id, Event.event_id.startswith(FEED_ID_PREFIX)).delete(
            synchronize_session=False
        )
        db.merge(MatchState(match_id=match_id, **match_state(match)))
        for event_data in match_events(match):
            new_event, _ = _build_event(db, match_id, event_data, event_data["id"])
            if new_event is not None:
                db.add(new_event)
        db.commit()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=API_HOST, port=API_PORT)
