import asyncio
import inspect
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy import event as sa_event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api
import vision
from events import database
from events.database import Base
from events.models import Event


def _mock_video_cap(width=1280, height=720, frames=50):
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda prop: {
        api.cv2.CAP_PROP_FRAME_COUNT: frames,
        api.cv2.CAP_PROP_FRAME_WIDTH: width,
        api.cv2.CAP_PROP_FRAME_HEIGHT: height,
    }[prop]
    return cap


def _memory_session_factory():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine)


class VideoRouteTests(unittest.TestCase):
    def test_analyze_video_stays_inside_the_upload_folder(self):
        with tempfile.TemporaryDirectory() as root:
            uploads = os.path.join(root, "uploads")
            os.mkdir(uploads)
            open(os.path.join(root, "secret.mp4"), "w").close()
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(vision, "run_video") as run,
            ):
                reply = TestClient(api.app).post("/analyze_video/..%5Csecret.mp4")
        self.assertEqual(reply.status_code, 404)
        run.assert_not_called()

    def test_model_paths_use_real_filenames(self):
        self.assertEqual(
            api.MODEL_PATHS,
            {
                "players": vision.ROOT / "models/football-player-detection.pt",
                "ball": vision.ROOT / "models/football-ball-detection.pt",
                "field": vision.ROOT / "models/football-pitch-detection.pt",
            },
        )

    def test_paths_do_not_depend_on_the_start_folder(self):
        self.assertEqual(api.VIDEO_UPLOAD_DIR, vision.ROOT / "uploads")
        self.assertEqual(database.DEFAULT_DB, vision.ROOT / "soccer_analytics.db")

    def test_analyze_video_route_is_sync(self):
        self.assertFalse(inspect.iscoroutinefunction(api.analyze_video))

    def test_analyze_video_rejects_missing_model_files(self):
        with tempfile.TemporaryDirectory() as uploads:
            open(os.path.join(uploads, "clip.mp4"), "wb").close()
            missing_models = {
                "players": os.path.join(uploads, "missing-player.pt"),
                "ball": os.path.join(uploads, "missing-ball.pt"),
                "field": os.path.join(uploads, "missing-pitch.pt"),
            }
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "MODEL_PATHS", missing_models),
                patch.object(vision, "run_video") as run,
            ):
                reply = TestClient(api.app).post("/analyze_video/clip.mp4")
        self.assertEqual(reply.status_code, 503)
        self.assertIn("missing-player.pt", reply.json()["detail"])
        run.assert_not_called()

    def test_analyze_video_passes_stored_file_to_run_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = os.path.join(tmp, "uploads")
            os.mkdir(uploads)
            clip_path = os.path.join(uploads, "clip.mp4")
            open(clip_path, "wb").close()
            fake_models = {k: os.path.join(tmp, f"{k}.pt") for k in api.MODEL_PATHS}
            for p in fake_models.values():
                open(p, "wb").close()
            csv_out = Path(tmp) / "processed_videos" / "clip_positions.csv"
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "MODEL_PATHS", fake_models),
                patch.object(vision, "ROOT", Path(tmp)),
                patch.object(api.cv2, "VideoCapture", return_value=_mock_video_cap()),
                patch.object(vision, "run_video", return_value=csv_out) as run,
            ):
                reply = TestClient(api.app).post("/analyze_video/clip.mp4")
        self.assertEqual(reply.status_code, 200)
        run.assert_called_once_with(clip_path, max_frames=api.MAX_VIDEO_FRAMES)
        self.assertEqual(
            reply.json(),
            {
                "filename": "clip.mp4",
                "positions_csv": str(csv_out),
                "video": str(csv_out.with_name("clip_phase2.mp4")),
            },
        )

    def test_analyze_video_maps_errors_and_keeps_earlier_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = os.path.join(tmp, "uploads")
            out_dir = Path(tmp) / "processed_videos"
            os.mkdir(uploads)
            out_dir.mkdir()
            open(os.path.join(uploads, "clip.mp4"), "wb").close()
            fake_models = {k: os.path.join(tmp, f"{k}.pt") for k in api.MODEL_PATHS}
            for p in fake_models.values():
                open(p, "wb").close()

            # Busy lock -> 429
            self.assertTrue(api._analysis_lock.acquire(blocking=False))
            try:
                with (
                    patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                    patch.object(api, "MODEL_PATHS", fake_models),
                ):
                    busy = TestClient(api.app).post("/analyze_video/clip.mp4")
                self.assertEqual(busy.status_code, 429)
            finally:
                api._analysis_lock.release()

            # Header resolution limit -> 413 without calling run_video
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "MODEL_PATHS", fake_models),
                patch.object(api.cv2, "VideoCapture", return_value=_mock_video_cap(width=4000, height=2000)),
                patch.object(vision, "run_video") as run,
            ):
                oversize = TestClient(api.app).post("/analyze_video/clip.mp4")
            self.assertEqual(oversize.status_code, 413)
            run.assert_not_called()

            earlier = out_dir / "clip_positions.csv"
            earlier.write_text("good", encoding="utf-8")
            for error, status in ((vision.VideoLimitError("too long"), 413), (RuntimeError("boom"), 500)):
                with (
                    self.subTest(status=status),
                    patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                    patch.object(api, "MODEL_PATHS", fake_models),
                    patch.object(vision, "ROOT", Path(tmp)),
                    patch.object(api.cv2, "VideoCapture", return_value=_mock_video_cap()),
                    patch.object(vision, "run_video", side_effect=error),
                ):
                    failed = TestClient(api.app).post("/analyze_video/clip.mp4")
                    self.assertEqual(failed.status_code, status)
                    self.assertIn(str(error), failed.json()["detail"])
                    self.assertFalse(api._analysis_lock.locked())
            self.assertEqual(earlier.read_text(encoding="utf-8"), "good")

    def test_upload_video_uses_unique_names_and_accepts_uppercase(self):
        with tempfile.TemporaryDirectory() as uploads:
            with patch.object(api, "VIDEO_UPLOAD_DIR", uploads):
                client = TestClient(api.app)
                r1 = client.post("/upload_video", files={"file": ("clip.MP4", b"first", "video/mp4")})
                r2 = client.post("/upload_video", files={"file": ("clip.MP4", b"second", "video/mp4")})
            self.assertEqual((r1.status_code, r2.status_code), (200, 200))
            n1, n2 = r1.json()["filename"], r2.json()["filename"]
            self.assertNotEqual(n1, n2)
            self.assertIn(n1, r1.json()["next_step"])
            self.assertTrue(os.path.isfile(os.path.join(uploads, n1)))
            self.assertTrue(os.path.isfile(os.path.join(uploads, n2)))

    def test_upload_video_rejects_missing_filename_and_bad_extension(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                api.upload_video(request=MagicMock(headers={}), file=UploadFile(file=io.BytesIO(b"x"), filename=""))
            )
        self.assertEqual(ctx.exception.status_code, 400)

        with tempfile.TemporaryDirectory() as uploads:
            with patch.object(api, "VIDEO_UPLOAD_DIR", uploads):
                bad_ext = TestClient(api.app).post("/upload_video", files={"file": ("notes.txt", b"x", "text/plain")})
            self.assertEqual(bad_ext.status_code, 400)
            self.assertEqual(os.listdir(uploads), [])

    def test_upload_video_enforces_size_limit_and_deletes_partial(self):
        with tempfile.TemporaryDirectory() as uploads:
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "MAX_UPLOAD_BYTES", 10),
                patch.object(api, "UPLOAD_CHUNK_BYTES", 4),
            ):
                reply = TestClient(api.app).post("/upload_video", files={"file": ("big.mp4", b"0" * 25, "video/mp4")})
            self.assertEqual(reply.status_code, 413)
            self.assertEqual(os.listdir(uploads), [])

    def test_concurrent_quota_reservation_allows_only_one(self):
        with tempfile.TemporaryDirectory() as uploads:
            with (
                patch.object(api, "MAX_UPLOAD_DIR_BYTES", 100),
                patch.object(api, "_reserved_upload_bytes", 0),
            ):
                self.assertTrue(api._reserve_upload_space(uploads, 60))
                self.assertFalse(api._reserve_upload_space(uploads, 60))
                api._release_upload_space(60)
                self.assertTrue(api._reserve_upload_space(uploads, 60))
                api._release_upload_space(60)

    def test_upload_quota_and_failed_or_cancelled_upload_releases_space(self):
        with tempfile.TemporaryDirectory() as uploads:
            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "MAX_UPLOAD_DIR_BYTES", 5),
            ):
                reply = TestClient(api.app).post(
                    "/upload_video", files={"file": ("clip.mp4", b"0123456789", "video/mp4")}
                )
            self.assertEqual(reply.status_code, 507)
            self.assertEqual(os.listdir(uploads), [])

            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "_reserved_upload_bytes", 0),
                patch.object(api, "uuid4", side_effect=RuntimeError("uuid boom")),
            ):
                with self.assertRaises(RuntimeError):
                    asyncio.run(
                        api.upload_video(
                            request=MagicMock(headers={"content-length": "10"}),
                            file=UploadFile(file=io.BytesIO(b"0123456789"), filename="clip.mp4"),
                        )
                    )
                self.assertEqual(api._reserved_upload_bytes, 0)

            class CancellingUpload:
                filename = "clip.mp4"

                def __init__(self):
                    self.calls = 0

                async def read(self, _size):
                    self.calls += 1
                    if self.calls == 1:
                        return b"part1"
                    raise asyncio.CancelledError()

            with (
                patch.object(api, "VIDEO_UPLOAD_DIR", uploads),
                patch.object(api, "_reserved_upload_bytes", 0),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    asyncio.run(
                        api.upload_video(
                            request=MagicMock(headers={"content-length": "10"}),
                            file=CancellingUpload(),
                        )
                    )
                self.assertEqual(api._reserved_upload_bytes, 0)
                self.assertEqual(os.listdir(uploads), [])


class SecurityTests(unittest.TestCase):
    def test_host_origin_and_body_limits(self):
        client = TestClient(api.app)
        self.assertEqual(client.get("/", headers={"Host": "evil.example"}).status_code, 400)
        self.assertEqual(client.post("/polling/stop", headers={"Origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(client.post("/polling/stop").status_code, 200)

        sent = []

        async def run_middleware():
            async def dummy_app(scope, receive, send):
                while True:
                    msg = await receive()
                    if not msg.get("more_body", False):
                        break

            chunks = [
                {"type": "http.request", "body": b"x" * 100, "more_body": True},
                {"type": "http.request", "body": b"x" * 100, "more_body": False},
            ]
            idx = 0

            async def receive():
                nonlocal idx
                item = chunks[idx]
                idx += 1
                return item

            async def send(msg):
                sent.append(msg)

            guard = api.RequestGuardMiddleware(dummy_app, [])
            with patch.object(api, "MAX_JSON_BODY_BYTES", 50):
                await guard({"type": "http", "method": "POST", "path": "/add_events", "headers": []}, receive, send)

        asyncio.run(run_middleware())
        self.assertEqual(sent[0]["status"], 413)

        async def call_real_app(path, content_type, chunks):
            out = []
            idx = 0

            async def receive():
                nonlocal idx
                body = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}

            async def send(msg):
                out.append(msg)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "headers": [(b"host", b"testserver"), (b"content-type", content_type.encode())],
            }
            await api.app(scope, receive, send)
            return out[0]["status"]

        boundary = "----chunkbound"
        mp = (
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="clip.mp4"\r\n'
                "Content-Type: video/mp4\r\n\r\n"
            ).encode()
            + b"x" * 200
            + f"\r\n--{boundary}--\r\n".encode()
        )
        with (
            patch.object(api, "MAX_UPLOAD_BYTES", 50),
            patch.object(api, "UPLOAD_MULTIPART_ALLOWANCE_BYTES", 20),
            patch.object(api, "MAX_JSON_BODY_BYTES", 50),
        ):
            mp_status = asyncio.run(
                call_real_app("/upload_video", f"multipart/form-data; boundary={boundary}", [mp[:60], mp[60:]])
            )
            js_status = asyncio.run(
                call_real_app(
                    "/add_events", "application/json", [b'{"match_id":1,"events":', b"[" + b"0," * 40 + b"0]}"]
                )
            )
        self.assertEqual(mp_status, 413)
        self.assertEqual(js_status, 413)

    def test_db_session_closes_before_response_sent(self):
        events = []

        def fake_get_db():
            events.append("open")
            db = MagicMock()
            db.query.return_value.options.return_value.filter.return_value.order_by.return_value.all.return_value = []
            db.get.return_value = None
            try:
                yield db
            finally:
                events.append("close")

        async def run():
            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg):
                if msg["type"] == "http.response.start":
                    events.append("response.start")

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/game-state",
                "raw_path": b"/game-state",
                "query_string": b"match_id=1&home_team=Arsenal",
                "headers": [(b"host", b"testserver")],
            }
            await api.app(scope, receive, send)

        api.app.dependency_overrides[api.get_db] = fake_get_db
        try:
            asyncio.run(run())
        finally:
            api.app.dependency_overrides.clear()
        self.assertLess(events.index("close"), events.index("response.start"))


class EventApiTests(unittest.TestCase):
    def test_event_validation_and_db_constraints(self):
        for fn in (api.get_match_events, api.get_game_state, api.add_events_from_video, api.test_event):
            self.assertFalse(inspect.iscoroutinefunction(fn))

        engine, Session = _memory_session_factory()
        with Session() as db:
            db.add(Event(match_id=1, event_id="e1", event_type="goal", minute=10, description="Goal", raw_data={}))
            db.add(Event(match_id=2, event_id="e1", event_type="goal", minute=10, description="Goal", raw_data={}))
            db.commit()
            db.add(Event(match_id=1, event_id="e1", event_type="goal", minute=11, description="Dup", raw_data={}))
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

        def override_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        statements = []

        @sa_event.listens_for(engine, "before_cursor_execute")
        def record_sql(conn, cursor, statement, parameters, context, executemany):
            statements.append(statement)

        api.app.dependency_overrides[api.get_db] = override_db
        try:
            client = TestClient(api.app)
            gs = client.get(
                "/game-state?match_id=1&home_team=Arsenal",
                headers={"Origin": "http://127.0.0.1:3000"},
            )
            self.assertEqual(gs.status_code, 200)
            self.assertEqual(gs.headers.get("access-control-allow-origin"), "http://127.0.0.1:3000")
            self.assertTrue(any("FROM events" in s and "raw_data" not in s for s in statements))

            too_many = [{"type": "goal", "event_id": str(i)} for i in range(501)]
            self.assertEqual(client.post("/add_events", json={"match_id": 1, "events": too_many}).status_code, 422)
            self.assertEqual(
                client.post(
                    "/events/test", json={"match_id": 1, "event_id": "x", "description": "d" * 501}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/events/test", json={"match_id": 1, "event_id": "x", "description": "Goal", "minute": True}
                ).status_code,
                422,
            )
            self.assertEqual(client.get("/matches/1/events?limit=501").status_code, 422)
            self.assertEqual(client.get("/matches/1/events?limit=1").status_code, 200)
        finally:
            api.app.dependency_overrides.clear()

    def test_test_event_rejects_unclassified_and_duplicates(self):
        _, Session = _memory_session_factory()

        def override_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        api.app.dependency_overrides[api.get_db] = override_db
        try:
            client = TestClient(api.app)
            bad = client.post("/events/test", json={"match_id": 7, "event_id": "e1", "description": "Throw-in"})
            self.assertEqual(bad.status_code, 422)

            ok = client.post(
                "/events/test",
                json={"match_id": 7, "event_id": "e2", "description": "Goal by Saka", "team_name": "Arsenal"},
            )
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["event_type"], "goal")

            dup = client.post("/events/test", json={"match_id": 7, "event_id": "e2", "description": "Goal again"})
            self.assertEqual(dup.status_code, 409)
        finally:
            api.app.dependency_overrides.clear()

    def test_out_of_range_numbers_are_rejected(self):
        client = TestClient(api.app)
        for url in (
            f"/matches/{2**63}/events",
            f"/matches/1/events?offset={2**63}",
            f"/game-state?match_id={2**63}&home_team=A",
        ):
            self.assertEqual(client.get(url).status_code, 422, url)
        self.assertEqual(client.post("/add_events", json={"match_id": 2**63, "events": []}).status_code, 422)

    def test_feed_ids_are_reserved(self):
        _, Session = _memory_session_factory()
        with Session() as db:
            for call in (
                lambda: api.add_events_from_video(
                    api.MatchEventRequest(match_id=1, events=[{"event_id": "FEED-1", "type": "Goal"}]), db
                ),
                lambda: api.test_event(api.TestEventRequest(match_id=1, event_id="feed-1", description="Goal"), db),
            ):
                with self.assertRaises(HTTPException) as caught:
                    call()
                self.assertEqual(caught.exception.status_code, 422)

    def test_event_id_zero_is_kept(self):
        _, Session = _memory_session_factory()
        event = {"event_id": 0, "type": "Goal"}
        with Session() as db:
            api.add_events_from_video(api.MatchEventRequest(match_id=1, events=[event, event]), db)
            self.assertEqual([e.event_id for e in db.query(Event)], ["0"])

    def test_add_events_skips_duplicates_and_assigns_unique_fallback_ids(self):
        _, Session = _memory_session_factory()
        with Session() as db:
            db.add(Event(match_id=5, event_id="existing", event_type="goal", minute=1, description="Goal", raw_data={}))
            db.commit()

        def override_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        api.app.dependency_overrides[api.get_db] = override_db
        try:
            client = TestClient(api.app)
            payload = {
                "match_id": 5,
                "events": [
                    {"type": "goal", "event_id": "existing"},
                    {"type": "goal", "event_id": "dup_in_batch"},
                    {"type": "goal", "event_id": "dup_in_batch"},
                    {"type": "goal", "playerName": "A" * 300},
                    {"type": "goal"},
                    {"comment": "Throw-in"},
                ],
            }
            reply = client.post("/add_events", json=payload)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.json()["events_added"], 3)

            with Session() as db:
                stored = db.query(Event).filter(Event.match_id == 5).all()
                self.assertEqual(len(stored), 4)
                ids = {e.event_id for e in stored}
                self.assertEqual(len(ids), 4)
                long_player = next(e for e in stored if e.player_name)
                self.assertEqual(len(long_player.player_name), api.MAX_NAME_LEN)
        finally:
            api.app.dependency_overrides.clear()


def _goal(minute, **extra):
    return {"minute": minute, "team": {"name": "Home FC"}, "scorer": {"name": "Scorer"}, **extra}


def _feed_match(status="IN_PLAY", minute=39, home=0, away=0, **events):
    return {"id": 5, "status": status, "minute": minute, "score": {"fullTime": {"home": home, "away": away}}, **events}


class PollingTests(unittest.TestCase):
    def setUp(self):
        _, self.Session = _memory_session_factory()
        patcher = patch.object(api, "SessionLocal", self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def poll(self, *replies, match_id=None):
        with patch.object(api.api_client, "_get", side_effect=replies) as get:
            error = api.poll_once(match_id)
        return error, get

    def state(self, match_id=5):
        with self.Session() as db:
            return api.get_game_state(match_id, "Home FC", db)

    def test_poll_replaces_corrected_and_cancelled_events(self):
        with self.Session() as db:
            db.add(Event(match_id=5, event_id="mine", event_type="shot_on_target", minute=1))
            db.commit()
        self.assertIsNone(self.poll(_feed_match(goals=[_goal(12)], home=1), match_id=5)[0])
        self.assertIsNone(self.poll(_feed_match(goals=[_goal(13)], home=1), match_id=5)[0])
        with self.Session() as db:
            self.assertEqual([(e.event_type, e.minute) for e in db.query(Event)], [("shot_on_target", 1), ("goal", 13)])
        self.assertEqual(self.state()["score"], {"home": 1, "away": 0})
        self.poll(_feed_match(), match_id=5)
        self.assertEqual(self.state()["score"], {"home": 0, "away": 0})

    def test_feed_events_are_classified(self):
        match = _feed_match(
            goals=[_goal(10), _goal(20, type="OWN")],
            bookings=[{"minute": 30, "card": "YELLOW"}, {"minute": 31, "card": "RED"}],
            substitutions=[{"minute": 57, "playerOut": {"name": "A"}, "playerIn": {"name": "B"}}],
        )
        self.poll(match, match_id=5)
        with self.Session() as db:
            stored = db.query(Event).order_by(Event.minute).all()
            self.assertEqual([e.event_type for e in stored], ["goal", "goal", "yellow_card", "substitution"])
            self.assertEqual((stored[1].description, stored[3].player_name), ("Own goal: Scorer", "B"))

    def test_live_poll_follows_a_match_to_full_time(self):
        self.assertIsNone(self.poll({"matches": [_feed_match(home=2, away=1)]})[0])
        self.assertEqual(self.state()["gamePhase"], "LIVE")
        error, get = self.poll({"matches": []}, {"matches": [_feed_match("FINISHED", 90, 2, 1)]})
        self.assertIsNone(error)
        self.assertEqual(get.call_args.args[1], {"ids": "5"})
        state = self.state()
        self.assertEqual((state["gamePhase"], state["score"]), ("FINAL", {"home": 2, "away": 1}))
        self.assertEqual(self.poll({"matches": []})[1].call_count, 1)

    def test_failed_final_lookup_still_stores_live_matches(self):
        self.poll({"matches": [_feed_match(), {**_feed_match(), "id": 6}]})
        error, _ = self.poll({"matches": [_feed_match(minute=41, home=2)]}, RuntimeError("429"))
        self.assertEqual(error, "final results: 429")
        self.assertEqual(self.state()["score"], {"home": 2, "away": 0})

    def test_failed_poll_is_reported_and_keeps_the_last_good_state(self):
        self.poll(_feed_match(goals=[_goal(12)], home=1), match_id=5)
        self.assertEqual(self.poll(RuntimeError("403 Forbidden"), match_id=5)[0], "403 Forbidden")
        with patch.object(api, "_build_event", side_effect=RuntimeError("disk full")):
            error, _ = self.poll(_feed_match(goals=[_goal(12)] * 2, home=2), match_id=5)
        self.assertEqual(error, "match 5: disk full")
        self.assertEqual(self.state()["score"], {"home": 1, "away": 0})
        with patch.object(api, "polling_error", error):
            self.assertIn("disk full", TestClient(api.app).get("/polling/status").json()["message"])

    def test_polling_never_starts_second_thread(self):
        client = TestClient(api.app)
        with (
            patch.object(api.api_client, "get_matches", return_value=[]),
        ):
            r1 = client.post("/polling/start")
            t1 = api.polling_thread
            r2 = client.post("/polling/start")
            t2 = api.polling_thread
            self.assertEqual((r1.status_code, r2.status_code), (200, 200))
            self.assertIs(t1, t2)
            client.post("/polling/stop")
            t1.join(timeout=2)
            self.assertFalse(t1.is_alive())

        blocker = threading.Event()
        slow = threading.Thread(target=blocker.wait, daemon=True)
        slow.start()
        try:
            with (
                patch.object(api, "polling_thread", slow),
                patch.object(api, "polling_active", False),
            ):
                reply = client.post("/polling/start")
            self.assertEqual(reply.status_code, 409)
        finally:
            blocker.set()
            slow.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
