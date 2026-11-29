# Soccer Visual Detection Analytics (master repo)

One repo for the whole product:

- **`backend/`** – Python. Computer vision on match footage (YOLO person detection, ByteTrack, jersey-colour teams, frame-0 homography to a 105x68 m pitch), a Premier League match-outcome model, event storage, and two HTTP servers.
- **`frontend/`** – React + Vite fan app, imported from [ClutchQ](https://github.com/srikarvangala02/ClutchQ) (commit `2df07a1`). Stadium map, wait times, rewards and the Gemini "Pit Stop Predictor". Its game state is still simulated (random) and not connected to the backend.
- **`docs/`** – [SETUP.md](docs/SETUP.md) (environment and keys), [ARCHITECTURE.md](docs/ARCHITECTURE.md) (file map, roadmap), [PROGRESS.md](docs/PROGRESS.md) (phase reports), `pipeline/` (vision plan).

## Run

Set up the `soccerpy311` conda env and `backend/.env` first: see [docs/SETUP.md](docs/SETUP.md). Every command below was run on 2026-11-28 from `backend/` with that env active (`conda activate soccerpy311`).

```powershell
cd backend
python -m unittest test_homography test_premier_league_predictions   # 5 tests
python premier_league_predictions.py   # writes analysis/premier_league_*
python homography_demo.py              # frame-0 bird's-eye view -> analysis/homography_frame_0000.*
python process_video.py                # default uploads/videoplaybacktest.mp4 -> processed_videos/*_detected_*.mp4 (~2 min on GPU)
python server.py                       # http://localhost:8082: upload a video, process_video.py runs in the background
python unified_soccer_api.py           # http://localhost:8000/docs, needs DATABASE_URL in .env (SQLite works)
```

Known limits: `/analyze_video` on the API returns 0 detections because `models/player.pt`, `ball.pt` and `field.pt` don't exist yet. The game page on :8082 shows the oldest processed video, not the newest.

Roboflow hosted model check (uses Roboflow credits; load `.env` first as shown in SETUP.md):

```powershell
python check_roboflow_api.py
```

Frontend:

```powershell
cd frontend
npm install
npm run build
npm run dev                            # http://localhost:3000
```

The app renders only when `GEMINI_API_KEY` is set in `frontend/.env.local`. Without it, the page is blank. Vite copies that key into the browser bundle, so don't deploy it until Phase 3 moves Gemini calls to the backend.
