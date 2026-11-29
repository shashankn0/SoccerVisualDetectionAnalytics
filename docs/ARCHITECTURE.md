# Architecture and roadmap

## What the product is

Two halves that were built separately and now live here:

| Half | Was | Does today | Should do |
|---|---|---|---|
| **Vision + predictions** (`backend/`) | SoccerVisualDetectionAnalytics | Detects people with a stock COCO YOLO model (`person` class only; no ball detection locally, referees/goalkeepers guessed from colour and position), tracks them (ByteTrack), splits teams by jersey colour (KMeans), projects frame 0 only onto a 105x68 m pitch, trains a Poisson match-outcome model on 5 PL seasons. Ball/keypoint/SigLIP work exists only in the notebooks via Roboflow hosted models | Turn live/broadcast footage + online data into a real-time **game state** (phase, stoppages, momentum, outcome probabilities) |
| **Fan app** (`frontend/`) | ClutchQ ("FanFlow") | React UI: stadium map, crowd-sourced vendor wait times, rewards, Gemini "Pit Stop Predictor" | Consume the backend's game state instead of its random simulator, so "go now / wait" is driven by what is actually happening on the pitch |

**The missing link:** `frontend/components/PitStopPredictor.tsx` builds its `GameState` from `Math.random()` every 8 s, and `frontend/services/geminiService.ts` asks Gemini to judge it. Nothing calls the backend. Every vendor, score and reward is mock data in `constants.tsx` / `App.tsx` state.

## Target data flow

```
broadcast / stadium video ─► detection (YOLO) ─► tracking (ByteTrack) ─► team assignment
                                                       │
                               keypoints ─► homography ─► pitch coordinates (m)
                                                       │
online data (fixtures, live events API, PL history) ───┤
                                                       ▼
                                     game-state service (backend API)
                                     - phase: LIVE / BREAK / stoppage
                                     - recent event, score, clock
                                     - outcome probabilities (Poisson → better)
                                                       │  REST / WebSocket
                                                       ▼
                                  frontend: Pit Stop Predictor, map, lines
```

`docs/pipeline/outline_flow.png` + `pipeline_outline.md` (from your vault) are the vision-side target: keypoint detection (32 pitch points), SigLIP→UMAP→KMeans team split, ball tracking, radar/Voronoi views.

## Current file map

### backend/ (state as of Phase 1, all run from `backend/` in `soccerpy311`)
| File | Role | State |
|---|---|---|
| `homography.py`, `homography_demo.py`, `calibrations/` | RANSAC image→pitch homography, demo render | Tests pass; demo runs (23 detections, 1.82 m RMSE). Calibration valid for frame 0 only |
| `process_video.py` | YOLOv8s `person` + ByteTrack + KMeans jersey colours, ref/goalie heuristics | Runs: 525-frame sample in 1 min 51 s on the RTX 3050 → `processed_videos/*_detected_*.mp4`. No ball, no pitch mapping |
| `video_detector.py` | `EnhancedSoccerDetector`: YOLOv8x `person` + own tracker + homography | Not run in Phase 1. Ball/field models disabled |
| `game_2d_recreation.py`, `pitch_2d_visualizer.py`, `jersey_number_detector.py` | 2D recreation, pitch drawing, OCR jersey numbers | Not run. Jersey OCR needs the Tesseract binary |
| `premier_league_predictions.py`, `data/premier_league/` (CSVs gitignored), `analysis/` | Poisson match model, 1,900 matches | Tests pass; 45.8% vs 42.6% always-home, 0 draws predicted |
| `unified_soccer_api.py` + `database.py`, `models.py`, `api_client.py`, `classifier.py` | FastAPI on :8000: video upload/analysis, event storage, live polling | Starts with SQLite; `/`, `/docs`, `/upload_video`, `/events/test`, `/matches/{id}/events`, `/polling/status` checked. `/analyze_video` returns 0 detections because `models/*.pt` don't exist. Live polling untested (needs football-data.org key) |
| `server.py` | Stdlib upload/viewer page on :8082 | Upload → `process_video.py` runs. Game page shows the first (oldest) processed video, not the newest |
| `process_video_roboflow.py`, `check_roboflow_api.py`, `check_roboflow_video.py` | Roboflow hosted v20 model (ball/goalkeeper/player/referee) | `check_roboflow_api.py` runs: 25 objects on frame 0. Uses Roboflow credits |
| `check_sports_package.py` | Roboflow `sports` package smoke script | Not run; `sports` not installed |
| `train_models.py`, `train_custom_model.py`, `download_roboflow_model.py`, `football-players-detection-3/` (gitignored) | Training on the Roboflow players dataset | Not run. Ball/field datasets come from `notebooks/dataset_download.ipynb` into `datasets/` |
| `notebooks/` | Roboflow tutorial (keypoints, SigLIP teams, ball paths), training, deployment | Paths fixed for `backend/notebooks/`; not executed |

Removed in Phase 1: `enhanced_video_detector.py`, `event_api.py` (its `/events/test` moved into `unified_soccer_api.py`), `main.py`, `detection_extractor.py`, `process_video_simple.py`, four print-only `test_*.py` checklists, six setup docs (replaced by `docs/SETUP.md`).

### frontend/
`App.tsx` (shell, tabs, rewards state), `components/` (`PitStopPredictor`, `StadiumMap`, `LineList`, `EarnSection`), `services/geminiService.ts`, `types.ts` (`GameState`, `Vendor`, `PitStopPrediction` – the contract the backend should serve).

## Roadmap

**Phase 0 – consolidate (done)**: one repo, `backend/` + `frontend/` + `docs/`.

**Phase 1 – clean up (done, see PROGRESS.md)**
Duplicates removed, one setup doc, CUDA env, notebook paths, run steps verified.
Deferred: split `backend/` into packages (`vision/`, `predictions/`, `events/`, `api/`) with tests in `tests/`.

**Phase 2 – make the vision pipeline correct**
1. Pitch keypoint detector (32 points) → per-frame homography; detect camera cuts.
2. ByteTrack IDs end-to-end + SigLIP/UMAP/KMeans team split (replaces colour heuristics).
3. Ball tracking with interpolation; radar / Voronoi outputs.
4. Evaluation set: labelled frames for detection mAP and homography error.

**Phase 3 – connect the halves**
1. Backend `GET /game-state` (and WebSocket) returning the frontend's `GameState` shape, fed by vision + live events API.
2. Frontend: swap the `Math.random()` simulator for that endpoint; keep Gemini (or a rules model) for the go/wait call.
3. Real vendor/wait-time storage instead of `MOCK_VENDORS`.

**Phase 4 – better predictions**
Dixon-Coles correction, rolling in-season updates, walk-forward validation; add in-game features from vision (possession, territory, shots) for live win probability.
