# Architecture and roadmap

## What the product is

Two halves that were built separately and now live here:

| Half | Was | Does today | Should do |
|---|---|---|---|
| **Vision + predictions** (`backend/`) | SoccerVisualDetectionAnalytics | Detects players/ball/refs with YOLO, tracks them (ByteTrack), splits teams by jersey colour (KMeans), projects frame 0 onto a 105x68 m pitch, trains a Poisson match-outcome model on 5 PL seasons | Turn live/broadcast footage + online data into a real-time **game state** (phase, stoppages, momentum, outcome probabilities) |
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

### backend/ – keep (working core)
| File | Role | State |
|---|---|---|
| `homography.py`, `homography_demo.py`, `calibrations/` | RANSAC image→pitch homography, demo render | Tested (`test_homography.py`); calibration valid for frame 0 only |
| `video_detector.py` | `EnhancedSoccerDetector`: YOLO detect + simple tracking + homography | Main detector; uses `models/*.pt` |
| `process_video.py` | End-to-end video run: YOLO + ByteTrack + KMeans team colours, ref/goalie rules | Most complete video script; `VIDEO_PATH` is hard-coded |
| `game_2d_recreation.py`, `pitch_2d_visualizer.py`, `jersey_number_detector.py` | 2D recreation, pitch drawing, OCR jersey numbers | Depend on `video_detector` |
| `premier_league_predictions.py`, `data/premier_league/`, `analysis/` | Poisson match model, 1,900 matches | Tested; 45.8% vs 42.6% baseline, never predicts draws |
| `unified_soccer_api.py` + `database.py`, `models.py`, `api_client.py`, `classifier.py` | FastAPI: video upload/analysis + live event polling into SQL | Main API; this is where the game-state endpoint belongs |
| `server.py` | Stdlib upload/viewer page on :8080 | Dev UI; overlaps with frontend |
| `train_models.py`, `train_custom_model.py`, `download_roboflow_model.py`, `football-players-detection-3/` | Training on the Roboflow dataset | `train_models.py` expects ball/field datasets that are not here |
| `notebooks/` | Roboflow tutorial, training, deployment experiments | Moved from root: relative paths inside may need `../` |

### backend/ – duplicates to merge or delete (decide in next pass)
| File | Overlaps with |
|---|---|
| `enhanced_video_detector.py` | Older copy of `video_detector.py` (same class name) |
| `event_api.py` | Subset of `unified_soccer_api.py` |
| `main.py` | 20-line upload stub, covered by `unified_soccer_api.py` |
| `process_video_simple.py`, `process_video_roboflow.py` | Hosted-Roboflow variants of `process_video.py` |
| `detection_extractor.py` | One-off CSV dump; `process_video.py` does this |
| `test_complete_pipeline.py`, `test_integration.py`, `test_detection_logic.py`, `test_enhanced_detection.py` | Print-based checklists, not real tests |
| `test_roboflow_api.py`, `test_roboflow_video.py`, `test_sports_package.py` | Manual integration scripts needing API keys |
| `docs/*SETUP*.md`, `QUICK_START.md`, `README_PYTHON_VERSION.md`, `PYTHON_VERSION_SUMMARY.md`, `ENVIRONMENT_SETUP_COMPLETE.md` | Six overlapping setup docs → one |

### frontend/
`App.tsx` (shell, tabs, rewards state), `components/` (`PitStopPredictor`, `StadiumMap`, `LineList`, `EarnSection`), `services/geminiService.ts`, `types.ts` (`GameState`, `Vendor`, `PitStopPrediction` – the contract the backend should serve).

## Roadmap

**Phase 0 – consolidate (done)**: one repo, `backend/` + `frontend/` + `docs/`.

**Phase 1 – clean up**
1. Delete/merge the duplicates above; collapse setup docs into one.
2. Turn `backend/` into packages (`vision/`, `predictions/`, `events/`, `api/`) and fix imports; move real tests into `tests/`.
3. Replace hard-coded `VIDEO_PATH`s with CLI args; one `environment.yml`.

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
