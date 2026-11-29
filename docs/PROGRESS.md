# Progress

Read this first in a new session, together with [ARCHITECTURE.md](ARCHITECTURE.md) and [SETUP.md](SETUP.md).

## Where things stand

- Branch: `phase1-cleanup` (local only, not pushed). `main` is untouched.
- Env: conda `soccerpy311` (Python 3.11.18, torch 2.14.1+cu126, CUDA on the RTX 3050) at `C:\Users\snell\miniconda3\envs\soccerpy311`.
- Secrets: `backend/.env` (gitignored) holds `ROBOFLOW_API_KEY` and `DATABASE_URL=sqlite:///./soccer_analytics.db`. The Roboflow key there is the **old, leaked** one. It still works, and it is still visible in public GitHub history (commit `0b158bf`). Rotate it and paste the new value into `backend/.env`. No commit contains a key.
- Phase 1 is finished and waiting for review. Phase 2 has not started.
- Visual status page: claude.ai artifact "Soccer Analytics Status" (https://claude.ai/artifact/ABLfY4oGutnotrKiDscvAo), built from `docs/status/index.html`. Update and republish it at every phase boundary, before the next phase starts.

## Phase 1 – Clean up (2026-11-28)

### What changed
| Commit | Change |
|---|---|
| `282b381` | Checkpoint: `backend/` + `frontend/` (ClutchQ `2df07a1`) + `docs/` layout. Stopped tracking `football-players-detection-3/`, `detection_results.csv` and the Premier League CSVs (still on disk, now gitignored) |
| `ea28e63` | Removed `enhanced_video_detector.py`, `main.py`, `detection_extractor.py`, `process_video_simple.py`, four print-only test scripts and six stale setup docs. Moved `POST /events/test` from `event_api.py` into `unified_soccer_api.py`, then removed `event_api.py`. Renamed the key-dependent scripts to `check_roboflow_api.py`, `check_roboflow_video.py` and `check_sports_package.py` |
| `9e0022b` | Notebook paths now resolve from `backend/notebooks/` |
| `4c6c7e4` | `environment.yml` pins CUDA 12.6 torch. Default sample video is now `uploads/videoplaybacktest.mp4` (the old `Downloads\samples` path didn't exist). Added `frontend/package-lock.json` |
| `ee12192` | Security and bug fixes in `server.py` and `unified_soccer_api.py` (below), plus SETUP.md, README, ARCHITECTURE.md and this file |

Fixes found while running things:
- **`server.py` served any file on disk, including `backend/.env`.** `GET /uploads/../.env` returned the Roboflow key, and the server listens on all network interfaces. Uploads could also write outside `uploads/`. The file name is now reduced to its basename in all three places. Verified: those requests now return 404, and an upload named `../x.mp4` lands in `uploads/`.
- **`unified_soccer_api.py` `/upload_video`** had the same write problem. Fixed the same way and verified.
- **`server.py` crashed after processing:** it unpacked two return values from `process_video()`, which returns one. Fixed.

### What ran and the results
All Python runs used `soccerpy311`, from `backend/`.

| Command | Result |
|---|---|
| `python -m unittest test_homography test_premier_league_predictions` | 5/5 pass |
| `python premier_league_predictions.py` | 1,520 training / 380 test matches. Accuracy 45.8% vs 42.6% always-home, log loss 1.046, Brier 0.630, 0 draws predicted. Same as before (differences only in the 17th decimal place) |
| `python homography_demo.py` | 23 detections projected, RMSE 1.82 m, 5/6 inliers. Coordinates within 0.3 mm of the committed output |
| `python process_video.py` | 525 frames in 1 min 51 s → `processed_videos/videoplaybacktest_detected_*.mp4`. Exit 0 |
| `python server.py` | :8082. `/` and video serving work, and upload starts processing. Verified: the background run logged "Processing complete" and wrote the video |
| `python unified_soccer_api.py` (SQLite) | :8000. `/`, `/docs`, `/upload_video`, `/events/test` (stored a goal), `/matches/1/events`, `/polling/status` all respond. `/analyze_video` returns 0 detections, because `models/*.pt` don't exist |
| `python check_roboflow_api.py` | Hosted v20 model found 25 objects on frame 0 (one API call) |
| `npm install`, `npm run build`, `npx tsc --noEmit` | All pass (one chunk-size warning; `/index.css` is referenced but missing) |
| `npm run dev` + browser | **Blank page without `GEMINI_API_KEY`**: `geminiService.ts` throws when the app loads. With a dummy key the UI renders, and the key appears in `dist/assets/*.js` |

I removed my test data afterwards: the test event row in `soccer_analytics.db`, the test uploads, and the `runs/` output.

### Corrections to earlier claims
- The local pipelines don't detect the ball or referees with YOLO. `process_video.py` and `video_detector.py` use the stock COCO `person` class; referees and goalkeepers are guessed from colour and position. The ball is detected only by Roboflow's hosted model (`process_video_roboflow.py`, `check_roboflow_*`, notebooks).
- Pitch mapping is frame-0 only (`valid_frame_range: [0, 0]`), as stated before.

### Not verified
- Notebooks: paths fixed but not executed. The training notebooks need the ball and field datasets, which `dataset_download.ipynb` downloads with the Roboflow key.
- `video_detector.py`, `game_2d_recreation.py`, `pitch_2d_visualizer.py`, `jersey_number_detector.py`, `train_*.py`, `process_video_roboflow.py`, `check_roboflow_video.py`, `check_sports_package.py`: not run.
- Live event polling: no football-data.org key.
- `conda env create -f environment.yml`: fails on this machine at Anaconda's Terms-of-Service check, because the user conda config includes `defaults`. The env was built with the two commands in SETUP.md instead.

### Known issues carried forward
- Hosted Gemini key is inlined into the browser bundle (Phase 3).
- The game page on :8082 shows the oldest processed video, and looks for `2d` videos that are no longer produced.
- `/analyze_video` reports success with 0 detections when models are missing, instead of an error.
- Both `opencv-python` and `opencv-python-headless` are installed (ultralytics pulls in the headless one). Nothing broke, but GUI windows (`cv2.imshow`) may fail.

### Decisions needed
1. Rotate the Roboflow key (you, in Roboflow), then paste the new key into `backend/.env`.
2. Optional: remove the old key from git history (rewrites `main`; needs a force-push).
3. Merge `phase1-cleanup` into `main`, or keep it open while Phase 2 runs.

## Phase 2 – plan (awaiting approval, 2026-11-28)

Sample clip: one continuous shot, 525 frames at 25 fps (21 s), no hard cuts. The camera moves from midfield to the penalty box and zooms in, with a fast pan at frames 446–451.

**Measurement (built first, before any vision change):**
| Part | Hand labels | Metric | Before |
|---|---|---|---|
| Pitch mapping | Pitch landmarks on 21 frames (1/s) | Landmark error in metres after mapping; share of 525 frames mapped | 1/525 frames (frame 0, 1.82 m fit error) |
| Team split | Team per ByteTrack track (~50) | Share of player detections with the right team; jersey colour vs SigLIP | not measured |
| Ball | Ball position or "not visible" every 5th frame (105) | Found within a few px; error of gap-filled positions | no local ball detector |
| Detection | none (13 test images on disk) | mAP for player and ball | not measured |

Tune thresholds on frames 0–262, report on 263–524. A second clip would be a stronger held-out test.

**Build order:** labelling page and evaluate script → per-frame 32-point keypoints + RANSAC, with camera-motion carry-forward ≤0.5 s marked "estimated", otherwise "unmapped" → soccer-trained player/ball detector → SigLIP+UMAP+KMeans vs jersey colour → ball tracking with speed-based outlier removal and marked gap filling → radar/Voronoi video + per-frame positions CSV → before/after report.

**Approvals needed:** download roboflow/sports pretrained weights from Google Drive (player 130 MB, ball 130 MB, pitch keypoints 134 MB; MIT repo, ultralytics AGPL), or use the Roboflow hosted API (credits) or train locally; download SigLIP base (813 MB, Hugging Face); add deps supervision, sports (GitHub), transformers, sentencepiece, protobuf, umap-learn, gdown; labelling full (~1 h) or light (~30 min); commit label JSON or not; second clip or not.
