# Master plan: Soccer Visual Detection Analytics + ClutchQ

Handoff document for any AI coding agent (or person) continuing this project. Read it fully before the first change. It records where the project stands on 2026-11-29, how to work, which models to use for each phase, and a step-by-step plan for every phase, including what to measure and when a step is done.

To start an agent session, paste the prompt in [HANDOFF_PROMPT.md](HANDOFF_PROMPT.md).

Companion files: [PROGRESS.md](PROGRESS.md) (phase reports), [ARCHITECTURE.md](ARCHITECTURE.md) (file map), [SETUP.md](SETUP.md) (environment), [pipeline/](pipeline/) (the owner's original vision plan and flow diagram), `graphify-out/` (code knowledge graph, see section 3).

---

## 0. The goal in one paragraph

Match video goes through a computer-vision pipeline (detect, track, split teams, map to a 2D pitch, track the ball, recognise events). Together with live match data, it produces a **game state** that the fan app (ClutchQ, in `frontend/`) uses. Its main job is to tell a fan in the stadium when it is safe to leave their seat ("Pit Stop Predictor"), plus line wait times and rewards. A separate match-outcome model predicts results. Every number shown to a fan must come from video, from a live data feed, or be clearly marked as unavailable. Nothing invented.

---

## 1. Rules for whoever continues (from the owner)

1. Start each phase by reading README.md, docs/ARCHITECTURE.md, docs/pipeline/, docs/PROGRESS.md, this file and the code involved. If they disagree with this plan, say so before acting.
2. Give the owner a short plan for the phase and wait for approval before editing. Stop at the end of each phase.
3. Ask before deleting or merging files, adding major dependencies, retraining large models or making paid API calls.
4. **Do not commit.** The owner commits himself so GitHub shows only his name. At the end of each phase, print the exact `git add` / `git commit` commands for him. Never add `Co-Authored-By` lines. Never push.
5. Never commit secrets, datasets, videos or model weights (`.gitignore` already covers `datasets/`, `models/`, `*.pt`, `*.mp4`, `.env`).
6. Run backend scripts from inside `backend/` with the `soccerpy311` conda env.
7. Don't describe something as working unless you ran it. Label anything simulated, estimated or placeholder.
8. Tune on validation data, report on test data, never the other way round.
9. At the end of each phase: update `docs/PROGRESS.md`, refresh the code graph (`graphify update .`), and refresh the status page (`docs/status/index.html`, published as the claude.ai artifact "Soccer Analytics Status" when the agent can publish; otherwise just update the file). The status page shows the **current state only**: rewrite its sections, delete what is stale or superseded, and never append dated update sections. History belongs in PROGRESS.md and git.
10. The owner has limited AI credits. Prefer cheap, local, measurable steps. Check spend before long jobs, and run long jobs (training, downloads) in the background.

---

## 2. Where things stand (2026-11-29)

### Repository
- Single branch `main`, local. History was rewritten on 2026-11-29: the old leaked Roboflow key is replaced by `REDACTED_ROBOFLOW_KEY` in every commit, and `Co-Authored-By: Claude` trailers are removed. **The owner must force-push once** (`git push --force-with-lease origin main`) for GitHub to match. The old key is revoked; a new one goes in `backend/.env` (gitignored) under `ROBOFLOW_API_KEY` (currently a placeholder).
- Layout: `backend/` (all Python, flat modules, run from `backend/`), `frontend/` (React/Vite fan app from ClutchQ), `docs/`.

### Verified working (all run on 2026-11-28/29)
| Piece | Result |
|---|---|
| Unit tests `test_homography`, `test_premier_league_predictions`, `test_game_state`, `test_vision` | 13/13 pass (2026-11-29) |
| Outcome model `premier_league_predictions.py` | 45.8% accuracy vs 42.6% always-home on 380 matches of 2025/26; log loss 1.046; never predicts a draw |
| `homography_demo.py` | Frame-0 manual calibration of the sample clip, 1.82 m fit RMSE |
| `process_video.py` | Stock YOLOv8s `person` + ByteTrack + jersey-colour KMeans; 525 frames in 1 min 51 s |
| `server.py` (:8082) | Upload → background processing works; path traversal fixed |
| `unified_soccer_api.py` (:8000, SQLite) | Event endpoints work; `/analyze_video` returns 0 detections because `models/player.pt` etc. never existed |
| Frontend | Builds and type-checks; blank page without `GEMINI_API_KEY`; with a key, the key is inlined into the browser bundle (must fix in Phase 3) |

### Added by a parallel session (not yet verified by the planner)
- `backend/game_state.py` + `GET /game-state?match_id=&home_team=` + CORS for `http://localhost:3000`, and `PitStopPredictor.tsx` polls it when `GAME_STATE_URL` is set (falls back to the random simulator otherwise). Its 4 unit tests (`backend/test_game_state.py`) pass as of 2026-11-29; the endpoint has not been exercised end to end with the frontend yet.

### Phase 2 work in progress (uncommitted at time of writing)
| File | What it is | State |
|---|---|---|
| `backend/eval/fetch_gsr.py` | Downloads chosen SoccerNet-GSR sequences via HTTP range reads (no 10 GB zips) | Works |
| `backend/eval/evaluate.py` | Grades detection, pitch mapping, team split, ball tracking against SN-GSR labels; caches model outputs in `datasets/sn-gsr/cache/` | All four parts ran on validation. See the dated §5.1 and §5.2 results in PROGRESS.md. |
| `backend/vision.py` | Phase 2 pipeline: soccer YOLOv8x detection, ByteTrack, SigLIP teams, per-frame homography from 32 keypoints with a 0.5 s hold, ball tracking with marked gap filling, radar + Voronoi video, positions CSV | **Written, not yet run end to end** |
| `backend/requirements.txt` | + supervision, transformers, sentencepiece, protobuf, umap-learn, gdown, sports (pinned commit `e933590`) | Installed in `soccerpy311` |

Downloaded (gitignored, on disk):
- `backend/models/football-player-detection.pt` (YOLOv8x, classes ball/goalkeeper/player/referee, imgsz 1280), `football-ball-detection.pt` (YOLOv8x, ball), `football-pitch-detection.pt` (YOLOv8x-pose, 32 keypoints, imgsz 640). From the MIT-licensed [roboflow/sports](https://github.com/roboflow/sports) repo (Google Drive links in `examples/soccer/setup.sh`). The weights are Ultralytics models (AGPL-3.0, see section 9).
- SoccerNet-GSR (GPL-3.0 data), under `backend/datasets/sn-gsr/`:
  - `valid/`: SNGS-021, 031, 041, all 750 frames each (tuning set)
  - `test/`: SNGS-116, 121, 126, 131, 136, 141, all 750 frames each (report set)
  - `train/`: all 57 manifest sequences, every 10th frame (4,275 frames, 2.2 GB, for fine-tuning)
- SigLIP (`google/siglip-base-patch16-224`, 813 MB) downloads automatically from Hugging Face on first use of `TeamClassifier`.

### Phase 2 measurements so far (SN-GSR **valid**, so not a final result)
| Pitch mapping variant | Frames mapped | Median error | 90th pct | Within 2 m |
|---|---|---|---|---|
| Pretrained keypoints, `sports` default template (41 × 20.15 m penalty box) | 94.4% | 10.3 m | 40.7 m | 6.0% |
| Same, FIFA template (40.32 × 16.5 m box), **now in `vision.py`** | 94.4% | 8.6 m | 28.1 m | 7.8% |
| + hold last homography 0.5 s | 96.7% | ~same | ~same | ~same |
| Square input and corrected penalty arcs, 0.5 s hold | 99.4% | 5.77 m | 16.83 m | 8.1% |
| PnLCalib every tenth frame, 0.5 s hold (selected) | 97.9% | 0.88 m | 3.37 m | 80.1% |
| Keypoint confidence 0.3 / 0.5 / 0.7 | 96.6 / 94.4 / 92.1% | 9.9 / 10.3 / 10.8 m (default template) | | |

Diagnosis so far: keypoint **identities are correct** (checked visually on SNGS-021 frame 300), the homography fits the detected keypoints tightly (median inlier RMSE 0.26 m), and the orientation is right (a flipped template gives 28–54 m). The remaining error is spread over every frame, so it is not a few bad frames. The likely causes are keypoint *localisation* error, made worse in perspective when only far-side or centre keypoints are visible, plus domain shift: the model was trained on Roboflow's broadcast images, not SoccerNet's. **Conclusion: the pretrained pitch keypoint model is not accurate enough on SoccerNet broadcasts (target is under 2 m median). Section 5.2 gives the fix.**

### Hardware (owner's laptop)
- CPU Intel i5-12450HX (8 cores / 12 threads), 15.7 GB RAM, 222 GB free disk.
- GPU NVIDIA RTX 3050 Laptop, **6 GB VRAM**, driver 577 (CUDA 12.9). PyTorch 2.14.1+cu126.
- What fits locally: inference with YOLOv8x-size models (about 4–8 fps at 1280 px per model); fine-tuning YOLO s/m sizes at 640–960 px with batch 4–8; YOLO-pose s/m at 640. Tight or too slow: anything x-size at 1280, RF-DETR medium/large, video transformers, VLM fine-tuning. For those, use a cloud GPU (Colab, Kaggle, RunPod with A100/L4) and copy the weights back.

---

## 3. Codebase map and the graphify knowledge graph

`graphify-out/` holds a knowledge graph of the repo (current counts in GRAPH_REPORT.md):
- `GRAPH_REPORT.md`: communities, "god nodes" (most connected), surprising links. Read this first for orientation.
- `graph.json`: the graph, for queries. `graph.html`: interactive view, open in a browser.
- Refresh after code changes with the CLI (`C:\Users\snell\.local\bin\graphify`, no LLM, no cost): `graphify update .` from the repo root. Query it: `graphify explain "run_video"`, `graphify path "PitStopPredictor" "build_game_state"`. In Claude Code, `/graphify` does the same with an LLM pass for docs.
- Only the report, `graph.json` and `graph.html` are committed; `cache/` and dated backup folders are gitignored.

Main communities: numpy/vision pipeline (`vision.py`), Frontend Game-State UI, ByteTrack Team Assignment (`process_video.py`), Premier League Predictions, JerseyNumberDetector, 2D Pitch Visualizer, Local Web Server (`server.py`), Enhanced Video Detector (`video_detector.py`), Database and API Startup, Event Classifier Rules, External Soccer API Client, `build_game_state`, `HttpFile` (`eval/fetch_gsr.py`), Model Training.

Most connected code: `EnhancedSoccerDetector` (video_detector.py), `Pitch2DVisualizer`, `transform_points()` / `estimate_homography()` (homography.py, reused by `vision.py`), `Game2DRecreator`, `JerseyNumberDetector`, `run_video()` (vision.py), `Event` (models.py).

Key flows:
- **Video (old):** `server.py` upload → `process_video.process_video()` → `processed_videos/*_detected_*.mp4`.
- **Video (Phase 2):** `vision.run_video()` → `processed_videos/<name>_phase2.mp4` + `<name>_positions.csv`.
- **Events:** `api_client.SoccerAPIClient` → `classifier.EventClassifier` → `models.Event` (SQL) → `game_state.build_game_state()` → `GET /game-state` → `frontend/components/PitStopPredictor.tsx`.
- **Predictions:** `data/premier_league/*.csv` → `premier_league_predictions.py` → `analysis/premier_league_*`.

Legacy code expected to be replaced by `vision.py` once it proves itself: `video_detector.py`, `game_2d_recreation.py`, `pitch_2d_visualizer.py`, `process_video_roboflow.py`. Don't delete them without the owner's approval.

---

## 4. Which AI model to use, per phase

The owner will run this with an AI coding agent and switch models as the work changes. Use the strongest model only where reasoning is hard. Model names change often, so these are tiers:

| Tier | Use for | Examples (pick what the agent offers) |
|---|---|---|
| **Top reasoning** | Planning a phase, debugging numeric or geometric errors (homography, calibration), evaluation design and leakage audits, reading research papers, architecture decisions | GPT-5-class "thinking" / o-series at high reasoning, Claude Opus-class |
| **Standard coding** | Writing and refactoring modules, tests, API endpoints, React components, data converters | GPT-5-class default / Codex-style coding model, Claude Sonnet-class |
| **Fast / mini** | Formatting docs, updating PROGRESS.md, renaming, small config edits, summarising logs | mini / flash / Haiku-class |
| **Multimodal** | Checking sample frames, overlays, failure-case galleries, UI screenshots | any model that accepts images |

Per phase:
- **Phase 2** (vision accuracy): top reasoning for 5.2 (pitch) and the evaluation design; standard coding for converters and training scripts; multimodal to review overlay frames.
- **Phase 3** (connect app): standard coding for most of it; top reasoning only for the data-contract and security review (keys, CORS).
- **Phase 4** (predictions): top reasoning for the leakage audit and evaluation protocol; standard coding for features and models.
- **Phase 5+**: top reasoning to choose methods; standard coding to integrate.

Not to be confused with the AI agent: **ASTRA** is also the name of a soccer *action-spotting* model (section 8.2).

---

## 5. Phase 2: make the vision pipeline correct

Goal: per-frame pitch positions, teams and ball that are **measured** against public labels, with before/after numbers, sample frames and failure cases.

### 5.1 Evaluation (validation run completed)
Data: SoccerNet Game State Reconstruction ([SN-GSR-2025 on Hugging Face](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025), GPL-3.0, no gating). Each 30 s, 25 fps broadcast clip has boxes for players, goalkeepers, referees and the ball, track IDs, role, **team (left/right)**, jersey number, each object's **pitch position in metres** (centre origin, x along the length, y across, top touchline y = −34), and pitch-line annotations. Schema: `info`, `images` (`is_labeled`), `annotations` (`bbox_image`, `bbox_pitch`, `bbox_pitch_raw`, `attributes`), `categories` (1 player, 2 goalkeeper, 3 referee, 4 ball, 5 pitch lines).

Commands (from `backend/`):
```powershell
python eval/fetch_gsr.py --split test --list
python eval/fetch_gsr.py --split valid --sequences SNGS-021 SNGS-031 SNGS-041
python eval/evaluate.py --split valid --parts detection teams ball     # first run: debug these parts
python eval/evaluate.py --split test                                   # report numbers only after tuning on valid
```
Metrics written to `analysis/phase2_metrics_<split>.json`:
- **Detection** (every 5th frame): AP50, precision and recall at conf 0.3, for "people" (player + goalkeeper + referee) at IoU 0.5 and for the ball (centre within 15 px); role accuracy for models that predict roles. Candidates: `stock_yolov8s_640` (today's pipeline), `sports_player_v9`, `sports_ball_v2`, plus `--finetuned <weights>`.
- **Pitch mapping** (every frame): share of frames mapped; error in metres between each labelled person's projected foot point and their true pitch position (median, 90th percentile, within 1 m / 2 m), split by `measured` and `held` frames.
- **Teams** (every 5th frame, ground-truth boxes, so detection errors don't leak in): accuracy per detection and per track (majority vote) for jersey-colour KMeans (today's method, reused from `process_video.get_player_team`) vs SigLIP + UMAP + KMeans (`sports.common.team.TeamClassifier`). Accuracy uses the better of the two label orders.
- **Ball** (every frame): recall and precision (within 15 px) for raw best-per-frame detections vs tracked + gap-filled, and precision of the estimated (gap-filled) positions alone.

Before numbers to record ("today"): stock YOLOv8s for detection; jersey colour for teams; no ball; pitch mapping = 0% of frames (only a manual one-frame calibration exists).

### 5.2 Pitch mapping: the main open problem
PnLCalib passed the validation target of under 2 m median at ≥90% coverage. The runtime measures every tenth frame and retains the 12-frame hold. On three validation clips it scored 0.88 m at 97.9% coverage. The corrected YOLO fallback scored 5.77 m at 99.4%. Freeze the selected pitch settings for the final test report. See the [comparison](PROGRESS.md).

1. **Check the measurement itself (top reasoning model, 30 min).** Fit a "ground-truth homography" per frame from SN-GSR's own correspondences: each labelled person's foot point in the image (`bbox_image` bottom-centre) ↔ `bbox_pitch_raw` bottom-middle. Run RANSAC over the 15–20 people in a frame. Project the 32 template points with that homography and compare them with the model's keypoints in pixels. This separates keypoint error (pixels) from template or convention error. If the ground-truth homography reprojects people under 0.5 m, the labels and convention are fine.
2. **Use more of what the model gives.** Weight RANSAC by keypoint confidence, require at least 6 inliers, reject homographies whose projected image corners fall far outside the pitch, and smooth across frames. Measure each change alone.
3. **Train a pitch keypoint model on SoccerNet labels, no hand labelling (likely the real fix).** With step 1's per-frame ground-truth homography on the 4,275 SN-GSR train frames, project the 32 FIFA-template points into each image, keep visible ones as YOLO-pose labels (`kpt_shape: [32, 3]`), and fine-tune `football-pitch-detection.pt` or a fresh YOLO-pose s/m at 640 px. Fits on 6 GB at batch 8; roughly 1–2 h for 50 epochs (estimate; measure the first epoch). Validate on the valid sequences.
4. **If still above 2 m, adopt a calibration method built on SoccerNet line annotations:** keypoints and lines with a full camera model. Candidates: [PnLCalib](https://arxiv.org/abs/2404.08401) (keypoints plus lines, non-linear refinement, evaluated on SoccerNet-Calibration and World Cup datasets) and the [keypoint-exploitation method](https://arxiv.org/html/2410.07401v1) that reports first place in the SoccerNet Camera Calibration Challenge 2023. Check their licences and whether weights are public before integrating.
5. Keep `PitchTracker`'s hold (0.5 s, marked `held`). Add camera-motion propagation (optical flow on the grass and stands, ignoring players) only if gaps remain a problem.

Done when: test median under 2 m and at least 90% of frames mapped, or a documented reason why not with the best achieved.

### 5.3 Detector: is Roboflow needed? (No, at runtime.)
"Roboflow" here means two different things:
- the **hosted API**: costs credits per frame, adds network latency, and needs a key; and
- **models trained on Roboflow datasets**: the `sports` weights are ordinary Ultralytics files that run locally.

The plan uses local models only. Roboflow stays useful as a **dataset source** (Universe, CC BY 4.0, free key to download).

Steps:
1. Run `evaluate.py --parts detection` on valid then test: stock YOLOv8s vs `sports_player_v9` vs `sports_ball_v2`. Expect the soccer-trained models to win clearly on people precision (stock YOLO also detects crowd and staff) and on the ball.
2. **Fine-tune on SN-GSR train** (public data, no labelling):
   - Write `eval/gsr_to_yolo.py` to convert the train and valid labels to YOLO detection format, with classes in the same order as the sports model (0 ball, 1 goalkeeper, 2 player, 3 referee).
   - Train `yolo11m` or `yolo26m` (Ultralytics ships both; YOLO26 adds small-target-aware label assignment, see [YOLO26 analysis](https://arxiv.org/pdf/2601.12882)) at imgsz 960–1280, batch 4, about 40 epochs, in the background.
   - Compare with `--finetuned runs/detect/<name>/weights/best.pt` on **valid**. Use the frozen selection for the test report in §5.8.
3. **Licence-friendly alternative:** [RF-DETR](https://roboflow.com/model-licenses/rf-detr). Sizes Nano to Large are Apache-2.0, while Ultralytics YOLO is AGPL-3.0. Train it on a cloud GPU (6 GB is too tight for medium and up). Worth doing before any commercial launch (section 9).
4. Select the detector on validation people AP50 and ball recall, then report its frozen result on test, at a usable speed. Target: at least 5 fps for the full pipeline offline on the laptop; real-time needs a server GPU (section 8.1).

### 5.4 Tracking
ByteTrack (in `vision.py`) is the start. Measure ID switches with SN-GSR track IDs (HOTA/IDF1 via [TrackEval](https://github.com/JonathonLuiten/TrackEval)). Then try BoT-SORT with camera-motion compensation (`ultralytics` `botsort.yaml`, `gmc_method: sparseOptFlow`) and ReID. Broadcast pans break plain IoU trackers. The 2024 GSR winner credits post-processing for association ([SoccerNet 2024 results](https://arxiv.org/pdf/2409.10587)).

### 5.5 Teams
Run `evaluate.py --parts teams`. Choose jersey colour or SigLIP using validation, then report the choice on test, and always vote per track (tracklet majority). Goalkeepers join the team whose players' centroid is nearest (implemented). Referees come from the detector's class. If both methods are below 95% per track, fit the classifier per match half and check kit-colour confusions (referee vs a team).

### 5.6 Ball
1. Measure `sports_ball_v2` at 1280 px raw vs `vision.track_ball` (most confident candidate within a 60 px/frame jump gate, switch to a clearly more confident candidate elsewhere after 5 frames, re-acquire after 1 s, linear fill of gaps of 10 frames or fewer marked `estimated`). Tune gate and gap length on valid.
2. If recall is low, add `sv.InferenceSlicer` tiles (the ball is about 10 px at 1080p) or fine-tune the ball model on SN-GSR ball boxes.
3. Next level: heatmap trackers over several frames, which handle blur and occlusion, such as [TrackNet](https://arxiv.org/pdf/1907.03698) and the [WASB sports-ball baseline](https://arxiv.org/pdf/2311.05237). Train on SN-GSR ball labels on a cloud GPU.
4. Report ball metrics for detected and estimated positions separately, always.

### 5.7 Radar and Voronoi views
`vision.run_video()` writes a broadcast + radar + Voronoi video and a positions CSV (`frame, track_id, role, team, x_img, y_img, x_m, y_m, pitch_state, estimated`). First runs:
```powershell
python vision.py uploads/videoplaybacktest.mp4
python vision.py datasets/sn-gsr/test/SNGS-116/img1   # a frames folder: add folder input if needed
```
The Voronoi panel is labelled "visible players only": a broadcast camera shows about half the pitch. Check the output frames with a multimodal model.

### 5.8 Phase 2 report
Before/after table (test split) for detection, pitch, teams and ball; 6–8 sample frames (good and bad); a failure-case list (fast pans, close-ups, replays, crowded penalty box, ball in the air or occluded, similar kit colours). Update PROGRESS.md, refresh graphify, update the status page, and give the owner commit commands.

---

## 6. Phase 3: connect backend and frontend

Contract: `frontend/types.ts` `GameState` (`sport, currentPeriod, timeRemaining, recentEvent, isCommercialBreak, score{home,away}, gamePhase PRE|LIVE|BREAK|FINAL`). Propose changes to the owner first. Recommended changes:
- Add `source` per field (`"events" | "video" | "unavailable"`) and `updatedAt`, so the app can show staleness.
- Make `timeRemaining` explicit: soccer counts up (`elapsedMinute`) plus `addedTime` when known.
- Replace `isCommercialBreak` for soccer with `stoppage: {kind, sinceSeconds}`, since soccer has no TV timeouts. Stoppage kinds come from events (substitution, VAR, injury, goal celebration) or video (ball out of play, from action spotting, section 8.2).

Where each field comes from:
| Field | Live events API | Video | Today |
|---|---|---|---|
| score, goals, cards, subs | yes | no (optional: scoreboard OCR) | from stored events (`build_game_state`) |
| period, elapsed minute | yes | scoreboard OCR possible | events (minute) |
| ball in or out of play, stoppage length | partly | yes, via action spotting | not yet |
| pitch positions, possession, attacking third | no | yes (Phase 2 outputs) | not yet |
| halftime, full time | yes (status) | partly | FINAL never reported (noted in code) |

Steps:
1. Verify the parallel session's work: run `python -m unittest test_game_state`, start the API, call `/game-state`, run the frontend with `GAME_STATE_URL` set, and see the predictor change when events are posted to `/events/test`.
2. **Move Gemini to the backend.** `POST /pit-stop` calls Gemini (or a rules model) server-side with the key from `backend/.env`. Remove the `process.env.API_KEY` inlining from `vite.config.ts` and the client SDK from the bundle. Afterwards, grep `frontend/dist` for any key to confirm.
3. Fix the blank page: no SDK construction when the app loads; show "prediction unavailable" when the backend fails.
4. Loading, stale and error states: show the age of the data, a "stale" badge after 30 s without an update, and a retry with backoff.
5. **Replay mode for demos:** a backend endpoint that steps through a recorded match (stored events plus a `vision.py` positions CSV) on a timer, labelled REPLAY in the UI. This lets the owner demo without a live match.
6. Live data provider: `api_client.py` targets football-data.org. Check the current free-tier limits and whether it gives minute-level events; alternatives are API-Football (api-sports.io) or a paid feed. For history and replay, [StatsBomb open data](https://github.com/statsbomb/open-data) (free event JSON for many matches) is ideal. Ask before any paid plan.
7. Replace `MOCK_VENDORS` with a backend `vendors` table plus a report endpoint (crowd-sourced wait times); rewards stay local until auth exists.

Done when: a sample upload or replay visibly updates the fan app, with steps for the owner to reproduce it.

---

## 7. Phase 4: improve predictions

Current: an independent Poisson model with attack/defence strengths, trained on 2021/22–2024/25 and tested on 2025/26. It scores 45.8% vs 42.6% always-home, log loss 1.046, Brier 0.630, and never predicts draws.

1. **Leakage audit first** (top reasoning model): features must use only matches before kickoff; there is no same-season future data; team-name normalisation must not use test-season info. Note that 2025/26 has already been looked at once, so treat it as "used". Make **2024/25 the validation season** for tuning. For a truly clean test, log predictions for the 2026/27 season *before* each matchday (prospective test) and score them weekly.
2. Baselines on the same protocol: always-home, empirical base rates, Elo (with home advantage), and the current Poisson.
3. Metrics: accuracy, log loss, Brier, **calibration** (reliability diagram, expected calibration error), and per-class precision/recall including **draws**.
4. One change at a time, each kept only if validation log loss improves:
   1. Dixon-Coles low-score correction plus time-decay weighting.
   2. Rolling in-season updates (refit weekly).
   3. Bivariate Poisson or ordered logistic / gradient boosting on rolling form features (goals, shots, xG where licensed).
   4. Bookmaker closing odds as a **benchmark** only (football-data.co.uk publishes them), never as a feature for a "pure" model.
5. Draws: don't force them. Report draw calibration. Use the full probability vector in the app.
6. Data: DataHub EPL CSVs (in repo, gitignored) plus football-data.co.uk seasons (results, shots, odds). Check each source's terms before scraping anything (for example Understat xG).

Done when: a table of what helped and what didn't. No improvement is an acceptable result.

---

## 8. Phase 5 and beyond (future)

### 8.1 Real time
- Today the pipeline is offline (a file in, videos and a CSV out). For live use: ingest the stream (RTSP or HLS) → batched GPU inference on a server (an L4 or A10 runs YOLO-m at well over 25 fps) → state updates over WebSocket or Server-Sent Events to the app. Latency budget: under 2 s glass-to-app for the Pit Stop Predictor.
- Process at a reduced rate (5–10 fps) for game state; full rate only for ball analytics.
- Detect camera cuts and replays (frame-difference spikes plus a small classifier), and pause pitch mapping during replays.

### 8.2 Events from video (stoppages for the Pit Stop Predictor)
SoccerNet action spotting covers classes such as ball out of play, throw-in, goal kick, corner, substitution, foul and goal. These are what decide "safe to leave". Candidates:
- [T-DEED](https://github.com/arturxe2/T-DEED), winner of the 2024 SoccerNet ball action spotting challenge;
- [ASTRA](https://github.com/arturxe2/ASTRA) (action-spotting transformer, 3rd in 2023; needs pre-extracted features).

Train or fine-tune on a cloud GPU, then map spotted actions to `stoppage` kinds.

### 8.3 Player identity
- Jersey numbers: torso crop (pose model) → scene-text OCR such as PARSeq, or a vision-language model on a few keyframes per track; aggregate per track. See [SoccerNet 2025 results](https://arxiv.org/pdf/2508.19182), where top game-state entries used PARSeq or VLMs, and [single-stage jersey recognition, CVPR-W 2025](https://lukaszgrad.github.io/jnr) (85.6% tracklet accuracy on SoccerNet).
- End-to-end benchmark: SoccerNet GSR's GS-HOTA metric ([paper](https://arxiv.org/abs/2404.11335)); the 2024 winner scored 63.81. A strong open pipeline is described in [From Broadcast to Minimap](https://arxiv.org/abs/2504.06357). Use the official `sn-gamestate` evaluation once the pipeline outputs per-frame identities.

### 8.4 Analytics features for the app
Possession share, territory (Voronoi area), pressure on the ball carrier, attacking-third entries and momentum. Each computed from Phase 2 outputs, labelled "estimated from broadcast video".

### 8.5 Product and engineering
- Restructure `backend/` into packages (`vision/`, `events/`, `predictions/`, `api/`) with tests under `tests/`. This was deferred from Phase 1; do it once `vision.py` replaces the legacy video scripts.
- Docker images for the API and the GPU worker; CI running unit tests and `evaluate.py` on a tiny fixture.
- Auth, rewards persistence and vendor management for ClutchQ.

---

## 9. Licences and risks

| Item | Licence | Consequence |
|---|---|---|
| Ultralytics YOLO (v8/11/26) code and weights, including the `sports` models | AGPL-3.0 | Fine for research and open source. A closed commercial product needs an Ultralytics Enterprise licence, or a switch to RF-DETR (Apache-2.0, Nano to Large) |
| roboflow/sports repo | MIT | Fine |
| SoccerNet-GSR data | GPL-3.0 | Use for training and evaluation; don't redistribute the data in the repo |
| Roboflow Universe datasets | mostly CC BY 4.0 | Attribute |
| SigLIP | Apache-2.0 (Google) | Fine |
| Broadcast video (PSG vs Real Madrid sample clip) | owned by the rights holder | Local testing only; never commit, never publish outputs commercially |

Other risks: pitch mapping accuracy (open), domain shift between datasets and real stadium cameras, the 6 GB GPU limiting training (use cloud), live-data provider limits and costs, and the AI credit budget (plan phases in small measured steps).

---

## 10. Workflow per work session

1. Check `git status` and read PROGRESS.md (the repo is worked on locally; the owner pushes).
2. `conda activate soccerpy311`, then `cd backend`.
3. Pick the next unchecked step from this plan; state the plan to the owner; get approval.
4. Implement the smallest change that moves the metric. Add or adjust a test for new logic.
5. Run: unit tests, the relevant `eval/evaluate.py --split valid` part, then (when final) `--split test`.
6. Record numbers in PROGRESS.md (command, numbers, what's unverified).
7. `graphify update .` from the repo root.
8. Print commit commands for the owner (section 11 shows the format). Never commit yourself.

---

## 11. Commit and push commands for the owner (template)

```powershell
cd C:\Users\snell\SoccerVisualDetectionAnalytics
git status
git add <files listed by the agent>
git commit -m "<short summary>"
```
Push is the owner's call: `git push origin main`. After the 2026-11-29 history rewrite, the **first** push must be `git push --force-with-lease origin main`.

---

## 12. Sources

- SoccerNet-GSR dataset: https://huggingface.co/datasets/SoccerNet/SN-GSR-2025 · paper: https://arxiv.org/abs/2404.11335
- SoccerNet challenge results 2023 / 2024 / 2025: https://arxiv.org/pdf/2309.06006 · https://arxiv.org/pdf/2409.10587 · https://arxiv.org/pdf/2508.19182
- From Broadcast to Minimap (GSR state of the art): https://arxiv.org/abs/2504.06357
- PnLCalib: https://arxiv.org/abs/2404.08401 · Keypoint exploitation for calibration: https://arxiv.org/html/2410.07401v1
- roboflow/sports: https://github.com/roboflow/sports
- RF-DETR licensing: https://roboflow.com/model-licenses/rf-detr · YOLO26 analysis: https://arxiv.org/pdf/2601.12882
- TrackNet: https://arxiv.org/pdf/1907.03698 · WASB: https://arxiv.org/pdf/2311.05237
- T-DEED: https://github.com/arturxe2/T-DEED · ASTRA: https://arxiv.org/abs/2404.01891, https://github.com/arturxe2/ASTRA
- Jersey number recognition (CVPR-W 2025): https://lukaszgrad.github.io/jnr
- TrackEval: https://github.com/JonathonLuiten/TrackEval · StatsBomb open data: https://github.com/statsbomb/open-data
