# Soccer Visual Detection Analytics — shared working notes

## Resume here · 2026-11-30

**Phase 2. The pitch method meets the validation target.** With the local PnLCalib assets installed, the video pipeline measures the camera every tenth frame and holds a measurement for up to 12 frames. The normal evaluator confirmed 0.88 m median error, 3.37 m p90 and 97.9% coverage on three validation clips. The YOLO fallback scored 5.77 m median. The ball tracker now uses detections from both existing models and a 40 px/frame jump gate. Tracked precision/recall reached 61.9%/40.7%. Shashank authorized continuing Phase 2 and validating model choices. The six official test clips are reserved for frozen settings in §5.8.

Open the local checkout at `C:\Users\snell\SoccerVisualDetectionAnalytics`. The Phase 2 implementation and measurements are in the working tree. A fresh clone can be missing them. At this checkpoint local `main` was at `87d44fa`, 10 ahead and 1 behind the local `origin/main` reference following a history rewrite. Recheck locally before giving Git instructions.

**Message for the next session:** “Read project_work.md, check the current working tree, and tell me the plan and model tier for the next unchecked step.” If approval is already explicit in Shashank's new message, proceed within that scope.

## Sharing work between sessions

1. On opening the repo, check `git status -sb` and the newest entry below. If another session is active, record the step, files it is editing, and any running command or log location before dividing work. Preserve other local changes.
2. Before changing a phase, follow the owner's read order: master plan, progress, architecture/setup/pipeline/README, then the graph report. The master plan defines the phases. The latest dated progress entry and saved outputs show which steps actually ran. Flag conflicts before acting. [Master plan](docs/MASTER_PLAN.md) · [Progress](docs/PROGRESS.md) · [Architecture](docs/ARCHITECTURE.md) · [Setup](docs/SETUP.md) · [Pipeline](docs/pipeline/) · [README](README.md) · [Graph report](graphify-out/GRAPH_REPORT.md)
3. At a handoff, reread this file to pick up any concurrent notes. Update **Resume here** and append one dated entry under **Work log**. Include approval and scope, files touched, exact command and short output, split and sample size, outstanding jobs or blockers, and the next decision. Put long logs and numeric output in their existing report files and link them here. Either tool can leave a question for Shashank in **Resume here**.
4. At a phase boundary or owner-requested stop, update the progress report and refresh the current facts on the status page. Refresh the graph from the repo root after code changes. The owner handles Git. The handoff prompt contains the exact PowerShell format for owner-run commands. [Status page](docs/status/index.html) · [Owner instructions](docs/HANDOFF_PROMPT.md)

## Reference diagnostic and evaluation protocol

- Start in `backend/eval/evaluate.py` at `load_seq`, `keypoints_for` and `eval_pitch`. Reuse `estimate_homography` and `transform_points` in `backend/homography.py`, and the 32-point FIFA template `vision.PITCH_M`. Validation keypoint predictions for all three clips are cached.
- Verify units, axes, missing labels and the difference between `bbox_pitch` (the current scorer) and `bbox_pitch_raw` (the proposed reference). Pair each person's image-box bottom centre with their pitch bottom-middle. The pitch is 105 × 68 m, centre origin, with the top touchline at y = −34 m.
- Fit image → pitch with RANSAC on a subset of labelled people in each usable frame. Report fit and **held-out player** errors separately, plus frame coverage, skipped frames and reasons. Invert usable reference matrices to project visible template points into the image. Compare them with cached model keypoints by identity in pixels. The plan proposes 0.5 m as the diagnostic reference threshold. Record what the data supports before deciding on refinement or training.
- Existing validation baseline: 8.6 m median, 28.1 m at the 90th percentile, 7.8% within 2 m, 94.4% of frames mapped. A 0.5 s hold raised coverage to 96.7%. The 0.26 m inlier fit residual reported for the model's own keypoints and the 1.82 m manual frame-0 fit on a different clip measure different things. The eventual target is a test median under 2 m at ≥90% coverage.
- After §5.2, the plan covers detector selection, track identity, teams, ball, radar/Voronoi, then a held-out report with good and bad frames (§§5.3–5.8). Choose settings and methods on **valid**, freeze them, then report on **test**. This resolves the conflicting “pick on test” wording in §§5.3 and 5.5. Large training or downloads need separate owner approval.

## Local runbook

```powershell
cd C:\Users\snell\SoccerVisualDetectionAnalytics\backend
conda activate soccerpy311
python -m unittest test_vision test_game_state test_homography test_premier_league_predictions
```

- Windows, Python 3.11, torch 2.14.1+cu126, RTX 3050 Laptop with 6 GB VRAM. The environment is at `C:\Users\snell\miniconda3\envs\soccerpy311`. If PowerShell's conda hook fails, the previous run activated the same environment via `cmd.exe` and `C:\Users\snell\miniconda3\Scripts\activate.bat`. Run backend scripts from `backend/`.
- Use `--split valid` explicitly. The evaluator defaults to **test**. Validation clips are SNGS-021/031/041 (750 frames each). The local train manifest lists 57 sequences and the working tree contains 4,275 train images. Earlier reports counted 58 and 4,350. The six test clips are reserved for the frozen evaluation.
- `backend/models/` holds the soccer player, ball and pitch YOLO weights. Stock `yolov8s.pt` sits directly under `backend/`. SigLIP is in the local Hugging Face cache. The successful run used `HF_HUB_OFFLINE=1` after the weights download. Under `backend/datasets/sn-gsr/cache/` this checkout has 9 detector, 3 ball and 3 keypoint prediction files. Reuse them for rescoring. The saved metrics suffice when a session only needs the baseline.
- From the repo root, use `& "$env:USERPROFILE\.local\bin\graphify.exe" explain run_video` to trace the pipeline, or `path eval_ball track_ball` with the same executable to trace ball scoring. Use `graphify update .` after code changes.
- State the model tier at task start. Use top reasoning for geometry and evaluation design, standard coding for implementation, multimodal for visual review and fast for notes. Keep long jobs in the background and check sparingly. Ask before deleting or merging files, adding major dependencies, downloading large files, large-model retraining or paid API calls. For heavy training, propose exact cloud steps and wait for approval.
- Shashank stages, commits and pushes. Keep credentials, datasets, media, weights and caches out of Git and out of handoff messages. Use explicit file paths for suggested staging. Check divergence before suggesting a push after the rewrite. Leave attribution trailers out. Report commands actually run, observed output and anything still unverified.

## Work log

### 2026-11-28/29 · Consolidation and Phase 1

Combined the Python backend and ClutchQ React/Vite frontend. The original vision outline and flow diagram live in `docs/pipeline/`. Phase 1 consolidated setup, fixed upload path handling and restored the legacy upload → processing flow. The stock person detector processed the 525-frame sample in 1 min 51 s. The Poisson match baseline trained on 1,520 matches and scored 45.8% accuracy on 380 held-out matches versus 42.6% always-home, with log loss 1.046 and zero draws predicted. Detailed commands and commit IDs are in the [phase report](docs/PROGRESS.md).

### 2026-11-29 · Phase 2 setup and §5.1

The new pipeline lives in `backend/vision.py`; `backend/eval/fetch_gsr.py` acquired the labelled sequences. Validation evidence below comes from this completed command, run from `backend/` in `soccerpy311`. [Saved metrics](backend/analysis/phase2_metrics_valid.json)

```text
python eval/evaluate.py --split valid --parts detection teams ball
wrote C:\Users\snell\SoccerVisualDetectionAnalytics\backend\analysis\phase2_metrics_valid.json
```

| Measurement | Validation result |
|---|---|
| Detection, every fifth frame (6,917 people, 434 ball boxes) | Stock people AP50 .871, soccer player model .834. Ball AP within 15 px: stock .212, soccer player .325, dedicated ball .268. At confidence .3 their ball recalls were .101, .304 and .286. Soccer model role accuracy was .948 on matched people. |
| Teams, 5,970 labelled crops and 61 known tracks | Jersey colour 84.7% per detection and 56/61 tracks. SigLIP 94.5% and 60/61. These scores use ground-truth boxes and IDs. |
| Dedicated ball model, all 2,250 frames, 2,165 with a labelled ball | Raw precision/recall 67.0%/28.6%. Tracked including gap fills 58.7%/32.2%. Detected positions 616/865 correct. Interpolated positions 82/324 correct. |

`backend/eval/evaluate.py` now gives each player track one majority vote, accepts either ball label in frames with two, and records measured and estimated ball counts separately. Regression coverage is in `backend/test_vision.py`. The four-module unit command above printed `Ran 18 tests` and `OK`. The graph refresh reported 660 nodes, 1,181 edges and 28 communities.

### 2026-11-29 · Shared handoff

Added this working file, the root `AGENTS.md` pointer and the `CLAUDE.md` import. Updated `docs/HANDOFF_PROMPT.md` to use the current checkpoint. Verified all three references and all 11 links in these notes. Reran the four-module unit command in the local environment: `Ran 18 tests in 0.036s`, `OK`. The validation metrics above are from the §5.1 run. Include the new handoff files when preparing the next owner-run staging command. The next implementation decision remains approval for §5.2 step 1.

### 2026-11-29 · §5.2 validation and training setup

`python -m eval.pitch_reference` fitted reference maps on 2,144 validation frames. Held-out median error was 0.023 m against raw player positions and 0.223 m against scored positions. `python -m eval.pitch_variants` tested confidence weighting, a six-inlier minimum, a corner gate, smoothing and square input independently. The adopted square resize reduced median error with hold from 8.69 to 6.41 m at 99.4% coverage. SNGS-041 regressed 0.45 m on commonly mapped frames. `python eval/evaluate.py --split valid --parts pitch` reproduced the new result at the normal entry point. [Reference diagnostic](backend/analysis/pitch_reference_valid.json) · [Ablations](backend/analysis/pitch_variants_valid.json)

`python -m eval.gsr_pitch_labels` built 3,957 train and 214 validation labels under the ignored `datasets/gsr-pitch-pose/` in the backend. All 4,171 image/label pairs were checked. A two-image CUDA dry run produced finite box, pose, visibility, class and DFL losses. The unit suite passed 21 tests. Check the phase report for the timed training result and the next decision. [Progress](docs/PROGRESS.md)

### 2026-11-29 · §5.2 model comparisons

From `backend/`, `python -m eval.train_pitch --epochs 1` completed in 474.3 seconds including validation. The checkpoint at `runs/pose/gsr_pitch_s/weights/best.pt` had pose AP50 of .0028. `python eval/evaluate.py --split valid --parts pitch --pitch-weights runs/pose/gsr_pitch_s/weights/best.pt` mapped 0/2,250 frames at the normal 0.5 threshold. At 0.3 it mapped 74% with 42.09 m median error. The separately scored candidate uses the original training-label template and its SHA-256 identifies the cache and result. [Saved scores](backend/analysis/phase2_metrics_valid.json)

`python -m eval.pitch_variants` and `python eval/evaluate.py --split valid --parts pitch` reproduced 5.77 m with the corrected template. `python -m eval.pitch_residuals` fitted on 3,953 usable training frames from games 4, 6 and 9. Validation games 2 and 3 supplied no training examples. Fixed landmark offsets worsened median error to 6.47 m. Trees improved the median on all three clips but raised p90 from 16.83 to 19.17 m overall. Keep the 5.77 m geometry as the runtime baseline for comparing PnLCalib. An ignored white-line registration pilot on 225 sampled frames improved median error from 5.70 to 5.15 m but worsened two of three clip medians. [Per-clip learned-correction results](backend/analysis/pitch_residuals_valid.json)

PnLCalib upstream is checked out at `backend/models/PnLCalib`, revision `42088864170f75ea02e76d20e9a9a1db59edb3e3`. `python -m pip install --no-deps shapely==2.0.7` resolved the missing geometry library. Importing the upstream `FramebyFrameCalib` then succeeded. Both models are public v1.0.0 single-view assets, with a separate CC BY 4.0 weights licence and GPL-2.0-or-later upstream code. The benchmark hashes both weights and reuses per-frame predictions between strides. Run `python -m eval.pnl_pitch --stride 10` for sparse inference and `python -m eval.pnl_pitch` for every frame. Both score all validation frames and explicitly report the hold. [Upstream model release](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0) · [Licence](https://github.com/mguti97/PnLCalib/blob/main/LICENSE)

## Integration work still open

### 2026-11-30 · Selected calibration and ball settings

The approved downloads completed. `python -m eval.pnl_pitch --stride 10` attempted 225 registrations. The scorer checked all 2,250 frames. Clip medians were 0.85, 1.04 and 0.82 m. Measured positions had 0.61 m median error and held positions 0.91 m. The benchmark records checkpoint hashes, revision, coverage and timing per clip. The current video and evaluator share `backend/pnl_calibration.py`. Without the optional local assets the video announces the square-input YOLO fallback. [PnLCalib benchmark](backend/analysis/pnl_pitch_valid_stride10.json)

`python -m eval.ball_variants` compared the dedicated detector, the player detector's ball class and both sources together. Pooling increased tracked recall on SNGS-041 from 0% to 26.4%. On SNGS-031 it fell from 65.7% to 62.2%. The combined tracker reported 741/1,008 correct detections and 140/416 correct interpolations. `python eval/evaluate.py --split valid --parts pitch ball` reproduced both adopted results at the normal entry point. [Ball comparisons](backend/analysis/ball_variants_valid.json) · [Selected scores](backend/analysis/phase2_metrics_valid.json)

Supervision 0.32.3 has no `sv.ByteTrack`. The new video path uses the Ultralytics ByteTrack already installed with the YOLO models. A synthetic two-frame check confirmed that its IDs persist and empty frames produce empty output. The four-module command passed 27 tests. In a restricted Windows environment set `$env:NUMBA_CACHE_DIR="$PWD/runs/numba-cache"` inside `backend/` so UMAP can compile into a writable directory. Set `$env:HF_HUB_OFFLINE='1'` to reuse the local SigLIP weights.

### Application integration

The product goal is match video and live events → backend game state → ClutchQ's Pit Stop Predictor. Fan-facing data must come from video or a feed, or show as unavailable. Interpolations and replay need explicit labels.

- `backend/server.py` on port 8082 still runs the legacy `process_video.py`. `vision.run_video()` implements the Phase 2 radar/Voronoi video and positions CSV. Its end-to-end run is pending. The legacy FastAPI video endpoint still expects different weight filenames.
- The event path is `api_client.py` → classifier → stored events → `game_state.build_game_state()` → `GET /game-state`. The predictor polls when `GAME_STATE_URL` is set and otherwise simulates events. The older README describes only the simulator. End-to-end frontend polling and live-feed behaviour remain unverified.
- Phase 3 covers a real or clearly unavailable game state, server-side Pit Stop prediction, stale/error handling and replay. Vite currently exposes the Gemini key in its client bundle when configured. Credential status in older notes conflicts with the owner's newer handoff; local vision evaluation uses no Roboflow key.
- Phase 4 covers match prediction, including a leakage audit, calibration and draws. See the master plan for evaluation design and later phases.
