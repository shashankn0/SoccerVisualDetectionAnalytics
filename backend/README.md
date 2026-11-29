# backend

Python side of the project. Run everything from this folder in the `soccerpy311` env ([../docs/SETUP.md](../docs/SETUP.md)). Relative paths such as `models/`, `uploads/` and `data/` resolve from here. What each file does and how well it works: [../docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## unified_soccer_api.py (port 8000)

`python unified_soccer_api.py`, then open http://localhost:8000/docs. Set `DATABASE_URL` in `.env` (`sqlite:///./soccer_analytics.db` needs no server).

| Route | Does | Checked in Phase 1 |
|---|---|---|
| `GET /` | Lists features | yes |
| `POST /upload_video` | Saves a video to `uploaded_videos/` | yes |
| `POST /analyze_video/{filename}` | Runs `models/*.pt` over the video | runs, but returns 0 detections: the model files don't exist |
| `POST /events/test` | Classifies one raw event and stores it | yes (stored a goal) |
| `POST /add_events` | Classifies and stores a batch of events | no |
| `GET /matches/{match_id}/events` | Stored events for a match | yes |
| `POST /polling/start`, `/polling/stop`, `GET /polling/status` | Background polling of football-data.org every 10 s | status only; polling needs `SOCCER_API_KEY` |

## server.py (port 8082)

Upload page. An upload is saved to `uploads/` and `process_video.py` runs in a background thread, writing `processed_videos/<name>_detected_<timestamp>.mp4`.

## Outputs

- `analysis/` – committed sample results (homography frame, Premier League metrics and predictions)
- `processed_videos/`, `uploads/`, `uploaded_videos/`, `runs/`, `models/`, `*.pt`, datasets – local only, gitignored
