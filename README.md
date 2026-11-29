# Soccer Visual Detection Analytics (master repo)

One repo for the whole product:

- **`backend/`** – Python. Computer vision on match footage (YOLO detection, ByteTrack, team assignment, homography to a 2D pitch), match-outcome predictions (Premier League Poisson model), live event ingestion, and the HTTP APIs.
- **`frontend/`** – React + Vite fan app, imported from [ClutchQ](https://github.com/srikarvangala02/ClutchQ) (commit `2df07a1`). Stadium line tracking, rewards, and the "Pit Stop Predictor" that tells a fan when to leave their seat.
- **`docs/`** – setup guides, the pipeline outline, and [ARCHITECTURE.md](docs/ARCHITECTURE.md) (file map, how the pieces connect, roadmap).

## Run

Backend (run every script from `backend/`; paths like `models/player.pt` and `data/` are relative to it):

```powershell
cd backend
conda env create -f environment.yml   # or: pip install -r requirements.txt
python unified_soccer_api.py          # FastAPI on :8000
python server.py                      # simple upload/viewer UI on :8080
python premier_league_predictions.py  # match-outcome model
```

Frontend:

```powershell
cd frontend
npm install
npm run dev                           # :3000, needs GEMINI_API_KEY in frontend/.env.local
```
