# Setup

Verified on Windows 11, Miniconda 26.7, NVIDIA RTX 3050 (driver 577, CUDA 12.9), Node 24.

## Backend environment (`soccerpy311`)

Run from `backend/`:

```powershell
conda create -y -n soccerpy311 --override-channels -c conda-forge python=3.11 pip
conda run -n soccerpy311 python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126 torchvision==0.29.1+cu126 -r requirements.txt
```

Check the GPU is visible:

```powershell
conda run -n soccerpy311 python -c "import torch; print(torch.cuda.is_available())"
```

- `--override-channels -c conda-forge` avoids Anaconda's `defaults` channel, which now requires accepting its Terms of Service. `conda env create -f environment.yml` describes the same environment but fails on this machine because the user conda config lists `defaults`.
- The `cu126` wheels need NVIDIA driver 560 or newer. Without an NVIDIA GPU, drop the `--extra-index-url` and the two pinned `torch*` packages; pip then installs the CPU build.
- `pytesseract` (used by `jersey_number_detector.py`) also needs the Tesseract binary on PATH. Nothing in the tested paths uses it.

## Configuration

Copy `backend/.env.example` to `backend/.env` (gitignored) and fill in:

| Variable | Used by | Notes |
|---|---|---|
| `DATABASE_URL` | `unified_soccer_api.py` | `sqlite:///./soccer_analytics.db` works with no server. The code default is MySQL and needs a running MySQL. |
| `ROBOFLOW_API_KEY` | `process_video_roboflow.py`, `download_roboflow_model.py`, `check_roboflow_*.py`, notebooks | Hosted inference uses Roboflow credits. |
| `SOCCER_API_KEY`, `SOCCER_API_BASE_URL` | live event polling (`api_client.py`) | football-data.org by default. Untested. |

`unified_soccer_api.py` and the notebooks load `.env` automatically. The Roboflow scripts read only the process environment, so load it first in PowerShell:

```powershell
Get-Content .env | ForEach-Object { $k, $v = $_ -split '=', 2; Set-Item "env:$k" $v }
```

## Phase 2 vision assets

From `backend/` in `soccerpy311`, the local pipeline expects the three football YOLO weights in `models/`. With the optional PnLCalib checkout and both weights present it uses the validated camera model automatically. To reproduce the checkout used in validation, run the following from `backend/` on a fresh machine.

```powershell
git clone https://github.com/mguti97/PnLCalib.git models/PnLCalib
git -C models/PnLCalib checkout 42088864170f75ea02e76d20e9a9a1db59edb3e3
python -m pip install shapely==2.0.7
curl.exe --fail --location --output models/SV_kp https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
curl.exe --fail --location --output models/SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
```

The releases total roughly 506 MB. See the model licence and attribution in [the upstream release](https://github.com/mguti97/PnLCalib#weights). In a restricted Windows shell, set `$env:NUMBA_CACHE_DIR="$PWD/runs/numba-cache"` so team classification can create its compilation cache. The optional tracking evaluator uses `trackeval==1.3.0` with the existing NumPy/SciPy environment.

## Frontend

```powershell
cd frontend
npm install
npm run build
```

`npm run dev` serves on port 3000. The Pit Stop Predictor needs `GEMINI_API_KEY` in `frontend/.env.local`. Vite inlines that key into the browser bundle (see `vite.config.ts`), which Phase 3 must fix before the app is shared.
