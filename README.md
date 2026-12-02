# Lab PPE Monitoring: Backend (FastAPI + YOLO)

## IMPORTANT: model classes
Your `best.pt` detects 13 classes: `Drinking, Eating, Gloves, Googles, Head Mask, Lab Coat, Mask,
No Gloves, No Head Mask, No Lab coat, No Mask, No googles, Safety Shoes`. It has **no `person` class**,
so the backend uses a second small COCO model (`yolo11s.pt`, auto-downloaded) only to detect and track people,
then assigns your PPE detections to each tracked person.
Class-to-item mapping lives in `app/config.py` (or a JSON via `PPE_CONFIG_FILE`, see `config/ppe_config.example.json`).
Startup fails with a clear message if a configured class name isn't in the model.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # install a CUDA build of torch first if you have a GPU
cp .env.example .env
# models/best.pt is already included in this package
uvicorn app.main:app --host 0.0.0.0 --port 8000     # keep a single worker
```
Interactive docs for your friend: **http://localhost:8000/docs**. Docker: `docker compose up --build`.
Install `ffmpeg` so annotated videos are browser-playable (H.264).

## What it does
- **Jobs**: upload a video, processed in the background, then timeline, per-person tracks, violations and an annotated video.
- **Live cameras**: register RTSP/webcam/file sources, start/stop, live counts (REST + WebSocket), annotated MJPEG stream.
- **Violations**: a person missing a required item for `VIOLATION_SECONDS`, or eating/drinking, creates one event plus a cropped image.
- **Person states**: `pending` (warm-up), `ok`, `unverified` (nothing missing but some items not visible), `missing`.
- **Item states**: `wearing`, `missing`, `unknown`. Items with a negative class (e.g. `No Mask`) are `missing` only when that class is seen. `safety_shoes` has no negative class, so absence counts as missing (`infer_missing`). Remove it from `required` if shoes are often hidden.

## API (all under `/api`, JSON)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/config`, `/model`, `/stats/overview` | status, labels for UI, model classes, dashboard totals |
| POST | `/analyze/image` (multipart `file`) | analyze one photo: people, items, raw detections, annotated image URL |
| POST | `/jobs` (multipart `file`) | upload video, returns job (202) |
| GET | `/jobs`, `/jobs/{id}` | list / status + `progress` + `summary` + `output_video_url` |
| POST/DELETE | `/jobs/{id}/cancel`, `/jobs/{id}` | cancel / delete |
| GET | `/jobs/{id}/timeline`, `/tracks`, `/violations` | charts, per-person table, violation log |
| GET | `/jobs/{id}/export/{snapshots\|tracks\|violations}` | CSV download |
| POST/GET | `/cameras`, `/cameras/{id}` (PATCH, DELETE) | camera CRUD (`source`: `rtsp://...`, `0`, or file path) |
| POST | `/cameras/{id}/start`, `/stop` | control |
| GET | `/cameras/{id}/live` | latest counts + people + boxes |
| GET | `/cameras/{id}/mjpeg`, `/frame.jpg` | `<img src>` live video / latest frame |
| GET | `/cameras/{id}/timeline?minutes=60`, `/tracks`, `/violations` | history |
| GET | `/violations?source_type=&source_id=&violation_type=&since=` | global log |
| WS | `/ws/cameras/{id}` | same payload as `/live`, every 0.5 s |

Files are served under `/media/...` (`output_video_url`, `image_url` fields are ready-to-use paths).

## Frontend notes
- Set `CORS_ORIGINS=https://your-frontend` in production.
- Optional auth: set `API_KEY`; send header `X-API-Key` (or `?api_key=` for `<img>`/WebSocket).
- Live snapshot shape: `{people_in_frame, evaluated, pending, fully_compliant, unverified, with_violations,
  compliance_pct, counts:{item:{wearing,missing,unknown}}, behaviors:{eating:n}, unique_total,
  people:[{track_id,state,items,missing,behaviors,box:[x1,y1,x2,y2]}], frame:{w,h}}`
- Poll `GET /jobs/{id}` every 1-2 s while `status` is `queued`/`processing`.

## Tuning and known limits
- Set `LIVE_FPS` to what your GPU sustains (see `processing_fps` in camera status); time windows assume it.
- Unique counts can inflate if the tracker loses and reassigns IDs; try `TRACKER=botsort.yaml`.
- Re-check `ZONES` (in config) on your camera angles; use `PPE_CONFIG_FILE` to adjust without code changes.
- `/media` is not behind the API key (filenames are random UUIDs); put a reverse proxy in front for real security.
- SQLite is fine for one server; set `DATABASE_URL` to PostgreSQL for more load.
- Faces are captured in violation images: set `RETENTION_DAYS` and get consent per local privacy rules.
