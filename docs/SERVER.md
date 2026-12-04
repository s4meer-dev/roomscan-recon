# Room Scan server

Receives captures from the phone app, builds the 3D model on this computer, serves the results to the
phone and to the dashboard. Code: `server/`. Decisions: [003](decisions/003-app-server.md),
[004](decisions/004-frame-sets.md); scope approval pending: [CR-001](change-requests/CR-001-app-server.md).

## Where the work happens
| Step | Where |
|---|---|
| Record or pick a video, pick the best frames (sharpness + overlap) | **phone** ([FRAMES.md](FRAMES.md)) |
| AR room scan: photos, motion, scan video | **phone** (CaptureKit) |
| Upload (resumable tus, Wi-Fi or USB cable) | phone -> this computer |
| Camera positions, depth, fusion, mesh, floor plan | **this computer** (GPU for depth) |
| Viewing the model | phone app and the dashboard |

Two upload kinds, told apart by content: a zip with `frames.json` is a **video** (pose-free SfM,
`server/frames_job.py`, sizes relative); anything else is a CaptureKit **room scan** (device poses,
metric, floor plan; `server/job.py`).

## Run it
- Start: `start_server.bat` (or `python -m server`). The dashboard opens at http://localhost:8789
  (http://localhost:8787 redirects there). Phones use port 8787.
- Wi-Fi: allow Python in the Windows Firewall question; pair in the app with the code shown under
  **Connect a phone**. USB cable with debugging on: no code needed (`adb reverse` is set up for you).
- Setup: `set UV_PROJECT_ENVIRONMENT=%USERPROFILE%/roomscan/venv`, then `uv sync --extra cu126 --python 3.12`.
- Data: `%USERPROFILE%/roomscan/data` (`ROOMSCAN_HOME` changes it); each job has `job.log` and `progress.json`.
- Without a phone: `python scripts/video_to_frames.py clip.mp4 out --zip out.zip` makes the same
  frame set the phone would (add `--rotate 90` for videos without a rotation tag).
- Tests: `pytest tests/test_server.py tests/test_frames.py -m "not heavy"`; the measured end-to-end
  run on a real phone video is `-m heavy -k real_phone_video`.

## Dashboard (this computer only)
Served on its own port, 8789, bound to 127.0.0.1: a phone on the USB cable also arrives from
127.0.0.1 (`adb reverse` forwards 8787 only), so tokenless access, the pairing code, delete and
retry exist only on the dashboard port.
Jobs list with live state; per job: a stage timeline with timings and measured values (frames placed,
reprojection error, focal length found, fused points, ...), the input frames, the live job log, a
WebGL viewer of the result (surface / points / camera path) and downloads (glTF, PLY, floor plan,
DXF). Top bar: CPU, RAM, GPU, disk, queue, connected phones (USB or Wi-Fi). Plain HTML/JS in
`server/web/`, no external code, strict CSP.

## API (v1)
Phone (bearer token) and dashboard (this computer): `GET /api/v1/scans`, `GET|DELETE /api/v1/scans/{id}`,
`POST .../retry`, `GET .../files/{name}`, `GET .../frames`, `GET .../frames/{i}?size=160|360|960`,
`GET .../log?offset=`. Each scan has `kind` (`scan`|`video`) and `stages` (see `server/progress.py`).
Dashboard only: `GET /api/v1/local` (pairing code, phones, address), `GET /api/v1/system`.
Upload: tus 1.0.0 at `/files` (creation + core; `Upload-Metadata`: `bundle_id`, `sha256`, `name`, `device`).

## Notes
- Room scans with `video/video.mp4` + `video/frames.json` (CaptureKit ADR 0040): `server/video.py`
  picks frames by camera motion (4 cm / 3 deg, sharpest nearby, max 180) instead of the photos.
- Video and scan-video frames are not face-blurred, and the converted bundle says so.
- Load: jobs run below normal priority with half the CPU threads (`store.JOB_THREADS`); depth and its
  consistency check run on the GPU when there is one.
- A model needs 20 frames. Video models are not metric: move around the subject while filming;
  turning on the spot is nearly degenerate for SfM (cameras that jump off the path are dropped).
- Plain HTTP: use it on a network you trust.
