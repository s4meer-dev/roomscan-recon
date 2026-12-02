# Room Scan server

Receives scans from the phone app, builds the 3D model and plan, serves the results. Code: `server/`.

- Start: `start_server.bat` (or `python -m server`). Dashboard and pairing code: http://localhost:8787.
- Wi-Fi: allow Python in the Windows Firewall question. USB cable with debugging: no code needed.
- Setup: `set UV_PROJECT_ENVIRONMENT=%USERPROFILE%/roomscan/venv`, then `uv sync --extra cu126 --python 3.12`.
- Scans: `%USERPROFILE%/roomscan/data` (`ROOMSCAN_HOME` changes it); each has a `job.log`. A model needs 20 frames.
- Video: when a scan carries `video/video.mp4` + `video/frames.json` (CaptureKit ADR 0040), `server/video.py` picks
  frames by camera motion (4 cm / 3 deg, sharpest nearby, max 180) and uses them instead of the photos. Video frames
  are not face-blurred, and the converted bundle says so.
- Load: jobs run below normal priority with half the CPU threads (`store.JOB_THREADS`); depth and its consistency
  check run on the GPU when there is one.
- Tests: `pytest tests/test_server.py`.
- Decision: [003](decisions/003-app-server.md); scope approval pending: [CR-001](change-requests/CR-001-app-server.md).
- Plain HTTP: use it on a network you trust.
