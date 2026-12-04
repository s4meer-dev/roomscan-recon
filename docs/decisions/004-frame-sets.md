# 004: Frame sets from any phone video, pose-free SfM, live dashboard

- **Date:** 2026-12-03
- **Status:** Proposed (built on the direct request of the owner; formal acceptance pending)
- **Decided by:** owner request of 2026-12-03 ("any video ... frames generated on the phone ... sent to the backend on the laptop ... a website to watch the model preparation")
- **Task:** T-033
- **Related:** extends ADR 003 (supersedes nothing); CaptureKit ADR 0041; docs/FRAMES.md

## Context
The server only took CaptureKit room scans (device poses, metric). A gallery video has no poses,
no known lens, and no gravity; the owner also wanted to watch every processing step on the laptop.

## Decision
- No new dependencies (`psutil` was already pinned).
- Upload kind by content: a zip with `frames.json` is a frame set (`server/frameset.py` validates it),
  run by `server/frames_job.py`: COLMAP SIMPLE_RADIAL self-calibration (focal + k1 refined),
  exhaustive matching up to 80 frames else sequential, incremental mapping, drop cameras that jump off
  the video path, up = mean camera up, scale = median scene depth 2.0 units (not metric), undistort,
  then the same `spatial.phase3` mono depth + joint alignment + consistency + TSDF as room scans.
- `server/progress.py`: every job writes a stage timeline with timings and measured values; the
  dashboard (`server/web/`, this computer only, strict CSP, no external code) shows it live with the
  input frames, the job log, machine load and a WebGL viewer of the result.

## Evidence (real 50 s phone video, 64 frames, RTX 4050 laptop)
| Check | Result |
|---|---|
| SfM | 64/64 placed, 0.86 px reprojection |
| Self-calibration vs the phone's ARCore intrinsics | 468.1 / 469.9 px vs 470.3 px |
| Camera path vs ARCore (Sim(3)) | median 1.9 cm, p95 4.4 cm |
| Dense model | 1.02 M fused points, 160 k triangles, 4-5 min end to end |
| Wrong registrations (a rerun with 62/64 placed) | 3 jumping cameras removed, 0 removed on the good run |

## Consequences
Video models have no real scale and no floor plan; the app and dashboard say so. Turning on the
spot is close to a degenerate case for SfM; the jump filter limits the damage, filming while moving
around the subject avoids it.
