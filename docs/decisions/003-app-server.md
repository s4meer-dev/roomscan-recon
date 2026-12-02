# 003: FastAPI server for the phone app, MCAP reader, joint mono alignment

- **Date:** 2026-12-01
- **Status:** Proposed (built on the direct request of the owner; formal acceptance pending)
- **Decided by:** owner request of 2026-12-01 (connect the phone app to the backend)
- **Task:** T-028, T-029, T-030
- **Related charter item:** section 6 items 1, 3; section 7 (see CR-001)

## Context
The app writes CaptureKit Scan Bundle 1.x (MCAP + JPEG); this repo read only Scan Bundle v0.1 and could not receive a scan.
Phone scans have no sensor depth, and per-frame mono scale left frames 5-15 % apart.

## Decision
- New dependencies: `fastapi`, `uvicorn` (HTTP), `mcap`, `protobuf` (phone streams); dev: `httpx`.
- `server/`: one zip per scan by tus, existing pipeline in a separate process, results served (docs/SERVER.md).
- `spatial/sfm/device_poses.py`: keep device poses when SfM registers < 90 % of the photos.
- `spatial/depth/joint_align.py` (`Phase3Config.joint`, default off): one scale field per frame, solved together.

## Evidence (ICL-NUIM livingroom1, 120 photos, poses with 2 %/m drift, ground-truth depth)
| | per-frame scale | joint |
|---|---|---|
| median abs. relative depth error | 6.8 % | 2.9 % |
| frames rejected | 20 / 120 | 0 / 120 |
| pixels kept by the consistency filter | 14 % | 71 % (rel_thresh 0.06, 8 neighbours) |
| error of the kept pixels | 3.4 % | 2.1 % |

Whole job on an RTX 4050: 2 min 39 s; 24.8-24.9 m2, ceiling 2.55 m, 4 walls. Not measured yet: a real walked phone scan.

## Consequences
The default behaviour of the CLI pipeline is unchanged.
