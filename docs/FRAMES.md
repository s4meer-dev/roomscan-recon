# Frame set 1 (`roomscan.frames`): video frames picked on the phone

The phone app turns any video (recorded in the app's "Video to 3D" flow or chosen from the
gallery) into a few dozen sharp, overlapping frames and sends only those to the server. The
server builds a 3D model from them with no device poses (pose-free SfM; the scale is not metric).
Owner of the format: this file. Phone side: CaptureKit `dev.capturekit.video` (ADR 0041).
Reference selector: `server/frame_select.py`; dev tool: `scripts/video_to_frames.py`.
Not to be confused with `video/frames.json` inside a CaptureKit scan (capture times only).

## Archive

One zip, uploaded with tus like a scan (`Upload-Metadata: bundle_id <id>, sha256 <hex>, name, device`):

```
frames.json             first entry
frames/000000.jpg       upright JPEGs, all the same size, long side <= 1600
frames/000001.jpg
...
```

## frames.json

| Field | Meaning |
|---|---|
| `format`, `version` | `"roomscan.frames"`, `1` (the server refuses any other version) |
| `id` | `[A-Za-z0-9_.-]{1,128}`, the same as `bundle_id` in the upload |
| `name`, `created` | what the user called it; ISO 8601 UTC |
| `device` | `{model, os, app_version}` |
| `source` | `{kind: "camera"\|"gallery", duration_ms, width, height, rotation_deg, fps?}` of the video |
| `selection` | `{method: "overlap-sharpness-1", candidates, picked, blurry, overlap_target, extract_ms}` |
| `camera` | `{focal_px: number\|null, source: "camera2"\|"none"}`: a focal-length hint for the frame size, never trusted as calibration |
| `width`, `height` | size of every frame |
| `frames[]` | `{file, t_ms, sharpness, sha256}` in video order; `t_ms` strictly increasing |

Rules the server checks (`server/frameset.py`): 20 to 400 frames; every file inside `frames/`,
present, a JPEG of the stated size with the listed sha256; nothing unlisted is read.

## Selection (phone and reference are identical)

Candidates at 6 fps (at most 720). A keyframe is due when the image overlap with the last
keyframe (2D shift search on 128 px thumbnails) drops below the target (0.85), when the best
alignment still differs by more than 0.08 (turns, zoom, new objects), or after 1.0 s; the sharpest
of the last 3 candidates is taken (never closer than 0.25 s); blurry ones (under 0.35 x median
sharpness) only when nothing else is there. The target moves between 0.55 and 0.92 so the set
has 30 to 200 frames; a short video is filled up to 30 from its largest gaps.
