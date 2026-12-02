"""CaptureKit Scan Bundle 1.x -> Scan Bundle v0.1 (docs/SCAN_BUNDLE.md), tier B: RGB plus device
poses. Device poses stay priors; nothing here refines or filters geometry."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from formats.scanbundle import MIN_FRAMES, SCHEMA_VERSION, sha256, validate_bundle
from server.capturekit import CaptureKitBundle, CaptureKitError

AR_POINTS_FILE = "ar_points.npz"  # beside the converted bundle: device sparse points per keyframe
AR_POINTS_WINDOW_NS = 400_000_000
POSE_SOURCE = {"android": "arcore", "ios": "arkit"}


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _usable(ck: CaptureKitBundle) -> tuple[list, list[str]]:
    """Keyframes that decode at the camera's size (Scan Bundle v0.1 has one image size)."""
    keep, skipped = [], []
    for k in ck.keyframes:
        try:
            with Image.open(ck.root / k.file) as im:
                size = im.size
        except OSError:
            skipped.append(f"{k.file}: unreadable image")
            continue
        if size != (ck.width, ck.height):
            skipped.append(f"{k.file}: {size} differs from the camera {(ck.width, ck.height)}")
            continue
        if keep and k.t_ns <= keep[-1].t_ns:
            skipped.append(f"{k.file}: duplicate timestamp")
            continue
        keep.append(k)
    return keep, skipped


def _points_per_frame(ck: CaptureKitBundle, keyframes: list) -> dict[str, np.ndarray]:
    """Device feature points seen around each keyframe (Y-up world), for depth scale only."""
    if not ck.points:
        return {}
    t = np.array([p[0] for p in ck.points], dtype=np.int64)
    out = {}
    for i, k in enumerate(keyframes):
        near = np.flatnonzero(np.abs(t - k.t_ns) <= AR_POINTS_WINDOW_NS)
        if len(near):
            out[f"{i:06d}"] = np.concatenate([ck.points[j][1] for j in near]).astype(np.float32)
    return out


def convert(ck: CaptureKitBundle, out: Path) -> Path:
    """Write the v0.1 bundle to `out` and validate it. Raises CaptureKitError when unusable."""
    keyframes, skipped = _usable(ck)
    if len(keyframes) < MIN_FRAMES:
        raise CaptureKitError(
            f"This scan has {len(keyframes)} usable photos and needs at least {MIN_FRAMES}. "
            "Walk slowly around the whole room so more photos are taken."
        )
    if out.exists():
        shutil.rmtree(out)
    files, frames = {}, []
    for i, k in enumerate(keyframes):
        fid = f"{i:06d}"
        rel = f"images/{fid}.jpg"
        _link(ck.root / k.file, out / rel)
        files[rel] = sha256(out / rel)
        frames.append(
            {
                "id": fid,
                "timestamp_ns": k.t_ns,
                "image": rel,
                "T_world_camera": k.T_world_camera.tolist(),
            }
        )
    man, device = ck.manifest, ck.manifest.get("device", {})
    consent, privacy = man.get("consent") or {}, man.get("privacy") or {}
    doc = {
        "schema_version": SCHEMA_VERSION,
        "capture_id": ck.bundle_id,
        "created": datetime.now(UTC).isoformat(),
        "device": {
            "model": str(device.get("model", "unknown")),
            "os": str(device.get("os", "unknown")),
            "app_version": str(device.get("app_version", "unknown")),
        },
        "tier": "B",
        "units": "metres",
        "coordinates": {"world_up": "+Y", "camera": "opencv"},
        "gravity_world": [0.0, -1.0, 0.0],
        "gravity_source": "imu_accel",
        "pose_source": POSE_SOURCE.get(str(device.get("platform")), "arcore"),
        "intrinsics": {
            "fx": float(ck.K[0, 0]),
            "fy": float(ck.K[1, 1]),
            "cx": float(ck.K[0, 2]),
            "cy": float(ck.K[1, 2]),
            "width": ck.width,
            "height": ck.height,
            "distortion": {"model": "opencv", "coeffs": ck.distortion[:5]}
            if len(ck.distortion) >= 4
            else None,
        },
        "frames": frames,
        # The phone refuses to record without consent, so a manifest with a consent block has it.
        "consent": {
            "scan_processing": bool(consent.get("version")),
            "training_use": False,
            # Video frames are never blurred on the phone (CaptureKit ADR 0040).
            "faces_blurred": privacy.get("redaction_mode") == "faces" and ck.source != "video",
        },
        "quality_report": {"skipped_keyframes": ck.skipped + skipped},
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    issues, _ = validate_bundle(out, check_checksums=False)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        listed = "; ".join(map(str, errors[:3]))
        raise CaptureKitError(f"The scan did not pass its checks: {listed}")
    np.savez_compressed(out.parent / AR_POINTS_FILE, **_points_per_frame(ck, keyframes))
    return out


__all__ = ["AR_POINTS_FILE", "convert"]
