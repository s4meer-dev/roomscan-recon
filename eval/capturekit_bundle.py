"""Writes CaptureKit Scan Bundle 1.x folders from known images and poses, for tests and for the
end-to-end check of server/ (the phone's C++ core is the real writer). Only the fields the server
reads are filled. Message numbering follows the CaptureKit spec (capturekit.proto)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.writer import Writer
from scipy.spatial.transform import Rotation

_F = descriptor_pb2.FieldDescriptorProto
_I64, _U32, _F64, _BOOL, _STR, _F32, _ENUM = (
    _F.TYPE_INT64, _F.TYPE_UINT32, _F.TYPE_DOUBLE, _F.TYPE_BOOL, _F.TYPE_STRING, _F.TYPE_FLOAT,
    _F.TYPE_INT32,
)  # fmt: skip
_MESSAGES = {
    "Pose": [("t_ns", 1, _I64), ("tx", 2, _F64), ("ty", 3, _F64), ("tz", 4, _F64), ("qw", 5, _F64),
             ("qx", 6, _F64), ("qy", 7, _F64), ("qz", 8, _F64), ("tracking_state", 9, _ENUM)],
    "Intrinsics": [("t_ns", 1, _I64), ("width", 2, _U32), ("height", 3, _U32), ("fx", 4, _F64),
                   ("fy", 5, _F64), ("cx", 6, _F64), ("cy", 7, _F64)],
    "FrameIndex": [("t_ns", 1, _I64), ("frame_id", 2, _U32), ("file", 3, _STR),
                   ("keyframe", 4, _BOOL), ("sharpness", 6, _F64)],
    "PointCloud": [("t_ns", 1, _I64), ("xyz", 2, _F32)],
}  # fmt: skip
_TOPICS = {
    "/pose": "Pose",
    "/intrinsics": "Intrinsics",
    "/frame_index": "FrameIndex",
    "/ar/points": "PointCloud",
}


def _descriptor_set() -> descriptor_pb2.FileDescriptorSet:
    fd = descriptor_pb2.FileDescriptorProto(
        name="capturekit.proto", package="capturekit.v1", syntax="proto3"
    )
    for name, fields in _MESSAGES.items():
        m = fd.message_type.add(name=name)
        for fname, num, ftype in fields:
            repeated = fname == "xyz"
            m.field.add(
                name=fname,
                number=num,
                type=ftype,
                label=_F.LABEL_REPEATED if repeated else _F.LABEL_OPTIONAL,
            )
    return descriptor_pb2.FileDescriptorSet(file=[fd])


def write_capturekit_bundle(
    out: Path,
    images: list[np.ndarray],
    poses: list[np.ndarray],
    K: np.ndarray,
    *,
    bundle_id: str = "scan_test",
    frame_dt_ns: int = 400_000_000,
    poses_per_frame: int = 8,
    points: list[np.ndarray] | None = None,
    consent: bool = True,
    tracking: list[int] | None = None,
    video: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
    video_fps: int = 15,
) -> Path:
    """`poses` are T_world_camera (Y-up world, OpenCV camera), one per BGR image. `video`:
    (frames, poses) recorded after the photos as video/video.mp4 + video/frames.json, the way the
    app writes them (CaptureKit ADR 0040), with one pose per frame."""
    (out / "keyframes").mkdir(parents=True)
    fds = _descriptor_set()
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fds.file[0])
    cls = {
        n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"capturekit.v1.{n}"))
        for n in _MESSAGES
    }
    h, w = images[0].shape[:2]
    t0 = 1_000_000_000_000
    msgs: dict[str, list] = {t: [] for t in _TOPICS}
    msgs["/intrinsics"].append(
        cls["Intrinsics"](
            t_ns=t0, width=w, height=h, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]
        )
    )
    for i, (img, T) in enumerate(zip(images, poses, strict=True)):
        t = t0 + i * frame_dt_ns
        rel = f"keyframes/{i:06d}.jpg"
        cv2.imwrite(str(out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        msgs["/frame_index"].append(
            cls["FrameIndex"](t_ns=t, frame_id=i, file=rel, keyframe=True, sharpness=100.0)
        )
        x, y, z, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
        for k in range(poses_per_frame):  # held still around the photo: any time inside is valid
            dt = (k - poses_per_frame // 2) * 20_000_000
            msgs["/pose"].append(
                cls["Pose"](
                    t_ns=t + dt,
                    tx=T[0, 3],
                    ty=T[1, 3],
                    tz=T[2, 3],
                    qw=qw,
                    qx=x,
                    qy=y,
                    qz=z,
                    tracking_state=1 if tracking is None else tracking[i],
                )  # fmt: skip
            )
        if points is not None and len(points[i]):
            msgs["/ar/points"].append(
                cls["PointCloud"](t_ns=t, xyz=points[i].astype(np.float32).ravel().tolist())
            )
    if video is not None:
        _write_video(out, video, video_fps, t0 + (len(images) + 2) * frame_dt_ns, cls, msgs)
    with (out / "streams.mcap").open("wb") as f:
        wr = Writer(f)
        wr.start()
        data = fds.SerializeToString()
        for topic, name in _TOPICS.items():
            sid = wr.register_schema(f"capturekit.v1.{name}", "protobuf", data)
            cid = wr.register_channel(topic, "protobuf", sid)
            for m in msgs[topic]:
                wr.add_message(cid, m.t_ns, m.SerializeToString(), m.t_ns)
        wr.finish()
    cam = {
        "model": "PINHOLE", "width": w, "height": h, "fx": K[0, 0], "fy": K[1, 1],
        "cx": K[0, 2], "cy": K[1, 2], "distortion": [],
        "orientation": {"storage": "SENSOR_NATIVE", "display_rotation_deg": 0},
    }  # fmt: skip
    (out / "camera.json").write_text(json.dumps(cam))
    files = [
        {
            "path": p.relative_to(out).as_posix(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "size": p.stat().st_size,
            "role": "file",
        }
        for p in sorted(out.rglob("*"))
        if p.is_file()
    ]
    man = {
        "schema_version": "1.4.0",
        "bundle_id": bundle_id,
        "session_id": bundle_id,
        "device": {"platform": "android", "model": "test", "os": "test", "app_version": "0"},
        "files": files,
        "counts": {"keyframes": len(images)},
        "privacy": {"redaction_mode": "faces"},
        "validation": {"verdict": "PASS", "issues": []},
    }
    if consent:
        man["consent"] = {"version": "1", "at": "2026-11-19T04:33:15Z"}
    (out / "manifest.json").write_text(json.dumps(man))
    return out


def _write_video(out: Path, video, fps: int, t0: int, cls: dict, msgs: dict) -> None:
    frames, poses = video
    h, w = frames[0].shape[:2]
    (out / "video").mkdir()
    times = [t0 + round(i * 1e9 / fps) for i in range(len(frames))]
    wr = cv2.VideoWriter(str(out / "video/video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for img in frames:
        wr.write(img)
    wr.release()
    for t, T in zip(times, poses, strict=True):
        x, y, z, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
        msgs["/pose"].append(
            cls["Pose"](
                t_ns=t,
                tx=T[0, 3],
                ty=T[1, 3],
                tz=T[2, 3],
                qw=qw,
                qx=x,
                qy=y,
                qz=z,
                tracking_state=1,
            )
        )
    doc = {
        "version": 1, "video": "video/video.mp4", "clock": "t_ns", "orientation": "SENSOR_NATIVE",
        "faces_redacted": False, "target_fps": fps, "dropped": 0, "t_ns": times,
    }  # fmt: skip
    (out / "video/frames.json").write_text(json.dumps(doc))


__all__ = ["write_capturekit_bundle"]
