"""Reader for CaptureKit Scan Bundle 1.x, the package the phone app writes (its SPEC.md owns the
format). The MCAP file carries its own protobuf schemas, so no .proto copy lives here.

Frames: world Y-up gravity metres, camera OpenCV, pose T_world_from_camera, quaternion w,x,y,z,
keyframe JPEGs in sensor-native orientation. All of that matches the camera intrinsics, so no
image is ever rotated."""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.exceptions import McapError
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation, Slerp

from server import video

SUPPORTED_MAJOR = 1
TRACKING_NORMAL = 1
POSE_BRACKET_NS = 100_000_000  # a keyframe needs a pose this close on both sides
BUNDLE_ID_RE = re.compile(r"(?!\.+$)[A-Za-z0-9_.-]{1,128}")


class CaptureKitError(ValueError):
    """The bundle cannot be used. The message is shown to the user, so it says what to do."""


@dataclass(frozen=True)
class Keyframe:
    frame_id: int
    t_ns: int
    file: str
    T_world_camera: np.ndarray  # 4x4, Y-up world, OpenCV camera
    sharpness: float


@dataclass
class CaptureKitBundle:
    root: Path
    manifest: dict
    width: int
    height: int
    K: np.ndarray
    distortion: list[float]
    keyframes: list[Keyframe]
    points: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (t_ns, Nx3 world)
    skipped: list[str] = field(default_factory=list)
    source: str = "photos"  # where the keyframes come from: "photos" or "video"

    @property
    def bundle_id(self) -> str:
        return self.manifest["bundle_id"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(root: Path) -> dict:
    try:
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise CaptureKitError("The scan has no manifest.json. Scan the room again.") from e
    except ValueError as e:
        raise CaptureKitError("The scan's manifest.json is damaged. Send the scan again.") from e
    major = str(man.get("schema_version", "")).split(".")[0]
    if major != str(SUPPORTED_MAJOR):
        raise CaptureKitError(
            f"Scan format {man.get('schema_version')!r} is not supported (this server reads 1.x). "
            "Update the app or the server."
        )
    if not BUNDLE_ID_RE.fullmatch(str(man.get("bundle_id", ""))):
        raise CaptureKitError("The scan has an invalid id.")
    return man


def verify_files(root: Path, manifest: dict) -> None:
    """Every listed file exists inside the bundle with the listed size and sha256."""
    base = root.resolve()
    for f in manifest.get("files", []):
        p = (root / f["path"]).resolve()
        if not p.is_relative_to(base):
            raise CaptureKitError(f"The scan lists a file outside itself: {f['path']}")
        if not p.is_file():
            raise CaptureKitError(f"{f['path']} is missing from the scan. Send the scan again.")
        if p.stat().st_size != f["size"] or sha256(p) != f["sha256"]:
            raise CaptureKitError(f"{f['path']} was damaged on the way. Send the scan again.")


def _decode(path: Path, topics: set[str]) -> dict[str, list]:
    """Decoded messages per topic. Schemas come from the file itself (FileDescriptorSet)."""
    classes: dict[int, type] = {}
    out: dict[str, list] = {t: [] for t in topics}
    with path.open("rb") as f:
        for schema, channel, message in make_reader(f).iter_messages(topics=list(topics)):
            cls = classes.get(schema.id)
            if cls is None:
                pool = descriptor_pool.DescriptorPool()
                for fd in descriptor_pb2.FileDescriptorSet.FromString(schema.data).file:
                    pool.Add(fd)
                cls = message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))
                classes[schema.id] = cls
            out[channel.topic].append(cls.FromString(message.data))
    return out


class _PoseTrack:
    """Poses interpolated to any time (slerp + linear), refused across gaps."""

    def __init__(self, poses: list):
        poses = [p for p in poses if p.t_ns > 0]
        self.t = np.array([p.t_ns for p in poses], dtype=np.int64)
        self.xyz = np.array([[p.tx, p.ty, p.tz] for p in poses], float).reshape(-1, 3)
        q = np.array([[p.qx, p.qy, p.qz, p.qw] for p in poses], float).reshape(-1, 4)
        self.rot = Rotation.from_quat(q) if len(q) else None
        self.ok = np.array([p.tracking_state == TRACKING_NORMAL for p in poses], bool)

    def at(self, t_ns: int) -> np.ndarray | None:
        n = len(self.t)
        i = bisect_left(self.t, t_ns)
        if i < n and self.t[i] == t_ns:
            lo = hi = i
        elif 0 < i < n:
            lo, hi = i - 1, i
        else:
            return None
        near = t_ns - self.t[lo] <= POSE_BRACKET_NS and self.t[hi] - t_ns <= POSE_BRACKET_NS
        if not (near and self.ok[lo] and self.ok[hi]):
            return None
        T = np.eye(4)
        if lo == hi:
            T[:3, :3], T[:3, 3] = self.rot[lo].as_matrix(), self.xyz[lo]
            return T
        a = (t_ns - self.t[lo]) / (self.t[hi] - self.t[lo])
        T[:3, :3] = Slerp([0.0, 1.0], self.rot[[lo, hi]])(a).as_matrix()
        T[:3, 3] = (1 - a) * self.xyz[lo] + a * self.xyz[hi]
        return T


def load(root: Path, *, verify: bool = True, use_video: bool = True) -> CaptureKitBundle:
    """Read a bundle folder. Keyframes without a trustworthy pose are dropped and listed. With a
    scan video (and use_video), the keyframes are frames picked from it instead of the photos."""
    root = Path(root)
    man = read_manifest(root)
    if verify:
        verify_files(root, man)
    try:
        cam = json.loads((root / "camera.json").read_text(encoding="utf-8"))
        msgs = _decode(
            root / "streams.mcap", {"/pose", "/intrinsics", "/frame_index", "/ar/points"}
        )
    except FileNotFoundError as e:
        raise CaptureKitError(f"{Path(e.filename).name} is missing from the scan.") from e
    except (McapError, ValueError, KeyError, TypeError) as e:
        raise CaptureKitError("The scan's motion data is unreadable. Scan the room again.") from e

    track = _PoseTrack(msgs["/pose"])
    keyframes, skipped = [], []
    # Paths in the stream are untrusted: only files the manifest lists (checked above) may be read.
    listed = {f["path"] for f in man.get("files", [])}
    for f in msgs["/frame_index"]:
        if not f.keyframe or not f.file:
            continue
        if f.file not in listed or not (root / f.file).resolve().is_relative_to(root.resolve()):
            skipped.append("a photo that is not part of the scan")
            continue
        if not (root / f.file).is_file():  # dropped on purpose by face redaction
            skipped.append(f"{f.file}: image not kept")
            continue
        T = track.at(f.t_ns)
        if T is None:
            skipped.append(f"{f.file}: no reliable position")
            continue
        keyframes.append(Keyframe(f.frame_id, f.t_ns, f.file, T, f.sharpness))
    keyframes.sort(key=lambda k: k.t_ns)
    source = "photos"
    if use_video and video.present(listed):
        frames, source = _video_keyframes(root, track, len(keyframes), skipped)
        keyframes = frames or keyframes

    intr = [k for k in msgs["/intrinsics"] if k.t_ns > 0 and k.width > 0]
    width, height = int(cam["width"]), int(cam["height"])
    same = [k for k in intr if (k.width, k.height) == (width, height)]
    if same:  # ARCore nudges the focal length while focusing; the median is the stable value
        fx, fy, cx, cy = np.median([[k.fx, k.fy, k.cx, k.cy] for k in same], axis=0)
    else:
        fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    points = [
        (p.t_ns, np.asarray(p.xyz, float).reshape(-1, 3))
        for p in msgs["/ar/points"]
        if len(p.xyz) >= 3 and len(p.xyz) % 3 == 0
    ]
    return CaptureKitBundle(
        root=root,
        manifest=man,
        width=width,
        height=height,
        K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]),
        distortion=[float(x) for x in cam.get("distortion", [])],
        keyframes=keyframes,
        points=points,
        skipped=skipped,
        source=source,
    )


def _video_keyframes(root: Path, track: _PoseTrack, photos: int, skipped: list[str]):
    """Keyframes picked from the scan video, or ([], "photos") when the video is missing or gives
    fewer frames than the photos (the reason goes to `skipped`)."""
    try:
        times = video.read_index(root)
        frames, notes = video.decode(root, times, track.at)
        picked = video.select(frames)
        if len(picked) < max(photos, 1):
            skipped.append(
                f"the video gave {len(picked)} frames, fewer than the photos: photos used"
            )
            return [], "photos"
        rels = video.write_frames(root, times, picked)
    except (ValueError, OSError) as e:
        skipped.append(f"the video is not usable ({e}): photos used")
        return [], "photos"
    skipped.extend(notes)
    keyframes = [
        Keyframe(f.index, f.t_ns, rel, f.T_world_camera, f.sharpness)
        for f, rel in zip(picked, rels, strict=True)
    ]
    return keyframes, "video"


__all__ = [
    "CaptureKitBundle",
    "CaptureKitError",
    "Keyframe",
    "load",
    "read_manifest",
    "sha256",
    "verify_files",
]
