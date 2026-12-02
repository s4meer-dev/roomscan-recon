"""server/: CaptureKit bundle reading and conversion, safe archives, joint depth alignment (measured
on the synthetic room), pairing, resumable upload and the scan API over real HTTP semantics."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import stat
import sys
import time
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np
import open3d as o3d
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from eval.capturekit_bundle import write_capturekit_bundle
from eval.synthetic_room import camera_model, cameras, render_depth, room_mesh
from formats.scanbundle import validate_bundle
from server import capturekit, products, video
from server.app import create_app
from server.archive import ArchiveError, extract
from server.auth import MAX_TRIES_PER_MINUTE, Auth, TooManyTries
from server.convert import AR_POINTS_FILE, convert
from server.discovery import QUESTION, Responder
from server.store import Store, StoreError
from spatial.depth.joint_align import field_images, joint_align
from spatial.io.scanbundle import load_scanbundle

pytestmark = pytest.mark.light

Z_UP_TO_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def _poses(n: int) -> list[np.ndarray]:
    """Small steps along a circle, Y-up world, OpenCV camera."""
    out = []
    for k in range(n):
        T = np.eye(4)
        a = np.radians(6 * k)
        T[:3, :3] = cv2.Rodrigues(np.array([0.0, a, 0.0]))[0] @ np.diag([1.0, -1, -1])
        T[:3, 3] = [0.1 * k, 1.4, 0.05 * k]
        out.append(T)
    return out


def _images(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (96, 128, 3), dtype=np.uint8) for _ in range(n)]


K = np.array([[110.0, 0, 63.5], [0, 110.0, 47.5], [0, 0, 1]])


def _bundle(tmp_path: Path, n: int = 24, name: str = "b", **kw) -> Path:
    return write_capturekit_bundle(tmp_path / name, _images(n), _poses(n), K, **kw)


def _zip(folder: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w") as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())
    return out


# --- CaptureKit -> Scan Bundle v0.1 ---------------------------------------------------------------
def test_conversion_keeps_every_pose_and_intrinsic(tmp_path):
    ck = capturekit.load(_bundle(tmp_path))
    assert len(ck.keyframes) == 24 and np.allclose(ck.K, K)
    ds = load_scanbundle(convert(ck, tmp_path / "sb"))
    assert ds.device_pose_source == "arcore" and np.allclose(ds.gravity_world_gt, [0, -1, 0])
    err = max(
        np.abs(f.T_world_camera_device - T).max()
        for f, T in zip(ds.frames, _poses(24), strict=True)
    )
    assert err < 1e-6
    issues, man = validate_bundle(tmp_path / "sb")
    assert [i for i in issues if i.level == "error"] == [] and man.consent.faces_blurred


def test_photos_without_tracking_are_dropped_and_too_few_is_a_clear_error(tmp_path):
    ck = capturekit.load(_bundle(tmp_path, n=24, tracking=[1] * 12 + [2] * 12))
    assert len(ck.keyframes) == 12 and len(ck.skipped) == 12
    with pytest.raises(capturekit.CaptureKitError, match="12 usable photos and needs at least 20"):
        convert(ck, tmp_path / "sb")


def test_scan_without_consent_is_refused(tmp_path):
    with pytest.raises(capturekit.CaptureKitError, match="E_CONSENT"):
        convert(capturekit.load(_bundle(tmp_path, consent=False)), tmp_path / "sb")


def test_damaged_missing_and_foreign_files_are_detected(tmp_path):
    b = _bundle(tmp_path)
    img = b / "keyframes/000003.jpg"
    img.write_bytes(img.read_bytes()[:-5])
    with pytest.raises(capturekit.CaptureKitError, match="000003.jpg was damaged"):
        capturekit.load(b)
    img.unlink()
    with pytest.raises(capturekit.CaptureKitError, match="000003.jpg is missing"):
        capturekit.load(b)
    b2 = _bundle(tmp_path, name="b2")
    man = json.loads((b2 / "manifest.json").read_text())
    man["files"][0]["path"] = "../outside.txt"
    (b2 / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(capturekit.CaptureKitError, match="outside itself"):
        capturekit.load(b2)
    man["schema_version"] = "2.0.0"
    (b2 / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(capturekit.CaptureKitError, match="not supported"):
        capturekit.load(b2)


def test_photos_outside_the_manifest_are_never_read(tmp_path):
    b = _bundle(tmp_path)
    man = json.loads((b / "manifest.json").read_text())
    man["files"] = [f for f in man["files"] if f["path"] != "keyframes/000005.jpg"]
    (b / "manifest.json").write_text(json.dumps(man))
    ck = capturekit.load(b)
    assert len(ck.keyframes) == 23 and ck.skipped == ["a photo that is not part of the scan"]


def test_device_points_are_stored_per_photo(tmp_path):
    pts = [np.full((5, 3), k, float) for k in range(24)]
    ck = capturekit.load(_bundle(tmp_path, points=pts, frame_dt_ns=2_000_000_000))
    convert(ck, tmp_path / "sb")
    with np.load(tmp_path / AR_POINTS_FILE) as z:
        assert len(z.files) == 24 and np.allclose(z["000007"], 7.0)


# --- archive ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "C:/x.txt", "a\\b.txt", "a/../../b"])
def test_archive_refuses_unsafe_names(tmp_path, name):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(zipfile.ZipInfo(name), b"x")
        if f.filelist[0].filename != name:  # zipfile normalises os.sep on Windows
            f.filelist[0].filename = name
    if "\\" in name and sys.platform == "win32":
        pytest.skip("zipfile rewrites backslashes on Windows")
    with pytest.raises(ArchiveError):
        extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_archive_refuses_links_duplicates_and_garbage(tmp_path):
    link = zipfile.ZipInfo("l")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    for i, entries in enumerate([[link], ["A.txt", "a.txt"]]):
        z = tmp_path / f"{i}.zip"
        with zipfile.ZipFile(z, "w") as f:
            for e in entries:
                f.writestr(e, b"target")
        with pytest.raises(ArchiveError):
            extract(z, tmp_path / f"out{i}")
    (tmp_path / "junk.zip").write_bytes(b"not a zip")
    with pytest.raises(ArchiveError):
        extract(tmp_path / "junk.zip", tmp_path / "o")


# --- joint depth alignment -----------------------------------------------------------------------
def test_joint_alignment_removes_per_frame_scale_error():
    """Known depths, each frame mis-scaled by up to 25 % plus a left-right tilt; half of the
    frames have metric points. The joint solve must bring every frame back to truth."""
    Kc, W, H = camera_model(160, 120, 90.0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(room_mesh()))
    T = cameras(0)[:24]
    gt = [render_depth(scene, t, Kc, W, H) for t in T]
    rng = np.random.default_rng(3)
    tilt = np.linspace(-0.05, 0.05, W)[None]
    bad = [(d * np.exp(rng.uniform(-0.25, 0.25) + tilt)).astype(np.float32) for d in gt]
    sparse = []
    for i, d in enumerate(gt):
        v, u = np.nonzero(d > 0.2)
        s = rng.choice(len(u), 30, replace=False) if i % 2 == 0 else np.zeros(0, int)
        sparse.append((np.c_[u[s], v[s]].astype(float), d[v[s], u[s]].astype(float)))
    nodes, stats = joint_align(bad, T, Kc, sparse)
    fields = field_images(nodes, (W, H), (6, 8))

    def error(ds):
        return [float(np.median(np.abs(a / b - 1)[b > 0.2])) for a, b in zip(ds, gt, strict=True)]

    before = error(bad)
    after = error([d * np.exp(f) for d, f in zip(bad, fields, strict=True)])
    assert np.median(before) > 0.08 and np.median(after) < 0.02 and max(after) < 0.06
    assert stats["pair_residual_median"][-1] < stats["pair_residual_median"][0] / 3
    again, _ = joint_align(bad, T, Kc, sparse)
    assert all(np.array_equal(a, b) for a, b in zip(nodes, again, strict=True))


# --- products --------------------
def test_mesh_and_cloud_files_round_trip(tmp_path):
    mesh = room_mesh()
    mesh.compute_vertex_normals()
    n = products.write_mesh(mesh, np.array([2.0, 1.75, 0.0]), tmp_path / "m.bin")
    raw = (tmp_path / "m.bin").read_bytes()
    nv, nt = np.frombuffer(raw, "<u4", 2, 8)
    assert raw[:4] == b"RSMH" and nt == n and len(raw) == 16 + nv * 28 + nt * 12
    pos = np.frombuffer(raw[16 : 16 + nv * 28], np.uint8).reshape(nv, 28)[:, :12].copy().view("<f4")
    assert np.allclose(pos[:, 1].min(), 0) and np.allclose(pos[:, 1].max(), 2.6)  # Y is up
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.random.rand(1000, 3)))
    assert products.write_cloud(pcd, np.zeros(3), tmp_path / "c.bin") == 1000
    assert len((tmp_path / "c.bin").read_bytes()) == 12 + 1000 * 16


# --- pairing ------------------------------------------------------------------------------------
def test_pairing_codes_tokens_and_rate_limit(tmp_path):
    auth = Auth(tmp_path / "d.json")
    code = auth.code
    wrong = "000000" if code != "000000" else "000001"
    assert auth.pair(wrong, "p", "1.1.1.1") is None
    token = auth.pair(code, "Phone", "1.1.1.1")
    assert token and auth.valid(token) and not auth.valid(token + "x") and auth.code != code
    assert token not in (tmp_path / "d.json").read_text()  # only its hash is stored
    assert Auth(tmp_path / "d.json").server_id == auth.server_id
    assert Auth(tmp_path / "d.json").valid(token)  # survives a restart
    for _ in range(MAX_TRIES_PER_MINUTE):
        auth.pair("999999" if auth.code != "999999" else "999998", "p", "2.2.2.2")
    with pytest.raises(TooManyTries):
        auth.pair(auth.code, "p", "2.2.2.2")


# --- HTTP --------------------
FAKE_JOB = """
import json, sys, time, zipfile
from pathlib import Path
d = Path(sys.argv[1])
names = zipfile.ZipFile(d / "upload.zip").namelist()
if "fail.txt" in names:
    (d / "progress.json").write_text(json.dumps({"stage": "failed", "error": "Too dark."}))
    sys.exit(2)
(d / "out").mkdir(exist_ok=True)
(d / "out" / "cloud.bin").write_bytes(b"RSPC")
(d / "out" / "summary.json").write_text(json.dumps({"floor_area_m2": 12.5}))
"""


@pytest.fixture
def api(tmp_path):
    job = tmp_path / "job.py"
    job.write_text(FAKE_JOB)
    store = Store(tmp_path / "home", job_cmd=[sys.executable, str(job)])
    app = create_app(tmp_path / "home", name="Test PC", store=store)
    with TestClient(app, base_url="http://192.168.0.9:8787", client=("192.168.0.4", 5)) as c:
        token = app.state.auth.pair(app.state.auth.code, "Phone", "x")
        c.headers["Authorization"] = f"Bearer {token}"
        c.app_ = app
        yield c


def _meta(**kw) -> str:
    return ",".join(f"{k} {base64.b64encode(v.encode()).decode()}" for k, v in kw.items())


def _create(c, data: bytes, sid: str = "scan_1", digest: str | None = None):
    digest = digest or hashlib.sha256(data).hexdigest()
    return c.post(
        "/files",
        headers={
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(len(data)),
            "Upload-Metadata": _meta(bundle_id=sid, sha256=digest, name="Kitchen"),
        },
    )


def _patch(c, url: str, data: bytes, offset: int):
    return c.patch(
        url,
        content=data,
        headers={"Upload-Offset": str(offset), "Content-Type": "application/offset+octet-stream"},
    )


def _wait(c, sid: str, states=("done", "failed")) -> dict:
    for _ in range(200):
        doc = c.get(f"/api/v1/scans/{sid}").json()
        if doc.get("state") in states:
            return doc
        time.sleep(0.05)
    raise AssertionError(doc)


def _zip_bytes(tmp_path: Path, **files: str) -> bytes:
    p = tmp_path / "up.zip"
    with zipfile.ZipFile(p, "w") as z:
        for n, text in files.items():
            z.writestr(n.replace("_txt", ".txt"), text)
    return p.read_bytes()


def test_upload_resumes_after_a_break_and_processes(api, tmp_path):
    data = _zip_bytes(tmp_path, a_txt="hello" * 500)
    url = _create(api, data).headers["Location"]
    assert _patch(api, url, data[:100], 0).headers["Upload-Offset"] == "100"
    head = api.head(url)  # the phone lost its connection and asks where to continue
    assert head.headers["Upload-Offset"] == "100"
    assert head.headers["Upload-Length"] == str(len(data))
    assert _patch(api, url, data[50:], 50).status_code == 409  # wrong offset is refused
    assert _patch(api, url, data[100:], 100).status_code == 204
    doc = _wait(api, "scan_1")
    assert doc["state"] == "done" and doc["summary"]["floor_area_m2"] == 12.5
    assert doc["name"] == "Kitchen" and doc["files"]["cloud.bin"] == 4
    assert api.get("/api/v1/scans/scan_1/files/cloud.bin").content == b"RSPC"
    for bad in ("upload.zip", "..%2Fscan.json", "mesh.bin"):
        assert api.get(f"/api/v1/scans/scan_1/files/{bad}").status_code == 404
    again = _create(api, data).headers["Location"]  # same scan again: already done, no new job
    _patch(api, again, data, 0)
    assert api.get("/api/v1/scans/scan_1").json()["state"] == "done"


def test_a_new_connection_takes_over_a_stalled_upload(tmp_path):
    """Real sockets: the first connection sends half and goes silent (Wi-Fi gone); the phone must
    be able to continue right away on a second one."""
    import threading

    import uvicorn

    job = tmp_path / "job.py"
    job.write_text(FAKE_JOB)
    home = tmp_path / "home"
    app = create_app(home, store=Store(home, job_cmd=[sys.executable, str(job)]))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    data = _zip_bytes(tmp_path, a_txt="y" * 4000)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}") as c:
        token = c.post("/api/v1/pair/usb", json={}).json()["token"]
        c.headers["Authorization"] = f"Bearer {token}"
        url = _create(c, data).headers["Location"]
        half = len(data) // 2
        lines = [
            f"PATCH {url} HTTP/1.1",
            f"Host: 127.0.0.1:{port}",
            f"Authorization: Bearer {token}",
            "Upload-Offset: 0",
            "Content-Type: application/offset+octet-stream",
            f"Content-Length: {len(data)}",
        ]
        head = "\r\n".join(lines) + "\r\n\r\n"
        with socket.create_connection(("127.0.0.1", port)) as stalled:
            stalled.sendall(head.encode() + data[:half])
            time.sleep(0.5)
            t0 = time.monotonic()
            assert c.head(url).headers["Upload-Offset"] == str(half)
            assert _patch(c, url, data[half:], half).status_code == 204
            assert time.monotonic() - t0 < 3
        assert _wait(c, "scan_1")["state"] == "done"
    server.should_exit = True


def test_patch_can_be_sent_as_post_with_method_override(api, tmp_path):
    data = _zip_bytes(tmp_path, a_txt="x" * 300)
    url = _create(api, data, sid="scan_o").headers["Location"]
    h = {"Upload-Offset": "0", "Content-Type": "application/offset+octet-stream"}
    assert api.post(url, content=data, headers=h).status_code == 405
    r = api.post(url, content=data, headers=h | {"X-HTTP-Method-Override": "PATCH"})
    assert r.status_code == 204 and _wait(api, "scan_o")["state"] == "done"


def test_damaged_upload_is_refused_and_failures_carry_the_reason(api, tmp_path):
    data = _zip_bytes(tmp_path, a_txt="x")
    url = _create(api, data, digest="0" * 64).headers["Location"]
    assert _patch(api, url, data, 0).status_code == 460
    assert api.get("/api/v1/scans/scan_1").status_code == 404
    data = _zip_bytes(tmp_path, fail_txt="x")
    url = _create(api, data, sid="scan_2").headers["Location"]
    _patch(api, url, data, 0)
    doc = _wait(api, "scan_2")
    assert (doc["state"], doc["error"]) == ("failed", "Too dark.")
    assert api.post("/api/v1/scans/scan_2/retry").json()["state"] in ("queued", "processing")
    assert _wait(api, "scan_2")["state"] == "failed"
    assert api.delete("/api/v1/scans/scan_2").json() == {"ok": True}
    assert api.get("/api/v1/scans").json() == {"scans": []}


def test_everything_private_needs_the_token(api):
    api.headers.pop("Authorization")
    for method, path in [
        ("GET", "/api/v1/scans"),
        ("GET", "/api/v1/scans/x"),
        ("POST", "/api/v1/scans/x/retry"),
        ("DELETE", "/api/v1/scans/x"),
        ("GET", "/api/v1/scans/x/files/cloud.bin"),
        ("POST", "/files"),
        ("HEAD", "/files/" + "0" * 32),
        ("PATCH", "/files/" + "0" * 32),
        ("GET", "/api/v1/me"),
    ]:
        assert api.request(method, path).status_code == 401, (method, path)
    for path in ("/", "/api/v1/local"):  # dashboard and pairing code: this computer only
        assert api.get(path).status_code == 403
    assert api.post("/api/v1/pair/usb", json={"device": "x"}).status_code == 403
    health = api.get("/api/v1/health").json()
    assert health["service"] == "roomscan" and "code" not in health and not health["usb"]


def test_bad_ids_and_sizes_are_rejected(api):
    for sid in ("..", "a/b", "", "x" * 200):
        assert _create(api, b"zz", sid=sid).status_code == 400
    r = api.post("/files", headers={"Upload-Length": str(5 << 30), "Upload-Metadata": ""})
    assert r.status_code == 413
    data = b"12345"
    url = _create(api, data).headers["Location"]
    assert _patch(api, url, b"123456789", 0).status_code == 413


def test_pairing_over_http_and_usb(api):
    auth = api.app_.state.auth
    bad = "000000" if auth.code != "000000" else "000001"
    assert api.post("/api/v1/pair", json={"code": bad}).status_code == 403
    assert api.post("/api/v1/pair", json={"code": "12ab"}).status_code == 422
    token = api.post("/api/v1/pair", json={"code": auth.code, "device": "P"}).json()["token"]
    assert api.get("/api/v1/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    local = TestClient(api.app_, base_url="http://127.0.0.1:8787", client=("127.0.0.1", 9))
    assert local.get("/api/v1/health").json()["usb"]
    usb = local.post("/api/v1/pair/usb", json={"device": "P"}).json()["token"]
    assert auth.valid(usb) and auth.code == local.get("/api/v1/local").json()["code"]
    assert local.get("/api/v1/scans").status_code == 200  # the dashboard
    stale = {"Authorization": "Bearer old"}
    assert local.get("/api/v1/scans", headers=stale).status_code == 401
    # A web page in the computer's browser must not be able to do the same.
    page = {"Origin": "http://evil.example"}
    assert local.post("/api/v1/pair/usb", json={}, headers=page).status_code == 403
    own = {"Origin": "http://127.0.0.1:8787"}  # the dashboard itself may
    assert local.post("/api/v1/scans/none/retry", headers=own).status_code == 404
    rebound = {"Host": "evil.example:8787"}
    assert local.get("/api/v1/local", headers=rebound).status_code == 403


def test_restart_requeues_an_interrupted_scan(tmp_path):
    job = tmp_path / "job.py"
    job.write_text(FAKE_JOB)
    home = tmp_path / "home"
    d = home / "scans" / "scan_9"
    d.mkdir(parents=True)
    (d / "upload.zip").write_bytes(_zip_bytes(tmp_path, a_txt="x"))
    doc = {"id": "scan_9", "name": "", "state": "processing", "created": "1", "updated": "1",
           "sha256": "", "size": 1, "device": "", "error": None}  # fmt: skip
    (d / "scan.json").write_text(json.dumps(doc))
    store = Store(home, job_cmd=[sys.executable, str(job)])
    assert store.get("scan_9")["state"] == "queued"
    store.start()
    for _ in range(200):
        if store.get("scan_9")["state"] == "done":
            break
        time.sleep(0.05)
    assert store.get("scan_9")["state"] == "done"
    store.stop()
    with pytest.raises(StoreError):
        store.scan_dir("../x")


def test_discovery_answers_only_the_question():
    r = Responder("Test PC", 8787, port=0, host="127.0.0.1")
    r.start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.3)
            s.sendto(b"hello", ("127.0.0.1", r.port))
            with pytest.raises(TimeoutError):
                s.recvfrom(512)
            s.settimeout(3)
            s.sendto(QUESTION, ("127.0.0.1", r.port))
            answer = json.loads(s.recvfrom(512)[0])
        assert answer == {"service": "roomscan", "name": "Test PC", "port": 8787}
    finally:
        r.stop()


def test_real_job_reports_a_friendly_error_for_a_short_scan(tmp_path):
    """The real job process, not the fake one: a 6-photo scan ends with the user-facing reason."""
    from server.job import main

    d = tmp_path / "scan"
    d.mkdir()
    _zip(_bundle(tmp_path, n=6), d / "upload.zip")
    assert main([str(d)]) == 2
    doc = json.loads((d / "progress.json").read_text())
    assert doc["stage"] == "failed" and "6 usable photos" in doc["error"]


@pytest.mark.light
def test_job_env_caps_cpu_threads_and_keeps_utf8_logs(monkeypatch):
    from server import job, store

    env = store.job_env({"PATH": "x", "OMP_NUM_THREADS": "64"})
    n = str(store.JOB_THREADS)
    assert env["PATH"] == "x" and env["PYTHONUTF8"] == "1"
    assert all(env[k] == n for k in store.THREAD_ENV)  # the owner's own setting is capped too
    assert 2 <= store.JOB_THREADS <= max(2, (os.cpu_count() or 4) // 2)
    monkeypatch.setenv("ROOMSCAN_JOB_THREADS", n)
    assert job._threads() == int(n)
    monkeypatch.setenv("ROOMSCAN_JOB_THREADS", "lots")
    assert job._threads() == -1  # unreadable: COLMAP's own default


# --- scan video (CaptureKit ADR 0040) ------------------------------------------------------------
def _walk(n: int) -> list[np.ndarray]:
    """A slow walk: 2.5 cm and 1 deg per video frame."""
    out = []
    for k in range(n):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(np.array([0.0, np.radians(k), 0.0]))[0] @ np.diag([1.0, -1, -1])
        T[:3, 3] = [0.025 * k, 1.4, 0.0]
        out.append(T)
    return out


def codes_of(issues, level: str) -> set[str]:
    return {i.code for i in issues if i.level == level}


def _video_bundle(tmp_path: Path, n_video: int = 120, name: str = "v") -> Path:
    return _bundle(tmp_path, n=20, name=name, video=(_images(n_video), _walk(n_video)))


def test_video_frames_replace_photos_and_carry_their_own_pose(tmp_path):
    b = capturekit.load(_video_bundle(tmp_path))
    assert b.source == "video"
    assert len(b.keyframes) > 20  # more than the photos
    walk = _walk(120)
    times = json.loads((b.root / "video/frames.json").read_text())["t_ns"]
    for k in b.keyframes:
        assert (b.root / k.file).is_file() and k.file.startswith("video_frames/")
        np.testing.assert_allclose(k.T_world_camera, walk[times.index(k.t_ns)], atol=1e-6)
    steps = [
        np.linalg.norm(
            b.keyframes[i + 1].T_world_camera[:3, 3] - b.keyframes[i].T_world_camera[:3, 3]
        )
        for i in range(len(b.keyframes) - 1)
    ]
    assert min(steps) >= video.MIN_MOVE_M - 1e-9  # picked by motion, not every frame
    with Image.open(b.root / b.keyframes[0].file) as im:
        assert im.size == (128, 96)  # same size as the photos and the intrinsics


def test_video_scan_converts_without_claiming_blurred_faces(tmp_path):
    b = capturekit.load(_video_bundle(tmp_path))
    sb = convert(b, tmp_path / "sb")
    man = json.loads((sb / "manifest.json").read_text())
    assert len(man["frames"]) == len(b.keyframes)
    assert man["consent"]["faces_blurred"] is False
    assert not codes_of(validate_bundle(sb, check_checksums=False)[0], "error")


def test_standing_still_video_falls_back_to_photos(tmp_path):
    still = [_walk(1)[0]] * 60
    d = _bundle(tmp_path, n=20, name="s", video=(_images(60), still))
    b = capturekit.load(d)
    assert b.source == "photos" and len(b.keyframes) == 20
    assert any("photos used" in s for s in b.skipped)


def test_broken_video_falls_back_to_photos(tmp_path):
    d = _video_bundle(tmp_path, name="x")
    (d / "video/video.mp4").write_bytes(b"not a video")
    b = capturekit.load(d, verify=False)
    assert b.source == "photos" and len(b.keyframes) == 20
    assert any("video" in s for s in b.skipped)


def test_video_frame_selection_takes_the_sharpest_nearby_frame():
    from server.video import VideoFrame, select

    walk = _walk(30)
    sharp = [1.0] * 30
    sharp[4] = 9.0  # inside the first window after the start
    frames = [VideoFrame(i, i * 66_666_667, walk[i], sharp[i]) for i in range(30)]
    picked = select(frames)
    assert picked[0].index == 4
    assert len(select(frames, max_frames=3)) == 3
