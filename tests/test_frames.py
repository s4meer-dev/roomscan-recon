"""Frame sets from phone videos (docs/FRAMES.md): selection, validation, the job's guards, progress,
the dashboard API, and one measured end-to-end run on a real phone video (heavy)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server import frame_select as fs
from server import frameset
from server.app import create_app
from server.frames_job import jump_outliers
from server.progress import Progress, Stage
from server.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_to_frames import make_frame_set, zip_frame_set  # noqa: E402


# --- selection (mirrors CaptureKit FrameSelectorTest) --------------------------------------
def _scene(w: int, h: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.random((h // 8 + 2, w // 8 + 2)).astype(np.float32)
    return cv2.resize(coarse, (w + 16, h + 16), interpolation=cv2.INTER_LINEAR)[:h, :w]


def _pan(n: int, px: float, blurry: frozenset[int] = frozenset()) -> list[fs.Candidate]:
    s = _scene(int(n * px) + 130, 72)
    return [
        fs.Candidate(
            i,
            int(i * 1000 / fs.CANDIDATE_FPS),
            5.0 if i in blurry else 100.0 + i % 7,
            np.ascontiguousarray(s[:, int(i * px) : int(i * px) + 128]),
        )
        for i in range(n)
    ]


@pytest.mark.light
def test_motion_measures_a_known_shift():
    s = _scene(300, 72)
    a = np.ascontiguousarray(s[:, :128])
    assert fs.motion(a, a) == (1.0, 0.0)
    overlap, res = fs.motion(a, np.ascontiguousarray(s[:, 20:148]))
    assert abs(overlap - (1 - 20 / 128)) < 0.02 and res < 0.02


@pytest.mark.light
def test_a_steady_pan_keeps_neighbouring_picks_overlapping():
    c = _pan(360, 4.0)
    sel = fs.select(c)
    assert fs.MIN_FRAMES <= len(sel.picked) <= fs.MAX_FRAMES
    for a, b in zip(sel.picked, sel.picked[1:], strict=False):
        assert (b - a) * 4.0 <= (1 - sel.overlap) * 128 + 3 * 4.0 + 1
        assert c[b].t_ms - c[a].t_ms >= fs.MIN_GAP_MS


@pytest.mark.light
def test_blurry_frames_are_avoided_and_counts_are_bounded():
    blurry = frozenset(i for i in range(360) if i % 3 == 1)
    sel = fs.select(_pan(360, 4.0, blurry))
    assert sel.blurry == len(blurry) and not set(sel.picked) & blurry
    assert len(fs.select(_pan(120, 0.0)).picked) == fs.MIN_FRAMES  # still: filled up
    assert fs.MIN_FRAMES <= len(fs.select(_pan(720, 30.0)).picked) <= fs.MAX_FRAMES  # fast: capped
    assert len(fs.candidate_times_ms(10_000)) == 60
    assert len(fs.candidate_times_ms(30 * 60_000)) == fs.MAX_CANDIDATES


# --- frame set validation ------------------------------------------------------------------
def _frame_set(root: Path, n: int = 24, w: int = 160, h: int = 120) -> dict:
    (root / "frames").mkdir(parents=True)
    frames = []
    for i in range(n):
        img = (np.random.default_rng(i).random((h, w, 3)) * 255).astype(np.uint8)
        rel = f"frames/{i:06d}.jpg"
        cv2.imwrite(str(root / rel), img)
        frames.append(
            {
                "file": rel,
                "t_ms": i * 500,
                "sharpness": 10.0,
                "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest(),
            }
        )
    doc = {
        "format": "roomscan.frames",
        "version": 1,
        "id": "vid_1",
        "name": "Chair",
        "width": w,
        "height": h,
        "frames": frames,
        "camera": {"focal_px": 150.0},
    }
    (root / "frames.json").write_text(json.dumps(doc))
    return doc


@pytest.mark.light
def test_a_good_frame_set_loads(tmp_path):
    _frame_set(tmp_path)
    f = frameset.load(tmp_path)
    assert (f.id, f.width, f.height, len(f.files), f.focal_px) == ("vid_1", 160, 120, 24, 150.0)
    assert f.t_ms[:3] == (0, 500, 1000)


@pytest.mark.light
@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda d: d.update(format="x"), "not a frame set"),
        (lambda d: d.update(version=2), "not supported"),
        (lambda d: d.update(id="../x"), "invalid id"),
        (lambda d: d.update(frames=d["frames"][:5]), "a model needs"),
        (lambda d: d["frames"][3].update(file="../frames.json"), "may not"),
        (lambda d: d["frames"][3].update(file="frames/nope.jpg"), "missing"),
        (lambda d: d["frames"][3].update(sha256="0" * 64), "damaged"),
        (lambda d: d["frames"][4].update(t_ms=0), "not in order"),
        (lambda d: d.update(width=200), "is not a 200x120 JPEG"),
    ],
)
def test_bad_frame_sets_are_refused_with_a_reason(tmp_path, change, says):
    doc = _frame_set(tmp_path)
    change(doc)
    (tmp_path / "frames.json").write_text(json.dumps(doc))
    with pytest.raises(frameset.FramesError, match=says):
        frameset.load(tmp_path)


@pytest.mark.light
def test_an_absurd_focal_hint_is_ignored(tmp_path):
    doc = _frame_set(tmp_path)
    doc["camera"]["focal_px"] = 5.0
    (tmp_path / "frames.json").write_text(json.dumps(doc))
    assert frameset.load(tmp_path).focal_px is None


# --- job guards ----------------------------------------------------------------------------
@pytest.mark.light
def test_cameras_that_jump_off_the_video_path_are_found():
    t = np.linspace(0, 2 * np.pi, 60)
    path = np.c_[np.cos(t), np.sin(t), 0.02 * t] * 2.0  # a walk around something, 2 m radius
    assert jump_outliers(path, depth=2.0) == []
    bad = path.copy()
    bad[20] += [3.0, 0, 0]
    bad[41] += [0, 0, -4.0]
    assert jump_outliers(bad, depth=2.0) == [20, 41]
    still = np.random.default_rng(0).normal(0, 0.003, (40, 3))  # standing still, hand shake
    assert jump_outliers(still, depth=2.0) == []


@pytest.mark.light
def test_progress_reports_stages_and_failures(tmp_path):
    a, b = Stage("a", "First", 0.4), Stage("b", "Second", 1.0)
    p = Progress(tmp_path / "progress.json", [a, b])
    p.start(a)
    p.metric(frames=12)
    p.within(0.5, "half")
    doc = json.loads((tmp_path / "progress.json").read_text())
    assert doc["progress"] == 0.2 and doc["stages"][0]["state"] == "running"
    assert doc["stages"][0]["detail"] == "half" and doc["stages"][0]["metrics"] == {"frames": 12}
    p.finish(a)
    p.start(b)
    p.fail("Too dark.")
    doc = json.loads((tmp_path / "progress.json").read_text())
    assert doc["stage"] == "failed" and doc["error"] == "Too dark." and doc["progress"] == 0.4
    assert [s["state"] for s in doc["stages"]] == ["done", "failed"]
    assert doc["stages"][0]["seconds"] >= 0


# --- API: a frame set through tus, then what the dashboard reads -------------------------
FAKE_JOB = """
import json, sys, zipfile
from pathlib import Path
d = Path(sys.argv[1])
zipfile.ZipFile(d / "upload.zip").extractall(d / "frames")
(d / "job.log").write_bytes(b"line one\\nline two\\n")
(d / "progress.json").write_text(json.dumps({"stage": "done", "progress": 1.0, "stages": [
    {"key": "sparse", "label": "Solving", "state": "done", "seconds": 1.5,
     "metrics": {"registered": 24}}]}))
(d / "out").mkdir(exist_ok=True)
(d / "out" / "cloud.bin").write_bytes(b"RSPC")
(d / "out" / "summary.json").write_text(json.dumps({"kind": "video", "metric": False}))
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
        yield c


def _upload(c, data: bytes, sid: str, **extra: str) -> int:
    fields = {"bundle_id": sid, "sha256": hashlib.sha256(data).hexdigest(), "name": "Chair"} | extra
    meta = ",".join(f"{k} {base64.b64encode(v.encode()).decode()}" for k, v in fields.items())
    headers = {"Tus-Resumable": "1.0.0", "Upload-Length": str(len(data)), "Upload-Metadata": meta}
    created = c.post("/files", headers=headers)
    if created.status_code != 201:
        return created.status_code
    r = c.patch(
        created.headers["Location"],
        content=data,
        headers={"Upload-Offset": "0", "Content-Type": "application/offset+octet-stream"},
    )
    assert r.status_code == 204
    return r.status_code


@pytest.mark.light
def test_a_frame_set_upload_becomes_a_video_job_the_dashboard_can_follow(api, tmp_path):
    _frame_set(tmp_path / "set")
    _upload(api, zip_frame_set(tmp_path / "set", tmp_path / "set.zip").read_bytes(), "vid_1")
    for _ in range(200):
        doc = api.get("/api/v1/scans/vid_1").json()
        if doc["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert doc["state"] == "done" and doc["kind"] == "video"
    assert doc["stages"][0]["metrics"]["registered"] == 24
    assert len(api.get("/api/v1/scans/vid_1/frames").json()["frames"]) == 24
    r = api.get("/api/v1/scans/vid_1/frames/3?size=160")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) <= 160
    assert api.get("/api/v1/scans/vid_1/frames/99").status_code == 404
    assert api.get("/api/v1/scans/vid_1/frames/1?size=123").status_code == 400
    log = api.get("/api/v1/scans/vid_1/log?offset=0").json()
    assert log["text"] == "line one\nline two\n" and log["offset"] == log["size"]
    assert api.get(f"/api/v1/scans/vid_1/log?offset={log['offset']}").json()["text"] == ""
    again = api.get("/api/v1/scans/vid_1/log?offset=999999").json()  # job.log restarted
    assert again["reset"] and again["text"] == log["text"]
    for path in ("/api/v1/system", "/static/app.js", "/api/v1/local"):  # this computer only
        assert api.get(path).status_code == 403
    # a picture nothing verified, too large to decode safely: refused before decoding
    big = next(
        (Path(api.app.state.store.scan_dir("vid_1")) / "frames" / "frames").glob("000005.jpg")
    )
    cv2.imwrite(str(big), np.zeros((50, 9000, 3), np.uint8))
    assert api.get("/api/v1/scans/vid_1/frames/5?size=160").status_code == 422


@pytest.mark.light
def test_the_original_video_rides_along_and_can_be_played_and_downloaded(api, tmp_path):
    assert _upload(api, b"not a job yet", "vid_9", kind="source_video") == 422
    _frame_set(tmp_path / "set")
    _upload(api, zip_frame_set(tmp_path / "set", tmp_path / "set.zip").read_bytes(), "vid_1")
    video = bytes(range(256)) * 400  # stands in for an mp4
    assert _upload(api, video, "vid_1", kind="source_video") == 204
    for _ in range(200):
        doc = api.get("/api/v1/scans/vid_1").json()
        if doc["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert doc["state"] == "done" and doc["video_size"] == len(video) and doc["input_size"] > 0
    r = api.get("/api/v1/scans/vid_1/video")
    assert r.status_code == 200 and r.content == video and r.headers["content-type"] == "video/mp4"
    part = api.get("/api/v1/scans/vid_1/video", headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.content == video[100:200]  # the player can seek
    z = api.get("/api/v1/scans/vid_1/input")
    assert z.status_code == 200 and z.content[:2] == b"PK"
    assert "vid_1_frames.zip" in z.headers["content-disposition"]
    assert _upload(api, video, "vid_1", kind="something_else") == 400


@pytest.mark.light
def test_tokenless_access_only_on_the_dashboard_port(tmp_path):
    """A phone on adb reverse also comes from loopback, but only on the phone port."""

    def app(home: str):
        return create_app(tmp_path / home, name="Test PC", port=8787, dashboard_port=8789)

    loop = ("127.0.0.1", 5)
    with TestClient(app("a"), base_url="http://localhost:8787", client=loop) as phone:
        r = phone.get("/", follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "http://localhost:8789/"
        assert phone.get("/api/v1/local").status_code == 403
        assert phone.get("/api/v1/system").status_code == 403
        assert phone.get("/api/v1/scans").status_code == 401
        assert phone.delete("/api/v1/scans/x").status_code == 401
        assert phone.post("/api/v1/scans/x/retry").status_code == 401
        assert phone.post("/api/v1/pair/usb", json={"device": "USB phone"}).status_code == 200
    with TestClient(app("b"), base_url="http://localhost:8789", client=loop) as dash:
        assert dash.get("/").status_code == 200
        assert "code" in dash.get("/api/v1/local").json()
        assert dash.get("/api/v1/scans").status_code == 200
        assert dash.delete("/api/v1/scans/x").status_code == 404


@pytest.mark.light
def test_the_dashboard_serves_only_its_own_files_on_this_computer(tmp_path):
    app = create_app(tmp_path / "home", name="Test PC")
    with TestClient(app, base_url="http://localhost:8787", client=("127.0.0.1", 5)) as c:
        page = c.get("/")
        assert page.status_code == 200
        assert "script-src 'self'" in page.headers["content-security-policy"]
        for name in ("app.js", "viewer.js", "app.css", "icon.svg"):
            assert c.get(f"/static/{name}").status_code == 200
        assert c.get("/static/..%2Fapp.py").status_code == 404
        assert c.get("/static/index.html").status_code == 404
        snap = c.get("/api/v1/system").json()
        assert 0 <= snap["cpu_pct"] <= 100 and snap["mem_total_gb"] > 0 and snap["queued"] == 0
        local = c.get("/api/v1/local").json()
        assert local["address"].endswith(":8787") and "code" in local


# --- real video, end to end (measured) -----------------------------------------------------
REAL = (
    Path(os.environ.get("ROOMSCAN_HOME") or Path.home() / "roomscan" / "data")
    / "scans"
    / "scan_20261202_152355"
)
ARCORE_FX = 470.32  # this phone's own calibration (bundle/camera.json)


@pytest.mark.heavy
@pytest.mark.skipif(
    not (REAL / "bundle" / "video" / "video.mp4").exists(), reason="needs the 2026-12-02 phone scan"
)
def test_a_real_phone_video_becomes_a_model(tmp_path):
    """The scan video as if it were any gallery video: frames picked like the phone, no poses."""
    from server import frames_job

    doc = make_frame_set(
        REAL / "bundle" / "video" / "video.mp4", tmp_path / "set", "Desk", rotate=90
    )
    assert 40 <= doc["selection"]["picked"] <= 120
    scan = tmp_path / "scan"
    scan.mkdir()
    zip_frame_set(tmp_path / "set", scan / "upload.zip")
    summary = frames_job.run(scan, Progress(scan / "progress.json", frames_job.PLAN))
    stages = {s["key"]: s for s in json.loads((scan / "progress.json").read_text())["stages"]}
    sp = stages["sparse"]["metrics"]
    assert sp["registered"] >= 0.9 * doc["selection"]["picked"]
    assert abs(sp["focal_px"] - ARCORE_FX) / ARCORE_FX < 0.03  # self-calibration vs the phone
    assert sp["reprojection_px"] < 1.5
    assert summary["dense"] and summary["points"] >= 50_000 and summary["triangles"] > 10_000
    for f in ("cloud.bin", "mesh.bin", "room.glb", "model.ply", "cameras.json", "preview.png"):
        assert (scan / "out" / f).stat().st_size > 0, f
    out = Path("runs/test_results")
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames_real_video.json").write_text(
        json.dumps({"selection": doc["selection"], "stages": stages, "summary": summary}, indent=1)
    )
