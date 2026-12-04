"""HTTP application. Contract: docs/SERVER.md (the phone app is the other side of it); the
dashboard (web/, this computer only) uses the same API plus /api/v1/local and /api/v1/system."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import platform
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from server import API_VERSION, __version__, system
from server.auth import Auth, TooManyTries
from server.discovery import lan_ip
from server.store import PRODUCTS, Store, StoreError

log = logging.getLogger("roomscan.app")

TUS = "1.0.0"
MAX_UPLOAD = 4 << 30
LOOPBACK = {"127.0.0.1", "::1"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
TUS_HEADERS = {"Tus-Resumable": TUS, "Cache-Control": "no-store"}
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)
WEB = Path(__file__).parent / "web"
STATIC = {
    "app.js": "text/javascript",
    "viewer.js": "text/javascript",
    "app.css": "text/css",
    "icon.svg": "image/svg+xml",
}


class PairRequest(BaseModel):
    code: str = Field(pattern=r"^\d{6}$")
    device: str = Field("", max_length=80)


class UsbPairRequest(BaseModel):
    device: str = Field("", max_length=80)


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - informational only
        return None


def _is_local(request: Request) -> bool:
    """A direct client on this computer (including a phone over `adb reverse`) or our own
    dashboard. Checking Host and Origin keeps other web pages (CSRF, DNS rebinding) out."""
    host = request.headers.get("host") or ""
    client = request.client.host if request.client else ""
    origin = request.headers.get("origin")
    return (
        client in LOOPBACK
        and host.rsplit(":", 1)[0] in LOCAL_HOSTS
        and (origin is None or origin == f"http://{host}")
    )


def _metadata(header: str) -> dict[str, str]:
    out = {}
    for part in filter(None, (p.strip() for p in header.split(","))):
        key, _, value = part.partition(" ")
        try:
            out[key] = base64.b64decode(value, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as e:
            raise StoreError(400, "bad Upload-Metadata") from e
    return out


class Receivers:
    """At most one connection writes an upload. The newest wins: after a Wi-Fi drop the old one
    can look alive for minutes, and the phone must be able to continue at once."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task] = {}

    async def stop(self, uid: str) -> None:
        task = self._tasks.get(uid)
        if task is not None:
            task.cancel()
            await asyncio.wait([task])

    async def run(self, uid: str, work) -> int:
        await self.stop(uid)
        task = asyncio.ensure_future(work)
        self._tasks[uid] = task
        try:
            return await task
        finally:
            if self._tasks.get(uid) is task:
                del self._tasks[uid]


async def _receive(store: Store, uid: str, request: Request, offset: int, length: int) -> int:
    """Append the request body; returns the new offset. Whatever arrived stays on disk."""
    if store.upload_state(uid)[0] != offset:
        raise StoreError(409, "offset mismatch")
    with store.upload_path(uid).open("ab") as f:
        async for chunk in request.stream():
            if offset + len(chunk) > length:
                raise StoreError(413, "more bytes than declared")
            f.write(chunk)  # small appends to the OS cache: not worth a thread hop per chunk
            offset += len(chunk)
    return offset


def create_app(
    home: Path,
    *,
    name: str | None = None,
    store: Store | None = None,
    port: int = 8787,
    dashboard_port: int | None = None,
) -> FastAPI:
    """`dashboard_port`: the loopback-only port of the dashboard. Tokenless access (the dashboard)
    is allowed only there, because a phone on `adb reverse` also arrives from loopback, on `port`.
    None (tests, single-port use) accepts any port."""
    store = store or Store(home)
    receivers = Receivers()
    auth = Auth(home / "devices.json")
    info = {
        "service": "roomscan",
        "id": auth.server_id,
        "api": API_VERSION,
        "version": __version__,
        "name": name or platform.node() or "This computer",
        "gpu": _gpu_name(),
    }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.start()
        yield
        await run_in_threadpool(store.stop)

    app = FastAPI(
        title="Room Scan",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.auth, app.state.store = auth, store

    @app.exception_handler(StoreError)
    async def _store_error(_: Request, e: StoreError):
        return JSONResponse({"error": str(e)}, status_code=e.status)

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, e: HTTPException):
        return JSONResponse({"error": e.detail}, status_code=e.status_code, headers=e.headers)

    def require_token(request: Request) -> None:
        scheme, _, token = (request.headers.get("authorization") or "").partition(" ")
        client = request.client.host if request.client else ""
        via = "usb" if client in LOOPBACK else "wifi"  # adb reverse arrives on loopback
        if scheme.lower() != "bearer" or not auth.valid(token.strip(), via):
            raise HTTPException(401, "Pair this phone with the computer first.")

    def is_dashboard(request: Request) -> bool:
        server = request.scope.get("server") or (None, None)
        return _is_local(request) and dashboard_port in (None, server[1])

    def require_token_or_local(request: Request) -> None:
        # A client that presents a token is the phone (maybe over USB): its token must be right.
        if "authorization" in request.headers or not is_dashboard(request):
            require_token(request)

    private = [Depends(require_token)]
    viewable = [Depends(require_token_or_local)]

    # --- info and pairing --------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health(request: Request):
        return info | {"usb": _is_local(request)}

    @app.post("/api/v1/pair")
    def pair(body: PairRequest, request: Request):
        client = request.client.host if request.client else "?"
        try:
            token = auth.pair(body.code, body.device, client)
        except TooManyTries:
            raise HTTPException(429, "Too many tries. Wait a minute and try again.") from None
        if token is None:
            raise HTTPException(403, "That code is not right. Check it on the computer.")
        log.info("paired %r", body.device)
        return {"token": token, "name": info["name"]}

    @app.post("/api/v1/pair/usb")
    def pair_usb(body: UsbPairRequest, request: Request):
        if not _is_local(request):
            raise HTTPException(403, "Only over a USB cable.")
        log.info("paired %r over USB", body.device)
        return {"token": auth.issue_local(body.device), "name": info["name"]}

    @app.get("/api/v1/me", dependencies=private)
    def me():
        return {"ok": True, "name": info["name"]}

    # --- scans -------------------------------------------------------------------------------
    @app.get("/api/v1/scans", dependencies=viewable)
    def scans():
        return {"scans": store.list()}

    @app.get("/api/v1/scans/{sid}", dependencies=viewable)
    def scan(sid: str):
        return store.get(sid)

    @app.post("/api/v1/scans/{sid}/retry", dependencies=viewable)
    def retry(sid: str):
        return store.retry(sid)

    @app.delete("/api/v1/scans/{sid}", dependencies=viewable)
    def delete(sid: str):
        store.delete(sid)
        return {"ok": True}

    @app.get("/api/v1/scans/{sid}/files/{name}", dependencies=viewable)
    def product(sid: str, name: str):
        return FileResponse(store.product(sid, name), media_type=PRODUCTS[name], filename=name)

    @app.get("/api/v1/scans/{sid}/video", dependencies=viewable)
    def source_video(sid: str):
        """The original video (seekable: the dashboard plays it)."""
        return FileResponse(
            store.attachment(sid, "video"), media_type="video/mp4", filename=f"{sid}.mp4"
        )

    @app.get("/api/v1/scans/{sid}/input", dependencies=viewable)
    def source_input(sid: str):
        """Exactly what the phone sent: the frame set or scan, as one zip."""
        doc = store.get(sid)
        name = f"{sid}_{'frames' if doc['kind'] == 'video' else 'scan'}.zip"
        return FileResponse(
            store.attachment(sid, "input"), media_type="application/zip", filename=name
        )

    @app.get("/api/v1/scans/{sid}/frames", dependencies=viewable)
    def frames(sid: str):
        return {"frames": store.frames(sid)}

    @app.get("/api/v1/scans/{sid}/frames/{index}", dependencies=viewable)
    def frame(sid: str, index: int, size: int = Query(360)):
        path = store.thumbnail(sid, index, size)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/v1/scans/{sid}/log", dependencies=viewable)
    def job_log(sid: str, offset: int = Query(-16384)):
        return store.log_text(sid, offset)

    # --- tus 1.0.0 (creation + core): one zip per scan ----------------------------------------
    @app.options("/files")
    def tus_options():
        return Response(
            status_code=204,
            headers=TUS_HEADERS
            | {"Tus-Version": TUS, "Tus-Extension": "creation", "Tus-Max-Size": str(MAX_UPLOAD)},
        )

    @app.post("/files", dependencies=private)
    def tus_create(request: Request):
        try:
            length = int(request.headers.get("upload-length", ""))
        except ValueError:
            raise StoreError(400, "Upload-Length is required") from None
        if not 0 < length <= MAX_UPLOAD:
            raise StoreError(413, "the scan is too large")
        uid = store.create_upload(length, _metadata(request.headers.get("upload-metadata", "")))
        return Response(status_code=201, headers=TUS_HEADERS | {"Location": f"/files/{uid}"})

    @app.head("/files/{uid}", dependencies=private)
    async def tus_head(uid: str):
        await receivers.stop(uid)  # the phone asks where to continue: an older connection is dead
        offset, length = store.upload_state(uid)
        return Response(
            headers=TUS_HEADERS | {"Upload-Offset": str(offset), "Upload-Length": str(length)}
        )

    @app.post("/files/{uid}", dependencies=private)
    async def tus_post(uid: str, request: Request):
        """PATCH for clients whose HTTP stack cannot send it (tus X-HTTP-Method-Override)."""
        if request.headers.get("x-http-method-override", "").upper() != "PATCH":
            raise StoreError(405, "method not allowed")
        return await tus_patch(uid, request)

    @app.patch("/files/{uid}", dependencies=private)
    async def tus_patch(uid: str, request: Request):
        if request.headers.get("content-type") != "application/offset+octet-stream":
            raise StoreError(415, "wrong content type")
        offset, length = store.upload_state(uid)
        if request.headers.get("upload-offset") != str(offset):
            # A dead connection may still be writing: stop it, so the next HEAD is final.
            await receivers.stop(uid)
            raise StoreError(409, "offset mismatch")
        try:
            offset = await receivers.run(uid, _receive(store, uid, request, offset, length))
        except (ClientDisconnect, asyncio.CancelledError):
            return Response(status_code=408)  # nobody is listening; the bytes so far are kept
        if offset == length:
            await run_in_threadpool(store.complete_upload, uid)
        return Response(status_code=204, headers=TUS_HEADERS | {"Upload-Offset": str(offset)})

    # --- dashboard (this computer only) --------------------------------------------------------
    def local_only(request: Request) -> None:
        if not is_dashboard(request):
            raise HTTPException(403, "Open this page on the computer itself.")

    local_deps = [Depends(local_only)]

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        if _is_local(request) and not is_dashboard(request):  # old bookmark on the phone port
            return RedirectResponse(f"http://localhost:{dashboard_port}/", status_code=307)
        local_only(request)
        return HTMLResponse(
            (WEB / "index.html").read_text(encoding="utf-8"),
            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store"},
        )

    @app.get("/static/{name}", dependencies=local_deps)
    def static(name: str):
        if name not in STATIC:
            raise HTTPException(404, "no such file")
        return FileResponse(
            WEB / name, media_type=STATIC[name], headers={"Cache-Control": "no-cache"}
        )

    @app.get("/api/v1/local", dependencies=local_deps)
    def local():
        return info | {
            "code": auth.code,
            "devices": auth.devices(),
            "address": f"{lan_ip() or 'this-computer'}:{port}",
            "home": str(home),
        }

    @app.get("/api/v1/system", dependencies=local_deps)
    def system_info():
        return system.snapshot(home) | {"queued": store.queue_length()}

    return app


__all__ = ["create_app"]
