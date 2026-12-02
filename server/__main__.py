"""Start the server: `python -m server` (or double-click start_server.bat)."""

from __future__ import annotations

import argparse
import logging
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from server.app import create_app
from server.discovery import DEFAULT_PORT, Responder

log = logging.getLogger("roomscan")

HTTP_PORT = 8787
ADB_POLL_S = 10


def default_home() -> Path:
    return Path(os.environ.get("ROOMSCAN_HOME") or Path.home() / "roomscan" / "data")


def _lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # no packet is sent; this only picks the interface
            return s.getsockname()[0]
    except OSError:
        return None


def _find_adb() -> str | None:
    if adb := shutil.which("adb"):
        return adb
    local = os.environ.get("LOCALAPPDATA")
    exe = Path(local or ".") / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    return str(exe) if exe.is_file() else None


def _keep_usb_tunnel(adb: str, port: int) -> None:
    """While a phone is plugged in, let it reach this server at 127.0.0.1 (`adb reverse`)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def call(*args: str) -> str:
        cmd = [adb, *args]
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=15, check=False, creationflags=flags
        ).stdout

    known: set[str] = set()
    while True:
        try:
            lines = call("devices").splitlines()[1:]
            serials = {ln.split()[0] for ln in lines if ln.strip().endswith("device")}
            for s in serials:
                if f"tcp:{port}" not in call("-s", s, "reverse", "--list"):
                    call("-s", s, "reverse", f"tcp:{port}", f"tcp:{port}")
            for s in serials - known:
                log.info("USB phone %s can reach the server over the cable", s)
            known = serials
        except (OSError, subprocess.SubprocessError) as e:
            log.debug("adb: %s", e)
        time.sleep(ADB_POLL_S)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m server", description=__doc__)
    ap.add_argument("--home", type=Path, default=default_home(), help="where scans are kept")
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on")
    ap.add_argument("--port", type=int, default=HTTP_PORT)
    ap.add_argument("--discovery-port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    ap.add_argument("--no-usb", action="store_true", help="do not set up the USB tunnel")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    name = platform.node() or "This computer"
    args.home.mkdir(parents=True, exist_ok=True)
    app = create_app(args.home, name=name)
    try:
        responder = Responder(name, args.port, args.discovery_port)
        responder.start()
    except OSError as e:
        responder = None
        log.warning("automatic discovery is off (%s); type the address in the app instead", e)
    if not args.no_usb and (adb := _find_adb()):
        threading.Thread(target=_keep_usb_tunnel, args=(adb, args.port), daemon=True).start()
    url = f"http://localhost:{args.port}"
    log.info("dashboard  %s", url)
    log.info("phone      %s:%d", _lan_ip() or "<this computer's IP>", args.port)
    log.info("pair code  %s", app.state.auth.code)
    log.info("scans in   %s", args.home)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        if responder:
            responder.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
