"""LAN discovery: the app broadcasts a question on UDP, the server answers with its name and port.
Answers hold nothing private; talking to the server still needs a pairing token."""

from __future__ import annotations

import json
import logging
import socket
import threading

log = logging.getLogger("roomscan.discovery")

QUESTION = b"ROOMSCAN?1"
DEFAULT_PORT = 8788


def lan_ip() -> str | None:
    """This computer's address on the local network (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # only picks the interface
            return s.getsockname()[0]
    except OSError:
        return None


class Responder:
    def __init__(self, name: str, http_port: int, port: int = DEFAULT_PORT, host: str = "0.0.0.0"):
        self._answer = json.dumps({"service": "roomscan", "name": name, "port": http_port}).encode()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(1.0)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="roomscan-discovery", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._sock.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(64)
                if data == QUESTION:
                    self._sock.sendto(self._answer, addr)
            except TimeoutError:
                continue
            except OSError as e:
                if self._stop.is_set():
                    return
                log.debug("discovery: %s", e)  # e.g. Windows reports an ICMP reset from a client


__all__ = ["DEFAULT_PORT", "QUESTION", "Responder", "lan_ip"]
