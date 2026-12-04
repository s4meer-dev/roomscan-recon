"""Pairing: the computer shows a 6-digit code, the phone types it once and gets a token.

Only token hashes are stored. Wrong codes are limited per client, and the code changes after it
was used and every 15 minutes."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from server.store import read_json, write_json

MAX_TRIES_PER_MINUTE = 5
CODE_LIFETIME_S = 15 * 60
MAX_DEVICES = 50


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _new_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


class TooManyTries(RuntimeError):
    """The client has to wait before trying another code."""


class Auth:
    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        doc = read_json(path) or {}
        self._devices: list[dict] = list(doc.get("devices", []))
        # Public and random: the app checks it, so another computer with the same name is not us.
        self.server_id: str = doc.get("server_id") or secrets.token_hex(8)
        if "server_id" not in doc:
            write_json(path, {"server_id": self.server_id, "devices": self._devices})
        self._code = _new_code()
        self._code_at = time.monotonic()
        self._tries: dict[str, deque[float]] = {}
        self._seen: dict[str, tuple[float, str]] = {}  # token hash -> (monotonic, "usb"|"wifi")

    @property
    def code(self) -> str:
        with self._lock:
            self._rotate_if_old()
            return self._code

    def devices(self) -> list[dict]:
        """Paired phones; `seen_s_ago` and `via` once the phone has called since the start."""
        now = time.monotonic()
        with self._lock:
            out = []
            for d in self._devices:
                seen = self._seen.get(d["token"])
                out.append(
                    {
                        "name": d["name"],
                        "paired": d["paired"],
                        "seen_s_ago": round(now - seen[0], 1) if seen else None,
                        "via": seen[1] if seen else None,
                    }
                )
            return out

    def pair(self, code: str, device: str, client: str) -> str | None:
        """A new token, or None for a wrong code."""
        with self._lock:
            self._check_rate(client)
            self._rotate_if_old()
            if not hmac.compare_digest(code.encode(), self._code.encode()):
                return None
            return self._issue(device)

    def issue_local(self, device: str) -> str:
        """Token for a client on this computer (USB cable): no code needed."""
        with self._lock:
            return self._issue(device)

    def valid(self, token: str, via: str | None = None) -> bool:
        """Whether the token belongs to a paired phone; `via` records how it is connected."""
        h = _hash(token)
        with self._lock:
            ok = any(hmac.compare_digest(d["token"], h) for d in self._devices)
            if ok and via:
                self._seen[h] = (time.monotonic(), via)
            return ok

    def _issue(self, device: str) -> str:
        token = secrets.token_urlsafe(32)
        entry = {
            "name": device[:80] or "Phone",
            "token": _hash(token),
            "paired": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._devices = [*self._devices, entry][-MAX_DEVICES:]
        write_json(self._path, {"server_id": self.server_id, "devices": self._devices})
        self._new_code()
        return token

    def _new_code(self) -> None:
        self._code, self._code_at = _new_code(), time.monotonic()

    def _rotate_if_old(self) -> None:
        """By time, not by wrong guesses: a stranger must not be able to keep changing the code."""
        if time.monotonic() - self._code_at > CODE_LIFETIME_S:
            self._new_code()

    def _check_rate(self, client: str) -> None:
        now = time.monotonic()
        tries = self._tries.setdefault(client, deque())
        while tries and now - tries[0] > 60:
            tries.popleft()
        if len(tries) >= MAX_TRIES_PER_MINUTE:
            raise TooManyTries
        tries.append(now)


__all__ = ["Auth", "TooManyTries"]
