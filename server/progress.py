"""Live progress of one job, written atomically to progress.json for the server, the app and
the dashboard:

  {"stage": key, "label": text, "progress": 0..1, "error"?: text,
   "stages": [{"key", "label", "state": pending|running|done|failed|skipped,
               "started"?, "ended"?, "seconds"?, "detail"?, "metrics": {...}}]}

`stage`, `label` and `progress` are what older apps read; `stages` is the dashboard's timeline."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger("roomscan.progress")


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    end: float  # overall fraction done when the stage ends


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Progress:
    """Pipeline timeline. `start`/`finish` mark a stage, `metric` adds measured values to the
    running one and `within` reports how far it is (0..1)."""

    def __init__(self, path: Path, plan: list[Stage] | None = None):
        self.path, self.done = path, 0.0
        self._plan = list(plan or [])
        self._stages = [
            {"key": s.key, "label": s.label, "state": "pending", "metrics": {}} for s in self._plan
        ]
        self._current: Stage | None = None
        self._t0 = 0.0
        self._last_write = 0.0

    # --- writing ---------------------------------------------------------------------------
    def write(self, **doc) -> None:
        doc.setdefault("stages", self._stages)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        for attempt in range(5):  # Windows: a reader may hold the file for a moment
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.02 * (attempt + 1))

    def _emit(self) -> None:
        s = self._current
        self.write(
            stage=s.key if s else "starting",
            label=s.label if s else "Starting",
            progress=round(self.done, 3),
        )

    def _entry(self, key: str) -> dict:
        for e in self._stages:
            if e["key"] == key:
                return e
        e = {"key": key, "label": key, "state": "pending", "metrics": {}}
        self._stages.append(e)
        return e

    # --- stages ----------------------------------------------------------------------------
    def start(self, stage: Stage) -> None:
        log.info("stage %s", stage.key)
        self._current, self._t0 = stage, time.perf_counter()
        e = self._entry(stage.key)
        e.update(state="running", started=_now(), label=stage.label)
        self._emit()

    def _start_fraction(self) -> float:
        i = next((k for k, s in enumerate(self._plan) if s is self._current), -1)
        return self._plan[i - 1].end if i > 0 else 0.0

    def within(self, fraction: float, detail: str | None = None) -> None:
        """Progress inside the running stage; written at most 4 times a second."""
        s = self._current
        if s is None:
            return
        a = self._start_fraction()
        self.done = max(self.done, a + (s.end - a) * min(max(fraction, 0.0), 1.0))
        if detail is not None:
            self._entry(s.key)["detail"] = detail
        now = time.monotonic()
        if now - self._last_write >= 0.25 or fraction >= 1.0:
            self._last_write = now
            self._emit()

    def metric(self, **values) -> None:
        if self._current is not None:
            self._entry(self._current.key)["metrics"].update(values)
            self._emit()

    def finish(self, stage: Stage, state: str = "done") -> None:
        e = self._entry(stage.key)
        e.update(state=state, ended=_now(), seconds=round(time.perf_counter() - self._t0, 2))
        e.pop("detail", None)
        self.done = stage.end
        self._emit()
        self._current = None

    def fail(self, error: str) -> None:
        if self._current is not None:
            e = self._entry(self._current.key)
            e.update(state="failed", ended=_now(), seconds=round(time.perf_counter() - self._t0, 2))
        for e in self._stages:
            if e["state"] == "pending":
                e["state"] = "skipped"
        self.write(stage="failed", error=error, progress=round(self.done, 3))

    def complete(self) -> None:
        self.write(stage="done", label="Done", progress=1.0)


__all__ = ["Progress", "Stage"]
