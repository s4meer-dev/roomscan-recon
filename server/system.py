"""How busy this computer is, for the dashboard: CPU, memory, disk and (NVIDIA) GPU. Cheap to
call often: the GPU query runs at most every GPU_EVERY_S seconds and never in a request's way
for long (nvidia-smi gets a short timeout)."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import psutil

GPU_EVERY_S = 3.0
GPU_FIELDS = "name,utilization.gpu,memory.used,memory.total,temperature.gpu"

_lock = threading.Lock()
_gpu: tuple[float, dict | None] = (0.0, None)
_started = time.time()
psutil.cpu_percent(interval=None)  # primes the counter: the first real call then means something


def _query_gpu() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [exe, f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
        name, util, used, total, temp = (x.strip() for x in out.splitlines()[0].split(","))
        return {
            "name": name,
            "util_pct": float(util),
            "mem_used_mb": float(used),
            "mem_total_mb": float(total),
            "temp_c": float(temp),
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu() -> dict | None:
    global _gpu
    with _lock:
        at, value = _gpu
        if time.monotonic() - at < GPU_EVERY_S:
            return value
    value = _query_gpu()
    with _lock:
        _gpu = (time.monotonic(), value)
    return value


def snapshot(home: Path) -> dict:
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(home))
    return {
        "cpu_pct": psutil.cpu_percent(interval=None),
        "cpu_count": psutil.cpu_count(),
        "mem_used_gb": round((mem.total - mem.available) / 2**30, 2),
        "mem_total_gb": round(mem.total / 2**30, 2),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "disk_total_gb": round(disk.total / 2**30, 1),
        "gpu": gpu(),
        "uptime_s": round(time.time() - _started),
    }


__all__ = ["gpu", "snapshot"]
