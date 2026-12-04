#!/usr/bin/env python3
"""Check the roomscan-recon environment: Python version, dependencies, GPU availability.

Run with:  python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import version as pkg_version

REQUIRED_PYTHON = (3, 11, 0)
REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "opencv-python",
    "pydantic",
    "typer",
    "open3d",
    "pycolmap",
    "pytest",
    "ruff",
]


def check_python() -> bool:
    ok = sys.version_info >= REQUIRED_PYTHON
    need = ".".join(map(str, REQUIRED_PYTHON))
    print(f"Python: {sys.version.split()[0]} (need >= {need}) {'OK' if ok else 'FAIL'}")
    return ok


def check_package(name: str) -> bool:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", pkg_version(name) or "unknown")
        print(f"  {name}: {ver} OK")
        return True
    except ImportError as e:
        print(f"  {name}: NOT INSTALLED ({e}) FAIL")
        return False


def check_packages() -> bool:
    print("Packages:")
    return all(check_package(p) for p in REQUIRED_PACKAGES)


def check_gpu() -> None:
    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"CUDA available: {cuda}")
        if cuda:
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    except ImportError:
        print("CUDA: torch not installed, cannot check GPU")


def main() -> int:
    print("=== roomscan-recon Environment Check ===\n")
    python_ok = check_python()
    print()
    pkg_ok = check_packages()
    print()
    check_gpu()
    print()
    if python_ok and pkg_ok:
        print("Environment check: PASSED")
        return 0
    print("Environment check: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())