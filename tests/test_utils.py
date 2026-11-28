"""Tests for spatial.utils: path helpers, logging setup, input validation."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from spatial.utils import ensure_parent, posix_key, safe_stem, setup_logging

pytestmark = pytest.mark.light


def test_posix_key_uses_forward_slashes(tmp_path: Path):
    """Manifest keys must use POSIX-style forward slashes, even on Windows."""
    base = tmp_path / "workspace"
    deep = base / "phase1" / "images" / "frame_001.jpg"
    deep.parent.mkdir(parents=True)
    key = posix_key(deep, base)
    assert key == "phase1/images/frame_001.jpg"
    assert "\\" not in key


def test_posix_key_same_file_returns_empty(tmp_path: Path):
    base = tmp_path / "workspace"
    key = posix_key(base, base)
    assert key == ""


def test_posix_key_nested_relative(tmp_path: Path):
    base = tmp_path / "root"
    child = base / "sub" / "dir" / "file.txt"
    assert posix_key(child, base) == "sub/dir/file.txt"


def test_ensure_parent_creates_directories(tmp_path: Path):
    target = tmp_path / "a" / "b" / "c.txt"
    ensure_parent(target)
    assert target.parent.exists()
    assert target.parent.is_dir()


def test_ensure_parent_idempotent(tmp_path: Path):
    target = tmp_path / "a" / "b" / "c.txt"
    ensure_parent(target)
    ensure_parent(target)  # should not raise
    assert target.parent.exists()


def test_safe_stem_strips_single_suffix():
    assert safe_stem(Path("frame.001.jpg")) == "frame"
    assert safe_stem(Path("image.png")) == "image"
    assert safe_stem(Path("noextension")) == "noextension"


def test_safe_stem_multi_dot_name():
    assert safe_stem(Path("scan.bundle.v2.json")) == "scan"


def test_safe_stem_edge_cases():
    assert safe_stem(Path(".gitignore")) == ""
    assert safe_stem(Path("archive.tar.gz")) == "archive"


def test_setup_logging_configures_root_logger():
    setup_logging(logging.DEBUG)
    root = logging.getLogger()
    assert root.level <= logging.DEBUG
    assert len(root.handlers) >= 1
