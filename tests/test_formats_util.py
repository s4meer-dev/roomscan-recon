"""Unit tests for formats.util runtime helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from formats.util import PeakRam, rel_posix, sha256_file, sha256_tree, versions

pytestmark = pytest.mark.light


def test_rel_posix_forward_slashes(tmp_path: Path):
    root = tmp_path / "repo"
    sub = root / "spatial" / "data" / "file.txt"
    sub.parent.mkdir(parents=True)
    sub.write_text("hello")
    res = rel_posix(sub, root)
    assert res == "spatial/data/file.txt"
    assert "\\" not in res


def test_sha256_file_empty(tmp_path: Path):
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    # Known SHA-256 for empty file
    assert sha256_file(empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_sha256_tree_order_independent(tmp_path: Path):
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("alpha")
    f2.write_text("beta")
    h1 = sha256_tree([f1, f2])
    h2 = sha256_tree([f2, f1])
    assert h1 == h2


def test_versions_contains_python():
    v = versions()
    assert isinstance(v, dict)
    assert "python" in v


def test_peak_ram_context_manager():
    with PeakRam(dt=0.01) as pr:
        data = [i for i in range(100_000)]
        del data
    assert pr.peak > 0
