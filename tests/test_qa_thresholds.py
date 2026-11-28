"""Unit tests for QA gate Thresholds defaults and range validity."""

from __future__ import annotations

import pytest

from qa.thresholds import Thresholds

pytestmark = pytest.mark.light


def test_thresholds_defaults_positive():
    t = Thresholds()
    assert t.reg_ratio_pass > 0
    assert t.reg_ratio_warn > 0
    assert t.reproj_pass_px > 0
    assert t.reproj_warn_px > 0


def test_thresholds_hierarchy():
    t = Thresholds()
    # Stricter criteria for pass than warn
    assert t.reg_ratio_pass >= t.reg_ratio_warn
    assert t.reproj_pass_px <= t.reproj_warn_px
    assert t.floor_coverage_pass >= t.floor_coverage_warn
    assert t.wall_coverage_pass >= t.wall_coverage_warn


def test_thresholds_custom_override():
    t = Thresholds(reg_ratio_pass=0.99, reproj_pass_px=0.5)
    assert t.reg_ratio_pass == 0.99
    assert t.reproj_pass_px == 0.5
