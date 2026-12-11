"""Unit tests for hardware safety monitoring and thermal/memory guardrails."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hw_guard import enforce_hw_safety, read_hw_snapshot, summarize_hw_snapshots  # noqa: E402


def _snap(
    *,
    ram_total_gb: float = 15.93,
    ram_used_gb: float = 8.0,
    ram_free_gb: float = 7.93,
    ram_pct: float = 50.2,
    vram_dedicated_mb: float | None = 2500.0,
    vram_shared_mb: float | None = 120.0,
    gpu_edge_c: float | None = 60.0,
    gpu_hotspot_c: float | None = 65.0,
    gpu_fan_rpm: int | None = 1200,
    llama_server_count: int = 0,
) -> dict[str, object]:
    return {
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "ram_free_gb": ram_free_gb,
        "ram_pct": ram_pct,
        "vram_dedicated_mb": vram_dedicated_mb,
        "vram_shared_mb": vram_shared_mb,
        "gpu_edge_c": gpu_edge_c,
        "gpu_hotspot_c": gpu_hotspot_c,
        "gpu_fan_rpm": gpu_fan_rpm,
        "llama_server_count": llama_server_count,
    }


def test_read_hw_snapshot_shape_and_types() -> None:
    snap = read_hw_snapshot()
    expected_keys = {
        "ram_total_gb",
        "ram_used_gb",
        "ram_free_gb",
        "ram_pct",
        "vram_dedicated_mb",
        "vram_shared_mb",
        "gpu_edge_c",
        "gpu_hotspot_c",
        "gpu_fan_rpm",
        "llama_server_count",
    }
    assert expected_keys.issubset(snap.keys())
    assert snap["ram_total_gb"] > 0.0
    assert snap["ram_free_gb"] >= 0.0
    assert 0.0 <= snap["ram_pct"] <= 100.0
    assert isinstance(snap["llama_server_count"], int) and snap["llama_server_count"] >= 0


def test_enforce_hw_safety_healthy_passthrough() -> None:
    healthy = _snap()
    with (
        patch("src.hw_guard.read_hw_snapshot", return_value=healthy),
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        res = enforce_hw_safety("healthy_test")
    assert res == healthy
    mock_sleep.assert_not_called()


def test_enforce_hw_safety_cooldown_then_recover() -> None:
    warm = _snap(gpu_edge_c=84.0, gpu_hotspot_c=88.0)
    cool = _snap(gpu_edge_c=74.0, gpu_hotspot_c=79.0)
    with (
        patch("src.hw_guard.read_hw_snapshot", side_effect=[warm, cool]),
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        res = enforce_hw_safety("cool_test", cooldown_sec=0.05, max_cooldowns=3)
    assert res["gpu_edge_c"] == 74.0
    mock_sleep.assert_called_once_with(0.05)


def test_enforce_hw_safety_immediate_abort_temp() -> None:
    hot = _snap(gpu_edge_c=91.0, gpu_hotspot_c=96.0)
    with (
        patch("src.hw_guard.read_hw_snapshot", return_value=hot),
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        with pytest.raises(RuntimeError, match="GPU thermal abort"):
            enforce_hw_safety("abort_edge")
    mock_sleep.assert_not_called()


def test_enforce_hw_safety_cooldown_escalates_to_abort() -> None:
    warm = _snap(gpu_edge_c=83.0, gpu_hotspot_c=96.0)
    critical = _snap(gpu_edge_c=86.0, gpu_hotspot_c=105.0)
    with (
        patch("src.hw_guard.read_hw_snapshot", side_effect=[warm, critical]),
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        with pytest.raises(RuntimeError, match="GPU thermal abort after cooldown"):
            enforce_hw_safety("abort_hotspot", cooldown_sec=0.05, max_cooldowns=3)
    mock_sleep.assert_called_once_with(0.05)


def test_enforce_hw_safety_ram_recovers_after_gc() -> None:
    high_ram = _snap(ram_used_gb=14.5, ram_free_gb=1.43, ram_pct=91.0)
    ok_ram = _snap(ram_used_gb=10.0, ram_free_gb=5.93, ram_pct=62.8)
    with (
        patch("src.hw_guard.read_hw_snapshot", side_effect=[high_ram, ok_ram]),
        patch("src.hw_guard.gc.collect") as mock_gc,
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        res = enforce_hw_safety("ram_recover")
    assert res["ram_pct"] == 62.8
    mock_gc.assert_called_once()
    mock_sleep.assert_called_once_with(2.0)


def test_enforce_hw_safety_ram_critical_aborts() -> None:
    crit_ram = _snap(ram_used_gb=14.9, ram_free_gb=1.03, ram_pct=93.5)
    with (
        patch("src.hw_guard.read_hw_snapshot", side_effect=[crit_ram, crit_ram]),
        patch("src.hw_guard.gc.collect") as mock_gc,
        patch("src.hw_guard.time.sleep") as mock_sleep,
    ):
        with pytest.raises(RuntimeError, match="RAM safety abort"):
            enforce_hw_safety("ram_abort", max_ram_pct=88.0, min_free_ram_gb=1.8)
    mock_gc.assert_called_once()
    mock_sleep.assert_called_once_with(2.0)


def test_enforce_hw_safety_vram_critical_aborts() -> None:
    crit_vram = _snap(vram_dedicated_mb=7800.0)
    with (
        patch("src.hw_guard.read_hw_snapshot", side_effect=[crit_vram, crit_vram]),
        patch("src.hw_guard.gc.collect"),
        patch("src.hw_guard.time.sleep"),
    ):
        with pytest.raises(RuntimeError, match="VRAM safety abort"):
            enforce_hw_safety("vram_abort", max_vram_mb=7500.0)


def test_summarize_hw_snapshots() -> None:
    snaps = [
        _snap(ram_used_gb=7.0, ram_free_gb=8.9, vram_dedicated_mb=3000.0, gpu_edge_c=58.0, gpu_hotspot_c=61.0),
        _snap(ram_used_gb=12.9, ram_free_gb=3.0, vram_dedicated_mb=7503.0, gpu_edge_c=71.0, gpu_hotspot_c=78.0),
        _snap(ram_used_gb=6.8, ram_free_gb=9.1, vram_dedicated_mb=None, gpu_edge_c=None, gpu_hotspot_c=None),
    ]
    summary = summarize_hw_snapshots(snaps)
    assert summary == {
        "ram_used_gb": 12.9,
        "ram_free_gb": 3.0,
        "vram_dedicated_mb": 7503.0,
        "gpu_edge_c": 71.0,
        "gpu_hotspot_c": 78.0,
    }
