from __future__ import annotations

import numpy as np

from slap2_voltage_extraction.qc import QCConfig
from slap2_voltage_extraction.qc.windows import measure_windows, select_representative_windows


def test_window_selection_finds_clean_noisy_and_typical_periods() -> None:
    rate = 10.0
    samples_per_window = 600
    rng = np.random.default_rng(42)
    dff = rng.normal(0.0, 0.01, (2, 15 * samples_per_window))
    f0 = np.full_like(dff, 100.0)
    motion = np.zeros(dff.shape[1], dtype=bool)

    dff[:, 0:samples_per_window] *= 0.1
    dff[:, samples_per_window : 2 * samples_per_window] *= 8.0
    motion[2 * samples_per_window : 3 * samples_per_window] = True
    f0[:, 3 * samples_per_window : 4 * samples_per_window] = np.linspace(
        80.0, 120.0, samples_per_window
    )

    windows = measure_windows(
        dff,
        f0,
        motion,
        rate,
        path_name="Path1",
        duration_s=60.0,
        stride_s=60.0,
    )
    selected = select_representative_windows(windows, per_category=5)

    assert len(windows) == 15
    assert {row["category"] for row in selected} == {"best", "worst", "typical"}
    assert sum(row["category"] == "best" for row in selected) == 5
    assert sum(row["category"] == "worst" for row in selected) == 5
    assert sum(row["category"] == "typical" for row in selected) == 5
    assert any(row["window"] == 2 and row["category"] == "worst" for row in selected)
    assert any(row["window"] == 3 and row["category"] == "worst" for row in selected)
    assert all(row["selection_reason"] for row in selected)


def test_short_session_is_one_typical_window() -> None:
    dff = np.zeros((1, 100))
    windows = measure_windows(
        dff,
        np.ones_like(dff),
        np.zeros(100, dtype=bool),
        10.0,
        path_name="Path1",
    )

    selected = select_representative_windows(windows)

    assert len(windows) == 1
    assert selected[0]["category"] == "typical"
    assert selected[0]["duration_s"] == 10.0


def test_default_windows_are_two_minutes_with_one_minute_stride() -> None:
    config = QCConfig()
    dff = np.zeros((1, 300))

    windows = measure_windows(
        dff,
        np.ones_like(dff),
        np.zeros(300, dtype=bool),
        1.0,
        path_name="Path1",
    )

    assert config.window_duration_s == 120.0
    assert config.window_stride_s == 60.0
    assert [row["start_time_s"] for row in windows] == [0.0, 60.0, 120.0, 180.0]
    assert all(row["duration_s"] == 120.0 for row in windows)