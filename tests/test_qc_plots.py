from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from slap2_voltage_extraction.qc.io import VoltageSummary
from slap2_voltage_extraction.qc.plots import (
    plot_full_session_fluorescence,
    plot_photobleaching,
)


def test_full_session_plots_cover_long_session_and_multiple_rois(tmp_path: Path) -> None:
    source = tmp_path / "VoltageSummary.h5"
    rate = 10.0
    samples = 6_000
    retention = np.asarray([0.70, 0.85])[:, None]
    f0 = 100.0 * np.linspace(np.ones(2), retention[:, 0], samples).T
    f0 = f0.T
    rng = np.random.default_rng(42)
    raw = f0 + rng.normal(0.0, 0.2, f0.shape)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("Path1/sample_rate_hz", data=rate)
        handle.create_dataset("Path1/frame_info/trial_num_frames", data=[[samples]])
        handle.create_dataset("Path1/frame_info/trial_epoch", data=[[1]])
        handle.create_dataset(
            "Path1/frame_info/motion_censor",
            data=np.zeros((samples, 1), dtype=np.uint8),
        )
        handle.create_dataset("Path1/sources/spatial/source_roi_index", data=[[1], [2]])
        handle.create_dataset("Path1/sources/spatial/roi_pixel_count", data=[[1], [1]])
        profiles = np.zeros((2, 1, 5, 6), dtype=np.float32)
        profiles[0, 0, 1, 2] = 1
        profiles[1, 0, 3, 4] = 1
        handle.create_dataset("Path1/sources/spatial/profiles", data=profiles)
        handle.create_dataset("Path1/sources/temporal/raw_f", data=raw[:, None, :])
        handle.create_dataset("Path1/sources/temporal/f0", data=f0[:, None, :])
        handle.create_dataset(
            "Path1/sources/temporal/dff",
            data=((raw - f0) / f0)[:, None, :],
        )

    with VoltageSummary(source) as summary:
        fluorescence = plot_full_session_fluorescence(
            summary,
            "Path1",
            tmp_path / "Path1_raw_f0.png",
        )
        photobleaching = plot_photobleaching(
            summary,
            "Path1",
            tmp_path / "Path1_photobleaching.png",
        )

    assert fluorescence.stat().st_size > 1_000
    assert photobleaching.stat().st_size > 1_000