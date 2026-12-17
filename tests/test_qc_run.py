from __future__ import annotations

from pathlib import Path

from aind_data_schema.core.quality_control import QualityControl, Status
import h5py
import numpy as np

from slap2_voltage_extraction.qc import QCConfig, generate_qc


def write_summary(path: Path) -> None:
    samples = 2_000
    rng = np.random.default_rng(31)
    raw = rng.normal(100.0, 0.1, samples)
    f0 = np.full(samples, 100.0)
    dff = (raw - f0) / f0
    dff[800] += 0.08
    with h5py.File(path, "w") as handle:
        handle.create_dataset("Path1/sample_rate_hz", data=1_000.0)
        handle.create_dataset("Path1/frame_info/trial_num_frames", data=[[1_000], [1_000]])
        handle.create_dataset("Path1/frame_info/trial_epoch", data=[[1], [1]])
        handle.create_dataset("Path1/frame_info/motion_censor", data=np.zeros((samples, 1), dtype=np.uint8))
        handle.create_dataset("Path1/sources/spatial/source_roi_index", data=[[1]])
        handle.create_dataset("Path1/sources/spatial/roi_pixel_count", data=[[1]])
        profiles = np.zeros((1, 1, 5, 6), dtype=np.float32)
        profiles[0, 0, 2, 3] = 1
        handle.create_dataset("Path1/sources/spatial/profiles", data=profiles)
        handle.create_dataset("Path1/sources/temporal/raw_f", data=raw[None, None, :])
        handle.create_dataset("Path1/sources/temporal/f0", data=f0[None, None, :])
        handle.create_dataset("Path1/sources/temporal/dff", data=dff[None, None, :])


def test_generate_qc_writes_portable_metrics_and_plot_hierarchy(tmp_path: Path) -> None:
    source = tmp_path / "VoltageSummary.h5"
    output = tmp_path / "qc"
    write_summary(source)

    result = generate_qc(
        tmp_path,
        output,
        config=QCConfig(
            window_duration_s=0.5,
            window_stride_s=0.5,
            windows_per_category=1,
        ),
    )

    assert Path(result["source"]) == source
    assert (output / "global_summary.png").stat().st_size > 1_000
    assert (output / "full_session" / "Path1_raw_f0.png").stat().st_size > 1_000
    assert (output / "full_session" / "Path1_photobleaching.png").stat().st_size > 1_000
    assert not (output / "trials").exists()
    assert (output / "windows" / "Path1_best.png").stat().st_size > 1_000
    assert (output / "windows" / "Path1_worst.png").stat().st_size > 1_000
    assert (output / "windows" / "Path1_typical.png").stat().st_size > 1_000
    assert (output / "signal_quality" / "Path1_signal_quality.png").stat().st_size > 1_000
    assert (output / "events" / "spike_candidates.png").stat().st_size > 1_000
    assert not list(output.rglob("*.csv"))
    quality_control = QualityControl.model_validate_json(
        (output / "quality_control.json").read_text(encoding="utf-8")
    )
    assert quality_control.metrics
    assert all(metric.status.status == Status.PENDING for metric in quality_control.metrics)
    references = [metric.reference for metric in quality_control.metrics if metric.reference]
    assert "global_summary.png" in references
    assert "full_session/Path1_raw_f0.png" in references
    assert "full_session/Path1_photobleaching.png" in references
    assert "windows/Path1_best.png" in references
    assert all((output / reference).is_file() for reference in references)
    assert all((output / reference).suffix == ".png" for reference in references)

    generate_qc(
        tmp_path,
        output,
        config=QCConfig(spike_threshold_sigma=1_000.0, step_threshold_sigma=1_000.0),
        max_trials=1,
    )

    assert not (output / "events" / "spike_candidates.png").exists()
    assert (output / "trials" / "Path1_trial_001_summary.png").is_file()