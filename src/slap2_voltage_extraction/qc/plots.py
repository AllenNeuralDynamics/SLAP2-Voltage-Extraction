"""Voltage-specific QC figures built from summary data and metric tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io import VoltageSummary


COLORS = ("#006d77", "#e29578", "#4d908e", "#bc4749", "#577590", "#f4a261")
WINDOW_COLORS = {"best": "#2a9d8f", "worst": "#d1495b", "typical": "#577590"}


def _display_trace(values: np.ndarray, max_points: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    if values.size <= max_points:
        return np.arange(values.size), values
    edges = np.linspace(0, values.size, max_points + 1, dtype=np.int64)
    samples = np.empty(max_points, dtype=np.int64)
    displayed = np.empty(max_points, dtype=np.float64)
    center = float(np.nanmedian(values))
    for index, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        segment = values[start:stop]
        finite = np.flatnonzero(np.isfinite(segment))
        if finite.size == 0:
            samples[index] = start
            displayed[index] = np.nan
        else:
            chosen = int(finite[np.argmax(np.abs(segment[finite] - center))])
            samples[index] = start + chosen
            displayed[index] = segment[chosen]
    return samples, displayed


def _display_median(values: np.ndarray, max_points: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    if values.size <= max_points:
        return np.arange(values.size), values
    edges = np.linspace(0, values.size, max_points + 1, dtype=np.int64)
    samples = (edges[:-1] + edges[1:] - 1) // 2
    displayed = np.asarray(
        [np.nanmedian(values[start:stop]) for start, stop in zip(edges[:-1], edges[1:], strict=True)]
    )
    return samples, displayed


def _pooled_trace(traces: list[np.ndarray]) -> np.ndarray:
    values = np.stack(traces)
    pooled = np.nansum(values, axis=0)
    pooled[~np.any(np.isfinite(values), axis=0)] = np.nan
    return pooled


def _finite_median(values: np.ndarray, fallback: float = 1.0) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else fallback


def _initial_reference(values: np.ndarray) -> float:
    width = max(1, values.size // 10)
    reference = _finite_median(values[:width])
    return reference if abs(reference) > np.finfo(float).eps else 1.0


def _format_duration(duration_s: float) -> str:
    if duration_s < 120.0:
        return f"{duration_s:.1f} s"
    return f"{duration_s / 60.0:.1f} min"


def _motion_spans(axis: plt.Axes, motion: np.ndarray, rate: float, offset: int = 0) -> None:
    padded = np.pad(motion.astype(np.int8), (1, 1))
    edges = np.flatnonzero(np.diff(padded)).reshape(-1, 2)
    for start, stop in edges:
        axis.axvspan((offset + start) / rate, (offset + stop) / rate, color="#7f8c8d", alpha=0.16, lw=0)


def _metric_rows(analysis: dict[str, Any], table: str, path_name: str) -> list[dict[str, Any]]:
    return [row for row in analysis[table] if row["path"] == path_name]


def plot_global_summary(
    summary: VoltageSummary,
    analysis: dict[str, Any],
    output: str | Path,
) -> Path:
    """Plot ROI geometry, full-session traces, motion, and event counts."""

    paths = summary.paths
    figure, axes = plt.subplots(len(paths), 3, figsize=(16, max(4.2, 4.2 * len(paths))), squeeze=False)
    for row_index, path_name in enumerate(paths):
        rate = summary.sample_rate_hz(path_name)
        n_rois = summary.n_rois(path_name)
        profiles = summary.profiles(path_name)
        motion = summary.motion_censor(path_name)
        geometry_axis, trace_axis, metric_axis = axes[row_index]
        geometry_axis.imshow(np.max(profiles, axis=0), cmap="gray", origin="lower")
        for roi, profile in enumerate(profiles):
            coordinates = np.argwhere(profile > 0)
            if coordinates.size:
                y, x = np.mean(coordinates, axis=0)
                geometry_axis.text(x, y, str(roi + 1), color=COLORS[roi % len(COLORS)], fontsize=9, weight="bold")
        geometry_axis.set_title(f"{path_name}: integration ROIs")
        geometry_axis.set_axis_off()

        roi_rows = _metric_rows(analysis, "roi_metrics", path_name)
        trace_offset = 6.0
        for roi in range(n_rois):
            dff = summary.trace(path_name, "dff", roi)
            samples, displayed = _display_trace(dff)
            scale = float(roi_rows[roi]["dff_robust_std"])
            scale = scale if np.isfinite(scale) and scale > 0 else 1.0
            center = float(np.nanmedian(dff))
            center = center if np.isfinite(center) else 0.0
            trace_axis.plot(
                samples / rate,
                (displayed - center) / scale + trace_offset * roi,
                lw=0.55,
                color=COLORS[roi % len(COLORS)],
            )
        _motion_spans(trace_axis, motion, rate)
        selected_windows = [
            row for row in analysis["selected_windows"] if row["path"] == path_name
        ]
        for window in selected_windows:
            trace_axis.axvspan(
                float(window["start_time_s"]),
                float(window["end_time_s"]),
                color=WINDOW_COLORS[str(window["category"])],
                alpha=0.07,
                lw=0,
            )
        trace_axis.set_title("Polarity-corrected dF/F (robust-scale normalized)")
        trace_axis.set_xlabel("Session time (s)")
        trace_axis.set_ylabel("ROI, vertically offset")
        trace_axis.set_yticks(
            [trace_offset * roi for roi in range(n_rois)],
            [str(roi + 1) for roi in range(n_rois)],
        )

        spike_rows = _metric_rows(analysis, "spike_candidates", path_name)
        step_rows = _metric_rows(analysis, "step_candidates", path_name)
        spike_counts = [sum(int(item["roi"]) == roi + 1 for item in spike_rows) for roi in range(n_rois)]
        step_counts = [sum(int(item["roi"]) == roi + 1 for item in step_rows) for roi in range(n_rois)]
        positions = np.arange(1, n_rois + 1)
        metric_axis.bar(positions - 0.18, spike_counts, width=0.36, label="Positive excursions", color="#006d77")
        metric_axis.bar(positions + 0.18, step_counts, width=0.36, label="Step candidates", color="#e29578")
        metric_axis.set_title("Candidate counts")
        path_metrics = next(row for row in analysis["paths"] if row["path"] == path_name)
        metric_axis.set_title(
            "Candidate counts\n"
            f"{float(path_metrics['duration_s']) / 60:.1f} min | "
            f"valid {100 * (1 - float(path_metrics['fraction_nan_dff'])):.1f}% | "
            f"motion {100 * float(path_metrics['motion_censored_fraction']):.1f}%"
        )
        metric_axis.set_xlabel("ROI")
        metric_axis.set_ylabel("Count")
        metric_axis.set_xticks(positions)
        metric_axis.set_ylim(0, max(1.0, 1.1 * max(spike_counts + step_counts, default=0)))
        metric_axis.legend(frameon=False)
    figure.suptitle(f"Voltage QC: {summary.path.parent.name}", fontsize=15)
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_full_session_fluorescence(
    summary: VoltageSummary,
    path_name: str,
    output: str | Path,
) -> Path:
    """Plot pooled and per-ROI raw fluorescence against F0 for the full session."""

    rate = summary.sample_rate_hz(path_name)
    n_rois = summary.n_rois(path_name)
    raw_traces = [summary.trace(path_name, "raw_f", roi) for roi in range(n_rois)]
    f0_traces = [summary.trace(path_name, "f0", roi) for roi in range(n_rois)]
    trace_pairs = [(_pooled_trace(raw_traces), _pooled_trace(f0_traces)), *zip(raw_traces, f0_traces)]
    labels = ["Pooled total", *[f"ROI {roi + 1}" for roi in range(n_rois)]]
    duration_s = max(raw.size for raw, _ in trace_pairs) / rate
    motion = summary.motion_censor(path_name)
    figure, axes = plt.subplots(
        len(trace_pairs),
        1,
        figsize=(16, max(4.5, 2.5 * len(trace_pairs))),
        squeeze=False,
        sharex=True,
    )
    for axis, (raw, f0), label in zip(axes[:, 0], trace_pairs, labels, strict=True):
        scale = abs(_finite_median(f0))
        scale = scale if scale > np.finfo(float).eps else 1.0
        raw_samples, displayed_raw = _display_trace(raw)
        f0_samples, displayed_f0 = _display_median(f0)
        axis.plot(raw_samples / rate / 60.0, 100.0 * displayed_raw / scale, color="#006d77", lw=0.45, label="Raw F")
        axis.plot(f0_samples / rate / 60.0, 100.0 * displayed_f0 / scale, color="#d1495b", lw=1.0, label="F0")
        _motion_spans(axis, motion, rate / 60.0)
        axis.set_xlim(0, duration_s / 60.0)
        axis.set_ylabel(f"{label}\n% median F0")
        axis.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper right")
    axes[-1, 0].set_xlabel("Session time (min)")
    figure.suptitle(
        f"{path_name}: full-session raw fluorescence and F0 | {_format_duration(duration_s)}",
        fontsize=14,
    )
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_photobleaching(
    summary: VoltageSummary,
    path_name: str,
    output: str | Path,
) -> Path:
    """Plot full-session F0 retention as a descriptive photobleaching view."""

    rate = summary.sample_rate_hz(path_name)
    n_rois = summary.n_rois(path_name)
    f0_traces = [summary.trace(path_name, "f0", roi) for roi in range(n_rois)]
    traces = [_pooled_trace(f0_traces), *f0_traces]
    labels = ["Pooled total", *[f"ROI {roi + 1}" for roi in range(n_rois)]]
    duration_s = max(trace.size for trace in traces) / rate
    figure, axis = plt.subplots(figsize=(16, 5.5))
    for index, (trace, label) in enumerate(zip(traces, labels, strict=True)):
        samples, displayed = _display_median(trace)
        retention = 100.0 * displayed / _initial_reference(trace)
        color = "#222222" if index == 0 else COLORS[(index - 1) % len(COLORS)]
        axis.plot(
            samples / rate / 60.0,
            retention,
            color=color,
            lw=1.4 if index == 0 else 0.8,
            alpha=1.0 if index == 0 else 0.8,
            label=label,
        )
    axis.axhline(100.0, color="#7f8c8d", ls="--", lw=0.8)
    axis.set_xlim(0, duration_s / 60.0)
    axis.set_xlabel("Session time (min)")
    axis.set_ylabel("F0 retention (% of initial 10%)")
    axis.set_title(f"{path_name}: full-session photobleaching view | {_format_duration(duration_s)}")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, ncol=min(4, len(traces)))
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_representative_windows(
    summary: VoltageSummary,
    analysis: dict[str, Any],
    path_name: str,
    category: str,
    output: str | Path,
) -> Path | None:
    """Plot selected dF/F and F0 windows for direct human comparison."""

    selected = [
        row
        for row in analysis["selected_windows"]
        if row["path"] == path_name and row["category"] == category
    ]
    if not selected:
        return None
    rate = summary.sample_rate_hz(path_name)
    n_rois = summary.n_rois(path_name)
    roi_rows = _metric_rows(analysis, "roi_metrics", path_name)
    motion = summary.motion_censor(path_name)
    figure, axes = plt.subplots(
        len(selected),
        2,
        figsize=(16, max(3.0, 2.8 * len(selected))),
        squeeze=False,
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )
    for row_index, window in enumerate(selected):
        start = int(window["start_sample"])
        stop = int(window["stop_sample"])
        dff_axis, f0_axis = axes[row_index]
        for roi in range(n_rois):
            dff = summary.trace(path_name, "dff", roi)[start:stop]
            f0 = summary.trace(path_name, "f0", roi)[start:stop]
            samples, displayed_dff = _display_trace(dff, max_points=5_000)
            dff_scale = float(roi_rows[roi]["dff_robust_std"])
            dff_scale = dff_scale if np.isfinite(dff_scale) and dff_scale > 0 else 1.0
            dff_center = float(np.nanmedian(dff))
            dff_center = dff_center if np.isfinite(dff_center) else 0.0
            dff_axis.plot(
                samples / rate,
                (displayed_dff - dff_center) / dff_scale + 5.0 * roi,
                color=COLORS[roi % len(COLORS)],
                lw=0.55,
            )
            samples, displayed_f0 = _display_trace(f0, max_points=5_000)
            f0_center = float(np.nanmedian(f0))
            f0_center = f0_center if np.isfinite(f0_center) else 1.0
            denominator = abs(f0_center) if abs(f0_center) > np.finfo(float).eps else 1.0
            f0_axis.plot(
                samples / rate,
                100.0 * (displayed_f0 - f0_center) / denominator + 8.0 * roi,
                color=COLORS[roi % len(COLORS)],
                lw=0.55,
            )
        window_motion = motion[start:stop]
        _motion_spans(dff_axis, window_motion, rate)
        _motion_spans(f0_axis, window_motion, rate)
        duration = (stop - start) / rate
        for axis in (dff_axis, f0_axis):
            axis.set_xlim(0, duration)
        dff_axis.set_yticks([5.0 * roi for roi in range(n_rois)], range(1, n_rois + 1))
        dff_axis.set_ylabel("ROI")
        f0_axis.set_yticks([8.0 * roi for roi in range(n_rois)], range(1, n_rois + 1))
        f0_axis.set_ylabel("ROI")
        dff_axis.set_title(
            f"{float(window['start_time_s']) / 60:.1f}-{float(window['end_time_s']) / 60:.1f} min | "
            f"quality {float(window['quality_score']):.2f} | "
            f"valid {100 * float(window['valid_fraction']):.1f}% | "
            f"noise {float(window['noise_sigma']):.4g} | "
            f"F0 drift {100 * float(window['f0_drift_fraction']):.2f}%\n"
            f"{window['selection_reason']}",
            fontsize=9,
            loc="left",
        )
        f0_axis.set_title("F0 change from local median (%)", fontsize=9)
        if row_index == len(selected) - 1:
            dff_axis.set_xlabel("Time within window (s)")
            f0_axis.set_xlabel("Time within window (s)")
    figure.suptitle(
        f"{path_name}: {category.capitalize()} representative windows | normalized dF/F and F0",
        fontsize=14,
        color=WINDOW_COLORS[category],
    )
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_signal_quality(
    analysis: dict[str, Any],
    path_name: str,
    output: str | Path,
) -> Path:
    """Plot interpretable signal-quality measurements for every ROI."""

    rows = _metric_rows(analysis, "roi_metrics", path_name)
    positions = np.arange(1, len(rows) + 1)
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    valid = [100.0 * float(row["derived_finite_fraction"]) for row in rows]
    noise = [float(row["dff_noise_sigma"]) for row in rows]
    dynamic = [float(row["dynamic_to_noise_ratio"]) for row in rows]
    event_median = [float(row["candidate_event_snr_median"]) for row in rows]
    event_p90 = [float(row["candidate_event_snr_p90"]) for row in rows]

    valid_bars = axes[0].bar(positions, valid, color="#2a9d8f")
    axes[0].set_ylim(0, 102)
    axes[0].set_title("Finite derived signal")
    axes[0].set_ylabel("Percent")
    noise_bars = axes[1].bar(positions, noise, color="#d1495b")
    axes[1].set_title("Point-noise estimate")
    axes[1].set_ylabel("dF/F")
    dynamic_bars = axes[2].bar(positions, dynamic, color="#577590")
    axes[2].set_title("Dynamic range / point noise")
    axes[2].set_ylabel("Ratio")
    event_bars = axes[3].bar(positions, event_p90, color="#e9c46a", label="90th percentile")
    axes[3].scatter(positions, event_median, color="#264653", s=24, label="Median", zorder=3)
    axes[3].set_title("Candidate-event SNR")
    axes[3].set_ylabel("SNR")
    axes[3].legend(frameon=False, fontsize=8)
    for axis, bars, format_string in (
        (axes[0], valid_bars, "{:.1f}"),
        (axes[1], noise_bars, "{:.3g}"),
        (axes[2], dynamic_bars, "{:.2f}"),
        (axes[3], event_bars, "{:.1f}"),
    ):
        labels = [
            format_string.format(bar.get_height()) if np.isfinite(bar.get_height()) else "n/a"
            for bar in bars
        ]
        axis.bar_label(bars, labels=labels, fontsize=7, padding=2)
    for axis in axes:
        axis.set_xlabel("ROI")
        axis.set_xticks(positions)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(f"{path_name}: signal quality by ROI", fontsize=14)
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_trial_summary(
    summary: VoltageSummary,
    analysis: dict[str, Any],
    path_name: str,
    trial_index: int,
    output: str | Path,
) -> Path:
    """Plot normalized fluorescence, voltage, events, and motion for one trial."""

    rate = summary.sample_rate_hz(path_name)
    trial_slice = summary.trial_slices(path_name)[trial_index]
    motion = summary.motion_censor(path_name)[trial_slice]
    n_rois = summary.n_rois(path_name)
    figure, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 0.45]})
    raw_axis, dff_axis, motion_axis = axes
    for roi in range(n_rois):
        raw = summary.trace(path_name, "raw_f", roi)[trial_slice]
        f0 = summary.trace(path_name, "f0", roi)[trial_slice]
        dff = summary.trace(path_name, "dff", roi)[trial_slice]
        scale = abs(float(np.nanmedian(f0)))
        scale = scale if np.isfinite(scale) and scale > np.finfo(float).eps else 1.0
        samples, displayed_raw = _display_trace((raw - f0) / scale)
        _, displayed_f0 = _display_trace(np.zeros_like(f0))
        time = samples / rate
        offset = 0.15 * roi
        raw_axis.plot(time, displayed_raw + offset, lw=0.65, color=COLORS[roi % len(COLORS)], label=f"ROI {roi + 1}")
        raw_axis.plot(time, displayed_f0 + offset, lw=0.5, color="#222222", alpha=0.45)
        samples, displayed_dff = _display_trace(dff)
        dff_axis.plot(samples / rate, displayed_dff + offset, lw=0.65, color=COLORS[roi % len(COLORS)])
    trial_spikes = [
        row for row in analysis["spike_candidates"]
        if row["path"] == path_name and int(row["trial"]) == trial_index + 1
    ]
    trial_steps = [
        row for row in analysis["step_candidates"]
        if row["path"] == path_name and int(row["trial"]) == trial_index + 1
    ]
    for row in trial_spikes:
        dff_axis.axvline(float(row["sample_in_trial"]) / rate, color="#006d77", alpha=0.25, lw=0.7)
    for row in trial_steps:
        dff_axis.axvline(float(row["sample_in_trial"]) / rate, color="#bc4749", alpha=0.45, lw=0.8)
    for axis in (raw_axis, dff_axis):
        _motion_spans(axis, motion, rate)
    raw_axis.set_title("Raw fluorescence relative to F0; black line is F0")
    raw_axis.set_ylabel("Normalized + ROI offset")
    dff_axis.set_title("Polarity-corrected dF/F; teal=positive excursion, red=step candidate")
    dff_axis.set_ylabel("dF/F + ROI offset")
    time = np.arange(motion.size) / rate
    motion_axis.fill_between(time, 0, motion.astype(float), color="#7f8c8d", step="post")
    motion_axis.set_ylim(0, 1.05)
    motion_axis.set_yticks([0, 1], ["valid", "censored"])
    motion_axis.set_xlabel("Trial time (s)")
    figure.suptitle(f"{path_name} trial {trial_index + 1:03d}")
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_candidate_summary(
    summary: VoltageSummary,
    rows: list[dict[str, Any]],
    output: str | Path,
    *,
    title: str,
    window_s: float,
    max_candidates: int = 12,
) -> Path | None:
    """Plot the strongest candidate-centered voltage snippets."""

    if not rows:
        return None
    selected = sorted(rows, key=lambda row: float(row["snr"]), reverse=True)[:max_candidates]
    columns = 3
    rows_count = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows_count, columns, figsize=(13, 3.1 * rows_count), squeeze=False)
    for axis, row in zip(axes.flat, selected, strict=False):
        path_name = str(row["path"])
        rate = summary.sample_rate_hz(path_name)
        trace = summary.trace(path_name, "dff", int(row["roi"]) - 1)
        center = int(row["sample_in_path"])
        radius = max(1, int(np.ceil(window_s * rate)))
        start = max(0, center - radius)
        stop = min(trace.size, center + radius + 1)
        time_ms = 1000.0 * (np.arange(start, stop) - center) / rate
        axis.plot(time_ms, trace[start:stop], color="#006d77", lw=0.9)
        axis.axvline(0, color="#bc4749", lw=0.8)
        axis.set_title(f"{path_name} ROI {row['roi']} trial {row['trial']} | SNR {float(row['snr']):.1f}", fontsize=9)
        axis.set_xlabel("Time from candidate (ms)")
        axis.set_ylabel("dF/F")
    for axis in axes.flat[len(selected):]:
        axis.set_visible(False)
    figure.suptitle(title)
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_concordance(analysis: dict[str, Any], output: str | Path) -> Path | None:
    """Plot exploratory all-ROI correlation matrices by imaging path."""

    paths = analysis["paths"]
    if not any(int(item["n_rois"]) > 1 for item in paths):
        return None
    figure, axes = plt.subplots(1, len(paths), figsize=(5 * len(paths), 4.5), squeeze=False)
    for axis, path_info in zip(axes.flat, paths, strict=True):
        path_name = str(path_info["path"])
        count = int(path_info["n_rois"])
        matrix = np.eye(count)
        for row in _metric_rows(analysis, "roi_concordance", path_name):
            left = int(row["roi_a"]) - 1
            right = int(row["roi_b"]) - 1
            matrix[left, right] = matrix[right, left] = float(row["pearson_r"])
        image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        axis.set_title(f"{path_name} ROI concordance")
        axis.set_xlabel("ROI")
        axis.set_ylabel("ROI")
        axis.set_xticks(range(count), range(1, count + 1))
        axis.set_yticks(range(count), range(1, count + 1))
        figure.colorbar(image, ax=axis, shrink=0.8, label="Pearson r")
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


__all__ = [
    "plot_candidate_summary",
    "plot_concordance",
    "plot_global_summary",
    "plot_representative_windows",
    "plot_signal_quality",
    "plot_trial_summary",
]