"""Measure and select human-review windows from full-session voltage traces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .metrics import robust_noise_sigma


_BURDEN_LABELS = {
    "invalid_fraction": "invalid data",
    "motion_censored_fraction": "motion censoring",
    "noise_sigma": "high-frequency noise",
    "f0_drift_fraction": "F0 drift",
    "repeated_extreme_fraction": "repeated extrema",
    "step_candidate_rate_hz": "step candidates",
}


def _fraction(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def _median(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else float("nan")


def _robust_spread(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    center = np.median(finite)
    return float(1.4826 * np.median(np.abs(finite - center)))


def _drift_fraction(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 20:
        return float("nan")
    width = max(10, finite.size // 10)
    scale = abs(float(np.median(finite)))
    if scale <= np.finfo(float).eps:
        return float("nan")
    return float((np.median(finite[-width:]) - np.median(finite[:width])) / scale)


def _extreme_fraction(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(max(np.mean(finite == np.min(finite)), np.mean(finite == np.max(finite))))


def _rank_burden(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    ranks = np.ones(array.size, dtype=float)
    if not np.any(finite):
        ranks.fill(0.5)
        return ranks
    finite_values = array[finite]
    if np.allclose(finite_values, finite_values[0]):
        ranks[finite] = 0.5
        return ranks
    unique_values = np.unique(finite_values)
    value_ranks = {
        value: index / (unique_values.size - 1)
        for index, value in enumerate(unique_values)
    }
    ranks[finite] = [value_ranks[value] for value in finite_values]
    return ranks


def _window_starts(total: int, width: int, stride: int) -> list[int]:
    if total <= width:
        return [0]
    starts = list(range(0, total - width + 1, stride))
    final = total - width
    if starts[-1] != final:
        starts.append(final)
    return starts


def measure_windows(
    dff: np.ndarray,
    f0: np.ndarray,
    motion: np.ndarray,
    sample_rate_hz: float,
    *,
    path_name: str,
    duration_s: float = 120.0,
    stride_s: float = 60.0,
    spike_candidates: Sequence[dict[str, Any]] = (),
    step_candidates: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Measure fixed-duration windows for one path and all of its ROIs."""

    traces = np.asarray(dff, dtype=float)
    baselines = np.asarray(f0, dtype=float)
    if traces.ndim != 2 or baselines.shape != traces.shape:
        raise ValueError("dff and f0 must have matching (roi, sample) shapes")
    if motion.shape != (traces.shape[1],):
        raise ValueError("motion must have one value per sample")
    width = min(traces.shape[1], max(1, int(round(duration_s * sample_rate_hz))))
    stride = max(1, int(round(stride_s * sample_rate_hz)))
    rows: list[dict[str, Any]] = []
    for window_index, start in enumerate(_window_starts(traces.shape[1], width, stride), start=1):
        stop = min(traces.shape[1], start + width)
        window_dff = traces[:, start:stop]
        window_f0 = baselines[:, start:stop]
        noise = [robust_noise_sigma(trace) for trace in window_dff]
        spread = [_robust_spread(trace) for trace in window_dff]
        dynamic_to_noise = [
            signal / point_noise
            if np.isfinite(signal) and np.isfinite(point_noise) and point_noise > 0
            else float("nan")
            for signal, point_noise in zip(spread, noise, strict=True)
        ]
        spike_snr = [
            float(candidate["snr"])
            for candidate in spike_candidates
            if start <= int(candidate["sample_in_path"]) < stop
            and np.isfinite(float(candidate["snr"]))
        ]
        step_count = sum(
            start <= int(candidate["sample_in_path"]) < stop
            for candidate in step_candidates
        )
        window_duration = (stop - start) / sample_rate_hz
        rows.append(
            {
                "path": path_name,
                "window": window_index,
                "start_sample": start,
                "stop_sample": stop,
                "start_time_s": start / sample_rate_hz,
                "end_time_s": stop / sample_rate_hz,
                "duration_s": window_duration,
                "valid_fraction": _fraction(np.isfinite(window_dff)),
                "motion_censored_fraction": _fraction(motion[start:stop]),
                "noise_sigma": _median(noise),
                "dff_robust_std": _median(spread),
                "dynamic_to_noise_ratio": _median(dynamic_to_noise),
                "f0_drift_fraction": _median(
                    [abs(_drift_fraction(trace)) for trace in window_f0]
                ),
                "repeated_extreme_fraction": _median(
                    [_extreme_fraction(trace) for trace in window_dff]
                ),
                "step_candidate_rate_hz": step_count / window_duration,
                "event_snr_median": _median(spike_snr),
                "event_snr_p90": (
                    float(np.percentile(spike_snr, 90)) if spike_snr else float("nan")
                ),
                "spike_candidate_count": len(spike_snr),
                "step_candidate_count": step_count,
            }
        )

    burden_names = list(_BURDEN_LABELS)
    burden_values = {
        "invalid_fraction": [1.0 - float(row["valid_fraction"]) for row in rows],
        **{
            name: [float(row[name]) for row in rows]
            for name in burden_names
            if name != "invalid_fraction"
        },
    }
    burden_ranks = {name: _rank_burden(values) for name, values in burden_values.items()}
    for index, row in enumerate(rows):
        window_burdens = np.asarray(
            [burden_ranks[name][index] for name in burden_names], dtype=float
        )
        combined_burden = 0.5 * float(np.max(window_burdens)) + 0.5 * float(
            np.mean(window_burdens)
        )
        row["quality_score"] = 1.0 - combined_burden
        row["typical_distance"] = float(
            np.sqrt(np.mean([(burden_ranks[name][index] - 0.5) ** 2 for name in burden_names]))
        )
        row["burden_ranks"] = {
            name: float(burden_ranks[name][index]) for name in burden_names
        }
    return rows


def _overlaps(row: dict[str, Any], selected: Sequence[dict[str, Any]]) -> bool:
    return any(
        int(row["start_sample"]) < int(other["stop_sample"])
        and int(other["start_sample"]) < int(row["stop_sample"])
        for other in selected
    )


def _selection_reason(row: dict[str, Any], category: str) -> str:
    if category == "typical":
        return "Closest to the session's typical artifact profile"
    ranks = row["burden_ranks"]
    ordered = sorted(ranks, key=ranks.get, reverse=category == "worst")[:2]
    prefix = "Low" if category == "best" else "High"
    return f"{prefix} {_BURDEN_LABELS[ordered[0]]} and {_BURDEN_LABELS[ordered[1]]}"


def select_representative_windows(
    windows: Sequence[dict[str, Any]],
    *,
    per_category: int = 5,
) -> list[dict[str, Any]]:
    """Select balanced, non-overlapping best, worst, and typical windows."""

    if per_category < 1:
        raise ValueError("per_category must be positive")
    if not windows:
        return []
    if len(windows) == 1:
        row = dict(windows[0])
        row.update(category="typical", selection_reason=_selection_reason(row, "typical"))
        return [row]
    rankings = {
        "best": sorted(windows, key=lambda row: (-float(row["quality_score"]), int(row["window"]))),
        "worst": sorted(windows, key=lambda row: (float(row["quality_score"]), int(row["window"]))),
        "typical": sorted(windows, key=lambda row: (float(row["typical_distance"]), int(row["window"]))),
    }
    selected: list[dict[str, Any]] = []
    counts = {category: 0 for category in rankings}
    while any(count < per_category for count in counts.values()):
        made_selection = False
        for category in ("best", "worst", "typical"):
            if counts[category] >= per_category:
                continue
            candidate = next(
                (row for row in rankings[category] if not _overlaps(row, selected)),
                None,
            )
            if candidate is None:
                continue
            chosen = dict(candidate)
            chosen["category"] = category
            chosen["selection_reason"] = _selection_reason(chosen, category)
            selected.append(chosen)
            counts[category] += 1
            made_selection = True
        if not made_selection:
            break
    return selected


__all__ = ["measure_windows", "select_representative_windows"]