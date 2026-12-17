"""Generate AIND quality-control JSON and figures from voltage extraction output."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

from .analysis import QCConfig, analyze_voltage_summary
from .io import VoltageSummary, find_voltage_summary
from .plots import (
    plot_candidate_summary,
    plot_concordance,
    plot_full_session_fluorescence,
    plot_global_summary,
    plot_photobleaching,
    plot_representative_windows,
    plot_signal_quality,
    plot_trial_summary,
)
from .schema import write_quality_control


def generate_qc(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: QCConfig | None = None,
    max_trials: int | None = None,
) -> dict[str, Any]:
    """Generate metrics and plots for one output folder or VoltageSummary file."""

    source = find_voltage_summary(input_path)
    destination = Path(output_dir).expanduser().resolve() if output_dir else source.parent / "qc"
    destination.mkdir(parents=True, exist_ok=True)
    for managed_directory in ("metrics", "trials", "events", "windows", "signal_quality", "full_session"):
        shutil.rmtree(destination / managed_directory, ignore_errors=True)
    for managed_file in ("global_summary.png", "roi_concordance.png", "quality_control.json"):
        (destination / managed_file).unlink(missing_ok=True)
    options = config or QCConfig()
    analysis = analyze_voltage_summary(source, options)
    artifacts: list[str] = []
    references: dict[str, str] = {}

    with VoltageSummary(source) as summary:
        global_path = plot_global_summary(summary, analysis, destination / "global_summary.png")
        artifacts.append(str(global_path))
        references["global_summary"] = global_path.relative_to(destination).as_posix()
        for path_name in summary.paths:
            fluorescence_path = plot_full_session_fluorescence(
                summary,
                path_name,
                destination / "full_session" / f"{path_name}_raw_f0.png",
            )
            photobleaching_path = plot_photobleaching(
                summary,
                path_name,
                destination / "full_session" / f"{path_name}_photobleaching.png",
            )
            artifacts.extend((str(fluorescence_path), str(photobleaching_path)))
            references[f"full_session_fluorescence:{path_name}"] = fluorescence_path.relative_to(destination).as_posix()
            references[f"photobleaching:{path_name}"] = photobleaching_path.relative_to(destination).as_posix()
            signal_path = plot_signal_quality(
                analysis,
                path_name,
                destination / "signal_quality" / f"{path_name}_signal_quality.png",
            )
            artifacts.append(str(signal_path))
            references[f"signal_quality:{path_name}"] = signal_path.relative_to(destination).as_posix()
            for category in ("best", "worst", "typical"):
                window_path = plot_representative_windows(
                    summary,
                    analysis,
                    path_name,
                    category,
                    destination / "windows" / f"{path_name}_{category}.png",
                )
                if window_path is not None:
                    artifacts.append(str(window_path))
                    references[f"windows:{path_name}:{category}"] = window_path.relative_to(destination).as_posix()
            trial_count = 0 if max_trials is None else min(
                len(summary.trial_slices(path_name)), max(0, int(max_trials))
            )
            for trial in range(trial_count):
                trial_path = plot_trial_summary(
                    summary,
                    analysis,
                    path_name,
                    trial,
                    destination / "trials" / f"{path_name}_trial_{trial + 1:03d}_summary.png",
                )
                artifacts.append(str(trial_path))
        spike_plot = plot_candidate_summary(
            summary,
            analysis["spike_candidates"],
            destination / "events" / "spike_candidates.png",
            title="Strongest positive-going excursion candidates",
            window_s=0.01,
        )
        step_plot = plot_candidate_summary(
            summary,
            analysis["step_candidates"],
            destination / "events" / "step_candidates.png",
            title="Strongest sustained step candidates",
            window_s=0.25,
        )
        concordance_plot = plot_concordance(analysis, destination / "roi_concordance.png")
        artifacts.extend(str(item) for item in (spike_plot, step_plot, concordance_plot) if item is not None)
        if spike_plot is not None:
            references["spike_candidates"] = spike_plot.relative_to(destination).as_posix()
        if step_plot is not None:
            references["step_candidates"] = step_plot.relative_to(destination).as_posix()
        if concordance_plot is not None:
            references["roi_concordance"] = concordance_plot.relative_to(destination).as_posix()
    quality_control_path = write_quality_control(
        analysis,
        options,
        references,
        destination / "quality_control.json",
    )
    artifacts.append(str(quality_control_path))
    return {
        "source": str(source),
        "output_dir": str(destination),
        "artifacts": artifacts,
        "analysis": analysis,
    }


__all__ = ["generate_qc"]