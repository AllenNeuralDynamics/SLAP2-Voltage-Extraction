"""Serialize Voltex measurements with the AIND quality-control schema."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import QCConfig


EVALUATOR = "Automated SLAP2 Voltex QC"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def build_quality_control(
    analysis: dict[str, Any],
    config: QCConfig,
    references: dict[str, str],
):
    """Build a validated AIND ``QualityControl`` model."""

    try:
        from aind_data_schema.core.quality_control import (
            QCMetric,
            QCStatus,
            QualityControl,
            Stage,
            Status,
        )
        from aind_data_schema_models.modalities import Modality
    except ImportError as exc:
        raise ImportError(
            "Voltage QC requires aind-data-schema; install slap2-voltage-extraction[qc]"
        ) from exc

    timestamp = datetime.now(timezone.utc)

    def metric(
        name: str,
        value: Any,
        *,
        tags: list[str],
        reference: str | None = None,
        description: str,
    ):
        return QCMetric(
            name=name,
            modality=Modality.POPHYS,
            stage=Stage.ANALYSIS,
            value=_json_safe(value),
            status_history=[
                QCStatus(
                    evaluator=EVALUATOR,
                    status=Status.PENDING,
                    timestamp=timestamp,
                )
            ],
            description=description,
            reference=reference,
            tags={
                f"tag_{index}": tag
                for index, tag in enumerate(["voltage", *tags], start=1)
            },
        )

    metrics = [
        metric(
            "Voltex QC configuration",
            {
                "summary": analysis["summary"][0],
                "parameters": asdict(config),
            },
            tags=["configuration"],
            description="Source summary and exact settings used to generate voltage QC.",
        )
    ]
    for path_row in analysis["paths"]:
        path_name = str(path_row["path"])
        path_rois = [row for row in analysis["roi_metrics"] if row["path"] == path_name]
        path_trials = [row for row in analysis["trial_metrics"] if row["path"] == path_name]
        path_windows = [row for row in analysis["window_metrics"] if row["path"] == path_name]
        selected = [row for row in analysis["selected_windows"] if row["path"] == path_name]
        path_spikes = [row for row in analysis["spike_candidates"] if row["path"] == path_name]
        path_steps = [row for row in analysis["step_candidates"] if row["path"] == path_name]
        path_concordance = [row for row in analysis["roi_concordance"] if row["path"] == path_name]
        metrics.append(
            metric(
                f"{path_name} session overview",
                path_row,
                tags=[path_name, "session_overview"],
                reference=references.get("global_summary"),
                description="Session dimensions, validity, motion burden, and aggregate signal statistics.",
            )
        )
        metrics.append(
            metric(
                f"{path_name} signal quality",
                path_rois,
                tags=[path_name, "signal_quality"],
                reference=references.get(f"signal_quality:{path_name}"),
                description="Per-ROI validity, baseline stability, point noise, dynamic range, and candidate-event SNR.",
            )
        )
        metrics.append(
            metric(
                f"{path_name} full-session fluorescence",
                path_rois,
                tags=[path_name, "full_session", "fluorescence"],
                reference=references.get(f"full_session_fluorescence:{path_name}"),
                description="Pooled and per-ROI raw fluorescence shown against F0 across the entire available session.",
            )
        )
        metrics.append(
            metric(
                f"{path_name} photobleaching",
                [
                    {
                        "roi": row["roi"],
                        "raw_drift_fraction": row["raw_drift_fraction"],
                        "f0_drift_fraction": row["f0_drift_fraction"],
                    }
                    for row in path_rois
                ],
                tags=[path_name, "full_session", "photobleaching"],
                reference=references.get(f"photobleaching:{path_name}"),
                description="Per-ROI full-session F0 retention with first-to-last raw and baseline drift measurements.",
            )
        )
        metrics.append(
            metric(
                f"{path_name} trial metrics",
                path_trials,
                tags=[path_name, "trials"],
                description="Per-trial descriptive signal and candidate-event measurements.",
            )
        )
        metrics.append(
            metric(
                f"{path_name} window measurements",
                path_windows,
                tags=[path_name, "windows"],
                reference=references.get("global_summary"),
                description="Measurements for candidate review windows used for representative selection.",
            )
        )
        for category in ("best", "worst", "typical"):
            category_rows = [row for row in selected if row["category"] == category]
            if category_rows:
                metrics.append(
                    metric(
                        f"{path_name} {category} representative windows",
                        category_rows,
                        tags=[path_name, "representative_windows", category],
                        reference=references.get(f"windows:{path_name}:{category}"),
                        description=(
                            "Selected configured-duration review windows with measurements and human-readable selection reasons."
                        ),
                    )
                )
        metrics.append(
            metric(
                f"{path_name} candidate events",
                {"positive_excursions": path_spikes, "steps": path_steps},
                tags=[path_name, "candidate_events"],
                reference=(
                    references.get("spike_candidates")
                    or references.get("step_candidates")
                ),
                description="Unclassified positive-excursion and sustained-step candidates for human review.",
            )
        )
        if path_concordance:
            metrics.append(
                metric(
                    f"{path_name} ROI concordance",
                    path_concordance,
                    tags=[path_name, "roi_concordance"],
                    reference=references.get("roi_concordance"),
                    description="Exploratory pairwise ROI correlation; not a same-cell assignment.",
                )
            )
    return QualityControl(
        metrics=metrics,
        default_grouping=["voltage"],
        notes=(
            "Automated descriptive QC. Metrics remain Pending until reviewed by a human; "
            "no scientific pass/fail thresholds are imposed."
        ),
    )


def write_quality_control(
    analysis: dict[str, Any],
    config: QCConfig,
    references: dict[str, str],
    output: str | Path,
) -> Path:
    """Validate and write one AIND quality-control JSON document."""

    quality_control = build_quality_control(analysis, config, references)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(quality_control.model_dump_json(indent=2), encoding="utf-8")
    json.loads(destination.read_text(encoding="utf-8"))
    return destination


__all__ = ["build_quality_control", "write_quality_control"]