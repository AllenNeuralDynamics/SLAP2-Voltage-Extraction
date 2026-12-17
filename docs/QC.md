# Voltage QC

`slap2_voltage_extraction.qc` provides reusable scientific measurements and plots for a completed `experiment_summary.h5`. It writes one AIND-data-schema `QualityControl` JSON document plus PNG figures. It does not modify extracted traces or impose unvalidated scientific pass/fail thresholds.

## Usage

```bash
pip install ".[qc]"
slap2-voltage-qc /path/to/output/folder --output /path/to/qc
python -m slap2_voltage_extraction.qc /path/to/source_extraction/experiment_summary.h5
```

Python callers can use `generate_qc`, `analyze_voltage_summary`, `measure_windows`, `select_representative_windows`, and `build_quality_control` directly. `QCConfig` exposes candidate thresholds and representative-window settings.

The input reader accepts both the repository's ROI-major temporal arrays and GIAnT-style time-major arrays. It reads HDF5 lazily by ROI and never changes the source file.

## Artifacts

- `quality_control.json`: AIND-schema-compliant measurements, selected windows, figure references, configuration, and Pending human-review status.
- `global_summary.png`: ROI masks, full-session polarity-corrected traces, selected-window overlays, headline measurements, motion spans, and candidate counts.
- `full_session/PathN_raw_f0.png`: pooled-total and per-ROI raw fluorescence plotted against F0 across the complete available session.
- `full_session/PathN_photobleaching.png`: pooled-total and per-ROI F0 retention across the complete available session, normalized to the first 10%.
- `windows/PathN_best.png`: up to five lowest-artifact two-minute examples.
- `windows/PathN_worst.png`: up to five highest-artifact two-minute examples.
- `windows/PathN_typical.png`: up to five examples nearest the session's typical artifact profile.
- `signal_quality/PathN_signal_quality.png`: per-ROI validity, point noise, dynamic-range/noise, and candidate-event SNR.
- `events/spike_candidates.png`: strongest positive-going excursion waveforms.
- `events/step_candidates.png`: strongest sustained level-change waveforms.
- `roi_concordance.png`: exploratory all-ROI correlation matrices when a path has multiple ROIs.
- `trials/PathN_trial_NNN_summary.png`: optional legacy per-trial figures, generated only when `--max-trials` is specified.

No CSV or PDF artifacts are emitted. All retained numeric measurements are stored in `quality_control.json`.

## Representative windows

By default, QC measures overlapping 120-second windows every 60 seconds. Window measurements include valid-data and motion fractions, robust point noise, dF/F dynamic range, F0 drift, repeated extrema, candidate-step rate, and candidate-event SNR. Selection is relative to the session rather than based on unvalidated universal thresholds.

Best windows have the lowest combined artifact burden. Worst windows emphasize both average burden and a severe single failure so motion, noise, or drift is not diluted by otherwise normal measurements. Typical windows are nearest the multivariate center of the session. Selections do not overlap and include human-readable reasons in the JSON and figure titles. Short recordings use the complete available duration.

## Definitions

`dff` is already polarity-corrected by extraction, so positive excursions correspond to positive membrane-voltage deflections for both brightening and quenched indicators.

Spike candidates are positive peaks in a trace after subtracting a local median baseline. By default, the baseline window is 20 ms and both peak height and prominence must exceed six robust residual standard deviations. These are review candidates, not classified action potentials.

Step candidates compare adjacent 50 ms windows. Their scale is estimated from the complete distribution of window contrasts, and the default threshold is eight robust standard deviations. The median level change must independently exceed the same threshold.

`dff_noise_sigma` estimates high-frequency point noise from the MAD of adjacent finite differences. `dff_robust_std` describes total robust trace variation. `raw_drift_fraction` and `f0_drift_fraction` compare the first and last 10% of finite values, normalized by the overall median.

The full-session raw/F0 figure expresses both signals as a percentage of each trace's median F0 so pooled and per-ROI panels are visually comparable. The photobleaching figure expresses F0 as a percentage of its median during the first 10% of the session. These normalizations are display aids; the JSON retains untransformed descriptive drift measurements.

`near_motion` means a candidate falls within the configured motion-edge window, 25 ms by default. Derived NaNs are reported both inside and outside the stored motion mask so censoring integrity can be checked directly.

Event tables use `sample_in_path` and `time_in_path_s` for coordinates in the concatenated imaging path. `sample_in_trial` and `time_in_trial_s` restart at zero for each trial.

QC validates temporal array dimensions against ROI metadata and summed trial lengths before analysis. Trial epochs and motion masks must align with the trial table; malformed or ambiguous layouts fail instead of being inferred.

## Interpretation

The measurements are descriptive and carry `Pending` status for human review. No detected spikes can mean a quiet neuron, an insensitive recording, or a poor trace. Candidate events require waveform review. Sudden steps can reflect motion-correction failure or membrane instability, while slower fluorescence drift can also reflect bleaching or illumination changes.

Same-neuron agreement requires an external annotation mapping ROIs to cells. The unannotated all-ROI correlation table is exploratory and must not be used to infer cell identity.