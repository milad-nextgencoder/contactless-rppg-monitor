# Pilot reference-comparison protocol

**Investigational Research Software — Not an FDA-Cleared Medical Device**

This is a proposed research workflow, not an approved IRB protocol, NIH certification, FDA clearance, or evidence of clinical equivalence. Obtain the institution's applicable human-subjects review, consent, privacy and data-management determinations before participant acquisition. Do not use estimates for treatment, triage or diagnosis.

## Preparation and reproducibility

1. Assign a study ID, protocol version, operator, camera model, reference instrument/firmware and calibration status. Record the software source archive or commit, Python and dependency versions, OS and model hash. Session JSON includes protocol settings/hash, source-file hashes, model hash and environment versions. There is no repository history available in this supplied workspace, so archive source with the report.
2. Run `python -m unittest discover -s tests -v`, `python benchmarks/run_benchmark.py`, and `python app.py --smoke-test`. Preserve the outputs and generated reports. Predefine performance thresholds, exclusions, subgroup analyses and stopping rules before collecting evaluation data. Do not tune SQI on the held-out evaluation cohort.
3. Use a stable RGB camera at nominal 640×480 and 30 FPS or better, no beauty filters, and a fixed mount. A starting setup is 0.5–1.0 m face-to-camera distance and diffuse 300–700 lux at the face, measured with a lux meter. These are proposed acquisition controls, not validated operating limits. Log actual lux, distance, resolution, exposure/gain/white balance and camera processing settings.
4. Check achieved processed FPS and timestamp gaps. Request stable exposure, but verify the driver actually applies settings; OpenCV property setters may be ignored. Disable automatic exposure/white balance when supported, then keep settings fixed per run. Avoid backlighting, saturated highlights, mains/PWM flicker and display illumination. Camera timestamps are host receipt times and have uncharacterized exposure latency.
5. Use a synchronized ECG reference with retained R peaks for HRV/PRV comparison. A validated pulse oximeter or reference PPG can support pulse-rate comparison, with documented averaging, signal quality and delay, but its displayed BPM is insufficient to validate beat intervals. Use a respiratory belt or another suitable synchronized breathing reference for respiration validation. A consumer watch manually entered in the HUD is exploratory only.

## Acquisition and alignment

1. Obtain a stationary baseline after a pre-specified acclimation period. Record at least five minutes per stationary segment for frequency-domain HRV comparisons. Configure a 310-second window if exploring the built-in LF/HF implementation; zero-phase sliding estimates remain retrospective. Increase update interval if CPU load requires it, and record the change.
2. Synchronize camera and reference clocks using a common event or hardware trigger visible in both streams. Measure clock drift and reference display lag. Pre-specify the signed offset; do not optimize alignment to minimize error on the evaluation data. Save reference timestamps in seconds on the session's relative clock.
3. Capture planned conditions: steady lighting, measured light changes, controlled head motion, partial ROI occlusion and safe activity/recovery under the institution's approved procedure. Include a representative participant population, record a validated skin-tone assessment independently of camera RGB, and account for age, perfusion and relevant clinical factors. Do not infer race or skin type from this program's RGB intensity.
4. Preserve failed acquisitions and quality rejections with reasons. Export Session Telemetry CSV and Clinical Audit Report JSON before stopping the server. Exports contain accepted and rejected analysis windows, UTC timestamps, relative window bounds, modes, SQI, PRV fields and frame counters. Audit events include mode/reset actions and explicit manual reference pairs. Logs are in memory until export and are neither durable nor tamper-evident. Raw identifiable video is not recorded by this dashboard; any separately recorded video requires consent, secure storage, access controls and an institutional retention policy.
5. For clinical analysis, use reference measurements averaged over the same pre-specified optical window, with reference-quality screening independent of the optical SQI. The built-in generic reader selects the nearest reference record at the window midpoint (within tolerance); supply appropriately aggregated reference values at those times. It does not perform ECG preprocessing or correct sensor delays automatically.

## Offline input contracts

RGB CSV (single measured ROI; all three algorithms rerun):

```csv
timestamp,r,g,b,motion
0.000,140.1,110.3,95.1,0.001
0.033333,140.2,110.4,95.2,0.001
```

Timestamps must be finite, strictly increasing relative seconds. `motion` is optional normalized landmark displacement (default zero means **unmeasured**, not proven motion-free). Supply all rows, not a quality-filtered subset. This format treats the RGB trace as a single forehead ROI; it cannot validate multi-ROI fusion. The video path extracts all three ROIs and assumes nominal constant FPS. Variable-frame-rate or uncertain-timestamp video is unsuitable without a verified timing conversion.

Reference CSV:

```csv
timestamp,bpm
16.0,72.3
48.0,73.1
```

Commands, from the repository root:

```powershell
python app.py --protocol configs/default_protocol.json
python benchmarks/run_benchmark.py --session recordings/rgb.csv --reference recordings/reference.csv --reference-tolerance 1 --reference-offset 0 --output-dir benchmarks/pilot
python benchmarks/run_benchmark.py --session recordings/session.mp4 --reference recordings/reference.csv --output-dir benchmarks/video-pilot
python benchmarks/run_benchmark.py --session recordings/pulsevision-session.csv --reference recordings/reference.csv --output-dir benchmarks/telemetry-pilot
```

Raw RGB/video uses nonoverlapping full protocol windows. Exported telemetry is evaluated only in its recorded algorithm mode; it cannot be used to manufacture a POS/CHROM/GREEN comparison. Telemetry pairs use update timestamps and retain overlapping windows, so report this distinction and do not treat their Pearson p-values as independent-sample evidence. Missing reference matches remain unmatched rather than extrapolated. Empty/short recordings fail explicitly.

## Analysis and reporting

Report dataset provenance, enrollment/withdrawal counts, attempted/accepted/matched windows and coverage with every error metric. Stratify by participant and acquisition conditions, including independently assessed skin tone and perfusion, rather than pooling away failures. Calculate MAE, RMSE, signed bias and LoA, inspect difference-versus-mean plots for proportional bias/heteroscedasticity, and use subject-level confidence intervals or a repeated-measures agreement model. Correlation alone is insufficient. Justify a sample size based on desired uncertainty of agreement estimates with a biostatistician.

Predefine beat-matching tolerance and independent artifact adjudication for ECG/PRV comparisons. Compare RMSSD, SDNN and pNN50 on equal-duration accepted segments; report missing/rejected intervals and reference arrhythmias. Assess breathing separately against the respiration reference. The automated RGB cohort validates only pulse-rate engineering recovery; analytical tests verify PRV formulas and simulated modulation behavior, not human HRV or respiration accuracy.

## Known limitations and residual risks

Motion, ambient flicker, low perfusion, skin melanin variance, facial hair, occlusion, makeup, camera compression and auto-exposure can distort pulse signals. Lower reflectance can reduce optical SNR and lead to inequitable rejection. Synthetic reflectance multipliers are not demographic evidence. Quality gating can still accept periodic interference, as GREEN benchmark errors illustrate. PCHIP and parabolic refinement do not create temporal information beyond the camera. Fundamental suppression and rate gating are heuristics, cannot guarantee freedom from octave errors, and can reject true rapid changes. Rate gates require operator reset for persistent transitions. PRV is not ECG HRV; LF/HF does not establish autonomic balance. No independent clinical cohort, webcam accuracy study or prospective safety validation is included.
