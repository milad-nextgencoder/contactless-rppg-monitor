# PulseVision AI â€” Contactless Physiological Research

**Investigational Research Software â€” Not an FDA-Cleared Medical Device**

A Windows-compatible CPU research platform for webcam-derived optical pulse rate, exploratory respiratory modulation and pulse-rate variability (PRV). The dashboard uses Python's standard HTTP server; the runtime stack remains OpenCV, MediaPipe, NumPy and SciPy. No neural training framework or web framework was added.

This release provides reproducible engineering tests and a reference-comparison workflow. It is **not clinically validated**, FDA-cleared, IEC 62304-certified, or ready for diagnostic use. Optical PRV is not ECG HRV, and LF/HF is not presented as a validated autonomic-balance measure. The previous stress classification has been disabled.

![Headless research dashboard preview, with no participant measurements](docs/assets/dashboard-desktop-v2.png)

The preview deliberately contains no participant data or simulated successful measurements.

## Architecture

```mermaid
flowchart LR
    Camera[Timestamped CPU webcam] --> ROI[Forehead and two cheek RGB traces]
    Camera --> Display[Display copy: LAB lift / denoise / clarity]
    Display --> Overlay[AA ROI outlines and display mirror]
    Overlay --> Video[MJPEG preview / Studio toggle]
    ROI --> Grid[Gap guard and PCHIP uniform grid]
    Grid --> Project[Independent POS / CHROM / GREEN per ROI]
    Project --> Quality[ROI spectral SQI and motion / light gates]
    Quality --> Fusion[SNR weighted polarity-aligned fusion]
    Fusion --> DSP[Butterworth and harmonic-aware rate estimation]
    DSP --> Vitals[PRV / respiration with duration gates]
    Vitals --> HUD[Local research HUD]
    Vitals --> Audit[UTC telemetry CSV and JSON audit]
    Protocol[Versioned protocol JSON] --> Grid
    Protocol --> Quality
    Recordings[Offline RGB / video / reference logs] --> Benchmark[Same window analyzer and agreement statistics]
```

Each ROI is independently projected and evaluated; noisy zones receive zero weight. Missing ROI samples are not interpolated across occlusion. Rejected windows clear the displayed metrics instead of preserving a stale value. PCHIP and sub-sample peak refinement improve numerical interpolation, but do not establish beat-timing accuracy.

## Run on Windows

From the repository root, use the existing environment that has the four runtime packages installed (for example `venv\Scripts\Activate.ps1` if that is your configured environment):

```powershell
python app.py
```

For a fresh environment, run `python -m venv .venv`, activate `.venv\Scripts\Activate.ps1`, then `python -m pip install -r requirements.txt`. All tests use standard-library `unittest`; no extra test framework is required. Download the model before a first camera run with `python -c "from check_camera import ensure_model_downloaded; ensure_model_downloaded()"`.

The dashboard opens at **http://127.0.0.1:8000**. Use steady diffuse lighting, keep your face in frame, and allow approximately 32 seconds for a full default window. Pulse-rate acquisition can begin after 4.5 seconds; exploratory PRV and respiration require at least 30 seconds. Choose POS, CHROM or GREEN from the selector. Mode changes and Reset Acquisition clear prior tracking. Export both Session Telemetry CSV and Clinical Audit Report JSON before exiting. No camera video is saved automatically.

```powershell
python app.py --protocol configs/default_protocol.json
python app.py --headless
python app.py --smoke-test
python app.py --headless --port 8001 --run-seconds 15
```

`--headless` serves the HUD without opening a camera or browser. `--smoke-test` performs a local HTTP telemetry round trip and exits. If the landmarker model is missing, `python check_camera.py` downloads it over verified HTTPS and runs the camera diagnostic. A physical webcam demonstration and reference-sensor study must be performed locally; automated checks here are headless.

`--no-browser` runs acquisition without opening a browser. `--port` supports an alternative port or `0` for an OS-assigned port. `--run-seconds` performs a bounded run and shuts down the server, camera worker, and stream handlers. Do not run two camera instances simultaneously.

## Studio camera, isolated from measurement

The **Studio Filter: ON/OFF** button controls only the preview. Measurement receives the camera-delivered BGR frame before any enhancement, overlay, or mirroring. The display branch performs LAB luminance CLAHE (1.6, 8Ã—8 tiles), smoothed adaptive gamma, reduced-resolution bilateral smoothing, a subtle unsharp mask, and a 48% processed / 52% full-resolution original blend. Thin antialiased ROI outlines and brackets are applied last. Toggling the filter does not reset the optical buffer or change the extraction algorithm.

The capture path requests 640Ã—480 at 30 FPS and a one-frame driver buffer. Set `frame_width=1280` and `frame_height=720` in a protocol to request HD; actual size and property support are exported. On Windows DirectShow, startup allows 45 automatic-exposure/white-balance frames to settle, then attempts a current-value lock only where supported. Unsupported or unknown controls retain/fall back to driver behavior. Driver readback and set results are evidence, not a guarantee of stability. Other backends are left unchanged instead of guessing their control semantics. Reopen acquisition after changing the lighting significantly.

Performance is measured by `python benchmarks/benchmark_display.py`, with results in `benchmarks/display_performance.json`. The target is under 8 ms/frame for enhancement alone at the default resolution; CPU load, resolution and scheduling can exceed it. The live HUD reports measured enhancement time. Capture, face tracking, overlays and JPEG encoding have separate costs. A software filter cannot recover a physiological signal from severe underexposure, motion blur or clipping.

## Protocols and audit trail

`configs/default_protocol.json` contains every `RPPGConfig` field, including version, sampling rate, filter bands, ROI priors, intensity gates, SQI threshold, acquisition duration and minimum metric durations. Load with `RPPGConfig.load_json(path)` and export with `config.export_json(path)`. Unsupported versions and invalid numeric configurations fail explicitly.

Default acquisition uses a 32-second window and 0.5-second update interval. **LF/HF is unavailable under the default protocol.** To explore it, export a protocol with `window_seconds=310.0` (and a slower update interval if needed); the estimator requires at least 300 seconds between valid interval timestamps and no rejected intervals. Longer windows cost more CPU and remain retrospective. Do not shorten the eligibility limits to make an unavailable metric appear.

Exports contain the protocol/hash, software/model hashes, dependency versions, UTC and relative timing, algorithm changes, reference-pair events, skipped capture-frame and failed-read counts, SQI rejections, and accepted/rejected time series. Data are retained in process memory until export; there is no claim of tamper-proof logging or clinical electronic-record compliance. Protect exported participant data under your study's policy.

The manual Watch / Reference BPM tool pairs one current accepted estimate per explicit click. It reports bias, MAE and descriptive 95% limits of agreement and rejects duplicate/stale pairs. A watch reading is not a synchronized clinical reference.

## Verification and benchmarking

```powershell
python -m unittest discover -s tests -v
python benchmarks/run_benchmark.py
python benchmarks/benchmark_display.py
python -c "import app; print('app import OK')"
python app.py --smoke-test
```

The benchmark writes `benchmarks/validation_report.md` and `benchmarks/validation_results.json`. A fixed seed covers six pulse rates (52â€“145 BPM), three simplified reflectance scales and four conditions (steady, forehead occlusion, motion, low light), totaling 72 windows per algorithm. Reflectance scaling is **not** a validated melanin model or evidence of demographic fairness. Error metrics use accepted finite pairs; all attempted windows remain in the coverage denominator. A successful benchmark exit means the runner completed, not that an accuracy criterion was met.

| Algorithm | Paired / total | Coverage % | MAE | RMSE | Bias | 95% LoA | r |
|---|---:|---:|---:|---:|---:|---|---:|
| POS | 36 / 72 | 50.000 | 0.011 | 0.015 | 0.000 | [-0.029, 0.029] | 1.000 |
| CHROM | 36 / 72 | 50.000 | 0.013 | 0.020 | -0.005 | [-0.043, 0.033] | 1.000 |
| GREEN | 36 / 72 | 50.000 | 19.002 | 34.269 | -18.166 | [-75.927, 39.596] | 0.552 |

POS/CHROM performance on this deliberately simplified generator must not be extrapolated to people. GREEN's periodic-lighting errors can pass spectral SQI; this is an important limitation of quality gating. Detailed condition/reflectance breakdowns, per-window estimates, protocol, source hashes, environment and Pearson p-values are in the JSON artifact.

Recorded comparisons:

```powershell
python benchmarks/run_benchmark.py --session recordings/rgb.csv --reference recordings/reference.csv --output-dir benchmarks/pilot
python benchmarks/run_benchmark.py --session recordings/session.mp4 --reference recordings/reference.csv --output-dir benchmarks/video-pilot
```

RGB inputs require `timestamp,r,g,b` and optional `motion`. Reference logs require `timestamp,bpm` on the same relative clock. The default nearest-reference tolerance is one second; `--reference-offset` adds a pre-specified time correction. Raw RGB/video reruns all algorithms; exported session CSV evaluates only the recorded mode. Video assumes constant FPS. See the validation protocol for alignment, gaps, reference averaging and repeated-measures limitations.

## Methods, study protocol and review evidence

- [Signal physics and equations](docs/SIGNAL_PHYSICS.md)
- [Pilot validation protocol and input schemas](docs/VALIDATION_PROTOCOL.md)
- [Requirements-to-tests traceability and residual risks](docs/TRACEABILITY.md)
- [Generated engineering benchmark report](benchmarks/validation_report.md)
- [Verification record](docs/VERIFICATION.md)
- [GitHub description and LinkedIn draft](docs/PUBLICATION.md)

`run_phase1.py` and `run_phase2.py` remain focused acquisition/waveform diagnostics. `run_phase3.py` is a compatibility launcher for the supported dashboard. They are retained to preserve existing entry points without duplicating the old stress-alert implementation.

## Scientific basis and limitations

The implementation uses the projection principles of [Wang et al., POS, IEEE TBME 2017](https://pubmed.ncbi.nlm.nih.gov/28113245/) and [de Haan & Jeanne, CHROM, IEEE TBME 2013](https://pubmed.ncbi.nlm.nih.gov/23744659/). HRV band conventions are drawn from the [ESC/NASPE Task Force, 1996](https://academic.oup.com/eurheartj/article-abstract/17/3/354/485572); agreement reporting follows [Bland & Altman, 1986](https://pubmed.ncbi.nlm.nih.gov/2868172/?dopt=Abstract). Implementation differences and assumptions are explicit in the methods document.

Motion, ambient flicker, low perfusion, skin melanin variance, facial occlusion, compression and auto-exposure can invalidate results. Harmonic suppression is heuristic; an absent fundamental cannot be recovered by guarantee. Rate gates can reject real rapid changes and may need an operator reset. The platform does not estimate SpOâ‚‚ or blood pressure, diagnose arrhythmia, classify stress, or establish clinical autonomic function. Human reference validation, subgroup analysis and institutional review remain outstanding.

## Publication and licensing

The source, synthetic reports, documentation and headless UI screenshot are prepared for review. Private recordings, browser profiles, secrets and downloaded model binaries are excluded by `.gitignore`. No repository has been pushed and no social-media post has been sent. No original-code license was present; rights remain with their respective owners until an authorized license is added. Do not describe the project as licensed open source or redistribute vendor model binaries without reviewing the applicable terms.

