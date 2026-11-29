# Research engineering traceability

**Investigational Research Software — Not an FDA-Cleared Medical Device**

This lightweight traceability record supports review. It is not an IEC 62304 conformity assessment, a complete quality system, a software safety classification or FDA submission. [IEC 62304's recognized scope](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfstandards/detail.cfm?standard__identification_no=38829) covers medical-device software lifecycle processes; a test suite alone does not satisfy that scope. [FDA software-validation guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/general-principles-software-validation) provides broader validation principles.

| Requirement / risk | Implementation / control | Verification evidence |
|---|---|---|
| R01: irregular sampling corrupts pulse timing | PCHIP, finite input checks, short linear fallback; live gap reset | `TestProtocolAndResampling.test_pchip_bounds_duplicate_sort_and_short_fallback` |
| R02: occluded ROI dominates signal | Independent ROI projection, lighting/motion gates, SNR fusion | `TestROIQuality.test_occluded_forehead_excluded`, `test_glare_shadow_pixels` |
| R03: noise appears as a vital | Null/unready telemetry for rejected windows | `test_no_accepted_signal_never_publishes_vitals`, `test_motion_and_low_light_hard_gates` |
| R04: octave/rate discontinuity | Fundamental candidate check; live change rejection | `TestRPPGSignalPipeline.test_rates_and_second_harmonic`, `test_rate_gate_rejects_octave_jump` |
| R05: invalid PRV or frequency inference | Adjacent-valid interval differences, minimum durations, no stress classifier | `TestVariability` analytical, constant-rate, spectral, duration and respiration tests |
| R06: misleading agreement math | Signed differences, sample SD, explicit missing pairs and coverage | `TestClinicalMetrics` |
| R07: nonreproducible experiments | Versioned validated protocol, environment/source/model hashes | `test_protocol_roundtrip`, `test_audit_rejections_and_csv` |
| R08: invalid API state / duplicate reference | Validated control JSON; explicit reference pairing with sequence ID | `TestServerAPI` |
| R09: silent reference extrapolation or invented algorithm comparison | Timestamp tolerance, recorded-mode preservation | `TestRecordedBenchmarks` |
| R10: unverified clinical claims | Investigational banner, disabled stress fields, limitations in HUD/docs | `TestServerAPI.test_home_and_schema`; document review |
| R11: cosmetic processing contaminates optical signal | Strict original-frame measurement / copied display branches | `TestDisplayEnhancer.test_roi_rgb_identical_before_after_display_operations`, `TestRawCapture.test_capture_never_mirrors_and_read_is_owned_copy` |
| R12: camera filters add noise, clipping or cost | Luminance-only processing at reduced size, original-image blend, measured latency | `TestDisplayEnhancer`, `benchmarks/benchmark_display.py` |
| R13: incorrect camera control creates underexposure | Backend-specific warm-up/current-value lock with support logging | `TestRawCapture.test_camera_settles_before_locking_current_values`, `test_unknown_backend_does_not_guess_exposure_values` |
| R14: MJPEG prevents process exit or control changes invalidate signals | Stream stop event, bounded CLI run, independent filter control | `TestHeadlessIntegration.test_cli_controls_stream_and_clean_shutdown`, `TestServerAPI.test_filter_toggle_is_audited_without_resetting_acquisition` |

All tests run through `python -m unittest discover -s tests -v`. Generated `benchmarks/validation_results.json` retains every attempted synthetic window and `validation_report.md` summarizes agreement. These evidence sources must be re-generated after signal-processing or protocol changes. The benchmark exits successfully when execution/report generation succeeds; it does not imply a clinical acceptance threshold was met.

Residual risks: periodic artifacts may pass SQI; true abrupt rate changes may remain gated; short PRV windows are not standard ECG HRV; video timing and camera hardware have not been validated; missing spatial ROIs are conservatively excluded for a full window; short RGB resampling alone does not reject long gaps; local HTTP has no authentication/TLS and is intended only on trusted loopback. Exported data may be sensitive and require institutional handling. Session logs do not survive process loss until explicitly exported. Before any medical-device intended use, perform formal risk management, configuration/change control, independent verification, usability/security assessment and prospective clinical validation under the applicable quality system.

Legacy `run_phase1.py` and `run_phase2.py` remain acquisition/waveform diagnostics; they are not the quality-gated validation platform. `run_phase3.py` now forwards to the supported dashboard, eliminating the old unsupported stress-alert workflow.
