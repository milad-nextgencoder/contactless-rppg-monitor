"""Deterministic synthetic engineering benchmark and timestamp-aligned recordings."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from benchmarks.clinical_metrics import clinical_metrics
from src.config import RPPGConfig
from src.dsp.pipeline import WindowAnalyzer
from src.dsp.resampler import resample_rgb_series


def synthetic_case(bpm, reflectance, condition, seed, duration=30, fs=30):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration*fs))/fs
    phase = 2*np.pi*bpm/60*t
    pulse = (1+0.15*np.sin(2*np.pi*0.25*t))*(np.sin(phase)+0.3*np.sin(2*phase))
    base = np.array([140,110,95])*reflectance
    illumination = 1+0.015*np.sin(2*np.pi*0.08*t)
    if condition in ("motion", "occlusion"):
        illumination += 0.06*np.sin(2*np.pi*0.95*t)
    traces = {}
    for name in ("forehead", "left_cheek", "right_cheek"):
        rgb = (base + reflectance*np.outer(pulse,[0.15,0.65,0.10]))*illumination[:,None]
        rgb += rng.normal(0,0.08,rgb.shape)
        if condition == "occlusion" and name == "forehead":
            rgb = rng.uniform(4,10,rgb.shape)
        if condition == "low_light":
            rgb *= 0.12
        if condition == "motion":
            rgb += rng.normal(0,0.6,rgb.shape)
        traces[name] = rgb
    motions = [0.03 if condition == "motion" else 0.001]*len(t)
    return traces, motions


def synthetic_benchmark(config, seed):
    rows = []
    case = 0
    for bpm in (52,65,78,100,120,145):
        for reflectance in (0.45,0.7,1.0):
            for condition in ("steady", "occlusion", "motion", "low_light"):
                traces, motions = synthetic_case(bpm, reflectance, condition, seed+case,
                                                 config.window_seconds, config.target_fs)
                for mode in ("POS", "CHROM", "GREEN"):
                    data = WindowAnalyzer(config).analyze(traces, mode, motions)
                    rows.append(dict(case=case, mode=mode, condition=condition, reflectance=reflectance,
                                     reference_bpm=bpm, estimate_bpm=data["bpm"],
                                     accepted=data["ready"] and data["is_reliable"],
                                     sqi=data["sqi_score"], roi_weights=data["roi_weights"]))
                case += 1
    return rows


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def reference_at(rows, timestamp, tolerance):
    times = np.array([float(r["timestamp"]) for r in rows])
    idx = int(np.argmin(np.abs(times-timestamp)))
    return float(rows[idx]["bpm"]) if abs(times[idx]-timestamp) <= tolerance else None


def recorded_benchmark(path, reference_path, config, tolerance, offset=0):
    reference = read_csv(reference_path)
    if not reference:
        raise ValueError("Reference CSV is empty")
    if not np.isfinite(tolerance) or tolerance < 0 or not np.isfinite(offset):
        raise ValueError("Reference tolerance must be nonnegative and offset finite")
    ref_values = np.array([[float(r["timestamp"]),float(r["bpm"])] for r in reference])
    if not np.isfinite(ref_values).all() or np.any(np.diff(ref_values[:,0]) <= 0) or np.any(ref_values[:,1] <= 0):
        raise ValueError("Reference needs increasing finite timestamps and positive finite BPM")
    rows = []
    if path.suffix.lower() == ".csv":
        source = read_csv(path)
        if not source:
            raise ValueError("Session CSV is empty")
        if "bpm" in source[0] and "r" not in source[0]:
            # Exported estimates cannot be rerun as other algorithms.
            for row in source:
                timestamp = float(row["elapsed_seconds"] if "elapsed_seconds" in row else row["timestamp"])
                if not np.isfinite(timestamp):
                    raise ValueError("Telemetry timestamps must be finite")
                ref = reference_at(reference, timestamp+offset, tolerance)
                rows.append(dict(mode=row.get("mode", "POS"), timestamp=timestamp,
                                 reference_bpm=ref, estimate_bpm=float(row["bpm"]) if row["bpm"] else None,
                                 accepted=row.get("ready", "True").lower() == "true" and
                                          row.get("is_reliable", "True").lower() == "true"))
            return rows
        samples = [(float(r["timestamp"]), {"forehead": np.array([float(r[c]) for c in ("r","g","b")])},
                    float(r.get("motion", 0))) for r in source]
    else:
        import cv2
        from src.capture.roi_extractor import FacialROIExtractor
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            capture.release()
            raise ValueError("Cannot read video or nominal FPS")
        extractor = None
        samples = []
        try:
            extractor = FacialROIExtractor(config)
            i = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = extractor.process_frame(frame, draw_overlay=False)
                samples.append((i/fps,result.roi_rgb_breakdown,result.motion_delta))
                i += 1
        finally:
            capture.release()
            if extractor:
                extractor.close()
    if len(samples) < 2:
        raise ValueError("At least two timestamped samples required")
    timestamps = np.array([s[0] for s in samples])
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Recording timestamps must be finite and strictly increasing")
    # Non-overlapping windows avoid treating overlap as independent agreement pairs.
    for end in np.arange(timestamps[0]+config.window_seconds, timestamps[-1]+1/config.target_fs+1e-7,
                         config.window_seconds):
        window = [s for s in samples if end-config.window_seconds <= s[0] < end]
        traces = {}
        if len(window)>1 and max(np.diff([s[0] for s in window])) <= config.max_gap_seconds:
            for name in config.roi_weights:
                if all(name in s[1] for s in window):
                    _, traces[name] = resample_rgb_series([s[0] for s in window],
                                                          [s[1][name] for s in window],config.target_fs)
        for mode in ("POS","CHROM","GREEN"):
            data = WindowAnalyzer(config).analyze(traces, mode, [s[2] for s in window])
            ref = reference_at(reference, end-config.window_seconds/2+offset, tolerance)
            rows.append(dict(mode=mode, timestamp=end-config.window_seconds/2, reference_bpm=ref,
                             estimate_bpm=data["bpm"], accepted=data["ready"] and data["is_reliable"]))
    if not rows:
        raise ValueError("Recording shorter than one full protocol window")
    return rows


def summarize(rows):
    return clinical_metrics([r["estimate_bpm"] if r["estimate_bpm"] is not None else np.nan for r in rows],
                            [r["reference_bpm"] if r["reference_bpm"] is not None else np.nan for r in rows],
                            [r["accepted"] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT/"configs/default_protocol.json")
    parser.add_argument("--session", type=Path, help="RGB CSV, exported telemetry CSV, or video")
    parser.add_argument("--reference", type=Path, help="CSV: timestamp,bpm; shared relative seconds")
    parser.add_argument("--reference-tolerance", type=float, default=1.0)
    parser.add_argument("--reference-offset", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks")
    args = parser.parse_args()
    if bool(args.session) != bool(args.reference):
        parser.error("--session and --reference must be provided together")
    config = RPPGConfig.load_json(args.protocol)
    rows = (recorded_benchmark(args.session,args.reference,config,args.reference_tolerance,args.reference_offset)
            if args.session else synthetic_benchmark(config,args.seed))
    summary = {mode:summarize([r for r in rows if r["mode"]==mode]) for mode in ("POS","CHROM","GREEN")}
    conditions = {f"{mode}/{condition}":summarize([r for r in rows if r["mode"]==mode and r.get("condition")==condition])
                  for mode in summary for condition in sorted({r["condition"] for r in rows if "condition" in r})}
    reflectances = {f"{mode}/{reflectance}":summarize([r for r in rows if r["mode"]==mode and r.get("reflectance")==reflectance])
                    for mode in summary for reflectance in sorted({r["reflectance"] for r in rows if "reflectance" in r})}
    report = dict(schema_version="1.0.0", dataset="recorded" if args.session else "synthetic",
                  seed=args.seed, protocol=config.to_dict(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, summary=summary,
                  by_condition=conditions, by_reflectance=reflectances, windows=rows,
                  protocol_sha256=hashlib.sha256(json.dumps(config.to_dict(),sort_keys=True).encode()).hexdigest(),
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((ROOT/"src").rglob("*.py"))+sorted((ROOT/"benchmarks").glob("*.py"))},
                  input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (args.session,args.reference) if p},
                  reference_tolerance_seconds=args.reference_tolerance, reference_offset_seconds=args.reference_offset)
    lines = ["# PulseVision engineering validation", "", "Investigational Research Software — Not an FDA-Cleared Medical Device", "",
             f"Dataset: {report['dataset']}; seed: {args.seed}. Differences = estimate − reference (BPM).", "",
             "| Algorithm | Paired / total | Coverage % | MAE | RMSE | Bias | 95% LoA | r |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    def fmt(x):
        return "NA" if x is None else f"{x:.3f}"
    for mode, m in summary.items():
        lines.append(f"| {mode} | {m['paired_windows']} / {m['total_windows']} | {fmt(m['sqi_coverage_pct'])} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['mean_bias'])} | [{fmt(m['loa_lower'])}, {fmt(m['loa_upper'])}] | {fmt(m['pearson_r'])} |")
    lines += ["", "These are engineering agreement statistics, not clinical validation or evidence of demographic fairness.",
              "Synthetic reflectance scaling is not a validated melanin/skin optics model. Six rates (52–145 BPM), three reflectance scales and four conditions yield 72 windows per algorithm.",
              "Rejected windows remain in the coverage denominator. Error metrics use accepted finite pairs only. JSON includes per-condition results, every window, Pearson p-values and protocol provenance.",
              "A spectral SQI can accept periodic nonphysiological interference. Coverage and error must be interpreted together.",
              "Recorded video uses nominal constant FPS; variable-frame-rate video must be converted with verified timing or supplied as timestamped RGB CSV.",
              "Reference alignment uses nearest sample within the specified tolerance at each window midpoint (exported telemetry: update time). No extrapolation.",
              "Repeated windows/subjects require clustered agreement inference; these descriptive LoA are not confidence intervals or clinical equivalence thresholds."]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"validation_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (args.output_dir/"validation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[6:11]))


if __name__ == "__main__":
    main()
