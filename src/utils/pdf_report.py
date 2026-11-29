"""Single-page medical-record-style PDF generator for PulseVision AI."""

from __future__ import annotations

import io
import math
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf, PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

_RENDER_LOCK = threading.Lock()

NAVY = "#0F2942"
SLATE_DARK = "#1E293B"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
CARD_BG = "#F8FAFC"
ALT_ROW = "#F1F5F9"
TEAL = "#0D9488"
TEAL_LIGHT = "#CCFBF1"
INDIGO = "#4F46E5"
AMBER_BG = "#FEF3C7"
AMBER_BORDER = "#D97706"
AMBER_TEXT = "#92400E"
RED = "#B91C1C"
GRID_PINK = "#F3E5E5"

DISCLAIMER_TEXT = (
    "INVESTIGATIONAL RESEARCH RECORD ? NOT AN FDA-CLEARED MEDICAL DEVICE OR CLINICAL DIAGNOSIS"
)


def _ok(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt(val: Any, decimals: int = 1, suffix: str = "", fallback: str = "--") -> str:
    if not _ok(val):
        return fallback
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_dur(seconds: Any) -> str:
    if not _ok(seconds):
        return "--"
    total = max(0, int(round(float(seconds))))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m {secs:02d}s" if hrs else f"{mins}m {secs:02d}s"


def _fmt_utc(iso_str: Optional[str]) -> str:
    if not iso_str:
        return "--"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return str(iso_str)[:19]


def _event_ts(ev: Dict[str, Any]) -> str:
    return _fmt_utc(ev.get("utc_timestamp") or ev.get("utc"))


def _format_event_short(ev: Dict[str, Any]) -> str:
    ts = _event_ts(ev)[11:19]
    act = str(ev.get("action", "ev"))
    if act == "add_bookmark":
        lbl = str(ev.get("label", "")).strip()
        bpm = ev.get("bpm")
        return f"{ts} bookmark:{lbl}" + (f"({float(bpm):.0f}bpm)" if _ok(bpm) else "")
    if act == "add_reference":
        return f"{ts} ref:{_fmt(ev.get('reference_bpm'), 0)}bpm"
    return f"{ts} {act}"


def _series(rows: Sequence[Dict[str, Any]], key: str, accepted_only: bool = True) -> List[float]:
    out: List[float] = []
    for r in rows:
        if accepted_only and not r.get("ready", False):
            continue
        v = r.get(key)
        if _ok(v):
            out.append(float(v))
    return out


def _stats(vals: Sequence[float], decimals: int = 1) -> Tuple[str, str]:
    if not vals:
        return "--", "--"
    arr = np.asarray(vals, dtype=float)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return f"{float(np.mean(arr)):.{decimals}f} ? {sd:.{decimals}f}", f"{float(np.min(arr)):.{decimals}f}?{float(np.max(arr)):.{decimals}f}"


def _latest(rows: Sequence[Dict[str, Any]], latest: Dict[str, Any], key: str) -> Any:
    if latest.get("ready") and _ok(latest.get(key)):
        return latest.get(key)
    for r in reversed(rows):
        if r.get("ready") and _ok(r.get(key)):
            return r.get(key)
    return latest.get(key) if _ok(latest.get(key)) else None


def _box(fig: Figure, x: float, y: float, w: float, h: float, fc: str = CARD_BG, ec: str = BORDER) -> None:
    fig.patches.append(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=fc, edgecolor=ec, linewidth=0.65, transform=fig.transFigure, clip_on=False,
        )
    )


def _sec(fig: Figure, x: float, y: float, title: str, note: str = "") -> None:
    fig.text(x, y, title.upper(), fontsize=7.2, fontweight="bold", color=NAVY, va="bottom")
    if note:
        fig.text(0.96, y, note, fontsize=6.3, color=MUTED, va="bottom", ha="right")
    fig.patches.append(
        Rectangle((x, y - 0.0025), 0.96 - x, 0.001, facecolor=NAVY, edgecolor="none", alpha=0.25, transform=fig.transFigure)
    )


def _build_page(
    report: Dict[str, Any],
    latest: Dict[str, Any],
    elapsed_seconds: float,
    reference_metrics: Optional[Dict[str, Any]],
) -> Figure:
    fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")
    FigureCanvasPdf(fig)

    meta = report.get("metadata", {})
    protocol = meta.get("protocol", {})
    rows: List[Dict[str, Any]] = list(report.get("telemetry", []))
    events: List[Dict[str, Any]] = list(report.get("events", []))
    session_id = str(meta.get("session_id", "UNKNOWN"))
    proto_ver = str(meta.get("protocol_version", "unknown"))
    exported_utc = _fmt_utc(report.get("exported_utc"))
    started_utc = _fmt_utc(meta.get("started_utc"))

    total_win = len(rows)
    acc_win = sum(1 for r in rows if r.get("ready", False))
    rej_win = total_win - acc_win
    abst_win = sum(1 for r in rows if r.get("abstained", False))
    acc_pct = (100.0 * acc_win / total_win) if total_win > 0 else 0.0

    # Header
    fig.patches.append(Rectangle((0.0, 0.946), 1.0, 0.054, facecolor=NAVY, edgecolor="none", transform=fig.transFigure))
    fig.patches.append(Rectangle((0.0, 0.943), 1.0, 0.003, facecolor=TEAL, edgecolor="none", transform=fig.transFigure))
    fig.text(0.04, 0.979, "PULSEVISION AI ? CLINICAL AUDIT & TELEMETRY RECORD", fontsize=10.8, fontweight="bold", color="white", va="center")
    fig.text(0.04, 0.957, "SINGLE-PAGE CONTACTLESS rPPG MEDICAL RECORD", fontsize=6.8, color="#CBD5E1", va="center")
    fig.text(0.96, 0.979, f"RECORD: {session_id[:16].upper()}", fontsize=7.2, fontweight="bold", color="#99F6E4", va="center", ha="right")
    fig.text(0.96, 0.957, f"EXPORTED: {exported_utc}", fontsize=6.5, color="#E2E8F0", va="center", ha="right")

    # Disclaimer
    _box(fig, 0.04, 0.916, 0.92, 0.021, fc=AMBER_BG, ec=AMBER_BORDER)
    fig.text(0.50, 0.9265, DISCLAIMER_TEXT, fontsize=6.5, fontweight="bold", color=AMBER_TEXT, va="center", ha="center")

    # 1. Session Metadata
    _sec(fig, 0.04, 0.896, "1. Session & Encounter Record", f"Windows: {total_win} ({acc_win} accepted / {acc_pct:.0f}%)")
    _box(fig, 0.04, 0.838, 0.92, 0.053)
    cam = meta.get("camera_settings", {}) or {}
    cam_str = f"{cam.get('width', '?')}x{cam.get('height', '?')} @ {_fmt(cam.get('fps'), 1, ' fps')}" if cam else f"{protocol.get('frame_width', '?')}x{protocol.get('frame_height', '?')}"
    mode = str(latest.get("mode") or (rows[-1].get("mode") if rows else "POS"))

    left_m = [f"Session ID : {session_id[:24]}", f"Started    : {started_utc}", f"Duration   : {_fmt_dur(elapsed_seconds)}  |  Mode: {mode}"]
    right_m = [
        f"Camera     : {cam_str}  |  StudioFilter: {'ON' if latest.get('studio_filter', True) else 'OFF'}",
        f"Window / Fs: {_fmt(protocol.get('window_seconds', 12.0), 0, 's')} / {_fmt(protocol.get('target_fs', 30.0), 0, 'Hz')}  |  SQI Gate: {protocol.get('min_reliable_sqi', 50)}%",
        f"Rejected   : {rej_win}  |  Abstained: {abst_win}  |  Protocol: {proto_ver}",
    ]
    for i, (lt, rt) in enumerate(zip(left_m, right_m)):
        y = 0.878 - i * 0.015
        fig.text(0.05, y, lt, fontsize=6.4, color=SLATE_DARK, va="center")
        fig.text(0.51, y, rt, fontsize=6.4, color=SLATE_DARK, va="center")

    # 2. Vitals & HRV Table
    _sec(fig, 0.04, 0.818, "2. Vitals, Optical Quality & Heart Rate Variability", "Latest accepted vs. session summary")
    cols = [0.048, 0.345, 0.525, 0.695, 0.835]
    heads = ["PARAMETER", "LATEST", "MEAN ? SD", "MIN?MAX", "NOTES"]
    hy = 0.799
    fig.patches.append(Rectangle((0.04, hy - 0.007), 0.92, 0.016, facecolor=NAVY, edgecolor="none", transform=fig.transFigure))
    for cx, h in zip(cols, heads):
        fig.text(cx, hy + 0.001, h, fontsize=6.2, fontweight="bold", color="white", va="center")

    lbpm = _latest(rows, latest, "bpm")
    lci = _latest(rows, latest, "bpm_uncertainty")
    bpm_disp = f"{_fmt(lbpm, 1)} ? {_fmt(lci, 1)}" if _ok(lbpm) and _ok(lci) else _fmt(lbpm, 1)

    vrows = [
        ("Heart Rate (Fused / Primary)", bpm_disp, *_stats(_series(rows, "bpm"), 1), "BPM (95% CI)"),
        ("Respiration Rate", _fmt(_latest(rows, latest, "respiration_brpm"), 1), *_stats(_series(rows, "respiration_brpm"), 1), "BrPM"),
        ("Signal Quality Index (SQI)", _fmt(_latest(rows, latest, "sqi_score"), 1, "%"), *_stats(_series(rows, "sqi_score", False), 1), "%"),
        ("Optical SNR", _fmt(_latest(rows, latest, "snr_db"), 1, " dB"), *_stats(_series(rows, "snr_db", False), 1), "dB"),
        ("HRV ? RMSSD / SDNN", f"{_fmt(_latest(rows, latest, 'rmssd_ms'), 0)} / {_fmt(_latest(rows, latest, 'sdnn_ms'), 0)}", *_stats(_series(rows, "rmssd_ms"), 0), "ms"),
        ("HRV ? pNN50 / LF:HF", f"{_fmt(_latest(rows, latest, 'pnn50_pct'), 0, '%')} / {_fmt(_latest(rows, latest, 'lf_hf_ratio'), 2)}", *_stats(_series(rows, "lf_hf_ratio"), 2), "% / ratio"),
        ("Exploratory Stress Index", _fmt(_latest(rows, latest, "stress_score"), 0), *_stats(_series(rows, "stress_score"), 0), "NOT VALIDATED"),
    ]
    rh = 0.0155
    for i, rvals in enumerate(vrows):
        ry = hy - 0.015 - i * rh
        if i % 2 == 1:
            fig.patches.append(Rectangle((0.04, ry - 0.0065), 0.92, rh, facecolor=ALT_ROW, edgecolor="none", transform=fig.transFigure))
        for cidx, (cx, val) in enumerate(zip(cols, rvals)):
            fig.text(
                cx, ry + 0.001, str(val), fontsize=6.3,
                fontweight="bold" if cidx in (0, 1) else "normal",
                color=AMBER_TEXT if (i == 6 and cidx == 4) else (NAVY if cidx == 1 else SLATE_DARK),
                va="center",
            )
    tbl_bot = hy - 0.015 - (len(vrows) - 1) * rh - 0.0065
    fig.patches.append(Rectangle((0.04, tbl_bot), 0.92, (hy + 0.009) - tbl_bot, facecolor="none", edgecolor=BORDER, linewidth=0.65, transform=fig.transFigure))

    # 3. Dual-Engine & ROI SQI
    sec3_y = tbl_bot - 0.018
    _sec(fig, 0.04, sec3_y, "3. Dual-Engine Fusion & Facial ROI Signal Quality")
    card_h = 0.072
    card_y = sec3_y - card_h - 0.006
    _box(fig, 0.04, card_y, 0.45, card_h)
    _box(fig, 0.51, card_y, 0.45, card_h)

    disag = _series(rows, "disagreement_bpm", False)
    n_ms = _series(rows, "neural_inference_ms", False)
    fig.text(0.05, card_y + 0.058, f"Classical: {_fmt(latest.get('classical_bpm'), 1, ' BPM')} ({_fmt(latest.get('classical_snr_db'), 1, ' dB')})", fontsize=6.3, color=SLATE_DARK)
    fig.text(0.05, card_y + 0.040, f"Neural ME-rPPG: {_fmt(latest.get('neural_bpm'), 1, ' BPM')} ({_fmt(n_ms[0] if n_ms else latest.get('neural_inference_ms'), 1, ' ms')})", fontsize=6.3, color=SLATE_DARK)
    fig.text(0.05, card_y + 0.022, f"Decision: {latest.get('fusion_decision', '--')}  |  ? {_fmt(np.mean(disag) if disag else None, 2, ' BPM')}", fontsize=6.3, fontweight="bold", color=NAVY)
    fig.text(0.05, card_y + 0.006, f"Guidance: {str(latest.get('guidance', '--'))[:56]}", fontsize=6.0, color=MUTED)

    for idx, (label, key) in enumerate([("Forehead", "forehead_sqi"), ("Left Cheek", "left_cheek_sqi"), ("Right Cheek", "right_cheek_sqi")]):
        ry = card_y + 0.056 - idx * 0.016
        vals = _series(rows, key, False)
        sc = max(0.0, min(100.0, float(np.mean(vals)) if vals else float(latest.get(key) or 0.0)))
        fig.text(0.52, ry, label, fontsize=6.2, fontweight="bold", color=SLATE, va="center")
        fig.patches.append(Rectangle((0.61, ry - 0.0035), 0.24, 0.007, facecolor="#E2E8F0", edgecolor="none", transform=fig.transFigure))
        fig.patches.append(Rectangle((0.61, ry - 0.0035), 0.24 * (sc / 100.0), 0.007, facecolor=TEAL if sc >= 50 else AMBER_BORDER, edgecolor="none", transform=fig.transFigure))
        fig.text(0.86, ry, f"{sc:4.1f}%", fontsize=6.2, fontweight="bold", color=SLATE_DARK, va="center")
    fig.text(0.52, card_y + 0.006, f"Rate-Spike Rejections: {sum(1 for r in rows if r.get('rate_rejected', False))}  |  Ref Pairs: {sum(1 for e in events if e.get('action') == 'add_reference')}", fontsize=6.1, color=SLATE)

    # 4. Waveform & FFT
    sec4_y = card_y - 0.018
    _sec(fig, 0.04, sec4_y, "4. Pulse Waveform & Spectral Lock")
    ax_w = fig.add_axes([0.08, sec4_y - 0.105, 0.53, 0.092])
    ax_f = fig.add_axes([0.66, sec4_y - 0.105, 0.30, 0.092])

    wave = [float(v) for v in (latest.get("waveform") or []) if _ok(v)]
    nwave = [float(v) for v in (latest.get("neural_waveform") or []) if _ok(v)]
    peaks = [int(p) for p in (latest.get("peaks") or []) if isinstance(p, (int, np.integer)) and 0 <= int(p) < len(wave)]
    fs = float(protocol.get("target_fs", 30.0)) or 30.0

    if len(wave) >= 4:
        t = np.arange(len(wave)) / fs
        ax_w.plot(t, wave, color=TEAL if latest.get("ready") else MUTED, linewidth=1.1, label="Optical BVP")
        if peaks:
            ax_w.scatter([t[p] for p in peaks], [wave[p] for p in peaks], color=RED, s=12, zorder=4)
        if len(nwave) >= 4:
            tn = np.linspace(0.0, t[-1], len(nwave))
            na, wa = np.asarray(nwave, dtype=float), np.asarray(wave, dtype=float)
            if np.std(na) > 1e-6 and np.std(wa) > 1e-6:
                na = (na - np.mean(na)) / np.std(na) * np.std(wa) + np.mean(wa)
            ax_w.plot(tn, na, color=INDIGO, linewidth=0.8, linestyle="--", alpha=0.75, label="ME-rPPG")
        ax_w.set_xlim(0, t[-1])
        ax_w.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", edgecolor=BORDER)
    else:
        ax_w.text(0.5, 0.5, "No pulse waveform captured", transform=ax_w.transAxes, ha="center", va="center", fontsize=6.8, color=MUTED)
    ax_w.set_title("BVP Waveform (s)", fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=2)
    ax_w.grid(True, color=GRID_PINK, linewidth=0.5)
    ax_w.tick_params(labelsize=5.8, colors=SLATE)
    for sp in ("top", "right"):
        ax_w.spines[sp].set_visible(False)

    fft_bpm = [float(v) for v in (latest.get("fft_bpm") or []) if _ok(v)]
    fft_pwr = [float(v) for v in (latest.get("fft_power") or []) if _ok(v)]
    if len(fft_bpm) >= 4 and len(fft_bpm) == len(fft_pwr):
        ax_f.fill_between(fft_bpm, fft_pwr, color=TEAL_LIGHT, alpha=0.75)
        ax_f.plot(fft_bpm, fft_pwr, color=TEAL, linewidth=1.0)
        if _ok(latest.get("bpm")):
            ax_f.axvline(float(latest["bpm"]), color=RED, linestyle="--", linewidth=0.9)
        ax_f.set_xlim(min(fft_bpm), max(fft_bpm))
    else:
        ax_f.text(0.5, 0.5, "No FFT lock", transform=ax_f.transAxes, ha="center", va="center", fontsize=6.8, color=MUTED)
    ax_f.set_title("FFT Power (BPM)", fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=2)
    ax_f.grid(True, linestyle=":", color=BORDER, linewidth=0.5)
    ax_f.tick_params(labelsize=5.8, colors=SLATE)
    for sp in ("top", "right"):
        ax_f.spines[sp].set_visible(False)

    # 5. Session Trend & Reference Metrics
    sec5_y = sec4_y - 0.126
    _sec(fig, 0.04, sec5_y, "5. Session Trend & Reference Validation")
    ax_tr = fig.add_axes([0.08, sec5_y - 0.102, 0.53, 0.089])
    times = [float(r["elapsed_seconds"]) if _ok(r.get("elapsed_seconds")) else float(i) for i, r in enumerate(rows)]
    acc_t = [t_v for t_v, r in zip(times, rows) if r.get("ready") and _ok(r.get("bpm"))]
    acc_b = [float(r["bpm"]) for r in rows if r.get("ready") and _ok(r.get("bpm"))]
    if acc_t:
        ax_tr.plot(acc_t, acc_b, color=TEAL, linewidth=1.2, marker="o", markersize=2.0, label="HR (BPM)")
        ax_tr.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", edgecolor=BORDER)
    else:
        ax_tr.text(0.5, 0.5, "No HR trend data", transform=ax_tr.transAxes, ha="center", va="center", fontsize=6.8, color=MUTED)
    ax_tr.set_title("Heart Rate Over Session (s)", fontsize=6.6, fontweight="bold", color=NAVY, loc="left", pad=2)
    ax_tr.grid(True, linestyle=":", color=BORDER, linewidth=0.5)
    ax_tr.tick_params(labelsize=5.8, colors=SLATE)
    for sp in ("top", "right"):
        ax_tr.spines[sp].set_visible(False)

    _box(fig, 0.63, sec5_y - 0.102, 0.33, 0.089)
    rm = reference_metrics or {}
    ref_evs = [e for e in events if e.get("action") == "add_reference"]
    fig.text(0.64, sec5_y - 0.025, f"Reference Pairs (N={len(ref_evs)})", fontsize=6.5, fontweight="bold", color=NAVY)
    fig.text(0.64, sec5_y - 0.045, f"MAE : {_fmt(rm.get('mae_bpm', rm.get('mae')), 2, ' BPM')}", fontsize=6.2, color=SLATE_DARK)
    fig.text(0.64, sec5_y - 0.062, f"RMSE: {_fmt(rm.get('rmse_bpm', rm.get('rmse')), 2, ' BPM')}", fontsize=6.2, color=SLATE_DARK)
    fig.text(0.64, sec5_y - 0.079, f"Bias: {_fmt(rm.get('mean_bias', rm.get('bias_bpm')), 2, ' BPM')}", fontsize=6.2, color=SLATE_DARK)
    fig.text(0.64, sec5_y - 0.096, f"r   : {_fmt(rm.get('pearson_r', rm.get('r')), 3)}", fontsize=6.2, color=SLATE_DARK)

    # 6. Audit Events & Provenance
    sec6_y = sec5_y - 0.123
    _sec(fig, 0.04, sec6_y, "6. Audit Events & Cryptographic Provenance")
    _box(fig, 0.04, 0.036, 0.92, sec6_y - 0.042, fc=ALT_ROW)

    ev_sum = "; ".join(_format_event_short(e) for e in events[-4:]) or "No audit events recorded"
    pkgs = meta.get("packages", {}) or {}
    pkg_str = ", ".join(f"{k}={v}" for k, v in sorted(pkgs.items()))
    prov_lines = [
        f"Recent Events : {ev_sum[:95]}",
        f"Protocol SHA  : {str(meta.get('protocol_sha256') or '--')[:64]}",
        f"Model SHA     : {str(meta.get('model_sha256') or 'None')[:64]}",
        f"Environment   : Python {meta.get('python', '--')}  |  {pkg_str[:72]}",
        f"Integrity     : Skipped={report.get('skipped_capture_frames', 0)}, ReadFail={report.get('capture_read_failures', 0)}, Unavail={report.get('unavailable_window_count', 0)}",
    ]
    top_p = sec6_y - 0.015
    for idx, line in enumerate(prov_lines):
        fig.text(0.05, top_p - idx * 0.0145, line, fontsize=5.9, color=SLATE_DARK, va="center", family="DejaVu Sans Mono")

    fig.text(0.04, 0.016, f"PulseVision AI Single-Page Medical Record  ?  Session {session_id[:12]}", fontsize=6.2, color=MUTED)
    fig.text(0.96, 0.016, "Page 1 of 1", fontsize=6.4, fontweight="bold", color=SLATE, ha="right")
    return fig


def generate_clinical_pdf(
    report: Dict[str, Any],
    latest_telemetry: Dict[str, Any],
    session_elapsed_seconds: float = 0.0,
    reference_metrics: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Render a single-page medical-record-style PDF report and return raw PDF bytes."""
    buf = io.BytesIO()
    with _RENDER_LOCK:
        with PdfPages(buf) as pdf:
            fig = _build_page(report, latest_telemetry, session_elapsed_seconds, reference_metrics)
            pdf.savefig(fig)
            info = pdf.infodict()
            session_id = str(report.get("metadata", {}).get("session_id", "unknown"))
            info["Title"] = f"PulseVision AI Clinical Audit Report ({session_id[:12]})"
            info["Author"] = "PulseVision AI Research Workstation"
            info["Subject"] = "Single-Page Contactless rPPG Clinical Audit Record"
            info["Creator"] = "PulseVision AI"
    return buf.getvalue()
