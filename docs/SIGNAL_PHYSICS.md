# Signal physics and implementation methods

**Investigational Research Software — Not an FDA-Cleared Medical Device**

The measured RGB sequence is reflected light, not a direct measurement of blood flow, ECG or arterial oxygen saturation. A simplified local model is C(t) = L(t)[c₀ + a·p(t)] + s(t) + ε(t), where L is illumination, c₀ is mean tissue reflectance, p is a pulsatile absorption component, s is specular reflection and ε includes sensor/quantization noise. This approximation does not model heterogeneous tissue, changing geometry, camera processing or demographic variation adequately for clinical inference.

## Spatial sampling and timing

### Strict separation of display and measurement

`WebcamStream.read()` returns an independently owned copy of camera-delivered BGR pixels. Neither mirroring nor enhancement runs in the capture loop. `FacialROIExtractor.process_frame(..., draw_overlay=False)` reads this original array first; its RGB means feed the temporal pipeline. The separate `render_display()` branch creates its own output, then applies optional enhancement, antialiased outlines/brackets and optional horizontal mirroring. Tests verify byte-for-byte raw-frame invariance and unchanged ROI RGB under repeated ON/OFF display processing.

Display processing is bounded to 256 pixels in working width for the expensive color-space and smoothing stages. In LAB space, the L channel receives CLAHE (`clipLimit=1.6`, 8×8 tiles), gentle gamma lift with an exponentially smoothed gamma parameter, a 5-pixel bilateral filter and low-strength unsharp masking (sigma 1.2, strength 0.16). A 48% wet / 52% original full-resolution blend retains original spatial detail. The gamma parameter is smoothed, not frames, so this stage introduces no temporal frame averaging. Clipped highlights, severe blur and absent optical information cannot be reconstructed. Exact hue and subjective sharpness cannot be guaranteed by an 8-bit color-space round trip.

The display timing report separates median, 95th percentile and maximum latency at SD/HD, excluding capture, face tracking, overlay and JPEG encoding. Under 8 ms is a target, not a cross-hardware upper bound. Display enhancement cannot improve the measurement SQI because measurement never consumes its output.

DirectShow exposure controls are backend-specific: the [OpenCV implementation](https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_dshow.cpp) uses 1/0 for automatic/manual selection. Using a fractional control intended for another backend can disable automatic exposure. On DirectShow the capture startup discards 45 warm-up frames with automatic exposure/white balance enabled when supported, reads the settled exposure/temperature, and attempts to retain those values in manual mode. Failed setters, unavailable readbacks, and non-DirectShow backends are recorded rather than silently claimed as locked. The exported protocol plus camera-control metadata must accompany comparisons.

MediaPipe CPU landmarks define forehead and cheek polygons. Pixels with any channel outside the protocol's strict intensity bounds are excluded; at least 25 valid pixels are required by default. Facial motion is normalized nose displacement per processed frame, a heuristic that depends on actual processing cadence. Pixel intensities are not a melanin measurement or lux meter.

Capture timestamps use a monotonic performance clock after camera read, not sensor exposure timestamps. The latest-frame capture architecture can skip frames; exports count skipped capture sequence IDs and failed camera reads separately. Neither counter measures hidden driver losses. A gap between valid optical samples above 0.25 seconds clears the live window. Brief tracking misses within that same limit preserve the buffer, while displayed estimates are unavailable during the miss. A missing ROI anywhere in a window excludes that ROI until it has a complete window again.

PCHIP interpolates each RGB channel using piecewise cubic Hermite polynomials with shape-preserving local slopes. Two or three unique samples use linear interpolation. Duplicate timestamps retain their first sample; samples are sorted. Nonfinite or malformed inputs are rejected. Resampling does not recover missing optical information or prove sub-frame timing accuracy. The caller, not the interpolator, enforces acquisition-gap rejection.

## POS and CHROM projections

For each overlapping 1.6-second segment, normalize each channel by its temporal mean: cₙ(t) = C(t)/mean(C). POS uses S₁ = Gₙ − Bₙ and S₂ = Gₙ + Bₙ − 2Rₙ; h = S₁ + [σ(S₁)/σ(S₂)]S₂. Subtract the segment mean and overlap-add h. A vectorized NumPy implementation avoids acquisition stalls from per-window Python loops. The projection suppresses components aligned with the normalized common-color direction under the model assumptions. See [Wang et al., Algorithmic Principles of Remote PPG, IEEE TBME (2017)](https://pubmed.ncbi.nlm.nih.gov/28113245/).

CHROM uses X = 3Rₙ − 2Gₙ, Y = 1.5Rₙ + Gₙ − 1.5Bₙ, and h = X − [σ(X)/σ(Y)]Y. See [de Haan and Jeanne, Robust pulse rate from chrominance-based rPPG, IEEE TBME (2013)](https://pubmed.ncbi.nlm.nih.gov/23744659/). This repository uses mean-removed rectangular overlap-add projections, rather than claiming a bit-identical reproduction of the published filtering/windowing pipeline. Edge overlap counts vary; the first and last seconds are excluded from optical peak timing. GREEN is −(G − mean(G))/mean(G).

## Independent ROI quality and fusion

Each complete ROI trace is projected independently, conditioned, and assigned a candidate rate. In-band spectral power within ±0.12 Hz of the candidate fundamental and ±0.15 Hz of its second harmonic forms Psignal. SNR = 10 log₁₀(Psignal/Pnoise), clipped to [−15,20] dB; this is a spectral concentration heuristic, not reference-derived physiological SNR.

SQI is 0.55·spectral score + 0.25·motion score + 0.20·lighting score. Acceptance also requires spectral score ≥30, motion score ≥50, lighting score ≥45 and protocol SQI ≥55 by default. Candidate ROI weights are prior_weight × 10^(SNR/10). ROIs differing by more than 12 BPM from the strongest candidate are excluded; remaining weights sum to one. Wave polarity is aligned to that candidate before normalized raw-wave fusion. Final fused quality is checked again.

This strategy excludes dark/noisy patches but cannot identify an occlusion reliably from RGB means alone. A high-SNR periodic artifact can dominate the selected anchor. GREEN's benchmark failure demonstrates this residual risk; SQI is not an accuracy probability.

## Filtering and spectral pulse rate

The cardiac path detrends and applies a fourth-order Butterworth bandpass (default 0.7–3 Hz) forward and backward, then standardizes variance. For the lowpass prototype, |H(jΩ)|² = 1/[1+(Ω/Ωc)^(2N)]; bandpass transformation maps this prototype to the two specified cutoffs. Forward/backward filtering gives zero net phase in the interior and squares the magnitude response, with edge transients and an effectively doubled order. It is retrospective over a sliding window, not causal instantaneous sensing.

Apply a Hann window and a zero-padded FFT. Zero padding samples the same spectrum more finely; it does not improve the window's intrinsic frequency resolution. For adjacent magnitudes a, b, c around the selected bin k, δ = (a−c)/[2(a−2b+c)], clipped to ±0.5, and f̂ = fₖ + δΔf. BPM = 60f̂. If power at a half-frequency candidate is represented by at least 0.42 times the dominant **magnitude**, select that candidate. This is a heuristic and cannot guarantee harmonic identification when the fundamental is absent.

Live rate changes beyond the protocol limit (8 BPM/s by default) are rejected without updating the previous accepted rate. Reset acquisition after a sustained change that remains gated. This favors continuity at the cost of responsiveness; exercise transitions and arrhythmias require separate validation.

## Optical pulse variability and respiratory proxies

Local maxima use expected-rate spacing and relative prominence, then three-point parabolic timing refinement. IBI = 1000·Δt in ms. Intervals outside 330–1450 ms or more than 25% from the median are rejected. These are artifact heuristics, not ectopic-beat diagnosis. RMSSD = sqrt(mean((IBIᵢ₊₁−IBIᵢ)²)), SDNN uses sample standard deviation (n−1), and pNN50 = 100·count(|ΔIBI|>50 ms)/count(ΔIBI). Successive differences are included only when both originally adjacent intervals are valid. Rejected gaps are never concatenated.

The live path requires ≥30 seconds and ≥90% valid intervals for exploratory time-domain metrics. These optical PRV measures are not interchangeable with ECG NN-interval HRV; ultra-short windows, timing quantization, pulse transit time and nonstationarity limit interpretation. The former stress score has been disabled.

Frequency metrics require ≥300 seconds between interval timestamps with no rejected intervals. Interpolate the IBI tachogram at 4 Hz using PCHIP, then Welch PSD with linear detrending, Hann segments of up to 1024 samples and SciPy's default 50% overlap. Integrate PSD across 0.04–0.15 Hz (LF) and 0.15–0.40 Hz (HF), inserting interpolated exact band edges. Power units are ms². LF/HF is null when HF is negligible. The default 32-second buffer cannot produce frequency HRV; a 310-second protocol buffer can, subject to quality. Band conventions and standard short-term recordings are described by the [ESC/NASPE Task Force (1996)](https://academic.oup.com/eurheartj/article-abstract/17/3/354/485572). LF/HF is reported as an exploratory ratio, not a validated measure of autonomic balance.

Respiration combines the un-highpassed projected BVP baseline, Hilbert amplitude envelope of cardiac BVP, and an interpolated valid IBI series (RSA proxy). Each path uses Welch spectral concentration in the configured respiratory band; candidates must concentrate ≥45% of in-band power within ±0.04 Hz of their maximum. Candidates within 3 BrPM are concentration-weighted; conflicting isolated candidates cause abstention. One qualifying path may produce an estimate and is not independent confirmation. Require ≥30 seconds; the default 0.15–0.40 Hz range cannot represent breathing outside 9–24 BrPM. Slow illumination and motion can mimic breathing. No measured respiration-reference accuracy is claimed.

## Agreement statistics

For accepted finite pairs x (estimate), y (reference), d=x−y. MAE=mean(|d|), RMSE=sqrt(mean(d²)), bias=mean(d), sᵈ=sqrt(sum((d−bias)²)/(n−1)), LoA=bias±1.96sᵈ. LoA describe an assumed difference distribution; they are not confidence intervals. Pearson r and a two-sided p-value quantify association, not agreement; undefined/constant/small-n cases return null. [Bland and Altman (1986)](https://pubmed.ncbi.nlm.nih.gov/2868172/?dopt=Abstract) motivates assessing differences between paired methods.

Coverage counts accepted windows over all attempted windows; invalid reference pairs are reported separately and never silently change its denominator. Overlapping live windows and repeated subjects violate independent-pair inference. Report descriptive summaries here, and use subject-clustered uncertainty estimates in a pre-specified human validation analysis.
