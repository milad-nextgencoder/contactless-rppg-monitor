"""Paired agreement statistics. Difference convention: estimate minus reference."""
import numpy as np
from scipy.stats import pearsonr


def clinical_metrics(estimates, references, accepted=None):
    x, y = np.asarray(estimates, float), np.asarray(references, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected equally sized one-dimensional paired values")
    mask = np.ones(len(x), bool) if accepted is None else np.asarray(accepted, bool)
    if mask.shape != x.shape:
        raise ValueError("Acceptance mask must match pairs")
    finite = np.isfinite(x) & np.isfinite(y)
    paired = finite & mask
    a, b = x[paired], y[paired]
    d = a-b
    n = len(d)
    bias = float(np.mean(d)) if n else None
    sd = float(np.std(d, ddof=1)) if n >= 2 else None
    r = p = None
    if n >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
        result = pearsonr(a,b)
        r, p = float(result.statistic), float(result.pvalue)
    return dict(total_windows=len(x), accepted_windows=int(mask.sum()), paired_windows=n,
                invalid_pairs=int((~finite).sum()),
                sqi_coverage_pct=float(100*mask.mean()) if len(x) else 0.0,
                mae=float(np.mean(np.abs(d))) if n else None,
                rmse=float(np.sqrt(np.mean(d**2))) if n else None,
                pearson_r=r, pearson_p=p, mean_bias=bias, sd_difference=sd,
                loa_lower=bias-1.96*sd if sd is not None else None,
                loa_upper=bias+1.96*sd if sd is not None else None)
