# Publication material

## Suggested repository description

CPU-based contactless optical pulse research with independent facial ROI fusion, display-only camera enhancement, transparent signal-quality gates, reproducible synthetic benchmarks, and auditable local telemetry.

## Suggested LinkedIn post

I have been developing PulseVision AI, a lightweight Python research workstation for exploring contactless optical pulse measurement from a webcam.

The latest iteration separates measurement pixels from the display pipeline. The camera preview can apply adaptive luminance correction and edge-aware smoothing, while POS, CHROM and GREEN operate on the original camera frames. It also adds per-region quality diagnostics, explicit rejection states, exploratory pulse variability, and exportable session provenance.

The repository includes deterministic synthetic benchmarks, agreement statistics, and headless API/stream integration tests. A useful finding: periodic lighting can produce an apparently strong spectral signal with an incorrect rate. Reporting coverage alongside error is essential.

This is investigational research software, not an FDA-cleared medical device. Synthetic accuracy does not establish human performance, and optical PRV is not interchangeable with ECG HRV. The next step is independent synchronized reference validation, including acquisition conditions and population subgroups.

I welcome technical review of the signal assumptions, acquisition timing, and validation design.

#BiomedicalEngineering #SignalProcessing #ComputerVision #OpenScience #Python

## Release boundaries

The post is a draft; nothing has been posted to GitHub or LinkedIn by this workflow. The dashboard screenshot in `docs/assets` is an explicitly empty headless interface, not participant data or a fabricated successful measurement. `recordings/` and `.local/` are excluded from version control; do not publish their contents. A Git ignore file does not remove files already tracked in another checkout, so inspect that checkout's staged files before pushing.

Original code licensing must be selected by the rights holder before describing this repository as open source. This workspace did not include an existing license or reliable ownership metadata; no copyright holder or redistribution authority has been invented. The MediaPipe model is downloaded separately from Google's versioned asset URL and is excluded from source publication. Review upstream model/package redistribution terms for any bundled release. Package names in `requirements.txt` do not confer model redistribution rights.

The included Windows/Linux GitHub Actions workflow is prepared but has not run on GitHub in this session. Local verification evidence is in `docs/VERIFICATION.md`. Hardware timing, visual quality, and clinical accuracy are separate claims; report their measured scope honestly.
