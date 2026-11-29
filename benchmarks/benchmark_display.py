"""Reproducible display-only timing; not an optical/clinical accuracy benchmark."""
import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from src.capture.display_enhancer import DisplayEnhancer


def run(frames: int = 100) -> dict:
    if frames < 10:
        raise ValueError("Use at least ten measured frames")
    rng = np.random.default_rng(20261129)
    rows = []
    for width,height in ((640,480),(1280,720)):
        frame = np.clip(rng.normal([65,90,125],8,(height,width,3)),0,255).astype(np.uint8)
        enhancer = DisplayEnhancer()
        for _ in range(10):
            enhancer.enhance(frame)
        times = []
        for _ in range(frames):
            enhancer.enhance(frame)
            times.append(enhancer.last_ms)
        rows.append(dict(width=width,height=height,frames=frames,median_ms=float(np.median(times)),
                         p95_ms=float(np.percentile(times,95)),max_ms=max(times),
                         fraction_under_8ms=float(np.mean(np.array(times)<8))))
    return dict(python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),
                opencv=cv2.__version__,opencv_threads=cv2.getNumThreads(),warmup_frames=10,
                seed=20261129,scope="Enhancement only; excludes tracking, overlay, capture and JPEG; synthetic images",results=rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=100)
    args=parser.parse_args()
    report=run(args.frames)
    (ROOT/'benchmarks/display_performance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
