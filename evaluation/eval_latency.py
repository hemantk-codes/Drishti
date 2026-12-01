"""
evaluation/eval_latency.py

Phase 7 of Drishti: latency benchmarking.

WHAT THIS SCRIPT DOES
----------------------
Runs the exact same three-stage pipeline backend/main.py's
_run_pipeline_sync() runs on every live frame (detect -> estimate_depth ->
fusion), but times each stage SEPARATELY, over a batch of N test frames.
main.py only ever logs the TOTAL per frame -- this script exists to answer
"where do the milliseconds actually go", which is what Phase 6 needed and
what your evaluation report needs numbers for.

Reports mean / median / p95 per stage as a printed table, a bar chart PNG,
and a per-frame CSV.

ON REUSING THE SAME FEW TEST PHOTOS N TIMES
-----------------------------------------------
If test_data/ only has one or two images, this script cycles through them
to reach N frames. That's fine for LATENCY (which is about how long
inference takes, not what it detects) but not for accuracy work -- if you
want more representative latency numbers, drop 5-10 varied phone photos
(different scenes, different numbers of objects) into test_data/ first.

Run with a single command from the project root:
    python evaluation/eval_latency.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import csv
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detection.detector import detect
from depth.depth_estimator import estimate_depth, load_calibration
from fusion.engine import Debouncer, build_observations, generate_frame_speech, score_and_rank

RESULTS_CSV = Path(__file__).parent / "latency_results.csv"
PLOT_PATH = Path(__file__).parent / "latency_chart.png"
DEFAULT_TEST_DATA_DIR = _PROJECT_ROOT / "test_data"

STAGES = ["detection_ms", "depth_ms", "fusion_ms", "total_ms"]


def _load_test_frames(source_dir: Path, n: int):
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png") for p in source_dir.glob(ext)
    )
    if not paths:
        raise FileNotFoundError(
            f"No images found in {source_dir}. Drop a handful of representative "
            f"phone photos there first (indoor + outdoor, near + far objects)."
        )
    frames = []
    i = 0
    while len(frames) < n:
        frame = cv2.imread(str(paths[i % len(paths)]))
        if frame is not None:
            frames.append(frame)
        i += 1
        if i > n * 10:  # safety valve in case every image in the folder is unreadable
            break
    if not frames:
        raise RuntimeError(f"Found image files in {source_dir} but none were readable by OpenCV.")
    return frames


def run_pipeline_timed(frame, calibration, debouncer, current_time):
    """
    Mirrors backend/main.py's _run_pipeline_sync() stage-for-stage, but
    times detection / depth / fusion separately instead of only the total.
    """
    t0 = time.perf_counter()
    detections = detect(frame)
    t1 = time.perf_counter()

    depth_map = estimate_depth(frame)
    t2 = time.perf_counter()

    frame_width = frame.shape[1]
    observations = build_observations(detections, depth_map, calibration, frame_width)
    ranked = score_and_rank(observations)
    if debouncer.should_speak(ranked, current_time):
        generate_frame_speech(ranked)
        debouncer.mark_spoken(ranked, current_time)
    t3 = time.perf_counter()

    return {
        "detection_ms": (t1 - t0) * 1000,
        "depth_ms": (t2 - t1) * 1000,
        "fusion_ms": (t3 - t2) * 1000,
        "total_ms": (t3 - t0) * 1000,
    }


def summarize(values):
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def print_report(all_results):
    print(f"\n=== Latency over {len(all_results)} frame(s) ===")
    print(f"  {'stage':12s} {'mean':>8s} {'median':>8s} {'p95':>8s}   (all ms)")
    summary = {}
    for stage in STAGES:
        s = summarize([r[stage] for r in all_results])
        summary[stage] = s
        print(f"  {stage:12s} {s['mean']:8.1f} {s['median']:8.1f} {s['p95']:8.1f}")
    return summary


def plot_summary(summary, out_path: Path):
    labels = ["Detection\n(YOLOv8n)", "Depth\n(Depth Anything V2)", "Fusion\n(scoring+debounce)", "Total"]
    means = [summary[s]["mean"] for s in STAGES]
    p95s = [summary[s]["p95"] for s in STAGES]

    x = np.arange(len(STAGES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, means, width, label="mean", color="#1f6feb")
    ax.bar(x + width / 2, p95s, width, label="p95", color="#e5534b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Drishti pipeline latency, per stage")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[eval_latency] Saved chart to {out_path}")


def save_csv(all_results, out_path: Path):
    fieldnames = ["frame_index"] + STAGES
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(all_results):
            writer.writerow({"frame_index": i, **{k: round(r[k], 2) for k in STAGES}})
    print(f"[eval_latency] Saved per-frame results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latency benchmark (Phase 7).")
    parser.add_argument("--source", default=str(DEFAULT_TEST_DATA_DIR),
                         help="Directory of test images (cycled if fewer than --n).")
    parser.add_argument("--n", type=int, default=30, help="Number of frames to run.")
    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n must be a positive integer.")

    print(f"[eval_latency] Loading {args.n} test frame(s) from {args.source} ...")
    frames = _load_test_frames(Path(args.source), args.n)

    calibration = load_calibration()
    debouncer = Debouncer()

    print(f"[eval_latency] Running full pipeline on {len(frames)} frame(s) (CPU-only, this may take a while)...")
    all_results = []
    t_start = time.time()
    for i, frame in enumerate(frames):
        result = run_pipeline_timed(frame, calibration, debouncer, current_time=time.time())
        all_results.append(result)
        print(f"  frame {i + 1:>3d}/{len(frames)}: total={result['total_ms']:.0f} ms "
              f"(det={result['detection_ms']:.0f}, depth={result['depth_ms']:.0f}, "
              f"fusion={result['fusion_ms']:.1f})")
    print(f"[eval_latency] Done in {time.time() - t_start:.1f}s.")

    summary = print_report(all_results)
    save_csv(all_results, RESULTS_CSV)
    plot_summary(summary, PLOT_PATH)
