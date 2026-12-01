"""
evaluation/eval_depth.py

Phase 7 of Drishti: depth accuracy evaluation.

WHAT THIS SCRIPT DOES
----------------------
Reads evaluation/depth_test_log.csv (object_name, real_distance_m,
predicted_distance_m), computes Mean Absolute Error (MAE) and Mean
Absolute Percentage Error (MAPE) against ~20-30 tape-measured real-world
points, and plots predicted vs real distance with a y=x reference line.

FILLING IN depth_test_log.csv
-------------------------------
Two ways to get predicted_distance_m for each row:

  OPTION A -- manual (one object at a time):
      from depth.depth_estimator import (
          estimate_depth, get_object_distance, relative_to_meters, load_calibration,
      )
      import cv2
      calibration = load_calibration()
      frame = cv2.imread("path/to/photo.jpg")
      depth_map = estimate_depth(frame)
      bbox = (x1, y1, x2, y2)          # pixel box of the object in that photo
      rel = get_object_distance(depth_map, bbox)
      predicted_m = relative_to_meters(rel, calibration)

  OPTION B -- let this script do it for all your points at once:
      Fill evaluation/depth_test_raw.csv instead, with columns:
          object_name,real_distance_m,image_path,x1,y1,x2,y2
      then run:
          python evaluation/eval_depth.py --from-raw evaluation/depth_test_raw.csv
      This runs the SAME calibrated pipeline the live backend uses (not a
      fresh guess) on each photo and writes the final 3-column CSV for you.

IMPORTANT -- DON'T REUSE YOUR CALIBRATION POINTS AS EVALUATION POINTS
--------------------------------------------------------------------------
Phase 2's calibrate() was FIT to the chair/desk/bed/shelf points (or
whatever objects you used there). Testing accuracy against those same
points measures how well the fit remembers its own training data, not how
well it generalises -- that's a classic overfitting-flavoured mistake an
evaluator will catch immediately. Use a DIFFERENT set of ~20-30 objects
here, ideally spread across your expected real-world distance range.

Run with a single command from the project root:
    python evaluation/eval_depth.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe: we only ever save a PNG, never pop up a window
import matplotlib.pyplot as plt

CSV_PATH = Path(__file__).parent / "depth_test_log.csv"
PLOT_PATH = Path(__file__).parent / "depth_accuracy_plot.png"
REQUIRED_COLUMNS = ["object_name", "real_distance_m", "predicted_distance_m"]


def load_rows(csv_path: Path):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"{csv_path} is missing column(s): {missing}. "
                f"Expected header: {','.join(REQUIRED_COLUMNS)}"
            )
        for i, row in enumerate(reader, start=2):  # row 1 is the header
            try:
                real = float(row["real_distance_m"])
                pred = float(row["predicted_distance_m"])
            except (TypeError, ValueError):
                print(f"  [skip] row {i}: non-numeric distance -- {row}")
                continue
            if not np.isfinite(real) or not np.isfinite(pred):
                print(f"  [skip] row {i}: distances must be finite numbers -- {row}")
                continue
            if real <= 0 or pred <= 0:
                print(f"  [skip] row {i}: real and predicted distances must be > 0 -- {row}")
                continue
            rows.append({"object_name": row["object_name"], "real": real, "pred": pred})
    return rows


def compute_metrics(rows):
    real = np.array([r["real"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    abs_err = np.abs(pred - real)
    return {
        "mae": float(np.mean(abs_err)),
        "mape": float(np.mean(abs_err / real) * 100),
        "n": len(rows),
        "real": real,
        "pred": pred,
        "abs_err": abs_err,
    }


def plot_predicted_vs_real(metrics, out_path: Path):
    real, pred = metrics["real"], metrics["pred"]
    lo = 0.0
    hi = max(real.max(), pred.max()) * 1.1

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(real, pred, color="#1f6feb", edgecolor="white", s=60, zorder=3,
               label=f"measured points (n={metrics['n']})")
    ax.plot([lo, hi], [lo, hi], "--", color="#888888", zorder=1, label="y = x (perfect prediction)")
    ax.set_xlabel("Real distance (m, tape-measured)")
    ax.set_ylabel("Predicted distance (m, Drishti pipeline)")
    ax.set_title(f"Depth accuracy: predicted vs real\nMAE={metrics['mae']:.2f} m, MAPE={metrics['mape']:.1f}%")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[eval_depth] Saved plot to {out_path}")


def print_report(rows, metrics):
    print(f"\n=== Depth accuracy ({metrics['n']} tape-measured points) ===")
    print(f"  MAE  (Mean Absolute Error)   : {metrics['mae']:.3f} m")
    print(f"  MAPE (Mean Absolute % Error) : {metrics['mape']:.1f} %")
    print(f"\n  {'object':20s} {'real (m)':>10s} {'pred (m)':>10s} {'abs err (m)':>12s}")
    for r, err in zip(rows, metrics["abs_err"]):
        print(f"  {r['object_name']:20s} {r['real']:10.2f} {r['pred']:10.2f} {err:12.2f}")


def compute_predictions_from_raw(raw_csv_path: Path, out_csv_path: Path):
    """
    Bonus helper (Option B above): auto-fills predicted_distance_m by
    running the ACTUAL calibrated pipeline -- the same functions
    backend/main.py calls on every live frame -- instead of you running
    the manual snippet by hand 20-30 times.

    raw_csv_path columns: object_name,real_distance_m,image_path,x1,y1,x2,y2
    (x1,y1,x2,y2 = pixel bbox of the object in that photo -- find it the
    same way you found the Phase 2 calibration boxes, e.g. hovering over
    corners in Windows Paint's status bar.)
    """
    import cv2
    from depth.depth_estimator import (
        estimate_depth, get_object_distance, relative_to_meters, load_calibration,
    )

    calibration = load_calibration()
    out_rows = []
    required_raw = ["object_name", "real_distance_m", "image_path", "x1", "y1", "x2", "y2"]
    out_rows = []
    with open(raw_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in required_raw if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"{raw_csv_path} is missing column(s): {missing}. "
                f"Expected header: {','.join(required_raw)}"
            )
        for i, row in enumerate(reader, start=2):
            try:
                real = float(row["real_distance_m"])
                bbox = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            except (TypeError, ValueError):
                print(f"  [skip] row {i}: invalid real distance or bbox -- {row}")
                continue
            if not np.isfinite(real) or real <= 0 or not all(np.isfinite(v) for v in bbox):
                print(f"  [skip] row {i}: real distance and bbox values must be finite; real distance > 0 -- {row}")
                continue
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                print(f"  [skip] row {i}: bbox must have x2>x1 and y2>y1 -- {row}")
                continue
            frame = cv2.imread(row["image_path"])
            if frame is None:
                print(f"  [skip] couldn't read image: {row['image_path']}")
                continue
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
                print(f"  [skip] row {i}: bbox is outside image bounds ({w}x{h})")
                continue
            depth_map = estimate_depth(frame)
            rel = get_object_distance(depth_map, bbox)
            pred = relative_to_meters(rel, calibration)
            out_rows.append({
                "object_name": row["object_name"],
                "real_distance_m": f"{real:.3f}",
                "predicted_distance_m": f"{pred:.3f}",
            })
            print(f"  {row['object_name']:20s} real={row['real_distance_m']:>6s}m  predicted={pred:.2f}m")

    with open(out_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\n[eval_depth] Wrote {len(out_rows)} prediction(s) to {out_csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Depth accuracy evaluation (Phase 7).")
    parser.add_argument("--csv", default=str(CSV_PATH), help="Path to the 3-column depth test CSV.")
    parser.add_argument("--out", default=str(PLOT_PATH), help="Where to save the predicted-vs-real plot.")
    parser.add_argument(
        "--from-raw", metavar="RAW_CSV", default=None,
        help="Auto-compute predicted_distance_m from (image_path, bbox) rows in RAW_CSV "
             "using the real calibrated pipeline, writing the result to --csv, then continue.",
    )
    args = parser.parse_args()

    if args.from_raw:
        print(f"[eval_depth] Computing predictions from {args.from_raw} via the real pipeline "
              f"(this loads the depth model and runs it once per photo -- may take a while on CPU)...")
        compute_predictions_from_raw(Path(args.from_raw), Path(args.csv))

    csv_path = Path(args.csv)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        print(f"""
{csv_path} doesn't exist yet or is empty.

Fill it in with ~20-30 real, tape-measured test points, one row per object:

    object_name,real_distance_m,predicted_distance_m
    door frame,1.50,1.62
    parked car,4.00,3.71

See the docstring at the top of this file for two ways to get
predicted_distance_m (manual snippet, or --from-raw to automate it).

Use DIFFERENT objects than your Phase 2 calibration points -- reusing them
here overstates accuracy.
""")
        raise SystemExit(1)

    print(f"[eval_depth] Reading {csv_path} ...")
    rows = load_rows(csv_path)
    if len(rows) < 2:
        print(f"[eval_depth] Only {len(rows)} usable row(s) -- need at least a few for meaningful MAE/MAPE.")
        raise SystemExit(1)

    metrics = compute_metrics(rows)
    print_report(rows, metrics)
    plot_predicted_vs_real(metrics, Path(args.out))
