"""Capture a paired SDK-aligned RGB-D frame, report raw units and device K."""
import argparse
import json
from pathlib import Path

import numpy as np

from control.camera.aurora930 import Aurora930, UNIT_EVIDENCE
from control.camera.diagnostics import frame_summary, new_run_dir, save_capture
from scripts.capture_aurora930 import _check_usb_access


def run_profile(directory, *, aligned=True, filter_size=110, correction=True,
                frames=20, warmup=10, reference=None, roi=None):
    measurements, last = [], None
    with Aurora930(aligned=aligned, filter_size=filter_size, depth_correction=correction) as camera:
        for _ in range(warmup):
            camera.capture_rgbd()
        camera.refresh_calibration()
        for _ in range(frames):
            frame = camera.capture_rgbd()
            if frame is not None:
                measurements.append(frame_summary(frame, reference, roi))
                last = frame
        if last is None:
            raise RuntimeError("No complete RGB/depth pairs received")
        coverages = [m["valid_nonzero_fraction"] for m in measurements]
        report = save_capture(directory, last, camera.calibration, reference_distance_m=reference, roi=roi,
                              extra={"frames": measurements, "profile": {"aligned": aligned,
                                     "remove_filter_size": filter_size, "depth_correction": correction},
                                     "mean_valid_fraction": float(np.mean(coverages))})
    print("\nSaved:", directory)
    print("Projection intrinsics:", report["projection_intrinsics"])
    print("Device RGB K:", report["calibration"]["rgb_intrinsics"])
    print("Device depth/IR K:", report["calibration"]["depth_intrinsics"])
    print("Raw depth dtype:", last.depth_raw.dtype, "; converted dtype:", last.depth_m.dtype)
    print("SDK-confirmed units: uint16 millimeters -> float32 meters (x 0.001)")
    print("Unit evidence:", UNIT_EVIDENCE["source"], UNIT_EVIDENCE["sections"])
    print("Samples:", json.dumps(report["summary"]["samples"]))
    print("Additional nonzero samples (unknown physical distances):", json.dumps(report["summary"]["nonzero_samples"]))
    print("Center/selected ROI:", report["summary"]["unit_check"])
    print(f"Mean valid depth over {len(measurements)} paired frames: {100 * np.mean(coverages):.2f}%")
    print("Equal sensor timestamps and indices:", all(m["frame_pair"]["equal_nonzero_sensor_timestamps"] for m in measurements))
    print("Physical alignment:", report["alignment_review"]["status"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--reference-distance-m", type=float, help="User-measured distance to matte face at ROI; omit to keep physical check pending")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--filter-size", type=int, default=110)
    parser.add_argument("--compare-profiles", action="store_true", help="Also capture unaligned baseline and unfiltered aligned diagnostic; no automatic winner selection")
    args = parser.parse_args()
    if args.frames < 1 or args.warmup_frames < 0 or args.filter_size < 0:
        parser.error("Frame count must be positive; warm-up and filter size must be nonnegative")
    if args.reference_distance_m is not None and (not np.isfinite(args.reference_distance_m) or args.reference_distance_m <= 0):
        parser.error("--reference-distance-m must be a positive finite distance in meters")
    output = args.output or new_run_dir("rgbd-test")
    try:
        _check_usb_access()
        if output.exists():
            raise RuntimeError(f"Output already exists: {output}")
        options = dict(frames=args.frames, warmup=args.warmup_frames,
                       reference=args.reference_distance_m, roi=args.roi)
        aligned = run_profile(output / "aligned" if args.compare_profiles else output,
                              filter_size=args.filter_size, **options)
        if args.compare_profiles:
            baseline = run_profile(output / "unaligned_baseline", aligned=False, correction=False, **options)
            unfiltered = run_profile(output / "aligned_filter0", filter_size=0, **options)
            (output / "profile_comparison.json").write_text(json.dumps({
                "aligned_default_mean_valid_fraction": aligned["mean_valid_fraction"],
                "unaligned_baseline_mean_valid_fraction": baseline["mean_valid_fraction"],
                "aligned_filter0_mean_valid_fraction": unfiltered["mean_valid_fraction"],
                "note": "Sequential captures of the current scene; coverage alone does not establish depth accuracy. No holes were filled and no profile was automatically selected."
            }, indent=2) + "\n")
        if args.reference_distance_m is not None and aligned["summary"]["unit_check"]["physical_check"] != "consistent_with_documented_mm":
            parser.exit(3, "Physical distance check did not pass; inspect the saved report.\n")
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
