"""Live Aurora930 RGB, SDK-aligned depth and registration review overlay.

S saves a real RGB-D snapshot. Q/Escape closes the camera. No robot is controlled.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import sys
import threading

# VS Code's "Run Python File" launches this by path, with only scripts/ on
# sys.path. Resolve the project from this file, independent of the shell's cwd.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from control.camera.aurora930 import Aurora930
from control.camera.diagnostics import alignment_review, colorize_depth, new_run_dir, save_capture
from scripts.capture_aurora930 import _check_usb_access


def run_live(output, *, max_frames=0, headless=False, filter_size=110):
    _check_usb_access()
    if output.exists():
        raise RuntimeError(f"Output already exists: {output}")
    frames = queue.Queue(maxsize=1)
    stop, done = threading.Event(), threading.Event()
    state = {"last": None, "calibration": None, "error": None, "count": 0,
             "coverage_sum": 0.0, "coverage_min": 1.0, "coverage_max": 0.0}

    def acquire():
        try:
            with Aurora930(filter_size=filter_size) as camera:
                for _ in range(10):
                    camera.capture_rgbd()
                state["calibration"] = camera.refresh_calibration()
                while not stop.is_set():
                    frame = camera.capture_rgbd()
                    if frame is None:
                        continue
                    state["last"] = frame
                    state["count"] += 1
                    coverage = float(np.mean(frame.depth_raw > 0))
                    state["coverage_sum"] += coverage
                    state["coverage_min"] = min(state["coverage_min"], coverage)
                    state["coverage_max"] = max(state["coverage_max"], coverage)
                    try:
                        frames.get_nowait()
                    except queue.Empty:
                        pass
                    frames.put_nowait(frame)
                    if max_frames and state["count"] >= max_frames:
                        break
        except Exception as exc:
            state["error"] = str(exc)
        finally:
            done.set()

    worker = threading.Thread(target=acquire, daemon=True)
    print("Live session output:", output, flush=True)
    worker.start()
    try:
        if headless:
            worker.join()
        else:
            import tkinter as tk
            from PIL import Image, ImageTk
            root = tk.Tk()
            root.title("Aurora930 Pro — Live RGB-D")
            pane_size = (480, 300)
            labels = []
            for row, column, title in ((0, 0, "RGB — rectified camera image"),
                                       (0, 1, "SDK-aligned depth — colors 0–1.5 m; black invalid"),
                                       (1, 0, "Edges: green RGB / pink depth / yellow target ROI")):
                panel = tk.Frame(root)
                panel.grid(row=row, column=column, padx=4, pady=4)
                tk.Label(panel, text=title).pack()
                placeholder = tk.PhotoImage(width=pane_size[0], height=pane_size[1])
                label = tk.Label(panel, image=placeholder)
                label.placeholder = placeholder
                label.pack()
                labels.append(label)
            text = tk.Label(root, text="Opening camera…", justify="left", anchor="nw",
                            font=("monospace", 11), padx=12, pady=20)
            text.grid(row=1, column=1, sticky="nsew")
            point = [320, 200]
            images = []

            def select(event):
                if state["last"] is not None:
                    h, w = state["last"].depth_raw.shape
                    point[:] = [min(w - 1, max(0, event.x * w // pane_size[0])),
                                min(h - 1, max(0, event.y * h // pane_size[1]))]

            for label in labels:
                label.bind("<Button-1>", select)

            def snapshot(_event=None):
                if state["last"] is not None:
                    stamp = datetime.now(timezone.utc).strftime("%H%M%S%f")
                    path = output / f"snapshot-{stamp}"
                    save_capture(path, state["last"], state["calibration"])
                    print("Snapshot:", path, flush=True)

            def close(_event=None):
                stop.set()
                root.destroy()

            root.protocol("WM_DELETE_WINDOW", close)
            root.bind("<Escape>", close)
            root.bind("q", close)
            root.bind("s", snapshot)

            def refresh():
                nonlocal images
                try:
                    frame = frames.get_nowait()
                except queue.Empty:
                    frame = None
                if frame is not None:
                    _, overlay = alignment_review(frame)
                    panels = [frame.rgb, colorize_depth(frame.depth_m), overlay]
                    images = [ImageTk.PhotoImage(Image.fromarray(array).resize(pane_size, Image.Resampling.LANCZOS))
                              for array in panels]
                    for label, image in zip(labels, images):
                        label.configure(image=image)
                frame = state["last"]
                if frame is not None:
                    x, y = point
                    raw = int(frame.depth_raw[y, x])
                    k = frame.intrinsics
                    coverage = 100 * np.mean(frame.depth_raw > 0)
                    text.configure(text=(
                        f"Live paired frame #{frame.info['rgb_index']}\n"
                        f"Valid depth: {coverage:.1f}%\n"
                        f"Point ({x}, {y}): {raw} mm / {raw * 0.001:.3f} m\n"
                        f"0 = invalid, not zero distance\n\n"
                        f"RGB projection K (pixels)\nfx={k['fx']:.3f}   fy={k['fy']:.3f}\n"
                        f"cx={k['cx']:.3f}   cy={k['cy']:.3f}\n\n"
                        "SDK alignment enabled; timestamps match\n"
                        "Units confirmed by matching SDK guide\n"
                        "Ruler / controlled-edge checks: pending\n\n"
                        "Click a panel to inspect a depth pixel\n"
                        "S: save snapshot    Q / Esc: close"))
                if done.is_set():
                    root.after(500, close)
                else:
                    root.after(40, refresh)

            root.after(40, refresh)
            root.mainloop()
    finally:
        stop.set()
        worker.join(timeout=5)
    if worker.is_alive():
        raise RuntimeError("Native camera thread did not stop within five seconds")
    if state["error"]:
        raise RuntimeError(state["error"])
    if state["last"] is None:
        raise RuntimeError("No live RGB/depth pair received")
    report = save_capture(output / "final", state["last"], state["calibration"])
    (output / "session.json").write_text(json.dumps({
        "paired_frame_count": state["count"],
        "mean_valid_fraction": state["coverage_sum"] / state["count"],
        "min_valid_fraction": state["coverage_min"], "max_valid_fraction": state["coverage_max"],
        "filter_size": filter_size, "physical_checks_pending": True,
        "ready_for_localization": report["ready_for_localization"],
    }, indent=2) + "\n")
    print("Saved last frame and session diagnostics:", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until closed")
    parser.add_argument("--headless", action="store_true", help="Finite stream test without a window")
    parser.add_argument("--filter-size", type=int, default=110)
    args = parser.parse_args()
    if args.max_frames < 0 or args.filter_size < 0 or (args.headless and args.max_frames == 0):
        parser.error("Use nonnegative counts and specify --max-frames for headless mode")
    try:
        run_live(args.output or new_run_dir("live"), max_frames=args.max_frames,
                 headless=args.headless, filter_size=args.filter_size)
    except (RuntimeError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
