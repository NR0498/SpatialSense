"""One native camera owner, latest-pair delivery, and timestamped demo video."""
import json
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from control.camera.aurora930 import Aurora930
from control.camera.diagnostics import colorize_depth


class RecordingCamera:
    def __init__(self, output, *, fps=10, camera_factory=Aurora930):
        self.output = output
        self.fps = fps
        self.factory = camera_factory
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = None
        self.sequence = self.delivered = 0
        self.error = None
        self.phase = "warmup"
        self.acquisition = None
        self.thread = None

    def __enter__(self):
        self.camera = self.factory().__enter__()
        self.calibration = self.camera.calibration
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        return self

    def annotate(self, *, phase=None, acquisition=None):
        with self.condition:
            if phase is not None:
                self.phase = phase
            if acquisition is not None:
                self.acquisition = np.array(acquisition, copy=True)

    def _worker(self):
        writer = None
        try:
            with (self.output / "video_timestamps.jsonl").open("x") as stamps:
                while not self.stop_event.is_set():
                    tick = time.monotonic()
                    frame = self.camera.capture_rgbd()
                    if frame is None:
                        continue
                    with self.condition:
                        self.latest = frame
                        self.sequence += 1
                        phase, acquisition = self.phase, self.acquisition
                        self.condition.notify_all()
                    h, w = frame.rgb.shape[:2]
                    canvas = Image.new("RGB", (w*2, h*2), "#101822")
                    canvas.paste(Image.fromarray(frame.rgb), (0, 0))
                    canvas.paste(Image.fromarray(colorize_depth(frame.depth_m)), (w, 0))
                    if acquisition is not None:
                        canvas.paste(Image.fromarray(acquisition).resize((w, h)), (0, h))
                    draw = ImageDraw.Draw(canvas)
                    for xy, text in [((8, 8), "LIVE RGB"), ((w+8, 8), "LIVE METRIC DEPTH"),
                                     ((8, h+8), "FROZEN ACQUISITION MASK / TARGET"),
                                     ((w+8, h+8), f"Phase: {phase}")]:
                        draw.text(xy, text, fill="yellow", stroke_width=1, stroke_fill="black")
                    draw.text((w+8, h+40), "Outcome requires visual review", fill="white")
                    draw.text((w+8, h+65), f"UTC epoch: {frame.host_timestamp_s:.3f}", fill="white")
                    if writer is None:
                        writer = cv2.VideoWriter(str(self.output / "camera.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w*2, h*2))
                        if not writer.isOpened():
                            raise RuntimeError("MP4 recording unavailable in this OpenCV build")
                    writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
                    stamps.write(json.dumps(dict(index=self.sequence, captured_at_s=frame.host_timestamp_s,
                                                  frame=frame.info, phase=phase))+"\n")
                    stamps.flush()
                    self.stop_event.wait(max(0, 1/self.fps-(time.monotonic()-tick)))
        except BaseException as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
        finally:
            if writer is not None:
                writer.release()

    def capture_rgbd(self, timeout_ms=3000):
        with self.condition:
            ready = self.condition.wait_for(lambda: self.sequence > self.delivered or self.error is not None,
                                            timeout_ms/1000)
            if self.error is not None:
                raise RuntimeError(f"Camera/recorder failed: {self.error}") from self.error
            if not ready:
                raise RuntimeError("Live RGB-D recorder timed out")
            self.delivered = self.sequence
            return self.latest

    def __exit__(self, *args):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Native camera worker did not stop; do not reopen camera in this process")
        self.camera.__exit__(*args)
