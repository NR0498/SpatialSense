"""Lazy, serialized model access; only one model occupies GPU memory at a time."""
from contextlib import contextmanager
from functools import lru_cache
import os
import threading

MODEL_IDS = {
    "depth": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "detect": "IDEA-Research/grounding-dino-tiny",
    "segment": "facebook/sam-vit-base",
}
MODEL_REVISIONS = {
    "depth": "8078d68a9c75a972131914f6afd0c1723be0da7f",
    "detect": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "segment": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
}
_LOCK = threading.RLock()
_LOADED = {}


@lru_cache(maxsize=1)
def device():
    import torch
    requested = os.environ.get("SPATIALSENSE_DEVICE", "auto")
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("SPATIALSENSE_DEVICE must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; check your WSL NVIDIA driver and PyTorch build")
    return "cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu"


def _load(kind):
    from transformers import (
        AutoImageProcessor, AutoModelForDepthEstimation,
        AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor,
    )
    classes = {
        "depth": (AutoImageProcessor, AutoModelForDepthEstimation),
        "detect": (AutoProcessor, AutoModelForZeroShotObjectDetection),
        "segment": (SamProcessor, SamModel),
    }
    processor_cls, model_cls = classes[kind]
    model_id = MODEL_IDS[kind]
    revision = os.environ.get(f"SPATIALSENSE_{kind.upper()}_REVISION", MODEL_REVISIONS[kind])
    kwargs = dict(revision=revision, local_files_only=os.environ.get("SPATIALSENSE_OFFLINE") == "1")
    try:
        processor = processor_cls.from_pretrained(model_id, use_fast=False, **kwargs)
        model = model_cls.from_pretrained(model_id, use_safetensors=True, **kwargs).eval()
        if kind == "depth" and getattr(model.config, "depth_estimation_type", None) != "metric":
            raise ValueError("Depth checkpoint must predict metric depth, not relative depth")
    except OSError as exc:
        raise RuntimeError(f"Cannot load {model_id}. Connect once to cache official weights or check HF_HOME / offline settings.") from exc
    return processor, model


@contextmanager
def model_session(kind):
    import torch
    with _LOCK:
        if kind not in _LOADED:
            _LOADED[kind] = _load(kind)
        processor, model = _LOADED[kind]
        target = device()
        try:
            model.to(target)
            with torch.inference_mode():
                yield processor, model, target
        finally:
            model.to("cpu")
            if target == "cuda":
                torch.cuda.empty_cache()


def model_manifest():
    return {kind: {"model_id": MODEL_IDS[kind],
                   "revision": getattr(model.config, "_commit_hash", None)}
            for kind, (_, model) in _LOADED.items()}
