"""Depth Anything V2 indoor metric depth; output is meters, never display intensity."""
import numpy as np
from .geometry import validate_image
from .runtime import model_session


def get_depth(image):
    """Return a float32 HxW Z-depth map in meters at original RGB resolution."""
    import torch
    image = validate_image(image)
    with model_session("depth") as (processor, model, target):
        inputs = processor(images=image, return_tensors="pt").to(target)
        prediction = model(**inputs).predicted_depth
        depth = torch.nn.functional.interpolate(
            prediction.unsqueeze(1), size=image.shape[:2],
            mode="bicubic", align_corners=False,
        )[0, 0].float().cpu().numpy().copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth.astype(np.float32, copy=False)
