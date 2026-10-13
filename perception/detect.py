"""Grounding DINO zero-shot, single-category object detection."""
import numpy as np
from .geometry import clip_box, validate_image
from .runtime import model_session


def detect_objects(image, text_query, *, box_threshold=0.35, text_threshold=0.25):
    """Return confidence-sorted detections with original-resolution xyxy boxes."""
    image = validate_image(image)
    if not isinstance(text_query, str) or not text_query.strip():
        raise ValueError("text_query must be a nonempty category")
    if not 0 <= box_threshold <= 1 or not 0 <= text_threshold <= 1:
        raise ValueError("detection thresholds must be between zero and one")
    query = text_query.strip().lower().rstrip(".").strip()
    if not query:
        raise ValueError("text_query must contain a category")
    with model_session("detect") as (processor, model, target):
        inputs = processor(images=image, text=query + ".", return_tensors="pt").to(target)
        outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs.input_ids, threshold=box_threshold,
            text_threshold=text_threshold, target_sizes=[image.shape[:2]],
        )[0]
        detections = []
        for score, box in zip(result["scores"].cpu().tolist(), result["boxes"].cpu().numpy()):
            if not np.isfinite(score):
                continue
            try:
                box = clip_box(box, image.shape)
            except ValueError:
                continue
            detections.append({"object_name": query, "box_xyxy": box.tolist(), "confidence": float(score)})
    return sorted(detections, key=lambda item: (-item["confidence"], *item["box_xyxy"]))
