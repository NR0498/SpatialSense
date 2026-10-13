"""Original SAM ViT-B, prompted by one Grounding DINO box."""
import numpy as np
from .geometry import clip_box, validate_image
from .runtime import model_session


def segment_object(image, box_xyxy):
    """Return an original-resolution boolean mask and SAM's predicted IoU score."""
    image = validate_image(image)
    box = clip_box(box_xyxy, image.shape).tolist()
    with model_session("segment") as (processor, model, target):
        inputs = processor(images=image, input_boxes=[[box]], return_tensors="pt")
        original_sizes = inputs["original_sizes"]
        reshaped_sizes = inputs["reshaped_input_sizes"]
        model_inputs = {key: value.to(target) for key, value in inputs.items()
                        if key not in ("original_sizes", "reshaped_input_sizes")}
        outputs = model(**model_inputs, multimask_output=True)
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), original_sizes, reshaped_sizes,
        )[0][0]
        scores = outputs.iou_scores[0, 0].float().cpu().numpy()
        index = int(np.argmax(scores))
        mask = masks[index].numpy().astype(bool)
    return {"mask": mask, "mask_quality_score": float(scores[index])}
