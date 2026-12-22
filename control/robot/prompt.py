"""Deliberately small instruction grammar for one object and one fixed tray."""
import re


def parse_instruction(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide an object description or a pick-and-place instruction")
    value = text.strip().lower().rstrip(".! ")
    value = re.sub(r"^(?:please\s+)?(?:pick\s+up|pick|grab|grasp)\s+", "", value)
    value = re.sub(r"\s+(?:and\s+)?(?:put|place|drop)\s+(?:it|the object)\s+"
                   r"(?:in|into|on)\s+(?:the\s+)?(?:fixed\s+)?tray$", "", value)
    value = re.sub(r"^(?:a|an|the)\s+", "", value).strip()
    # Never silently reinterpret an unsupported destination or multi-action task.
    if not value or re.search(r"\b(?:and|then|into|beside|behind|between|onto|place|put|drop)\b", value):
        raise ValueError("Supported task: 'pick up the <object> and put it in the tray'")
    if not re.fullmatch(r"[a-z0-9][a-z0-9 -]{0,95}", value):
        raise ValueError("Use a short, specific object description")
    return {"instruction": text.strip(), "object_description": value,
            "query": f"a {value}.", "destination": "fixed_tray"}
