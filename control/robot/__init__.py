"""Prompt-driven physical SO-101 tools; planning never opens a motor port."""
import os
from pathlib import Path

# Match the project's existing simulator cache, without downloading or overriding
# an explicitly selected cache. Set before any Hugging Face module is imported.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache/huggingface"))
os.environ.setdefault("SPATIALSENSE_OFFLINE", "1")
