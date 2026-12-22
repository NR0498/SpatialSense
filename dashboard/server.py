"""FastAPI development server for the SpatialSense Interactive Cloud Product.

Mirrors every Vercel Serverless API route (/api/health, /api/predict,
/api/inspections, /api/trials, /api/robot-sessions, /api/model/report,
/api/benchmarks, /api/datasets/*) locally.

Run from the repository root:
    python dashboard/server.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.index import (  # noqa: E402
    ROBOT_SPECS,
    _db_backend,
    db_insert,
    db_list,
    run_spatialsense_inference,
)

DASHBOARD_DIR = ROOT / "dashboard"
DATASETS_DIR = ROOT / "datasets"
MODELS_DIR = ROOT / "models"
PRESENTATIONS_DIR = ROOT / "docs" / "presentations"

try:
    import pybullet  # noqa: F401
    HAS_PYBULLET = True
except ImportError:
    HAS_PYBULLET = False

app = FastAPI(title="SpatialSense Studio API", version="2.5.0")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project": "SpatialSense",
        "model": "SpatialSenseNet v2",
        "database": _db_backend(),
        "pybullet": HAS_PYBULLET,
        "robots": list(ROBOT_SPECS.keys()),
        "datasets_available": sorted(p.name for p in DATASETS_DIR.glob("*.json")) if DATASETS_DIR.is_dir() else [],
    }


@app.get("/api/model/report")
def model_report():
    p = MODELS_DIR / "training_report.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Run python scripts/train_spatialsense_model.py first")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict(payload: dict):
    return run_spatialsense_inference(payload)


@app.post("/api/vision-analyze")
@app.post("/api/vlm-pipeline")
def vision_analyze(payload: dict):
    import os
    import urllib.request

    provider = str(payload.get("provider") or "local").lower()
    api_key = (
        payload.get("api_key")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("HF_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or ""
    )
    if provider == "local" or not api_key:
        return {"provider": "spatialsense-local-v2", "ai_enhanced": False}

    prompt = str(payload.get("prompt") or "Describe all objects and spatial layout.")
    mode = str(payload.get("mode") or "vision")
    image_b64 = str(payload.get("image_base64") or "")
    mime_type = str(payload.get("mime_type") or "image/jpeg")
    sys_prompt = (
        f'You are Qwen/SpatialSense VLM. Analyze image for "{prompt}" (mode={mode}). Return ONLY JSON: '
        '{"summary":"2-3 crisp sentences","objects":[{"label":"name","color":"color","position":"center",'
        '"est_distance_m":0.7,"est_size_cm":5.0,"confidence":0.93}],"lighting":"note","scene_notes":"note",'
        '"grasp_strategy":"top-down","recommended_jaw_mm":48,"safety_notes":"checked"}'
    )

    if provider in ("qwen_openrouter", "qwen_hf"):
        url = (
            "https://openrouter.ai/api/v1/chat/completions"
            if provider == "qwen_openrouter"
            else "https://router.huggingface.co/v1/chat/completions"
        )
        model_id = (
            "qwen/qwen2.5-vl-72b-instruct:free"
            if provider == "qwen_openrouter"
            else "Qwen/Qwen2.5-VL-7B-Instruct"
        )
        req_body = json.dumps({
            "model": model_id,
            "temperature": 0.2,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": sys_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                ],
            }],
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=req_body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_text = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        used = "Qwen2.5-VL-72B (OpenRouter Free)" if provider == "qwen_openrouter" else "Qwen2.5-VL-7B (HuggingFace Free)"
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        req_body = json.dumps({
            "contents": [{"parts": [{"text": sys_prompt}, {"inline_data": {"mime_type": mime_type, "data": image_b64}}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=req_body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "{}")
        used = "Gemini 2.5 Flash (Google AI Free)"

    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {"summary": raw_text, "objects": [], "lighting": "auto", "scene_notes": ""}
    return {"provider": used, "ai_enhanced": True, "result": parsed}


@app.get("/api/inspections")
def list_inspections():
    return {"database": _db_backend(), "items": db_list("vision_inspections")}


@app.post("/api/inspections")
def create_inspection(payload: dict):
    return {"database": _db_backend(), "item": db_insert("vision_inspections", payload)}


@app.get("/api/trials")
def list_trials():
    return {"database": _db_backend(), "items": db_list("sim_trials")}


@app.post("/api/trials")
def create_trial(payload: dict):
    return {"database": _db_backend(), "item": db_insert("sim_trials", payload)}


@app.get("/api/robot-sessions")
def list_robot_sessions():
    return {"database": _db_backend(), "items": db_list("robot_sessions")}


@app.post("/api/robot-sessions")
def create_robot_session(payload: dict):
    return {"database": _db_backend(), "item": db_insert("robot_sessions", payload)}


@app.get("/api/benchmarks")
def benchmarks():
    bundle = DASHBOARD_DIR / "data" / "spatialsense_data.json"
    if not bundle.is_file():
        raise HTTPException(status_code=404, detail="Run python scripts/build_dashboard_datasets.py first")
    return json.loads(bundle.read_text(encoding="utf-8"))


@app.get("/api/datasets/{name}")
def get_dataset(name: str):
    allowed = {
        "reachability": DATASETS_DIR / "so101_workspace_reachability.json",
        "clutter": DATASETS_DIR / "clutter_occlusion_stress_dataset.json",
        "ablation": DATASETS_DIR / "sensor_noise_ablation_dataset.json",
    }
    path = allowed.get(name)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{name}'")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def index():
    return FileResponse(DASHBOARD_DIR / "index.html")


if DATASETS_DIR.is_dir():
    app.mount("/datasets", StaticFiles(directory=str(DATASETS_DIR)), name="datasets")
if PRESENTATIONS_DIR.is_dir():
    app.mount("/docs/presentations", StaticFiles(directory=str(PRESENTATIONS_DIR)), name="presentations")
app.mount("/", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    print(f"SpatialSense Studio running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
