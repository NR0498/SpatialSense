/**
 * Zero-dependency Vercel Serverless API for SpatialSense Studio v2.5
 * Runs exact PyTorch-exported SpatialSenseNet v2 weights + Cloud Database (Supabase Postgres / Neon / Memory fallback).
 */
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
let WEIGHTS = null;
let REPORT = null;
let BENCHMARKS = null;

// Ephemeral fallback store when no cloud DB env var is attached yet
const MEM_DB = {
  vision_inspections: [
    {
      id: 1,
      created_at: "2026-12-22T12:00:00Z",
      image_name: "Aurora930 Real Tabletop",
      prompt: "a red cube.",
      robot_type: "so101",
      depth_mode: "rgbd",
      detected_label: "a red cube",
      confidence: 0.888,
      raw_z_m: 0.64,
      calibrated_z_m: 0.636,
      est_x_m: 0.05,
      est_y_m: -0.05,
      est_z_m: 0.768,
      span_cm: 3.5,
      reach_prob: 0.996,
      success_prob: 0.991,
      verdict: "GO — HIGH CONFIDENCE",
      details_json: { source: "aurora930_baseline" },
    },
  ],
  sim_trials: [
    {
      id: 1,
      created_at: "2026-12-22T12:05:00Z",
      robot_type: "so101",
      prompt: "a large blue cube.",
      depth_mode: "geometry-center",
      compound_jaw: true,
      box_gate: true,
      target_err_mm: 2.85,
      reach_prob: 0.995,
      success_prob: 0.988,
      outcome: "PLACED OK",
      passed: true,
    },
  ],
  robot_sessions: [
    {
      id: 1,
      created_at: "2026-12-22T12:10:00Z",
      robot_type: "so101",
      protocol: "usb_serial_bus",
      endpoint: "/dev/ttyACM0",
      status: "verified_90s_60hz",
      telemetry_hz: 60.0,
      latency_ms: 1.21,
      notes: "5,358 read-only bus polls, 0 faults",
    },
  ],
};

const ROBOT_SPECS = {
  so101: { name: "SO-101 5-DOF", maxReach: 0.375, maxJawMm: 62 },
  ur5e: { name: "UR5e 6-DOF Cobot", maxReach: 0.58, maxJawMm: 85 },
  franka: { name: "Franka Research 3 (7-DOF)", maxReach: 0.62, maxJawMm: 80 },
  scara: { name: "SCARA-400 (4-DOF Vacuum)", maxReach: 0.52, maxJawMm: 110 },
};

function loadJson(rel) {
  const p = path.join(ROOT, rel);
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null;
}

function getWeights() {
  if (!WEIGHTS) WEIGHTS = loadJson("models/spatialsense_v2_weights.json");
  return WEIGHTS;
}

function linear(x, layer) {
  return layer.b.map((b, i) => b + layer.w[i].reduce((s, w, j) => s + w * x[j], 0));
}
function relu(v) {
  return v.map((x) => (x > 0 ? x : 0));
}
function sigmoid(v) {
  const c = Math.max(-30, Math.min(30, v));
  return 1 / (1 + Math.exp(-c));
}

function runInference(payload = {}) {
  const w = getWeights();
  const gw = w.grasp_reachability;
  const dw = w.depth_calibrator;

  const robotType = String(payload.robot_type || "so101").toLowerCase();
  const spec = ROBOT_SPECS[robotType] || ROBOT_SPECS.so101;
  const x = Number(payload.x_m ?? 0.04);
  const y = Number(payload.y_m ?? -0.04);
  const sizeMm = Number(payload.object_size_mm ?? 35);
  const z = Number(payload.z_m ?? 0.75 + sizeMm / 2000);
  const radial = Math.hypot(x - -0.22, y);
  const ratio = ROBOT_SPECS.so101.maxReach / spec.maxReach;

  const gRaw = [
    -0.22 + (x - -0.22) * ratio,
    y * ratio,
    z,
    radial * ratio,
    sizeMm,
    Number(payload.clutter_objects ?? 1),
    Number(payload.occlusion_pct ?? 8),
    Number(payload.depth_noise_mm ?? 2),
    Number(payload.handeye_err_mm ?? 7.09),
    payload.compound_jaw !== false ? 1 : 0,
    payload.is_rgbd !== false ? 1 : 0,
  ];
  const gNorm = gRaw.map((v, i) => (v - gw.mean[i]) / (gw.std[i] || 1));
  let h = relu(linear(gNorm, gw.layers[0]));
  h = relu(linear(h, gw.layers[1]));
  const gOut = linear(h, gw.layers[2]);

  const reachProb = sigmoid(gOut[0]);
  let succProb = sigmoid(gOut[1]);
  if (sizeMm > spec.maxJawMm) succProb = Math.min(succProb, 0.14);
  const errMm = Math.max(0.5, Math.min(120, gOut[2] * (gw.error_scale_mm || 80)));

  let verdict = "GO — HIGH CONFIDENCE";
  if (reachProb < 0.5) verdict = `ABORT — OUTSIDE ${spec.name} REACH`;
  else if (sizeMm > spec.maxJawMm) verdict = "ABORT — EXCEEDS JAW SPAN";
  else if (succProb < 0.45) verdict = "ABORT — HIGH FAIL RISK";
  else if (succProb < 0.78) verdict = "CAUTION — MARGINAL";

  const sensors = ["kv1", "kv2", "realsense", "xtion", "structure_sensor", "sim_rgbd"];
  const cats = ["book", "bottle", "bowl", "cup", "cube", "other"];
  const rawZ = Math.max(0.1, Number(payload.raw_z_m ?? 1.2));
  const conf = Number(payload.confidence ?? 0.78);
  const iou = Number(payload.box_iou ?? 0.85);
  const sensor = String(payload.sensor_type || (payload.is_rgbd !== false ? "sim_rgbd" : "kv1"));
  const cat = String(payload.category || "cube");

  const dRaw = [
    rawZ,
    Math.log(rawZ),
    conf,
    iou,
    sensor === "sim_rgbd" ? 1 : 0,
    ...sensors.map((s) => (s === sensor ? 1 : 0)),
    ...cats.map((c) => (c === cat || (c === "other" && !cats.slice(0, -1).includes(cat)) ? 1 : 0)),
  ];
  const dNorm = dRaw.map((v, i) => (v - dw.mean[i]) / (dw.std[i] || 1));
  let dh = relu(linear(dNorm, dw.layers[0]));
  dh = relu(linear(dh, dw.layers[1]));
  const dOut = linear(dh, dw.layers[2]);
  const scale = Math.exp(Math.max(-0.6, Math.min(0.6, dOut[0])));
  const bias = Math.max(-0.4, Math.min(0.4, dOut[1]));

  return {
    model: w.model_name,
    robot_type: robotType,
    robot_name: spec.name,
    reach_prob: Number(reachProb.toFixed(4)),
    success_prob: Number(succProb.toFixed(4)),
    predicted_error_mm: Number(errMm.toFixed(2)),
    radial_dist_m: Number(radial.toFixed(4)),
    verdict,
    depth_calibration: {
      raw_z_m: Number(rawZ.toFixed(4)),
      calibrated_z_m: Number(Math.max(0.05, rawZ * scale + bias).toFixed(4)),
      scale_factor: Number(scale.toFixed(4)),
      bias_delta_m: Number(bias.toFixed(4)),
    },
  };
}

function hasSupabase() {
  return Boolean(process.env.SUPABASE_URL && (process.env.SUPABASE_SERVICE_ROLE_KEY || process.env.SUPABASE_ANON_KEY));
}

async function dbList(table) {
  if (hasSupabase()) {
    try {
      const base = process.env.SUPABASE_URL.replace(/\/$/, "");
      const key = process.env.SUPABASE_SERVICE_ROLE_KEY || process.env.SUPABASE_ANON_KEY;
      const r = await fetch(`${base}/rest/v1/${table}?select=*&order=created_at.desc&limit=25`, {
        headers: { apikey: key, Authorization: `Bearer ${key}` },
      });
      if (r.ok) return { database: "supabase-postgres", items: await r.json() };
    } catch (_) {}
  }
  return { database: "cloud-memory", items: MEM_DB[table] || [] };
}

async function dbInsert(table, payload) {
  if (hasSupabase()) {
    try {
      const base = process.env.SUPABASE_URL.replace(/\/$/, "");
      const key = process.env.SUPABASE_SERVICE_ROLE_KEY || process.env.SUPABASE_ANON_KEY;
      const r = await fetch(`${base}/rest/v1/${table}`, {
        method: "POST",
        headers: {
          apikey: key,
          Authorization: `Bearer ${key}`,
          "Content-Type": "application/json",
          Prefer: "return=representation",
        },
        body: JSON.stringify(payload),
      });
      if (r.ok) {
        const rows = await r.json();
        return { database: "supabase-postgres", item: Array.isArray(rows) ? rows[0] : rows };
      }
    } catch (_) {}
  }
  const item = { id: Date.now(), created_at: new Date().toISOString(), ...payload };
  MEM_DB[table] = [item, ...(MEM_DB[table] || [])].slice(0, 30);
  return { database: "cloud-memory", item };
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(200).json({ ok: true });

  const urlPath = (req.url || "/api/health").split("?")[0].replace(/\/$/, "");

  try {
    if (req.method === "GET") {
      if (urlPath === "/api" || urlPath === "/api/health" || urlPath === "/api/handler") {
        return res.status(200).json({
          status: "ok",
          project: "SpatialSense Studio",
          model: "SpatialSenseNet v2",
          deployment: "vercel-serverless",
          database: hasSupabase() ? "supabase-postgres" : "cloud-memory",
          robots: Object.keys(ROBOT_SPECS),
        });
      }
      if (urlPath === "/api/model/report") {
        if (!REPORT) REPORT = loadJson("models/training_report.json");
        return res.status(REPORT ? 200 : 404).json(REPORT || { error: "not found" });
      }
      if (urlPath === "/api/benchmarks") {
        if (!BENCHMARKS) BENCHMARKS = loadJson("dashboard/data/spatialsense_data.json");
        return res.status(BENCHMARKS ? 200 : 404).json(BENCHMARKS || { error: "not found" });
      }
      if (urlPath === "/api/inspections") return res.status(200).json(await dbList("vision_inspections"));
      if (urlPath === "/api/trials") return res.status(200).json(await dbList("sim_trials"));
      if (urlPath === "/api/robot-sessions") return res.status(200).json(await dbList("robot_sessions"));
      if (urlPath.startsWith("/api/datasets/")) {
        const name = urlPath.split("/").pop();
        const map = {
          reachability: "datasets/so101_workspace_reachability.json",
          clutter: "datasets/clutter_occlusion_stress_dataset.json",
          ablation: "datasets/sensor_noise_ablation_dataset.json",
        };
        const ds = map[name] ? loadJson(map[name]) : null;
        return res.status(ds ? 200 : 404).json(ds || { error: `Unknown dataset ${name}` });
      }
      return res.status(404).json({ error: `Unknown endpoint ${urlPath}` });
    }

    if (req.method === "POST") {
      const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
      if (urlPath === "/api/predict") return res.status(200).json(runInference(body));
      if (urlPath === "/api/vision-analyze" || urlPath === "/api/vlm-pipeline") {
        // Multi-provider Free VLM endpoint: Qwen2.5-VL (OpenRouter Free / HF Free) or Gemini 2.5 Flash Free
        const provider = String(body.provider || "local").toLowerCase();
        const prompt = String(body.prompt || "Describe all objects and spatial layout in this image.");
        const mode = String(body.mode || "vision"); // "vision" (standalone) or "robot" (hardware planning)
        const imageBase64 = String(body.image_base64 || "");
        const mimeType = String(body.mime_type || "image/jpeg");

        const openrouterKey = body.api_key || process.env.OPENROUTER_API_KEY || "";
        const hfKey = body.api_key || process.env.HF_API_KEY || "";
        const geminiKey = body.api_key || process.env.GEMINI_API_KEY || "";

        if (provider === "local" || (!openrouterKey && !hfKey && !geminiKey)) {
          return res.status(200).json({
            provider: "spatialsense-local-v2",
            ai_enhanced: false,
            message: "Zero-key local CV + SpatialSenseNet v2 pipeline active. Add a free Qwen2.5-VL (OpenRouter/HF) or Gemini API key to enable cloud VLM reasoning.",
          });
        }
        if (!imageBase64) {
          return res.status(400).json({ error: "image_base64 required for cloud VLM analysis" });
        }

        const sysPrompt =
          mode === "robot"
            ? `You are Qwen/SpatialSense Robotics VLM Planner. Analyze the workspace image for robot task: "${prompt}". ` +
              `Return ONLY valid JSON: {"summary":"2 crisp sentences on target & safe grasp strategy","target_object":"name","grasp_strategy":"top-down / side / cautious","obstacles":["list"],"recommended_jaw_mm":48,"safety_notes":"collision/occlusion warning","objects":[{"label":"name","color":"color","position":"center","est_distance_m":0.64,"est_size_cm":3.5,"confidence":0.93}]}.`
            : `You are SpatialSense Vision VLM. Analyze this image for user prompt: "${prompt}". ` +
              `Return ONLY valid JSON: {"summary":"2-3 vivid, accurate sentences answering the prompt with spatial details","objects":[{"label":"name","color":"color","position":"left/center/right/foreground","est_distance_m":0.7,"est_size_cm":5.0,"confidence":0.93}],"lighting":"brief lighting note","scene_notes":"composition, clutter, or spatial depth notes"}.`;

        let rawText = "{}";
        let usedProvider = provider;

        if (provider === "qwen_openrouter") {
          const r = await fetch("https://openrouter.ai/api/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${openrouterKey}`,
              "Content-Type": "application/json",
              "HTTP-Referer": "https://spatialsense-studio.vercel.app",
              "X-Title": "SpatialSense Studio",
            },
            body: JSON.stringify({
              model: "qwen/qwen2.5-vl-72b-instruct:free",
              temperature: 0.2,
              messages: [
                {
                  role: "user",
                  content: [
                    { type: "text", text: sysPrompt },
                    { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } },
                  ],
                },
              ],
            }),
          });
          if (!r.ok) return res.status(502).json({ error: `OpenRouter Qwen2.5-VL error (${r.status}): ${(await r.text()).slice(0, 220)}` });
          const j = await r.json();
          rawText = j?.choices?.[0]?.message?.content || "{}";
          usedProvider = "Qwen2.5-VL-72B (OpenRouter Free)";
        } else if (provider === "qwen_hf") {
          const r = await fetch("https://router.huggingface.co/v1/chat/completions", {
            method: "POST",
            headers: { Authorization: `Bearer ${hfKey}`, "Content-Type": "application/json" },
            body: JSON.stringify({
              model: "Qwen/Qwen2.5-VL-7B-Instruct",
              temperature: 0.2,
              max_tokens: 512,
              messages: [
                {
                  role: "user",
                  content: [
                    { type: "text", text: sysPrompt },
                    { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } },
                  ],
                },
              ],
            }),
          });
          if (!r.ok) return res.status(502).json({ error: `HuggingFace Qwen2.5-VL error (${r.status}): ${(await r.text()).slice(0, 220)}` });
          const j = await r.json();
          rawText = j?.choices?.[0]?.message?.content || "{}";
          usedProvider = "Qwen2.5-VL-7B (HuggingFace Free)";
        } else {
          const geminiUrl = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(geminiKey)}`;
          const gResp = await fetch(geminiUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              contents: [{ parts: [{ text: sysPrompt }, { inline_data: { mime_type: mimeType, data: imageBase64 } }] }],
              generationConfig: { temperature: 0.2, responseMimeType: "application/json" },
            }),
          });
          if (!gResp.ok) return res.status(502).json({ error: `Gemini Vision error (${gResp.status}): ${(await gResp.text()).slice(0, 220)}` });
          const gJson = await gResp.json();
          rawText = gJson?.candidates?.[0]?.content?.parts?.[0]?.text || "{}";
          usedProvider = "Gemini 2.5 Flash (Google AI Free)";
        }

        // Clean optional markdown code fences around JSON
        const cleaned = rawText.replace(/^```json\s*/i, "").replace(/^```\s*/i, "").replace(/```$/i, "").trim();
        let parsed = {};
        try {
          parsed = JSON.parse(cleaned);
        } catch (_) {
          parsed = { summary: rawText, objects: [], lighting: "auto", scene_notes: "" };
        }
        return res.status(200).json({ provider: usedProvider, ai_enhanced: true, result: parsed });
      }
      if (urlPath === "/api/inspections") return res.status(201).json(await dbInsert("vision_inspections", body));
      if (urlPath === "/api/trials") return res.status(201).json(await dbInsert("sim_trials", body));
      if (urlPath === "/api/robot-sessions") return res.status(201).json(await dbInsert("robot_sessions", body));
      return res.status(404).json({ error: `Unknown POST endpoint ${urlPath}` });
    }

    return res.status(405).json({ error: "Method not allowed" });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
};
