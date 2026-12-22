/* Exact JavaScript forward-pass engine for PyTorch-trained SpatialSenseNet v2 weights (Multi-Robot aware) */
(function () {
  "use strict";

  const ROBOT_SPECS = {
    so101: { id: "so101", name: "SO-101 5-DOF", dof: 5, maxReach: 0.375, minReach: 0.12, maxJawMm: 62, gripper: "Compound Parallel Jaw" },
    ur5e: { id: "ur5e", name: "UR5e 6-DOF Cobot", dof: 6, maxReach: 0.58, minReach: 0.11, maxJawMm: 85, gripper: "Robotiq 2F-85" },
    franka: { id: "franka", name: "Franka FR3 (7-DOF)", dof: 7, maxReach: 0.62, minReach: 0.12, maxJawMm: 80, gripper: "Franka Precision Fingers" },
    scara: { id: "scara", name: "SCARA-400 (4-DOF)", dof: 4, maxReach: 0.52, minReach: 0.14, maxJawMm: 110, gripper: "Pneumatic Vacuum Cup" },
  };

  function linear(x, layer) {
    const out = new Array(layer.b.length);
    for (let i = 0; i < layer.b.length; i++) {
      let sum = layer.b[i];
      const wRow = layer.w[i];
      for (let j = 0; j < wRow.length; j++) sum += wRow[j] * x[j];
      out[i] = sum;
    }
    return out;
  }

  function relu(vec) {
    return vec.map((v) => (v > 0 ? v : 0));
  }

  function sigmoid(v) {
    return 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, v))));
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function standardize(raw, mean, std) {
    return raw.map((v, i) => (v - mean[i]) / (std[i] || 1.0));
  }

  function predictGrasp(params) {
    const w = window.SPATIALSENSE_DATA?.trained_model?.weights?.grasp_reachability;
    if (!w) return null;

    const robotId = (params.robot_type || "so101").toLowerCase();
    const spec = ROBOT_SPECS[robotId] || ROBOT_SPECS.so101;

    const baseX = -0.22;
    const baseY = 0.0;
    const x = Number(params.x_m ?? 0.04);
    const y = Number(params.y_m ?? -0.04);
    const sizeMm = Number(params.object_size_mm ?? 35);
    const z = Number(params.z_m ?? 0.75 + sizeMm / 2000.0);
    const radial = Math.hypot(x - baseX, y - baseY);

    // Scale coordinates proportionally to robot's reach envelope against canonical SO-101 URDF
    const ratio = ROBOT_SPECS.so101.maxReach / spec.maxReach;
    const effX = baseX + (x - baseX) * ratio;
    const effY = y * ratio;
    const effRad = radial * ratio;

    const raw = [
      effX,
      effY,
      z,
      effRad,
      sizeMm,
      Number(params.clutter_objects ?? 1),
      Number(params.occlusion_pct ?? 8),
      Number(params.depth_noise_mm ?? 2.0),
      Number(params.handeye_err_mm ?? 7.09),
      params.compound_jaw !== false ? 1.0 : 0.0,
      params.is_rgbd !== false ? 1.0 : 0.0,
    ];

    const xn = standardize(raw, w.mean, w.std);
    let h = relu(linear(xn, w.layers[0]));
    h = relu(linear(h, w.layers[1]));
    const out = linear(h, w.layers[2]);

    const reachProb = sigmoid(out[0]);
    let succProb = sigmoid(out[1]);
    if (sizeMm > spec.maxJawMm) succProb = Math.min(succProb, 0.14);
    const errMm = clamp(out[2] * (w.error_scale_mm || 80.0), 0.5, 120.0);

    let verdict = "GO — HIGH CONFIDENCE";
    let tone = "emerald";
    if (reachProb < 0.5) {
      verdict = `ABORT — OUTSIDE ${spec.name} REACH`;
      tone = "rose";
    } else if (sizeMm > spec.maxJawMm) {
      verdict = "ABORT — EXCEEDS GRIPPER SPAN";
      tone = "rose";
    } else if (succProb < 0.45) {
      verdict = "ABORT — HIGH FAIL RISK";
      tone = "rose";
    } else if (succProb < 0.78) {
      verdict = "CAUTION — MARGINAL";
      tone = "amber";
    }

    return {
      robot_type: spec.id,
      robot_name: spec.name,
      reach_prob: reachProb,
      success_prob: succProb,
      predicted_error_mm: errMm,
      radial_dist_m: radial,
      verdict,
      tone,
    };
  }

  function calibrateDepth(params) {
    const w = window.SPATIALSENSE_DATA?.trained_model?.weights?.depth_calibrator;
    if (!w) return null;

    const sensors = ["kv1", "kv2", "realsense", "xtion", "structure_sensor", "sim_rgbd"];
    const categories = ["book", "bottle", "bowl", "cup", "cube", "other"];
    const rawZ = Math.max(0.1, Number(params.raw_z_m ?? 1.2));
    const conf = Number(params.confidence ?? 0.78);
    const iou = Number(params.box_iou ?? 0.85);
    const sensor = params.sensor_type || "kv1";
    const cat = params.category || "cup";
    const isRgbd = sensor === "sim_rgbd" ? 1.0 : 0.0;

    const raw = [
      rawZ,
      Math.log(rawZ),
      conf,
      iou,
      isRgbd,
      ...sensors.map((s) => (s === sensor ? 1.0 : 0.0)),
      ...categories.map((c) => (c === cat || (c == "other" && !categories.slice(0, -1).includes(cat)) ? 1.0 : 0.0)),
    ];

    const xn = standardize(raw, w.mean, w.std);
    let h = relu(linear(xn, w.layers[0]));
    h = relu(linear(h, w.layers[1]));
    const out = linear(h, w.layers[2]);

    const scale = Math.exp(clamp(out[0], -0.6, 0.6));
    const bias = clamp(out[1], -0.4, 0.4);
    const calibratedZ = Math.max(0.05, rawZ * scale + bias);

    return {
      raw_z_m: rawZ,
      calibrated_z_m: calibratedZ,
      scale_factor: scale,
      bias_delta_m: bias,
    };
  }

  window.SpatialSenseModel = { predictGrasp, calibrateDepth, ROBOT_SPECS };
})();
