/* Advanced Multi-Robot 3D Tabletop Simulator (SO-101, UR5e, Franka FR3, SCARA-400) + Multi-Step Prompts + TCP Trail */
(function () {
  "use strict";

  const TABLE_Z = 0.75;
  const BASE_POS = { x: -0.22, y: 0.0, z: 0.753 };
  const CAM_EYE = { x: 0.65, y: -0.75, z: 1.35 };
  const DROP_ZONE = { x: 0.06, y: 0.16, z: TABLE_Z };

  const ROBOTS = {
    so101: {
      id: "so101",
      name: "SO-101 5-DOF",
      dof: 5,
      maxReach: 0.375,
      baseH: 0.095,
      l1: 0.116,
      l2: 0.135,
      l3: 0.105,
      baseColor: "#eab308",
      linkColors: ["#facc15", "#eab308", "#facc15", "#1e293b"],
      jointAccent: "#38bdf8",
      gripperType: "parallel",
      desc: "Desktop 3D-printed 5-DOF · Compound Jaw",
    },
    ur5e: {
      id: "ur5e",
      name: "UR5e 6-DOF Cobot",
      dof: 6,
      maxReach: 0.58,
      baseH: 0.115,
      l1: 0.175,
      l2: 0.185,
      l3: 0.115,
      baseColor: "#64748b",
      linkColors: ["#cbd5e1", "#94a3b8", "#e2e8f0", "#0284c7"],
      jointAccent: "#0ea5e9",
      gripperType: "robotiq",
      desc: "Industrial 6-DOF Cobot · Robotiq 2F-85",
    },
    franka: {
      id: "franka",
      name: "Franka FR3 (7-DOF)",
      dof: 7,
      maxReach: 0.62,
      baseH: 0.125,
      l1: 0.185,
      l2: 0.195,
      l3: 0.120,
      baseColor: "#e2e8f0",
      linkColors: ["#f8fafc", "#cbd5e1", "#f8fafc", "#334155"],
      jointAccent: "#10b981",
      gripperType: "franka",
      desc: "Research 7-DOF Panda · Precision Fingers",
    },
    scara: {
      id: "scara",
      name: "SCARA-400 (4-DOF)",
      dof: 4,
      maxReach: 0.52,
      baseH: 0.25,
      l1: 0.22,
      l2: 0.20,
      l3: 0.09,
      baseColor: "#1e293b",
      linkColors: ["#334155", "#06b6d4", "#0e7490", "#67e8f9"],
      jointAccent: "#22d3ee",
      gripperType: "vacuum",
      desc: "High-Speed 4-DOF Planar + Vacuum Suction",
    },
  };

  const PRESETS = {
    clutter_4: {
      prompt: "sort all objects into drop tray",
      objects: [
        { id: "obj1", name: "red cube", shape: "cube", size: 0.035, color: "#ef4444", x: 0.04, y: -0.06, z: TABLE_Z + 0.0175, occluded: 0.14 },
        { id: "obj2", name: "large blue cube", shape: "cube", size: 0.050, color: "#3b82f6", x: 0.12, y: 0.03, z: TABLE_Z + 0.025, occluded: 0.05 },
        { id: "obj3", name: "green cylinder", shape: "cylinder", size: 0.036, color: "#10b981", x: -0.02, y: 0.05, z: TABLE_Z + 0.018, occluded: 0.10 },
        { id: "obj4", name: "amber sphere", shape: "sphere", size: 0.036, color: "#f59e0b", x: 0.11, y: -0.11, z: TABLE_Z + 0.018, occluded: 0.08 },
      ],
    },
    stack_task: {
      prompt: "stack red cube on large blue cube",
      objects: [
        { id: "obj1", name: "red cube", shape: "cube", size: 0.035, color: "#ef4444", x: 0.02, y: -0.08, z: TABLE_Z + 0.0175, occluded: 0.06 },
        { id: "obj2", name: "large blue cube", shape: "cube", size: 0.050, color: "#3b82f6", x: 0.09, y: 0.07, z: TABLE_Z + 0.025, occluded: 0.04 },
      ],
    },
    single_red: {
      prompt: "a red cube.",
      objects: [
        { id: "obj1", name: "red cube", shape: "cube", size: 0.035, color: "#ef4444", x: 0.05, y: -0.05, z: TABLE_Z + 0.0175, occluded: 0.08 },
      ],
    },
    occlusion_p14: {
      prompt: "locate occluded cube behind cylinder",
      objects: [
        { id: "obj1", name: "red cube", shape: "cube", size: 0.035, color: "#ef4444", x: -0.03, y: -0.02, z: TABLE_Z + 0.0175, occluded: 0.68 },
        { id: "obj3", name: "green cylinder", shape: "cylinder", size: 0.048, color: "#10b981", x: 0.02, y: -0.06, z: TABLE_Z + 0.024, occluded: 0.04 },
      ],
    },
    reach_g12: {
      prompt: "far-edge reach boundary test (G12)",
      objects: [
        { id: "obj2", name: "large blue cube", shape: "cube", size: 0.050, color: "#3b82f6", x: 0.22, y: -0.16, z: TABLE_Z + 0.025, occluded: 0.05 },
      ],
    },
  };

  const CAM_VIEWS = {
    iso: { yaw: -0.68, pitch: 0.56, dist: 1.06 },
    top: { yaw: -1.57, pitch: 1.36, dist: 1.04 },
    side: { yaw: -1.55, pitch: 0.24, dist: 1.12 },
    sensor: { yaw: -0.84, pitch: 0.62, dist: 1.16 },
  };

  class SpatialSenseSim3D {
    constructor() {
      this.canvas = document.getElementById("simCanvas");
      this.ctx = this.canvas.getContext("2d");
      this.rgbCanvas = document.getElementById("camRgbCanvas");
      this.rgbCtx = this.rgbCanvas.getContext("2d");
      this.depthCanvas = document.getElementById("camDepthCanvas");
      this.depthCtx = this.depthCanvas.getContext("2d");

      this.robotId = "so101";
      this.speed = 1.0;

      // Smooth orbit camera with target interpolation
      this.yaw = CAM_VIEWS.iso.yaw;
      this.pitch = CAM_VIEWS.iso.pitch;
      this.dist = CAM_VIEWS.iso.dist;
      this.camTargetYaw = this.yaw;
      this.camTargetPitch = this.pitch;
      this.camTargetDist = this.dist;
      this.target = { x: 0.02, y: 0.0, z: 0.82 };
      this.dragging = false;
      this.lastMouse = { x: 0, y: 0 };

      this.joints = [0.16, 0.28, 0.85, 1.05, 0.0, 0.85];
      this.targetJoints = [...this.joints];
      this.heldObject = null;
      this.tcpTrail = [];

      this.objects = [];
      this.predictedDot = null;
      this.selectedObject = null;
      this.running = false;
      this.stageStates = Array(6).fill("idle");
      this.trialLog = [];

      this.loopActive = false;
      this.rafId = null;
      this.initControls();
      this.loadPreset("clutter_4");
      this.bindMouse();
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && this.isSimVisible()) this.ensureLoop();
      });
      this.ensureLoop();
    }

    getRobot() {
      return ROBOTS[this.robotId] || ROBOTS.so101;
    }

    initControls() {
      // Robot Platform Switcher Cards
      const rWrap = document.getElementById("simRobotCards");
      rWrap.innerHTML = Object.values(ROBOTS)
        .map(
          (r) => `
          <button class="robot-card ${r.id === this.robotId ? "active" : ""}" data-robot="${r.id}">
            <strong>${r.name}</strong>
            <span>${r.desc}</span>
          </button>`
        )
        .join("");
      rWrap.querySelectorAll(".robot-card").forEach((btn) => {
        btn.addEventListener("click", () => {
          this.robotId = btn.dataset.robot;
          rWrap.querySelectorAll(".robot-card").forEach((b) => b.classList.toggle("active", b.dataset.robot === this.robotId));
          this.tcpTrail = [];
          this.resetArm(false);
          this.previewPerception();
          this.setHud(`SWITCHED PLATFORM: ${this.getRobot().name.toUpperCase()} (${this.getRobot().maxReach * 100} cm REACH)`, "OUTCOME: READY");
        });
      });

      // Camera view presets
      document.querySelectorAll("[data-camview]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const v = CAM_VIEWS[btn.dataset.camview];
          if (!v) return;
          this.camTargetYaw = v.yaw;
          this.camTargetPitch = v.pitch;
          this.camTargetDist = v.dist;
        });
      });

      // Speed pills
      document.querySelectorAll("[data-speed]").forEach((btn) => {
        btn.addEventListener("click", () => {
          this.speed = Number(btn.dataset.speed);
          document.querySelectorAll("[data-speed]").forEach((b) => b.classList.toggle("active-toggle", b === btn));
        });
      });

      // Joint sliders
      const sliderDefs = [
        { key: 0, label: "Base / Pan", min: -115, max: 115, val: 9 },
        { key: 1, label: "Shoulder / Link1", min: -95, max: 95, val: 16 },
        { key: 2, label: "Elbow / Link2", min: -95, max: 115, val: 49 },
        { key: 3, label: "Wrist / Z-Quill", min: -95, max: 115, val: 60 },
        { key: 4, label: "Tool Roll", min: -150, max: 150, val: 0 },
        { key: 5, label: "Gripper / Suction", min: 0, max: 100, val: 85 },
      ];
      const container = document.getElementById("jointSliders");
      container.innerHTML = sliderDefs
        .map(
          (d) => `
          <div class="slider-row">
            <div class="ctrl-label"><span>${d.label}</span><span class="mono" id="jVal_${d.key}">${d.key === 5 ? d.val + "%" : d.val + "°"}</span></div>
            <input type="range" id="jSlide_${d.key}" min="${d.min}" max="${d.max}" value="${d.val}" />
          </div>`
        )
        .join("");

      sliderDefs.forEach((d) => {
        const el = document.getElementById(`jSlide_${d.key}`);
        el.addEventListener("input", () => {
          const v = Number(el.value);
          document.getElementById(`jVal_${d.key}`).textContent = d.key === 5 ? `${v}%` : `${v}°`;
          this.running = false;
          this.joints[d.key] = d.key === 5 ? v / 100 : (v * Math.PI) / 180;
          this.targetJoints[d.key] = this.joints[d.key];
        });
      });

      document.getElementById("simPreset").addEventListener("change", (e) => this.loadPreset(e.target.value));
      document.getElementById("simDepthMode").addEventListener("change", () => this.previewPerception());
      ["chkBoxGate", "chkCompoundJaw", "chkReachRing", "chkFrustum", "chkTrail"].forEach((id) => {
        const node = document.getElementById(id);
        if (node) node.addEventListener("change", () => this.previewPerception());
      });
      document.querySelectorAll(".prompt-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.getElementById("simPrompt").value = btn.dataset.prompt;
          if (btn.dataset.preset) this.loadPreset(btn.dataset.preset);
          else this.previewPerception();
        });
      });
      document.getElementById("simPrompt").addEventListener("input", () => this.previewPerception());
      document.getElementById("btnRunCycle").addEventListener("click", () => this.runFullCycle());
      document.getElementById("btnRandomize").addEventListener("click", () => this.randomizeScene());
      document.getElementById("btnBatchEval").addEventListener("click", () => this.runBatchEval(10));
      document.getElementById("btnResetSim").addEventListener("click", () => this.resetArm());
    }

    spawnFromVision(analysis) {
      this.robotId = analysis.robot_type || "so101";
      document.querySelectorAll("#simRobotCards .robot-card").forEach((b) =>
        b.classList.toggle("active", b.dataset.robot === this.robotId)
      );
      this.objects = [
        {
          id: "vis_obj",
          name: analysis.detected_label || "detected object",
          shape: analysis.detected_label.includes("sphere") ? "sphere" : analysis.detected_label.includes("cylinder") ? "cylinder" : "cube",
          size: Math.max(0.028, Math.min(0.06, (analysis.span_cm || 3.5) / 100)),
          color: analysis.hex_color || "#ef4444",
          x: Math.max(-0.08, Math.min(0.24, analysis.est_x_m || 0.05)),
          y: Math.max(-0.18, Math.min(0.16, analysis.est_y_m || -0.04)),
          z: TABLE_Z + Math.max(0.028, Math.min(0.06, (analysis.span_cm || 3.5) / 100)) / 2,
          occluded: 0.08,
        },
      ];
      document.getElementById("simPrompt").value = analysis.prompt || "a red cube.";
      this.resetArm(false);
      this.previewPerception();
      this.setHud(`IMPORTED FROM VISION STUDIO: "${analysis.prompt}"`, "OUTCOME: READY TO EXECUTE");
    }

    syncSlidersFromJoints() {
      for (let i = 0; i < 6; i++) {
        const el = document.getElementById(`jSlide_${i}`);
        const lbl = document.getElementById(`jVal_${i}`);
        if (!el || !lbl) continue;
        if (i === 5) {
          const pct = Math.round(this.joints[i] * 100);
          el.value = pct;
          lbl.textContent = `${pct}%`;
        } else {
          const deg = Math.round((this.joints[i] * 180) / Math.PI);
          el.value = deg;
          lbl.textContent = `${deg}°`;
        }
      }
    }

    loadPreset(key) {
      const p = PRESETS[key] || PRESETS.clutter_4;
      this.running = false;
      this.heldObject = null;
      this.tcpTrail = [];
      this.objects = p.objects.map((o) => ({ ...o }));
      const sel = document.getElementById("simPreset");
      if (sel) sel.value = key;
      document.getElementById("simPrompt").value = p.prompt;
      this.resetArm(false);
      this.previewPerception();
    }

    randomizeScene() {
      this.running = false;
      this.heldObject = null;
      this.tcpTrail = [];
      const shapes = [
        { name: "red cube", shape: "cube", size: 0.035, color: "#ef4444" },
        { name: "large blue cube", shape: "cube", size: 0.050, color: "#3b82f6" },
        { name: "green cylinder", shape: "cylinder", size: 0.036, color: "#10b981" },
        { name: "amber sphere", shape: "sphere", size: 0.036, color: "#f59e0b" },
      ];
      const count = 2 + Math.floor(Math.random() * 3);
      const chosen = [...shapes].sort(() => Math.random() - 0.5).slice(0, count);
      this.objects = chosen.map((s, idx) => ({
        id: `rand_${idx}`,
        ...s,
        x: Number((-0.04 + Math.random() * 0.24).toFixed(3)),
        y: Number((-0.15 + Math.random() * 0.22).toFixed(3)),
        z: TABLE_Z + s.size / 2,
        occluded: Number((0.04 + Math.random() * 0.25).toFixed(2)),
      }));
      document.getElementById("simPrompt").value = `a ${this.objects[0].name}.`;
      this.resetArm(false);
      this.previewPerception();
    }

    resetArm(clearStages = true) {
      this.running = false;
      this.heldObject = null;
      this.tcpTrail = [];
      this.targetJoints = [0.16, 0.28, 0.85, 1.05, 0.0, 0.85];
      this.joints = [...this.targetJoints];
      this.syncSlidersFromJoints();
      if (clearStages) {
        this.stageStates = Array(6).fill("idle");
        this.renderStageStrip();
        this.setHud(`STAGE: IDLE · ${this.getRobot().name.toUpperCase()} READY`, "OUTCOME: STANDBY");
      }
    }

    matchPromptTarget() {
      const q = document.getElementById("simPrompt").value.toLowerCase();
      let best = this.objects[0] || null;
      let bestScore = -1;
      for (const obj of this.objects) {
        let s = 0;
        if (q.includes("red") && obj.name.includes("red")) s += 3;
        if (q.includes("blue") && obj.name.includes("blue")) s += 3;
        if (q.includes("green") && obj.name.includes("green")) s += 3;
        if ((q.includes("amber") || q.includes("yellow")) && obj.name.includes("amber")) s += 3;
        if (q.includes("cube") && obj.shape === "cube") s += 2;
        if (q.includes("large") && obj.size >= 0.045) s += 2;
        if (q.includes("cylinder") && obj.shape === "cylinder") s += 2;
        if (q.includes("sphere") && obj.shape === "sphere") s += 2;
        if (s > bestScore) {
          bestScore = s;
          best = obj;
        }
      }
      return best;
    }

    previewPerception(targetObj = null) {
      const obj = targetObj || this.matchPromptTarget();
      this.selectedObject = obj;
      if (!obj) return null;

      const robot = this.getRobot();
      const mode = document.getElementById("simDepthMode").value;
      const boxGate = document.getElementById("chkBoxGate").checked;
      const occ = obj.occluded || 0.05;

      let conf = 0.89 - occ * 0.45 - (occ > 0.55 ? (occ - 0.55) * 1.45 : 0);
      conf = Math.max(0.14, Math.min(0.95, conf));
      const oversizedTableHit = !boxGate && occ >= 0.14;

      let pred = { x: obj.x, y: obj.y, z: obj.z };
      if (oversizedTableHit) {
        pred = { x: obj.x + 0.095, y: obj.y + 0.065, z: TABLE_Z + 0.005 };
      } else if (mode === "monocular") {
        const vx = obj.x - CAM_EYE.x, vy = obj.y - CAM_EYE.y, vz = obj.z - CAM_EYE.z;
        const norm = Math.hypot(vx, vy, vz) || 1;
        pred = { x: obj.x + (vx / norm) * 0.54, y: obj.y + (vy / norm) * 0.54, z: obj.z + (vz / norm) * 0.54 };
      } else if (mode === "rgbd_grasp") {
        pred = { x: obj.x + 0.007, y: obj.y - 0.008, z: obj.z + 0.009 };
      } else {
        pred = { x: obj.x + 0.004, y: obj.y - 0.004, z: obj.z + 0.003 };
      }

      const errMm = Math.hypot(pred.x - obj.x, pred.y - obj.y, pred.z - obj.z) * 1000;
      const radialFromBase = Math.hypot(pred.x - BASE_POS.x, pred.y - BASE_POS.y);
      const reachable = radialFromBase >= 0.11 && radialFromBase <= robot.maxReach && pred.z >= TABLE_Z - 0.02;

      this.predictedDot = {
        ...pred,
        errMm,
        conf,
        oversizedTableHit,
        gateRejected: boxGate && conf < 0.35,
        reachable,
        radialFromBase,
      };

      // Live SpatialSenseNet v2 neural inference (multi-robot aware!)
      if (window.SpatialSenseModel) {
        const isRgbd = mode !== "monocular";
        const ml = window.SpatialSenseModel.predictGrasp({
          robot_type: this.robotId,
          x_m: obj.x,
          y_m: obj.y,
          z_m: obj.z,
          object_size_mm: obj.size * 1000,
          clutter_objects: this.objects.length,
          occlusion_pct: occ * 100,
          depth_noise_mm: isRgbd ? (mode === "geometry_center" ? 1.5 : 4.0) : 42.0,
          handeye_err_mm: 7.09,
          compound_jaw: document.getElementById("chkCompoundJaw").checked,
          is_rgbd: isRgbd,
        });
        if (ml) {
          this.lastMl = ml;
          const rEl = document.getElementById("simMlReach");
          const sEl = document.getElementById("simMlSucc");
          const eEl = document.getElementById("simMlErr");
          const vEl = document.getElementById("simModelVerdict");
          if (rEl) rEl.textContent = `${(ml.reach_prob * 100).toFixed(1)}%`;
          if (sEl) sEl.textContent = `${(ml.success_prob * 100).toFixed(1)}%`;
          if (eEl) eEl.textContent = `${ml.predicted_error_mm.toFixed(1)} mm`;
          if (vEl) {
            vEl.textContent = ml.verdict;
            vEl.className = `pill ${ml.tone}`;
            vEl.style.padding = "2px 8px";
            vEl.style.fontSize = "10px";
          }
        }
      }

      this.renderCameraInsets();
      return this.predictedDot;
    }

    solveIK(tx, ty, tz, jawOpen = 0.85) {
      const r = this.getRobot();
      const dx = tx - BASE_POS.x;
      const dy = ty - BASE_POS.y;
      if (r.id === "scara") {
        // 2-link planar SCARA IK + vertical Z quill
        const dist = Math.min(r.l1 + r.l2 - 0.01, Math.max(0.06, Math.hypot(dx, dy)));
        const cos2 = Math.max(-1, Math.min(1, (dist * dist - r.l1 * r.l1 - r.l2 * r.l2) / (2 * r.l1 * r.l2)));
        const q2 = Math.acos(cos2);
        const q1 = Math.atan2(dy, dx) - Math.atan2(r.l2 * Math.sin(q2), r.l1 + r.l2 * Math.cos(q2));
        const quillDrop = Math.max(0.02, Math.min(0.24, BASE_POS.z + r.baseH - tz));
        return [q1, q2, quillDrop * 4.5, 0.0, 0.0, jawOpen];
      }

      const pan = Math.atan2(dy, dx);
      const horiz = Math.hypot(dx, dy);
      const shoulderZ = BASE_POS.z + r.baseH;
      const wristR = Math.max(0.05, horiz - 0.02);
      const wristZ = tz + r.l3;
      const dz = wristZ - shoulderZ;
      const d = Math.min(r.l1 + r.l2 - 0.008, Math.max(0.05, Math.hypot(wristR, dz)));
      const cosElbow = Math.max(-1, Math.min(1, (d * d - r.l1 * r.l1 - r.l2 * r.l2) / (2 * r.l1 * r.l2)));
      const elbow = Math.acos(cosElbow);
      const alpha = Math.atan2(wristR, dz);
      const beta = Math.acos(Math.max(-1, Math.min(1, (r.l1 * r.l1 + d * d - r.l2 * r.l2) / (2 * r.l1 * d))));
      const shoulder = alpha - beta;
      const wristFlex = Math.PI - (shoulder + elbow);
      return [
        Math.max(-2.1, Math.min(2.1, pan)),
        Math.max(-1.75, Math.min(1.75, shoulder)),
        Math.max(-1.75, Math.min(1.75, elbow)),
        Math.max(-1.75, Math.min(1.75, wristFlex)),
        0.0,
        jawOpen,
      ];
    }

    computeArmPoints(joints) {
      const r = this.getRobot();
      if (r.id === "scara") {
        const [q1, q2, qz] = joints;
        const p0 = { x: BASE_POS.x, y: BASE_POS.y, z: BASE_POS.z };
        const p1 = { x: BASE_POS.x, y: BASE_POS.y, z: BASE_POS.z + r.baseH };
        const p2 = { x: p1.x + r.l1 * Math.cos(q1), y: p1.y + r.l1 * Math.sin(q1), z: p1.z };
        const p3 = { x: p2.x + r.l2 * Math.cos(q1 + q2), y: p2.y + r.l2 * Math.sin(q1 + q2), z: p2.z };
        const drop = Math.max(0.03, Math.min(0.24, qz / 4.5));
        const p4 = { x: p3.x, y: p3.y, z: p3.z - drop };
        return [p0, p1, p2, p3, p4];
      }

      const [pan, lift, elbow, wflex] = joints;
      const cp = Math.cos(pan), sp = Math.sin(pan);
      const p0 = { x: BASE_POS.x, y: BASE_POS.y, z: BASE_POS.z };
      const p1 = { x: BASE_POS.x, y: BASE_POS.y, z: BASE_POS.z + r.baseH };
      const p2 = { x: p1.x + Math.sin(lift) * r.l1 * cp, y: p1.y + Math.sin(lift) * r.l1 * sp, z: p1.z + Math.cos(lift) * r.l1 };
      const a2 = lift + elbow;
      const p3 = { x: p2.x + Math.sin(a2) * r.l2 * cp, y: p2.y + Math.sin(a2) * r.l2 * sp, z: p2.z + Math.cos(a2) * r.l2 };
      const a3 = a2 + wflex;
      const p4 = { x: p3.x + Math.sin(a3) * r.l3 * cp, y: p3.y + Math.sin(a3) * r.l3 * sp, z: p3.z + Math.cos(a3) * r.l3 };
      return [p0, p1, p2, p3, p4];
    }

    renderStageStrip() {
      document.querySelectorAll("#simStageStrip .stage-pill").forEach((el, idx) => {
        el.className = "stage-pill";
        if (this.stageStates[idx] === "active") el.classList.add("active");
        if (this.stageStates[idx] === "done") el.classList.add("done");
        if (this.stageStates[idx] === "fail") el.classList.add("fail");
      });
    }

    setHud(statusText, outcomeText) {
      document.getElementById("simHudStatus").textContent = statusText;
      if (outcomeText) document.getElementById("simHudOutcome").textContent = outcomeText;
    }

    logTrial(mode, errMm, outcome, ok) {
      this.trialLog.unshift({ n: this.trialLog.length + 1, robot: this.robotId.toUpperCase(), mode, errMm, outcome, ok });
      const body = document.getElementById("simLogBody");
      body.innerHTML = this.trialLog
        .slice(0, 12)
        .map(
          (r) => `
          <tr>
            <td class="mono">${r.robot}</td>
            <td class="mono">${r.mode}</td>
            <td class="mono">${r.errMm != null ? r.errMm.toFixed(1) + "mm" : "—"}</td>
            <td><span class="pill ${r.ok ? "emerald" : "rose"}" style="padding:2px 7px;font-size:10px;">${r.outcome}</span></td>
          </tr>`
        )
        .join("");
      const wins = this.trialLog.filter((r) => r.ok).length;
      document.getElementById("simSessionStats").textContent = `${wins}/${this.trialLog.length} (${Math.round((100 * wins) / this.trialLog.length)}%)`;

      // Persist trial asynchronously to DB (/api/trials)
      fetch("/api/trials", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          robot_type: this.robotId,
          prompt: document.getElementById("simPrompt").value,
          depth_mode: mode,
          compound_jaw: document.getElementById("chkCompoundJaw").checked,
          box_gate: document.getElementById("chkBoxGate").checked,
          target_err_mm: errMm,
          reach_prob: this.lastMl ? this.lastMl.reach_prob : 0.95,
          success_prob: this.lastMl ? this.lastMl.success_prob : 0.95,
          outcome,
          passed: ok,
        }),
      }).catch(() => {});
    }

    async executeSinglePickPlace(obj, dest, highArc = false) {
      const pred = this.previewPerception(obj);
      const modeLabel = document.getElementById("simDepthMode").value.replace("_", "-");
      const compoundJaw = document.getElementById("chkCompoundJaw").checked;
      const wait = (ms) => new Promise((res) => setTimeout(res, Math.max(90, ms / this.speed)));

      const stepStage = (idx, label) => {
        this.stageStates[idx] = "active";
        this.renderStageStrip();
        this.setHud(label, "OUTCOME: EXECUTING...");
      };

      stepStage(0, `STAGE 1/6: PERCEIVE "${obj.name}" [${this.getRobot().name}]`);
      await wait(340);
      if (pred.gateRejected) {
        this.stageStates[0] = "fail";
        this.renderStageStrip();
        this.setHud("STAGE 1 FAILED: OCCLUSION DROPPED CONF < 0.35", "OUTCOME: PERCEPTION MISS");
        this.logTrial(modeLabel, null, "OCCLUSION MISS", false);
        return false;
      }
      this.stageStates[0] = "done";

      stepStage(1, `STAGE 2/6: BOX-SANITY & DEPTH (${pred.errMm.toFixed(1)} mm)`);
      await wait(320);
      if (pred.oversizedTableHit) {
        this.stageStates[1] = "fail";
        this.renderStageStrip();
        this.setHud("STAGE 2 FAILED: OVERSIZED TABLE BOX", "OUTCOME: WRONG BOX");
        this.logTrial(modeLabel, pred.errMm, "OVERSIZED BOX", false);
        return false;
      }
      this.stageStates[1] = "done";

      stepStage(2, "STAGE 3/6: EYE-TO-HAND CALIBRATION TRANSFORM");
      await wait(280);
      this.stageStates[2] = "done";

      stepStage(3, `STAGE 4/6: ${this.getRobot().dof}-DOF INVERSE KINEMATICS`);
      await wait(300);
      if (!pred.reachable) {
        this.stageStates[3] = "fail";
        this.renderStageStrip();
        const reason = pred.z < TABLE_Z - 0.02 ? "BELOW TABLE (MONOCULAR)" : `OUTSIDE ${this.getRobot().name} REACH`;
        this.setHud(`STAGE 4 REJECTED: ${reason}`, "OUTCOME: IK REJECT");
        this.logTrial(modeLabel, pred.errMm, pred.z < TABLE_Z - 0.02 ? "BELOW TABLE" : "REACH LIMIT", false);
        return false;
      }
      this.stageStates[3] = "done";

      stepStage(4, "STAGE 5/6: APPROACH, GRASP & SUSTAINED LIFT");
      this.targetJoints = this.solveIK(pred.x, pred.y, pred.z + (highArc ? 0.14 : 0.09), 0.9);
      await wait(520);
      this.targetJoints = this.solveIK(pred.x, pred.y, pred.z + 0.008, 0.9);
      await wait(480);
      this.targetJoints = this.solveIK(pred.x, pred.y, pred.z + 0.008, 0.12);
      await wait(360);

      const legacyCubeSlip = this.robotId === "so101" && !compoundJaw && obj.shape === "cube" && obj.size >= 0.045;
      if (legacyCubeSlip) {
        this.targetJoints = this.solveIK(pred.x, pred.y, pred.z + 0.11, 0.12);
        await wait(480);
        this.stageStates[4] = "fail";
        this.renderStageStrip();
        this.setHud("STAGE 5 FAILED: LEGACY HULL JAW SLIPPED 50mm CUBE", "OUTCOME: GRASP SLIP");
        this.logTrial(modeLabel, pred.errMm, "JAW SLIP", false);
        return false;
      }

      this.heldObject = obj;
      this.targetJoints = this.solveIK(pred.x, pred.y, pred.z + (highArc ? 0.15 : 0.11), 0.14);
      await wait(520);
      this.stageStates[4] = "done";

      stepStage(5, "STAGE 6/6: TRANSPORT & CONTROLLED RELEASE");
      this.targetJoints = this.solveIK(dest.x, dest.y, dest.z + (highArc ? 0.15 : 0.11), 0.14);
      await wait(580);
      this.targetJoints = this.solveIK(dest.x, dest.y, dest.z + obj.size / 2 + 0.006, 0.14);
      await wait(460);
      this.heldObject = null;
      obj.x = dest.x;
      obj.y = dest.y;
      obj.z = dest.z + obj.size / 2;
      this.targetJoints = this.solveIK(dest.x, dest.y, dest.z + 0.12, 0.9);
      await wait(400);
      this.stageStates[5] = "done";
      this.renderStageStrip();
      this.logTrial(modeLabel, pred.errMm, "PLACED OK", true);
      return true;
    }

    async runFullCycle() {
      if (this.running) return;
      this.running = true;
      this.heldObject = null;
      this.tcpTrail = [];
      this.stageStates = Array(6).fill("idle");
      const q = document.getElementById("simPrompt").value.toLowerCase();

      if (q.includes("sort all") && this.objects.length > 1) {
        let placed = 0;
        for (let i = 0; i < this.objects.length; i++) {
          const dest = { x: DROP_ZONE.x - 0.03 + (i % 2) * 0.055, y: DROP_ZONE.y - 0.025 + Math.floor(i / 2) * 0.055, z: TABLE_Z };
          const ok = await this.executeSinglePickPlace(this.objects[i], dest, false);
          if (ok) placed++;
        }
        this.setHud(`AUTO-SORT COMPLETE: ${placed}/${this.objects.length} OBJECTS SORTED`, `OUTCOME: ${placed}/${this.objects.length} SORTED`);
        if (window.showToast) window.showToast(`Auto-sort finished: ${placed}/${this.objects.length} placed`, placed === this.objects.length ? "emerald" : "amber");
      } else if (q.includes("stack") && this.objects.length >= 2) {
        const src = this.objects.find((o) => o.name.includes("red")) || this.objects[0];
        const base = this.objects.find((o) => o.id !== src.id);
        const dest = { x: base.x, y: base.y, z: TABLE_Z + base.size };
        const ok = await this.executeSinglePickPlace(src, dest, true);
        if (ok) {
          this.setHud("STACK COMPLETE · RED CUBE STACKED ON BLUE CUBE", "OUTCOME: STACKED OK");
          if (window.showToast) window.showToast("Stack complete: red cube on blue cube", "emerald");
        }
      } else {
        const obj = this.matchPromptTarget();
        if (obj) {
          const ok = await this.executeSinglePickPlace(obj, DROP_ZONE, q.includes("avoid"));
          if (ok) {
            this.setHud(`PIPELINE COMPLETE · ${this.getRobot().name} PLACED`, "OUTCOME: SUCCESS");
            if (window.showToast) window.showToast(`${this.getRobot().name} placed ${obj.name}`, "emerald");
          } else if (window.showToast) {
            window.showToast(`${this.getRobot().name} aborted — inspect failed stage`, "rose");
          }
        }
      }
      this.previewPerception();
      this.running = false;
    }

    runBatchEval(n) {
      const mode = document.getElementById("simDepthMode").value;
      const boxGate = document.getElementById("chkBoxGate").checked;
      const compoundJaw = document.getElementById("chkCompoundJaw").checked;
      const robot = this.getRobot();
      for (let i = 0; i < n; i++) {
        const rx = -0.05 + Math.random() * 0.28;
        const ry = -0.17 + Math.random() * 0.28;
        const radial = Math.hypot(rx - BASE_POS.x, ry - BASE_POS.y);
        if (mode === "monocular") this.logTrial("monocular", 410 + Math.random() * 180, "BELOW TABLE", false);
        else if (!boxGate && Math.random() < 0.45) this.logTrial("no-gate", 140 + Math.random() * 150, "OVERSIZED BOX", false);
        else if (radial > robot.maxReach) this.logTrial(mode.replace("_", "-"), 9.0, "REACH LIMIT", false);
        else if (robot.id === "so101" && !compoundJaw && Math.random() < 0.35) this.logTrial("legacy-jaw", 9.5, "JAW SLIP", false);
        else this.logTrial(mode.replace("_", "-"), 4.2 + Math.random() * 6.0, "PLACED OK", true);
      }
      this.setHud(`BATCH COMPLETE: ${n} TRIALS ON ${robot.name.toUpperCase()}`, "OUTCOME: LOGGED TO DB");
      if (window.showToast) window.showToast(`Batch logged: ${n} trials on ${robot.name}`, "violet");
    }

    project(pt) {
      const w = this.canvas.width, h = this.canvas.height;
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const camX = this.target.x + this.dist * cp * cy;
      const camY = this.target.y + this.dist * cp * sy;
      const camZ = this.target.z + this.dist * sp;
      const fx = this.target.x - camX, fy = this.target.y - camY, fz = this.target.z - camZ;
      const fl = Math.hypot(fx, fy, fz) || 1;
      const F = [fx / fl, fy / fl, fz / fl];
      const rx = F[1], ry = -F[0], rl = Math.hypot(rx, ry) || 1;
      const R = [rx / rl, ry / rl, 0];
      const U = [R[1] * F[2], -R[0] * F[2], R[0] * F[1] - R[1] * F[0]];
      const vx = pt.x - camX, vy = pt.y - camY, vz = pt.z - camZ;
      const cx = vx * R[0] + vy * R[1], cy2 = vx * U[0] + vy * U[1] + vz * U[2], cz = vx * F[0] + vy * F[1] + vz * F[2];
      if (cz <= 0.05) return null;
      const focal = h * 1.15;
      return { x: w * 0.5 + (cx / cz) * focal, y: h * 0.52 - (cy2 / cz) * focal, depth: cz, scale: focal / cz };
    }

    drawLine3D(a, b, color, width = 1.5, dash = []) {
      const pa = this.project(a), pb = this.project(b);
      if (!pa || !pb) return;
      this.ctx.save();
      this.ctx.strokeStyle = color;
      this.ctx.lineWidth = width;
      this.ctx.setLineDash(dash);
      this.ctx.beginPath();
      this.ctx.moveTo(pa.x, pa.y);
      this.ctx.lineTo(pb.x, pb.y);
      this.ctx.stroke();
      this.ctx.restore();
    }

    drawPoly3D(pts, fill, stroke = null, lineWidth = 1) {
      const proj = pts.map((p) => this.project(p));
      if (proj.some((p) => !p)) return;
      this.ctx.beginPath();
      proj.forEach((p, i) => (i === 0 ? this.ctx.moveTo(p.x, p.y) : this.ctx.lineTo(p.x, p.y)));
      this.ctx.closePath();
      if (fill) { this.ctx.fillStyle = fill; this.ctx.fill(); }
      if (stroke) { this.ctx.strokeStyle = stroke; this.ctx.lineWidth = lineWidth; this.ctx.stroke(); }
    }

    shadeHex(hex, factor) {
      const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
      if (!m) return hex;
      return `rgb(${Math.min(255, Math.round(parseInt(m[1], 16) * factor))},${Math.min(255, Math.round(parseInt(m[2], 16) * factor))},${Math.min(255, Math.round(parseInt(m[3], 16) * factor))})`;
    }

    drawBox3D(cx, cy, cz, sx, sy, sz, baseColor, highlight = false) {
      const hx = sx / 2, hy = sy / 2, hz = sz / 2;
      const v = [
        { x: cx - hx, y: cy - hy, z: cz - hz }, { x: cx + hx, y: cy - hy, z: cz - hz },
        { x: cx + hx, y: cy + hy, z: cz - hz }, { x: cx - hx, y: cy + hy, z: cz - hz },
        { x: cx - hx, y: cy - hy, z: cz + hz }, { x: cx + hx, y: cy - hy, z: cz + hz },
        { x: cx + hx, y: cy + hy, z: cz + hz }, { x: cx - hx, y: cy + hy, z: cz + hz },
      ];
      const faces = [
        { idx: [4, 5, 6, 7], shade: 1.08 }, { idx: [0, 1, 5, 4], shade: 0.86 },
        { idx: [1, 2, 6, 5], shade: 0.72 }, { idx: [2, 3, 7, 6], shade: 0.65 }, { idx: [3, 0, 4, 7], shade: 0.80 },
      ];
      faces
        .map((f) => {
          const pts = f.idx.map((i) => v[i]);
          const pr = pts.map((p) => this.project(p));
          return { pts, shade: f.shade, avgD: pr.reduce((s, p) => s + (p ? p.depth : 10), 0) / 4 };
        })
        .sort((a, b) => b.avgD - a.avgD)
        .forEach((f) => this.drawPoly3D(f.pts, this.shadeHex(baseColor, f.shade), highlight ? "#ffffff" : "rgba(15,23,42,0.45)", highlight ? 1.6 : 0.8));
    }

    render3D() {
      // Tabletop & velvet purple studio backdrop
      const ctx = this.ctx, w = this.canvas.width, h = this.canvas.height;
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, "#140b24");
      grad.addColorStop(1, "#06030c");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      // Tabletop
      this.drawPoly3D(
        [{ x: -0.35, y: -0.32, z: TABLE_Z }, { x: 0.44, y: -0.32, z: TABLE_Z }, { x: 0.44, y: 0.32, z: TABLE_Z }, { x: -0.35, y: 0.32, z: TABLE_Z }],
        "#291c38", "#6d4c9c", 1.6
      );
      for (let x = -0.30; x <= 0.40; x += 0.05) this.drawLine3D({ x, y: -0.30, z: TABLE_Z + 0.0005 }, { x, y: 0.30, z: TABLE_Z + 0.0005 }, "rgba(196,160,255,0.14)", 1);
      for (let y = -0.30; y <= 0.30; y += 0.05) this.drawLine3D({ x: -0.30, y, z: TABLE_Z + 0.0005 }, { x: 0.40, y, z: TABLE_Z + 0.0005 }, "rgba(196,160,255,0.14)", 1);

      const robot = this.getRobot();
      if (document.getElementById("chkReachRing").checked) {
        const ringPts = [];
        for (let a = -1.25; a <= 1.25; a += 0.07) {
          const rx = BASE_POS.x + robot.maxReach * Math.cos(a);
          const ry = BASE_POS.y + robot.maxReach * Math.sin(a);
          if (rx <= 0.44 && Math.abs(ry) <= 0.32) ringPts.push({ x: rx, y: ry, z: TABLE_Z + 0.001 });
        }
        for (let i = 0; i < ringPts.length - 1; i++) {
          this.drawLine3D(ringPts[i], ringPts[i + 1], "rgba(192, 132, 252, 0.72)", 2.2, [5, 4]);
        }
      }

      // Drop zone tray
      const dz = DROP_ZONE;
      this.drawPoly3D(
        [
          { x: dz.x - 0.065, y: dz.y - 0.065, z: TABLE_Z + 0.0015 },
          { x: dz.x + 0.065, y: dz.y - 0.065, z: TABLE_Z + 0.0015 },
          { x: dz.x + 0.065, y: dz.y + 0.065, z: TABLE_Z + 0.0015 },
          { x: dz.x - 0.065, y: dz.y + 0.065, z: TABLE_Z + 0.0015 },
        ],
        "rgba(232, 121, 249, 0.16)", "#e879f9", 2
      );
      const dropLbl = this.project({ x: dz.x, y: dz.y + 0.085, z: TABLE_Z + 0.005 });
      if (dropLbl) {
        ctx.fillStyle = "#f0abfc";
        ctx.font = "600 10.5px JetBrains Mono, Consolas, monospace";
        ctx.fillText("DROP TRAY", dropLbl.x - 28, dropLbl.y);
      }

      // Fixed external RGB-D camera stand + frustum
      const camBase = { x: 0.40, y: -0.28, z: TABLE_Z }, camHead = { x: 0.40, y: -0.28, z: TABLE_Z + 0.35 };
      this.drawLine3D(camBase, camHead, "#64748b", 4);
      this.drawBox3D(camHead.x, camHead.y, camHead.z, 0.06, 0.028, 0.024, "#1e293b", true);
      if (document.getElementById("chkFrustum").checked) {
        [{ x: -0.14, y: -0.16, z: TABLE_Z }, { x: 0.26, y: -0.16, z: TABLE_Z }, { x: 0.26, y: 0.18, z: TABLE_Z }, { x: -0.14, y: 0.18, z: TABLE_Z }]
          .forEach((c) => this.drawLine3D(camHead, c, "rgba(6, 182, 212, 0.22)", 1.1, [4, 4]));
      }

      const pts = this.computeArmPoints(this.joints);
      const tcp = pts[4];
      if (this.heldObject) {
        this.heldObject.x = tcp.x;
        this.heldObject.y = tcp.y;
        this.heldObject.z = tcp.z - 0.012;
      }

      // Record glowing 3D TCP trajectory trail
      if (this.running) {
        const last = this.tcpTrail[this.tcpTrail.length - 1];
        if (!last || Math.hypot(tcp.x - last.x, tcp.y - last.y, tcp.z - last.z) > 0.006) {
          this.tcpTrail.push({ ...tcp });
          if (this.tcpTrail.length > 90) this.tcpTrail.shift();
        }
      }
      if (document.getElementById("chkTrail")?.checked && this.tcpTrail.length > 1) {
        for (let i = 1; i < this.tcpTrail.length; i++) {
          const alpha = (i / this.tcpTrail.length) * 0.85;
          this.drawLine3D(this.tcpTrail[i - 1], this.tcpTrail[i], `rgba(232, 121, 249, ${alpha.toFixed(2)})`, 2.6);
        }
      }

      // Crisp 3D coordinate axes triad (X, Y, Z) at robot base
      const axLen = 0.085;
      const axO = { x: BASE_POS.x, y: BASE_POS.y, z: TABLE_Z + 0.002 };
      this.drawLine3D(axO, { x: axO.x + axLen, y: axO.y, z: axO.z }, "#fb7185", 2);
      this.drawLine3D(axO, { x: axO.x, y: axO.y + axLen, z: axO.z }, "#34d399", 2);
      this.drawLine3D(axO, { x: axO.x, y: axO.y, z: axO.z + axLen }, "#60a5fa", 2);
      const pX = this.project({ x: axO.x + axLen + 0.015, y: axO.y, z: axO.z });
      const pY = this.project({ x: axO.x, y: axO.y + axLen + 0.015, z: axO.z });
      const pZ = this.project({ x: axO.x, y: axO.y, z: axO.z + axLen + 0.015 });
      ctx.font = "700 9.5px JetBrains Mono, Consolas, monospace";
      if (pX) { ctx.fillStyle = "#fb7185"; ctx.fillText("X", pX.x, pX.y + 3); }
      if (pY) { ctx.fillStyle = "#34d399"; ctx.fillText("Y", pY.x, pY.y + 3); }
      if (pZ) { ctx.fillStyle = "#60a5fa"; ctx.fillText("Z", pZ.x - 3, pZ.y); }

      // Subtle pulsing target-lock ring around selected prompt object
      if (this.selectedObject) {
        const so = this.selectedObject;
        const pulse = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
          ? 1
          : 1 + 0.14 * Math.sin(performance.now() * 0.005);
        const rad = so.size * 0.92 * pulse;
        const ring = [];
        for (let a = 0; a <= Math.PI * 2 + 0.1; a += 0.35) {
          ring.push({ x: so.x + rad * Math.cos(a), y: so.y + rad * Math.sin(a), z: TABLE_Z + 0.002 });
        }
        for (let i = 0; i < ring.length - 1; i++) {
          this.drawLine3D(ring[i], ring[i + 1], "rgba(232, 121, 249, 0.78)", 1.7);
        }
      }

      // Draw objects sorted back-to-front
      [...this.objects]
        .sort((a, b) => (this.project(b)?.depth || 0) - (this.project(a)?.depth || 0))
        .forEach((obj) => {
          const isSel = this.selectedObject && this.selectedObject.id === obj.id;
          const sh = this.project({ x: obj.x, y: obj.y, z: TABLE_Z + 0.001 });
          if (sh) {
            ctx.fillStyle = "rgba(0,0,0,0.38)";
            ctx.beginPath();
            ctx.ellipse(sh.x, sh.y, obj.size * sh.scale * 0.55, obj.size * sh.scale * 0.28, 0, 0, Math.PI * 2);
            ctx.fill();
          }
          if (obj.shape === "sphere") {
            const p = this.project(obj);
            if (p) {
              const r = (obj.size / 2) * p.scale;
              const sg = ctx.createRadialGradient(p.x - r * 0.3, p.y - r * 0.3, r * 0.1, p.x, p.y, r);
              sg.addColorStop(0, "#fef3c7");
              sg.addColorStop(0.5, obj.color);
              sg.addColorStop(1, "#78350f");
              ctx.fillStyle = sg;
              ctx.beginPath();
              ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
              ctx.fill();
              if (isSel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6; ctx.stroke(); }
            }
          } else {
            this.drawBox3D(obj.x, obj.y, obj.z, obj.size, obj.size, obj.size, obj.color, isSel);
          }
        });

      // Predicted Magenta Target Dot
      if (this.predictedDot) {
        const pd = this.project(this.predictedDot);
        if (pd) {
          this.drawLine3D(this.predictedDot, { x: this.predictedDot.x, y: this.predictedDot.y, z: TABLE_Z }, "rgba(232,121,249,0.7)", 1.5, [3, 3]);
          ctx.fillStyle = "#e879f9";
          ctx.beginPath();
          ctx.arc(pd.x, pd.y, 6.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 2;
          ctx.stroke();
          const lbl = this.predictedDot.z < TABLE_Z - 0.02 ? "MODEL TARGET (BELOW TABLE!)" : `MODEL (${this.predictedDot.errMm.toFixed(1)}mm)`;
          ctx.font = "700 10px JetBrains Mono, Consolas, monospace";
          const tw = ctx.measureText(lbl).width;
          const lx = pd.x - tw / 2;
          const ly = pd.y + 22;
          ctx.fillStyle = "rgba(12, 8, 24, 0.88)";
          ctx.strokeStyle = "rgba(232, 121, 249, 0.65)";
          ctx.lineWidth = 1;
          ctx.fillRect(lx - 5, ly - 10, tw + 10, 15);
          ctx.strokeRect(lx - 5, ly - 10, tw + 10, 15);
          ctx.fillStyle = "#f5d0fe";
          ctx.fillText(lbl, lx, ly + 1);
        }
      }

      // Draw active Robot Platform
      this.drawBox3D(BASE_POS.x, BASE_POS.y, BASE_POS.z + 0.028, 0.095, 0.095, 0.056, robot.baseColor);
      const widths = robot.id === "scara" ? [17, 14, 13, 7] : [15, 13, 10, 8];
      for (let i = 0; i < 4; i++) {
        const pa = this.project(pts[i]), pb = this.project(pts[i + 1]);
        if (!pa || !pb) continue;
        ctx.strokeStyle = "#090f1d";
        ctx.lineWidth = widths[i] + 3;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();

        ctx.strokeStyle = robot.linkColors[i];
        ctx.lineWidth = widths[i];
        ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();

        ctx.fillStyle = "#0f172a";
        ctx.beginPath(); ctx.arc(pa.x, pa.y, widths[i] * 0.56, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = robot.jointAccent;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      // End-effector (Vacuum Cup for SCARA vs Parallel/Robotiq/Franka Jaws)
      if (robot.gripperType === "vacuum") {
        const pt = this.project(tcp);
        if (pt) {
          ctx.fillStyle = this.heldObject ? "#10b981" : "#22d3ee";
          ctx.beginPath();
          ctx.ellipse(pt.x, pt.y, 11, 5.5, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      } else {
        const spread = 0.012 + this.joints[5] * 0.026;
        const pan = this.joints[0];
        const nx = -Math.sin(pan) * spread, ny = Math.cos(pan) * spread;
        const jawColor = robot.id === "so101" ? (document.getElementById("chkCompoundJaw").checked ? "#10b981" : "#f59e0b") : robot.jointAccent;
        this.drawLine3D({ x: tcp.x + nx, y: tcp.y + ny, z: tcp.z + 0.028 }, { x: tcp.x + nx, y: tcp.y + ny, z: tcp.z - 0.016 }, jawColor, 4.6);
        this.drawLine3D({ x: tcp.x - nx, y: tcp.y - ny, z: tcp.z + 0.028 }, { x: tcp.x - nx, y: tcp.y - ny, z: tcp.z - 0.016 }, jawColor, 4.6);
      }

      const errTxt = this.predictedDot ? `${this.predictedDot.errMm.toFixed(1)} mm` : "--";
      document.getElementById("simHudMetrics").textContent =
        `${robot.name} · TCP: (${tcp.x.toFixed(2)}, ${tcp.y.toFixed(2)}, ${tcp.z.toFixed(2)}) m · ERR: ${errTxt}`;
    }

    renderCameraInsets() {
      const rctx = this.rgbCtx, rw = this.rgbCanvas.width, rh = this.rgbCanvas.height;
      rctx.fillStyle = "#141d2e";
      rctx.fillRect(0, 0, rw, rh);
      rctx.fillStyle = "#57402e";
      rctx.beginPath(); rctx.moveTo(26, 28); rctx.lineTo(rw - 26, 28); rctx.lineTo(rw - 8, rh - 10); rctx.lineTo(8, rh - 10); rctx.closePath(); rctx.fill();

      const dctx = this.depthCtx, dw = this.depthCanvas.width, dh = this.depthCanvas.height;
      const dg = dctx.createLinearGradient(0, 0, 0, dh);
      dg.addColorStop(0, "#1e1b4b"); dg.addColorStop(0.5, "#0e7490"); dg.addColorStop(1, "#facc15");
      dctx.fillStyle = dg; dctx.fillRect(0, 0, dw, dh);

      const toUV = (o) => ({ u: rw * 0.5 + (o.x - 0.05) * 410, v: rh * 0.54 - (o.y + 0.02) * 310, sz: o.size * 480 });
      this.objects.forEach((o) => {
        const uv = toUV(o);
        rctx.fillStyle = o.color;
        if (o.shape === "sphere") { rctx.beginPath(); rctx.arc(uv.u, uv.v, uv.sz * 0.55, 0, Math.PI * 2); rctx.fill(); }
        else rctx.fillRect(uv.u - uv.sz * 0.5, uv.v - uv.sz * 0.5, uv.sz, uv.sz);
        dctx.fillStyle = "#fde047";
        dctx.fillRect(uv.u - uv.sz * 0.5, uv.v - uv.sz * 0.5, uv.sz, uv.sz);
      });

      const obj = this.selectedObject, pred = this.predictedDot;
      if (obj && pred) {
        const uv = toUV(obj);
        if (!pred.gateRejected && !pred.oversizedTableHit) {
          rctx.fillStyle = "rgba(16, 185, 129, 0.36)";
          rctx.fillRect(uv.u - uv.sz * 0.52, uv.v - uv.sz * 0.52, uv.sz * 1.04, uv.sz * 1.04);
          rctx.strokeStyle = "#facc15"; rctx.lineWidth = 2;
          rctx.strokeRect(uv.u - uv.sz * 0.65, uv.v - uv.sz * 0.65, uv.sz * 1.3, uv.sz * 1.3);
          dctx.strokeStyle = "#fff"; dctx.lineWidth = 1.5;
          dctx.beginPath(); dctx.moveTo(uv.u - 8, uv.v); dctx.lineTo(uv.u + 8, uv.v); dctx.moveTo(uv.u, uv.v - 8); dctx.lineTo(uv.u, uv.v + 8); dctx.stroke();
        }
        const zDist = Math.hypot(obj.x - CAM_EYE.x, obj.y - CAM_EYE.y, obj.z - CAM_EYE.z);
        document.getElementById("insetDinoLabel").textContent = `640×480 · conf ${pred.conf.toFixed(2)}`;
        document.getElementById("insetDepthLabel").textContent = `Z: ${(document.getElementById("simDepthMode").value === "monocular" ? zDist + 0.54 : zDist).toFixed(2)} m · cov ${pred.gateRejected ? "28" : "91.5"}%`;
      }
    }

    bindMouse() {
      this.canvas.addEventListener("mousedown", (e) => { this.dragging = true; this.lastMouse = { x: e.clientX, y: e.clientY }; });
      window.addEventListener("mouseup", () => (this.dragging = false));
      window.addEventListener("mousemove", (e) => {
        if (!this.dragging) return;
        this.camTargetYaw -= (e.clientX - this.lastMouse.x) * 0.008;
        this.camTargetPitch = Math.max(0.12, Math.min(1.4, this.camTargetPitch + (e.clientY - this.lastMouse.y) * 0.007));
        this.lastMouse = { x: e.clientX, y: e.clientY };
      });
      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.camTargetDist = Math.max(0.62, Math.min(1.85, this.camTargetDist + e.deltaY * 0.0008));
      });
    }

    isSimVisible() {
      const tab = document.getElementById("tab-simulation");
      return Boolean(tab && tab.classList.contains("active"));
    }

    ensureLoop() {
      if (this.loopActive) return;
      this.loopActive = true;
      this.loop();
    }

    loop() {
      if (document.hidden || !this.isSimVisible()) {
        this.loopActive = false;
        this.rafId = null;
        return;
      }

      // Smooth camera interpolation
      this.yaw += (this.camTargetYaw - this.yaw) * 0.12;
      this.pitch += (this.camTargetPitch - this.pitch) * 0.12;
      this.dist += (this.camTargetDist - this.dist) * 0.12;

      let moved = false;
      const lerpRate = Math.min(0.28, 0.14 * this.speed);
      for (let i = 0; i < 6; i++) {
        const diff = this.targetJoints[i] - this.joints[i];
        if (Math.abs(diff) > 0.001) { this.joints[i] += diff * lerpRate; moved = true; }
      }
      if (moved) this.syncSlidersFromJoints();
      this.render3D();
      this.rafId = requestAnimationFrame(() => this.loop());
    }
  }

  window.initSpatialSenseSim = function () {
    if (!window._sim3dInstance) {
      window._sim3dInstance = new SpatialSenseSim3D();
    } else {
      window._sim3dInstance.render3D();
      window._sim3dInstance.renderCameraInsets();
      window._sim3dInstance.ensureLoop();
    }
    return window._sim3dInstance;
  };
})();
