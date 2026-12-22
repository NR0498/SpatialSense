/* SpatialSense Studio v2.6 — Velvet Purple & Black Theme, Sliding Nav, Interactive Tooltips, Toasts & Keyboard Nav */
(function () {
  "use strict";

  const DATA = window.SPATIALSENSE_DATA;

  const TAB_ORDER = ["overview", "vision", "simulation", "benchmarks", "connect"];

  const PIPELINE_STAGES = [
    {
      num: "01",
      name: "Detect (DINO)",
      metric: "92.5–94.8% cov",
      module: "perception/detect.py",
      io: "RGB frame + natural-language prompt → candidate boxes & Grounding DINO confidence scores (0.35 / 0.25).",
      fix: "Refined query & measured exact occlusion decay curve (passes ≤55.2%, drops at 71.4%).",
    },
    {
      num: "02",
      name: "Box-Sanity Gate",
      metric: "10.53 → 1.44 cm",
      module: "perception/box_sanity.py",
      io: "Candidate boxes + aligned depth + K → rejects oversized table/pedestal false positives before SAM.",
      fix: "Rejected 14/18 legacy oversized hits and safely rejected P14 occluded table box.",
    },
    {
      num: "03",
      name: "VLM + Depth v2",
      metric: "0.34 → 0.12 m (v2)",
      module: "models/spatialsense_v2.pt",
      io: "Qwen2.5-VL / Gemini semantic reasoning + SAM mask + DepthCalibrationNet v2 (no oracle bucket routing).",
      fix: "Cuts held-out median depth error by 64.8% and boosts ≤10% accuracy from 28.6% to 52.4%.",
    },
    {
      num: "04",
      name: "Hand-Eye Frame",
      metric: "0.709 cm held-out",
      module: "calibration/solve_handeye.py",
      io: "Camera XYZ → Robot base frame via 12-pose ArUco/AprilTag OpenCV Tsai hand-eye calibration.",
      fix: "Validated on 12 unseen held-out poses; physical setup tracks TAG36H11 ID3 at 0.169 px PnP.",
    },
    {
      num: "05",
      name: "GraspNet v2 + IK",
      metric: "97.89% acc · 918 IK",
      module: "api/handler.js · pick_lift.py",
      io: "Multi-task PyTorch GraspReachabilityNet predicts reachability (99.16%) & success before arm motion.",
      fix: "Retraining on 1,184 integrated samples lifts held-out accuracy from 55.7% → 97.89% (+42.2 pp).",
    },
    {
      num: "06",
      name: "Compound Grasp",
      metric: "17/28 → 27/28",
      module: "control/sim/grasp_control.py",
      io: "Compound jaw collision mesh + physical jaw closure, sustained lift, transport & controlled release.",
      fix: "50mm large cube jumped 0/7 → 6/7 and overall paired 4-shape placement hit 96.4%.",
    },
  ];

  /* ==================== SLIDING NAV PILL, TOASTS & TOOLTIPS ==================== */
  function positionSlider(container, activeBtn, sliderClass, instant = false) {
    if (!container || !activeBtn) return;
    const slider = container.querySelector(`.${sliderClass}`);
    if (!slider) return;
    const cRect = container.getBoundingClientRect();
    const bRect = activeBtn.getBoundingClientRect();
    if (bRect.width <= 0) return;
    if (instant) {
      slider.style.transition = "none";
      slider.style.width = `${bRect.width}px`;
      slider.style.transform = `translateX(${bRect.left - cRect.left}px)`;
      slider.style.opacity = "1";
      void slider.offsetWidth;
      slider.style.transition = "";
      return;
    }
    slider.style.width = `${bRect.width}px`;
    slider.style.transform = `translateX(${bRect.left - cRect.left}px)`;
    slider.style.opacity = "1";
  }

  function refreshAllSliders(instant = false) {
    positionSlider(
      document.querySelector(".nav-tabs"),
      document.querySelector(".nav-tab.active"),
      "nav-slider",
      instant
    );
    positionSlider(
      document.getElementById("benchSubnav"),
      document.querySelector("#benchSubnav .subnav-btn.active"),
      "subnav-slider",
      instant
    );
  }

  window.showToast = function (message, tone = "violet") {
    const stack = document.getElementById("toastStack");
    if (!stack) return;
    const dotColor =
      tone === "emerald" ? "#34d399" :
      tone === "amber" ? "#fbbf24" :
      tone === "rose" ? "#fb7185" :
      "#e879f9";
    const toast = document.createElement("div");
    toast.className = `toast ${tone}`;
    toast.innerHTML = `<span class="dot" style="background:${dotColor}"></span><span>${message}</span>`;
    stack.appendChild(toast);
    while (stack.children.length > 4) stack.removeChild(stack.firstChild);
    setTimeout(() => {
      toast.classList.add("out");
      setTimeout(() => toast.remove(), 220);
    }, 2800);
  };

  function initChartTooltips() {
    const tip = document.getElementById("chartTooltip");
    if (!tip) return;
    document.addEventListener("pointermove", (e) => {
      const target = e.target.closest("[data-tip]");
      if (!target) {
        tip.classList.remove("visible");
        tip.setAttribute("aria-hidden", "true");
        return;
      }
      tip.textContent = target.getAttribute("data-tip");
      const x = Math.min(window.innerWidth - 20, Math.max(20, e.clientX));
      const y = Math.max(44, e.clientY);
      tip.style.left = `${x}px`;
      tip.style.top = `${y}px`;
      tip.classList.add("visible");
      tip.setAttribute("aria-hidden", "false");
    });
    document.addEventListener("pointerleave", () => {
      tip.classList.remove("visible");
      tip.setAttribute("aria-hidden", "true");
    });
  }

  function escAttr(str) {
    return String(str).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  /* ==================== TAB & SUB-PAGE SWITCHING ==================== */
  window.switchTab = function (tabName, subName = null, instant = false) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      const isActive = b.dataset.tab === tabName;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-selected", String(isActive));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      const isTarget = p.id === `tab-${tabName}`;
      p.classList.toggle("active", isTarget);
      if (isTarget && instant) p.style.animation = "none";
      else if (isTarget) p.style.animation = "";
    });

    if (tabName === "vision" && window.initVisionStudio) window.initVisionStudio();
    if (tabName === "simulation" && window.initSpatialSenseSim) {
      const sim = window.initSpatialSenseSim();
      if (sim && sim.ensureLoop) sim.ensureLoop();
    }
    if (tabName === "connect" && window.initRobotConnect) window.initRobotConnect();
    if (tabName === "benchmarks" && subName) switchSubpage(subName, instant);

    if (instant) refreshAllSliders(true);
    else requestAnimationFrame(() => refreshAllSliders(false));

    const url = new URL(window.location.href);
    url.searchParams.set("tab", tabName);
    if (subName) url.searchParams.set("sub", subName);
    else url.searchParams.delete("sub");
    window.history.replaceState({}, "", url.toString());
  };

  function switchSubpage(subId, instant = false) {
    document.querySelectorAll("#benchSubnav .subnav-btn").forEach((b) => {
      const isActive = b.dataset.sub === subId;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-selected", String(isActive));
    });
    document.querySelectorAll("#tab-benchmarks .subpage-panel").forEach((p) => {
      const isTarget = p.id === subId;
      p.classList.toggle("active", isTarget);
      if (isTarget && instant) p.style.animation = "none";
      else if (isTarget) p.style.animation = "";
    });
    if (instant) {
      positionSlider(
        document.getElementById("benchSubnav"),
        document.querySelector("#benchSubnav .subnav-btn.active"),
        "subnav-slider",
        true
      );
    } else {
      requestAnimationFrame(() =>
        positionSlider(
          document.getElementById("benchSubnav"),
          document.querySelector("#benchSubnav .subnav-btn.active"),
          "subnav-slider",
          false
        )
      );
    }
  }

  function el(tag, attrs = {}, html = "") {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (html) node.innerHTML = html;
    return node;
  }

  /* ==================== REUSABLE VELVET-PURPLE SVG CHARTS ==================== */
  function renderBarChartSVG(containerId, items, opts = {}) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const W = 640, H = opts.height || 245, pad = { l: 48, r: 18, t: 22, b: 56 };
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const maxVal = opts.maxVal || Math.max(...items.map((d) => d[opts.valueKey || "value"]), 1) * 1.15;
    const barW = Math.min(54, (cw / items.length) * 0.56);
    const step = cw / items.length;
    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ch - (ch * i) / 4;
      const v = (maxVal * i) / 4;
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(196,160,255,0.12)" />`;
      grid += `<text x="${pad.l - 8}" y="${y + 4}" fill="#9d8bc9" font-size="10.5" text-anchor="end">${v.toFixed(maxVal <= 2 ? 2 : 0)}${opts.unit || ""}</text>`;
    }
    const bars = items
      .map((d, i) => {
        const val = d[opts.valueKey || "value"] || 0;
        const bh = Math.max(3, (val / maxVal) * ch);
        const x = pad.l + i * step + (step - barW) / 2;
        const y = pad.t + ch - bh;
        const subText = opts.subKey && d[opts.subKey] ? ` · ${d[opts.subKey]}` : "";
        const tip = escAttr(`${d.label}: ${val.toFixed(maxVal <= 2 ? 3 : 1)}${opts.unit || ""}${subText}`);
        return `
          <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="8" fill="${d.color || "#c084fc"}" opacity="0.94" data-tip="${tip}" />
          <text x="${x + barW / 2}" y="${y - 6}" fill="#f6f2ff" font-size="11.2" font-weight="700" text-anchor="middle">${val.toFixed(maxVal <= 2 ? 2 : 1)}${opts.unit || ""}</text>
          <text x="${x + barW / 2}" y="${H - 30}" fill="#dcd0f5" font-size="10.8" font-weight="600" text-anchor="middle">${d.label}</text>
          ${opts.subKey && d[opts.subKey] ? `<text x="${x + barW / 2}" y="${H - 14}" fill="#9d8bc9" font-size="9.2" text-anchor="middle">${d[opts.subKey]}</text>` : ""}`;
      })
      .join("");
    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${bars}</svg>`;
  }

  function renderGroupedBarSVG(containerId, groups, series, opts = {}) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const W = 640, H = opts.height || 245, pad = { l: 48, r: 18, t: 30, b: 48 };
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const maxVal = opts.maxVal || Math.max(...groups.flatMap((g) => series.map((s) => g[s.key] || 0)), 1) * 1.15;
    const step = cw / groups.length;
    const subW = Math.min(28, (step * 0.68) / series.length);
    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ch - (ch * i) / 4;
      const v = (maxVal * i) / 4;
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(196,160,255,0.12)" />`;
      grid += `<text x="${pad.l - 8}" y="${y + 4}" fill="#9d8bc9" font-size="10.5" text-anchor="end">${v.toFixed(0)}${opts.unit || ""}</text>`;
    }
    const legend = series
      .map(
        (s, idx) => `
        <rect x="${pad.l + idx * 195}" y="6" width="11" height="11" rx="3" fill="${s.color}" />
        <text x="${pad.l + idx * 195 + 16}" y="15" fill="#dcd0f5" font-size="11" font-weight="600">${s.label}</text>`
      )
      .join("");
    const bars = groups
      .map((g, gi) => {
        const gx = pad.l + gi * step + (step - subW * series.length - 4 * (series.length - 1)) / 2;
        const inner = series
          .map((s, si) => {
            const v = g[s.key] || 0;
            const bh = Math.max(3, (v / maxVal) * ch);
            const x = gx + si * (subW + 4);
            const y = pad.t + ch - bh;
            const lbl = g[s.labelKey] || v.toFixed(0);
            const tip = escAttr(`${g.label} — ${s.label}: ${lbl}`);
            return `
              <rect x="${x}" y="${y}" width="${subW}" height="${bh}" rx="5" fill="${s.color}" data-tip="${tip}" />
              <text x="${x + subW / 2}" y="${y - 5}" fill="#f6f2ff" font-size="10" font-weight="700" text-anchor="middle">${lbl}</text>`;
          })
          .join("");
        return `${inner}<text x="${pad.l + gi * step + step / 2}" y="${H - 18}" fill="#dcd0f5" font-size="11" font-weight="600" text-anchor="middle">${g.label}</text>`;
      })
      .join("");
    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${legend}${grid}${bars}</svg>`;
  }

  /* ==================== TAB 1: OVERVIEW ==================== */
  function renderOverview() {
    const p = DATA.project;
    const gm = DATA.trained_model?.report?.grasp_reachability_net;
    const kpis = [
      { label: "Paired Sim Placement", value: `${p.latest_paired_sim.rate_pct}%`, sub: "27/28 placements (up from 17/28)", accent: "#e879f9" },
      { label: "SpatialSenseNet v2 Acc", value: `${gm ? gm.v2_integrated.success_accuracy_pct : 97.9}%`, sub: "+42.2 pp over legacy v1 (237 val)", accent: "#c084fc" },
      { label: "RGB-D Center Error", value: `${p.rgbd_mean_error_cm} cm`, sub: "vs 55.05 cm monocular baseline", accent: "#a855f7" },
      { label: "Supported Robot Arms", value: "4", sub: "SO-101 · UR5e · Franka FR3 · SCARA", accent: "#34d399" },
      { label: "Integrated Dataset Pool", value: "1,266", sub: "68 real + 74 sim + 1,128 new probes", accent: "#f0abfc" },
    ];
    document.getElementById("overviewKpis").innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-card">
          <div class="kpi-label"><span class="kpi-dot" style="background:${k.accent}"></span>${k.label}</div>
          <div class="kpi-value">${k.value}</div>
          <div class="kpi-sub">${k.sub}</div>
        </div>`
      )
      .join("");

    const flowEl = document.getElementById("pipelineFlow");
    flowEl.innerHTML = PIPELINE_STAGES.map(
      (s, i) => `
      <button class="pipe-node ${i === 4 ? "active" : ""}" data-idx="${i}">
        <div class="pipe-num">STAGE ${s.num}</div>
        <div class="pipe-name">${s.name}</div>
        <div class="pipe-metric">${s.metric}</div>
      </button>`
    ).join("");
    function showStage(idx) {
      flowEl.querySelectorAll(".pipe-node").forEach((n, i) => n.classList.toggle("active", i === idx));
      const s = PIPELINE_STAGES[idx];
      document.getElementById("pipelineDetail").innerHTML = `
        <div><h4>Stage ${s.num}: ${s.name}</h4><p>${s.io}</p></div>
        <div><h4>Source Module</h4><p class="mono" style="color:#f0abfc">${s.module}</p><p style="margin-top:4px;color:var(--text-muted)">Key Metric: <strong>${s.metric}</strong></p></div>
        <div><h4>Engineering Fix &amp; Evidence</h4><p>${s.fix}</p></div>`;
    }
    flowEl.querySelectorAll(".pipe-node").forEach((btn) => btn.addEventListener("click", () => showStage(Number(btn.dataset.idx))));
    showStage(4);

    renderBarChartSVG(
      "milestoneChart",
      [
        { label: "P1 SUN Raw", rate: 17.5, note: "48.1cm err", color: "#fb7185" },
        { label: "P1 Calib v2", rate: 52.4, note: "11.9cm err", color: "#f472b6" },
        { label: "P2 Place 20", rate: 75.0, note: "15/20 placed", color: "#a855f7" },
        { label: "Legacy 28", rate: 60.7, note: "17/28 4-shape", color: "#8b5cf6" },
        { label: "Compound 28", rate: 96.4, note: "27/28 4-shape", color: "#c084fc" },
        { label: "GraspNet v2", rate: 97.9, note: "237 held-out", color: "#e879f9" },
      ],
      { unit: "%", maxVal: 105, height: 250, valueKey: "rate", subKey: "note" }
    );

    const matrix = [
      ["Standalone Vision + Qwen VLM", "Vision Studio (5-stage)", "Verified on Aurora930 frame"],
      ["Depth Calibration (v2)", "0.1195 m (52.4% ≤10%)", "SDK uint16 mm (91.5% ROI)"],
      ["Multi-Robot 3D Kinematics", "SO-101/UR5e/FR3/SCARA", "Web Serial + ROS2 Bridge"],
      ["GraspReachabilityNet v2", "97.89% acc / 99.16% IK", "Live cloud /api/predict"],
      ["Motor bus & teleop", "PyBullet 27/28 (96.4%)", "90s @ 60Hz (0 faults)"],
      ["Autonomous physical pick", "Simulated only", "Safety-locked (8 SHA gates)"],
    ];
    document.getElementById("readinessMatrixBody").innerHTML = matrix
      .map(
        ([cap, sim, hw]) => `
        <tr>
          <td><strong>${cap}</strong></td>
          <td><span class="pill violet" style="font-size:11px;padding:3px 8px;">${sim}</span></td>
          <td><span class="pill ${hw.includes("Verified") || hw.includes("90s") || hw.includes("Live") ? "emerald" : "amber"}" style="font-size:11px;padding:3px 8px;">${hw}</span></td>
        </tr>`
      )
      .join("");
  }

  /* ==================== TAB 4 SUB-PAGES: MODEL, PHASE 2, DATASETS, PHASE 1 ==================== */
  function renderModelSubpage() {
    const tm = DATA.trained_model;
    if (!tm || !tm.report) return;
    const dm = tm.report.depth_calibration_net;
    const gm = tm.report.grasp_reachability_net;

    const kpis = [
      { label: "Held-Out Success Acc (v2)", value: `${gm.v2_integrated.success_accuracy_pct}%`, sub: `vs ${gm.v1_legacy_only.success_accuracy_pct}% v1 (+${(gm.v2_integrated.success_accuracy_pct - gm.v1_legacy_only.success_accuracy_pct).toFixed(1)} pp)`, accent: "#e879f9" },
      { label: "Held-Out Reachability Acc", value: `${gm.v2_integrated.reach_accuracy_pct}%`, sub: `vs ${gm.v1_legacy_only.reach_accuracy_pct}% v1 (237 val)`, accent: "#c084fc" },
      { label: "3D Grasp Error MAE", value: `${gm.v2_integrated.error_mae_mm} mm`, sub: `down from ${gm.v1_legacy_only.error_mae_mm} mm (-83%)`, accent: "#a855f7" },
      { label: "Depth Calib Med Err (v2)", value: `${dm.val_all_after_v2.median_abs_err_m} m`, sub: `from ${dm.val_all_before_raw.median_abs_err_m} m · ${dm.val_all_after_v2.within_10_pct}% ≤10%`, accent: "#fbbf24" },
      { label: "Integrated Training Pool", value: `${(gm.total_samples + dm.total_samples).toLocaleString()}`, sub: `PyTorch · Seed ${tm.report.seed}`, accent: "#34d399" },
    ];
    document.getElementById("modelKpis").innerHTML = kpis
      .map((k) => `<div class="kpi-card"><div class="kpi-label"><span class="kpi-dot" style="background:${k.accent}"></span>${k.label}</div><div class="kpi-value">${k.value}</div><div class="kpi-sub">${k.sub}</div></div>`)
      .join("");

    const srcLabels = { pybullet_reachability: "PyBullet IK (918)", paired_28_sim: "Paired 28 Sim", clutter_stress: "Clutter Stress", sensor_ablation: "Sensor Ablation" };
    const compGroups = [
      { label: "Overall Val (237)", v1: gm.v1_legacy_only.success_accuracy_pct, v2: gm.v2_integrated.success_accuracy_pct, l1: `${gm.v1_legacy_only.success_accuracy_pct.toFixed(1)}%`, l2: `${gm.v2_integrated.success_accuracy_pct.toFixed(1)}%` },
      ...Object.entries(gm.by_source).map(([k, v]) => ({ label: srcLabels[k] || k, v1: v.v1_success_acc_pct, v2: v.v2_success_acc_pct, l1: `${v.v1_success_acc_pct.toFixed(0)}%`, l2: `${v.v2_success_acc_pct.toFixed(0)}%` })),
    ];
    renderGroupedBarSVG("modelCompareChart", compGroups, [{ key: "v1", labelKey: "l1", label: "v1 Baseline (46 train)", color: "#fb7185" }, { key: "v2", labelKey: "l2", label: "v2 Retrained (947 train)", color: "#c084fc" }], { unit: "%", maxVal: 108, height: 240 });

    const hist = gm.history || [];
    const W = 640, H = 240, pad = { l: 48, r: 20, t: 32, b: 36 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const maxL = Math.max(...hist.flatMap((h) => [h.train_loss, h.val_loss]), 1.0) * 1.08;
    const maxEp = hist.length ? hist[hist.length - 1].epoch : 200;
    let lsvg = `<line x1="${pad.l}" y1="12" x2="${pad.l + 18}" y2="12" stroke="#a855f7" stroke-width="3" /><text x="${pad.l + 24}" y="16" fill="#dcd0f5" font-size="11" font-weight="600">Train Loss</text><line x1="${pad.l + 125}" y1="12" x2="${pad.l + 143}" y2="12" stroke="#e879f9" stroke-width="3" /><text x="${pad.l + 149}" y="16" fill="#dcd0f5" font-size="11" font-weight="600">Validation Loss (237 Held-Out)</text>`;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ch - (ch * i) / 4;
      lsvg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(196,160,255,0.12)" /><text x="${pad.l - 7}" y="${y + 4}" fill="#9d8bc9" font-size="10" text-anchor="end">${((maxL * i) / 4).toFixed(2)}</text>`;
    }
    [1, 50, 100, 150, 200].forEach((ep) => (lsvg += `<text x="${pad.l + (ep / maxEp) * cw}" y="${H - 14}" fill="#9d8bc9" font-size="10" text-anchor="middle">Ep ${ep}</text>`));
    const toPath = (k) => hist.map((h, i) => `${i === 0 ? "M" : "L"}${(pad.l + (h.epoch / maxEp) * cw).toFixed(1)},${(pad.t + ch - (h[k] / maxL) * ch).toFixed(1)}`).join(" ");
    lsvg += `<path d="${toPath("train_loss")}" fill="none" stroke="#a855f7" stroke-width="2.6" /><path d="${toPath("val_loss")}" fill="none" stroke="#e879f9" stroke-width="3" />`;
    hist.forEach((h) => {
      const cx = (pad.l + (h.epoch / maxEp) * cw).toFixed(1);
      const ty = (pad.t + ch - (h.train_loss / maxL) * ch).toFixed(1);
      const vy = (pad.t + ch - (h.val_loss / maxL) * ch).toFixed(1);
      lsvg += `<circle cx="${cx}" cy="${ty}" r="3.6" fill="#a855f7" opacity="0.01" data-tip="${escAttr(`Epoch ${h.epoch} — Train Loss: ${h.train_loss.toFixed(4)}`)}" />`;
      lsvg += `<circle cx="${cx}" cy="${vy}" r="4.2" fill="#e879f9" opacity="0.85" data-tip="${escAttr(`Epoch ${h.epoch} — Val Loss: ${h.val_loss.toFixed(4)} · Acc: ${(h.val_success_acc_pct ?? 0).toFixed(1)}%`)}" />`;
    });
    document.getElementById("modelLossChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${lsvg}</svg>`;

    const topImp = (gm.feature_importances || []).slice(0, 6);
    const maxImp = Math.max(...topImp.map((d) => d.importance_drop_pct), 1);
    let isvg = "";
    topImp.forEach((d, idx) => {
      const y = 8 + idx * 27, bw = Math.max(4, (d.importance_drop_pct / maxImp) * 230);
      const tip = escAttr(`${d.feature}: -${d.importance_drop_pct.toFixed(2)}% accuracy when shuffled`);
      isvg += `<text x="122" y="${y + 14}" fill="#dcd0f5" font-size="11" font-family="JetBrains Mono,monospace" text-anchor="end">${d.feature}</text><rect x="130" y="${y + 3}" width="${bw}" height="15" rx="5" fill="${idx < 2 ? "#e879f9" : "#a855f7"}" data-tip="${tip}" /><text x="${136 + bw}" y="${y + 14}" fill="#f6f2ff" font-size="11" font-weight="700">-${d.importance_drop_pct.toFixed(1)}%</text>`;
    });
    document.getElementById("modelImportanceChart").innerHTML = `<svg viewBox="0 0 420 175">${isvg}</svg>`;

    const cm = gm.v2_integrated.confusion_matrix;
    document.getElementById("modelConfusionBox").innerHTML = [
      { k: "True Pos", v: cm.tp, c: "#a7f3d0" }, { k: "True Neg", v: cm.tn, c: "#e9d5ff" },
      { k: "False Pos", v: cm.fp, c: "#fde68a" }, { k: "False Neg", v: cm.fn, c: "#fecdd3" },
    ].map((b) => `<div style="background:var(--inset);border:1px solid var(--border);border-radius:10px;padding:8px;text-align:center;"><div style="font-size:11px;color:var(--text-muted);text-transform:uppercase">${b.k}</div><div style="font-size:18px;font-weight:800;font-variant-numeric:tabular-nums;color:${b.c}">${b.v}</div></div>`).join("");

    const inputs = ["mp_robot", "mp_x", "mp_y", "mp_sz", "mp_cl", "mp_occ", "mp_dn", "mp_he", "mp_rz", "mp_cj", "mp_rgbd"];
    function runPlayground() {
      const p = {
        robot_type: document.getElementById("mp_robot").value,
        x_m: Number(document.getElementById("mp_x").value),
        y_m: Number(document.getElementById("mp_y").value),
        object_size_mm: Number(document.getElementById("mp_sz").value),
        clutter_objects: Number(document.getElementById("mp_cl").value),
        occlusion_pct: Number(document.getElementById("mp_occ").value),
        depth_noise_mm: Number(document.getElementById("mp_dn").value),
        handeye_err_mm: Number(document.getElementById("mp_he").value),
        raw_z_m: Number(document.getElementById("mp_rz").value),
        compound_jaw: document.getElementById("mp_cj").checked,
        is_rgbd: document.getElementById("mp_rgbd").checked,
      };
      document.getElementById("mpVal_x").textContent = p.x_m.toFixed(2);
      document.getElementById("mpVal_y").textContent = p.y_m.toFixed(2);
      document.getElementById("mpVal_sz").textContent = p.object_size_mm;
      document.getElementById("mpVal_cl").textContent = p.clutter_objects;
      document.getElementById("mpVal_occ").textContent = `${p.occlusion_pct}%`;
      document.getElementById("mpVal_dn").textContent = p.depth_noise_mm.toFixed(1);
      document.getElementById("mpVal_he").textContent = p.handeye_err_mm.toFixed(1);
      document.getElementById("mpVal_rz").textContent = p.raw_z_m.toFixed(2);
      if (!window.SpatialSenseModel) return;
      const g = window.SpatialSenseModel.predictGrasp(p);
      const d = window.SpatialSenseModel.calibrateDepth({ raw_z_m: p.raw_z_m, confidence: Math.max(0.2, 0.9 - p.occlusion_pct * 0.006), box_iou: 0.85, sensor_type: p.is_rgbd ? "sim_rgbd" : "kv1", category: "cube" });
      document.getElementById("modelPlaygroundOutput").innerHTML = `
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:6px;flex-wrap:wrap;">
            <span class="kpi-label">${g.robot_name} Prediction</span>
            <span class="pill ${g.tone}">${g.verdict}</span>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px;">
            <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px;">
              <div class="kpi-label">Placement Success</div>
              <div style="font-size:26px;font-weight:800;font-variant-numeric:tabular-nums;color:${g.success_prob >= 0.78 ? "#a7f3d0" : g.success_prob >= 0.45 ? "#fde68a" : "#fecdd3"}">${(g.success_prob * 100).toFixed(1)}%</div>
            </div>
            <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px;">
              <div class="kpi-label">IK Reachability</div>
              <div style="font-size:26px;font-weight:800;font-variant-numeric:tabular-nums;color:${g.reach_prob >= 0.5 ? "#e9d5ff" : "#fecdd3"}">${(g.reach_prob * 100).toFixed(1)}%</div>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12.2px;">
            <div><span style="color:var(--text-muted)">Pred 3D Error:</span> <strong class="mono">${g.predicted_error_mm.toFixed(2)} mm</strong></div>
            <div><span style="color:var(--text-muted)">Radial Dist:</span> <strong class="mono">${g.radial_dist_m.toFixed(3)} m</strong></div>
            <div><span style="color:var(--text-muted)">Raw → Calib Z:</span> <strong class="mono">${d.raw_z_m.toFixed(2)}m → ${d.calibrated_z_m.toFixed(3)}m</strong></div>
            <div><span style="color:var(--text-muted)">Scale / Bias:</span> <strong class="mono">×${d.scale_factor.toFixed(3)} (${d.bias_delta_m >= 0 ? "+" : ""}${d.bias_delta_m.toFixed(2)}m)</strong></div>
          </div>
        </div>
        <div class="mono" style="margin-top:10px;padding-top:8px;border-top:1px solid var(--border);font-size:11px;color:var(--text-dim)">models/spatialsense_v2.pt · Live browser + Vercel /api/predict</div>`;
    }
    inputs.forEach((id) => { const n = document.getElementById(id); if (n) { n.addEventListener("input", runPlayground); n.addEventListener("change", runPlayground); } });
    runPlayground();
  }

  function renderPhase2AndDatasetsSubpages() {
    const g = DATA.phase2.paired_grip_28.summary;
    const shapes = [{ key: "cube35", label: "35mm Cube" }, { key: "sphere35", label: "35mm Sphere" }, { key: "cylinder35", label: "35mm Cyl" }, { key: "cube50", label: "50mm Cube" }];
    const pairedGroups = shapes.map((s) => ({
      label: s.label,
      legacy: (100 * g.legacy.by_shape[s.key].successes) / g.legacy.by_shape[s.key].attempted,
      improved: (100 * g.improved.by_shape[s.key].successes) / g.improved.by_shape[s.key].attempted,
      legLbl: `${g.legacy.by_shape[s.key].successes}/7`,
      impLbl: `${g.improved.by_shape[s.key].successes}/7`,
    }));
    pairedGroups.push({ label: "All 28", legacy: 60.7, improved: 96.4, legLbl: "17/28", impLbl: "27/28" });
    renderGroupedBarSVG("p2PairedChart", pairedGroups, [{ key: "legacy", labelKey: "legLbl", label: "Legacy Hull (60.7%)", color: "#8b5cf6" }, { key: "improved", labelKey: "impLbl", label: "Compound Jaw v2 (96.4%)", color: "#e879f9" }], { unit: "%", maxVal: 106, height: 240 });

    const sw = DATA.phase2.rgbd_paired_18;
    const W = 640, H = 240, pad = { l: 44, r: 16, t: 28, b: 36 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b, step = cw / sw.length;
    let svg = `<rect x="${pad.l}" y="6" width="11" height="11" rx="3" fill="#fb7185" /><text x="${pad.l + 16}" y="15" fill="#dcd0f5" font-size="11" font-weight="600">Before Gate (10.53 cm)</text><rect x="${pad.l + 175}" y="6" width="11" height="11" rx="3" fill="#c084fc" /><text x="${pad.l + 191}" y="15" fill="#dcd0f5" font-size="11" font-weight="600">After Box-Sanity Gate (1.44 cm)</text>`;
    for (let v = 0; v <= 40; v += 10) {
      const y = pad.t + ch - (v / 40) * ch;
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(196,160,255,0.12)" /><text x="${pad.l - 6}" y="${y + 4}" fill="#9d8bc9" font-size="10" text-anchor="end">${v}cm</text>`;
    }
    sw.forEach((r, i) => {
      const x = pad.l + i * step + 4, bw = Math.max(6, step * 0.36);
      const b1 = ((r.before_err_cm || 0) / 40) * ch;
      const beforeTip = escAttr(`${r.id} Before Gate: ${(r.before_err_cm || 0).toFixed(2)} cm error`);
      svg += `<rect x="${x}" y="${pad.t + ch - b1}" width="${bw}" height="${Math.max(2, b1)}" rx="3" fill="#fb7185" opacity="0.85" data-tip="${beforeTip}" />`;
      if (r.after_err_cm != null) {
        const b2 = (r.after_err_cm / 40) * ch;
        const afterTip = escAttr(`${r.id} After Gate: ${r.after_err_cm.toFixed(2)} cm error`);
        svg += `<rect x="${x + bw + 2}" y="${pad.t + ch - b2}" width="${bw}" height="${Math.max(2, b2)}" rx="3" fill="#c084fc" data-tip="${afterTip}" />`;
      } else {
        svg += `<text x="${x + bw + 5}" y="${pad.t + ch - 6}" fill="#fde68a" font-size="8.5" font-weight="700" data-tip="${escAttr(`${r.id}: Safely rejected by Box-Sanity Gate`)}">REJ</text>`;
      }
      svg += `<text x="${x + bw}" y="${H - 14}" fill="#b5a6d4" font-size="9" text-anchor="middle">${r.id}</text>`;
    });
    document.getElementById("p2RgbdSweepChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;

    renderReachabilityHeatmap("35mm_cube");
    document.querySelectorAll("#reachHeightBtns button").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#reachHeightBtns button").forEach((x) => x.classList.remove("active-toggle"));
        b.classList.add("active-toggle");
        renderReachabilityHeatmap(b.dataset.h);
      });
    });

    const clu = DATA.new_datasets.clutter_stress.summary.by_clutter_density;
    renderBarChartSVG("clutterStressChart", Object.entries(clu).map(([k, v]) => ({ label: `${k} Obj`, value: v.rgbd_grasp_ready_pct, sub: `${v.rgbd_grasp_ready}/${v.rgbd_scenarios} ready`, color: v.rgbd_grasp_ready_pct >= 65 ? "#e879f9" : v.rgbd_grasp_ready_pct >= 45 ? "#a855f7" : "#fb7185" })), { unit: "%", maxVal: 100, height: 235, valueKey: "value", subKey: "sub" });

    const ablPts = DATA.new_datasets.sensor_ablation.points;
    const curves = [
      { label: "Compound Jaw · Sim HE (0.71 cm)", jaw: "compound_jaw_v2", he: 7.09, color: "#e879f9" },
      { label: "Compound Jaw · Aurora (3.61 cm)", jaw: "compound_jaw_v2", he: 36.06, color: "#a855f7" },
      { label: "Legacy Hull · Sim HE (0.71 cm)", jaw: "legacy_convex_hull", he: 7.09, color: "#fbbf24" },
      { label: "Legacy Hull · Aurora (3.61 cm)", jaw: "legacy_convex_hull", he: 36.06, color: "#fb7185" },
    ];
    const AW = 640, AH = 235, ap = { l: 46, r: 20, t: 38, b: 38 }, acw = AW - ap.l - ap.r, ach = AH - ap.t - ap.b;
    let asvg = "";
    curves.forEach((c, idx) => { const lx = ap.l + (idx % 2) * 290, ly = idx < 2 ? 12 : 27; asvg += `<line x1="${lx}" y1="${ly}" x2="${lx + 16}" y2="${ly}" stroke="${c.color}" stroke-width="3" /><text x="${lx + 22}" y="${ly + 4}" fill="#dcd0f5" font-size="10.2">${c.label}</text>`; });
    for (let yv = 0; yv <= 100; yv += 25) { const y = ap.t + ach - (yv / 100) * ach; asvg += `<line x1="${ap.l}" y1="${y}" x2="${AW - ap.r}" y2="${y}" stroke="rgba(196,160,255,0.12)" /><text x="${ap.l - 7}" y="${y + 4}" fill="#9d8bc9" font-size="10" text-anchor="end">${yv}%</text>`; }
    [0, 10, 20, 30, 40, 50].forEach((xv) => (asvg += `<text x="${ap.l + (xv / 50) * acw}" y="${AH - 16}" fill="#9d8bc9" font-size="10" text-anchor="middle">${xv}mm</text>`));
    curves.forEach((c) => {
      const pts = ablPts.filter((p) => p.jaw_model === c.jaw && p.handeye_error_mm === c.he);
      asvg += `<path d="${pts.map((p, i) => `${i === 0 ? "M" : "L"}${(ap.l + (p.depth_noise_sigma_mm / 50) * acw).toFixed(1)},${(ap.t + ach - (p.predicted_placement_pct / 100) * ach).toFixed(1)}`).join(" ")}" fill="none" stroke="${c.color}" stroke-width="2.6" />`;
      pts.forEach((p) => {
        const cx = (ap.l + (p.depth_noise_sigma_mm / 50) * acw).toFixed(1);
        const cy = (ap.t + ach - (p.predicted_placement_pct / 100) * ach).toFixed(1);
        const tip = escAttr(`${c.label} · σz=${p.depth_noise_sigma_mm}mm → ${p.predicted_placement_pct.toFixed(1)}% placement`);
        asvg += `<circle cx="${cx}" cy="${cy}" r="3.8" fill="${c.color}" data-tip="${tip}" />`;
      });
    });
    document.getElementById("sensorAblationChart").innerHTML = `<svg viewBox="0 0 ${AW} ${AH}">${asvg}</svg>`;
  }

  function renderReachabilityHeatmap(heightLabel) {
    const ds = DATA.new_datasets.reachability;
    const xs = ds.grid.x_m, ys = ds.grid.y_m;
    const probes = ds.probes.filter((p) => p.height_label === heightLabel);
    const stats = ds.summary.by_height[heightLabel];
    document.getElementById("reachStatsPanel").innerHTML = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
        <div><span style="color:var(--text-muted)">Reachable Grid Cells</span><div style="font-size:20px;font-weight:800;font-variant-numeric:tabular-nums;color:#e879f9">${stats.reachable_count} / ${stats.total_probes} (${stats.reachable_pct}%)</div></div>
        <div><span style="color:var(--text-muted)">Mean Reachable IK Err</span><div style="font-size:20px;font-weight:800;font-variant-numeric:tabular-nums;color:#c084fc">${stats.mean_reachable_ik_error_mm} mm</div></div>
        <div><span style="color:var(--text-muted)">Min Reach Radius</span><div class="mono">${stats.min_reachable_radius_m} m</div></div>
        <div><span style="color:var(--text-muted)">Max Reach Radius</span><div class="mono">${stats.max_reachable_radius_m} m</div></div>
      </div>`;

    const canvas = document.getElementById("reachabilityCanvas"), ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, pad = { l: 58, r: 22, t: 24, b: 44 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const cellW = cw / xs.length, cellH = ch / ys.length;
    ctx.fillStyle = "#06030c"; ctx.fillRect(0, 0, W, H);
    const lookup = new Map();
    probes.forEach((p) => lookup.set(`${p.x_m}_${p.y_m}`, p));
    xs.forEach((x, xi) => {
      ys.forEach((y, yi) => {
        const p = lookup.get(`${x}_${y}`), px = pad.l + xi * cellW, py = pad.t + (ys.length - 1 - yi) * cellH;
        if (p && p.reachable) ctx.fillStyle = `rgba(168, 85, 247, ${(0.28 + 0.65 * Math.min(1, p.min_joint_margin * 1.4)).toFixed(2)})`;
        else if (p && p.ik_error_mm < 25) ctx.fillStyle = "rgba(251, 191, 36, 0.34)";
        else ctx.fillStyle = "rgba(251, 113, 133, 0.22)";
        ctx.fillRect(px + 1, py + 1, cellW - 2, cellH - 2);
      });
    });

    const impTrials = DATA.phase2.paired_grip_28.trials.filter((t) => t.branch === "improved");
    const minX = xs[0], maxX = xs[xs.length - 1], minY = ys[0], maxY = ys[ys.length - 1];
    impTrials.forEach((t) => {
      const tx = pad.l + ((t.pickup_x_m - minX) / (maxX - minX)) * (cw - cellW) + cellW / 2;
      const ty = pad.t + ((maxY - t.pickup_y_m) / (maxY - minY)) * (ch - cellH) + cellH / 2;
      ctx.beginPath(); ctx.arc(tx, ty, t.success ? 4.2 : 6.5, 0, Math.PI * 2);
      ctx.fillStyle = t.success ? "#fff" : "#fb7185"; ctx.fill(); ctx.strokeStyle = "#06030c"; ctx.lineWidth = 1.5; ctx.stroke();
      if (!t.success) {
        const lbl = `${t.id} (REACH LIMIT)`;
        ctx.font = "700 10.5px JetBrains Mono, Consolas, monospace";
        const tw = ctx.measureText(lbl).width;
        const lx = Math.max(pad.l + 4, tx - tw - 10);
        const ly = Math.max(pad.t + 16, ty - 18);
        ctx.fillStyle = "rgba(12, 8, 24, 0.9)";
        ctx.strokeStyle = "rgba(251, 113, 133, 0.7)";
        ctx.lineWidth = 1;
        ctx.fillRect(lx - 5, ly - 11, tw + 10, 16);
        ctx.strokeRect(lx - 5, ly - 11, tw + 10, 16);
        ctx.fillStyle = "#fecdd3";
        ctx.fillText(lbl, lx, ly);
      }
    });
    ctx.fillStyle = "#b5a6d4"; ctx.font = "11px JetBrains Mono, Consolas, monospace";
    for (let xi = 0; xi < xs.length; xi += 3) ctx.fillText(xs[xi].toFixed(2), pad.l + xi * cellW + 4, H - 22);
    for (let yi = 0; yi < ys.length; yi += 4) ctx.fillText(ys[yi].toFixed(2), 10, pad.t + (ys.length - 1 - yi) * cellH + 14);
    ctx.fillStyle = "#dcd0f5"; ctx.fillText("Tabletop World X (m) — White: 27/28 Passed · Rose: G12 Reach Limit", pad.l, H - 6);

    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const xi = Math.floor((((e.clientX - rect.left) / rect.width) * W - pad.l) / cellW);
      const yi = ys.length - 1 - Math.floor((((e.clientY - rect.top) / rect.height) * H - pad.t) / cellH);
      if (xi >= 0 && xi < xs.length && yi >= 0 && yi < ys.length) {
        const p = lookup.get(`${xs[xi]}_${ys[yi]}`);
        if (p) document.getElementById("reachHoverPanel").innerHTML = `<div><strong>World (X,Y,Z):</strong> (${p.x_m.toFixed(3)}, ${p.y_m.toFixed(3)}, ${p.z_m.toFixed(4)}) m</div><div><strong>Status:</strong> <span style="color:${p.reachable ? "#e879f9" : "#fecdd3"}">${p.reachable ? "REACHABLE" : "UNREACHABLE"}</span></div><div><strong>IK Error:</strong> ${p.ik_error_mm} mm · <strong>Tilt:</strong> ${p.down_tilt_deg}°</div><div><strong>Joint Margin:</strong> ${(p.min_joint_margin * 100).toFixed(1)}%</div>`;
      }
    };
  }

  function renderPhase1Subpage() {
    const exps = [
      { id: "sun40", label: "SUN RGB-D (40 Raw)", obj: DATA.phase1.sunrgbd_40.overall, cats: DATA.phase1.sunrgbd_40.by_object_category },
      { id: "corr32", label: "SUN Scale-Corrected (32)", obj: DATA.phase1.sunrgbd_corrected_32.corrected_test.overall, cats: DATA.phase1.sunrgbd_corrected_32.corrected_test.by_object_category },
      { id: "comb58", label: "Combined SUN+REAL275 (58)", obj: DATA.phase1.combined_58.overall, cats: DATA.phase1.combined_58.by_object_category },
      { id: "near52", label: "Near/Far Corrected (52)", obj: DATA.phase1.near_corrected_52.corrected_test.overall, cats: DATA.phase1.near_corrected_52.corrected_test.by_object_category },
    ];
    const btnWrap = document.getElementById("phase1ExpButtons");
    btnWrap.innerHTML = exps.map((e, i) => `<button class="btn sm ${i === 0 ? "active-toggle" : ""}" data-exp="${e.id}">${e.label}</button>`).join("");
    function selectExp(expId) {
      btnWrap.querySelectorAll("button").forEach((b) => b.classList.toggle("active-toggle", b.dataset.exp === expId));
      const e = exps.find((x) => x.id === expId) || exps[0], o = e.obj;
      document.getElementById("phase1Kpis").innerHTML = [
        { label: "Targets", value: `${o.targets}`, sub: `${o.valid_predictions} valid`, accent: "#c084fc" },
        { label: "Coverage", value: `${o.coverage_percent.toFixed(1)}%`, sub: "DINO + SAM", accent: "#a855f7" },
        { label: "Median Abs Err", value: `${o.median_absolute_error_m.toFixed(3)} m`, sub: "Monocular", accent: "#fb7185" },
        { label: "Median Rel Err", value: `${(o.median_relative_error * 100).toFixed(1)}%`, sub: "Scale drift", accent: "#fbbf24" },
        { label: "Within ±10%", value: `${o.percent_within_10.toFixed(1)}%`, sub: "All targets", accent: "#e879f9" },
      ].map((k) => `<div class="kpi-card"><div class="kpi-label"><span class="kpi-dot" style="background:${k.accent}"></span>${k.label}</div><div class="kpi-value">${k.value}</div><div class="kpi-sub">${k.sub}</div></div>`).join("");
      const pal = ["#c084fc", "#e879f9", "#a855f7", "#8b5cf6", "#f472b6", "#34d399"];
      renderBarChartSVG("p1CategoryChart", Object.entries(e.cats).map(([name, v], idx) => ({ label: name, value: v.median_absolute_error_m || 0, sub: `${v.targets} scenes`, color: pal[idx % pal.length] })), { unit: "m", height: 240, valueKey: "value", subKey: "sub" });
    }
    btnWrap.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => selectExp(b.dataset.exp)));
    selectExp("sun40");

    const rows = DATA.phase1.sunrgbd_40_targets;
    const valid = rows.filter((r) => r.true_m != null && r.pred_m != null);
    const W = 640, H = 240, pad = { l: 48, r: 20, t: 18, b: 34 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b, maxM = 3.2;
    const sx = (v) => pad.l + (Math.min(v, maxM) / maxM) * cw, sy = (v) => pad.t + ch - (Math.min(v, maxM) / maxM) * ch;
    let svg = `<polygon points="${sx(0)},${sy(0)} ${sx(maxM)},${sy(maxM * 1.1)} ${sx(maxM)},${sy(maxM * 0.9)}" fill="rgba(192,132,252,0.16)" /><line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(maxM)}" y2="${sy(maxM)}" stroke="#c084fc" stroke-dasharray="5 4" stroke-width="1.5" />`;
    for (let v = 0; v <= 3; v++) svg += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="rgba(196,160,255,0.12)" /><text x="${pad.l - 8}" y="${sy(v) + 4}" fill="#9d8bc9" font-size="10" text-anchor="end">${v}m</text><text x="${sx(v)}" y="${H - 12}" fill="#9d8bc9" font-size="10" text-anchor="middle">${v}m</text>`;
    valid.forEach((r) => {
      const tip = escAttr(`${r.scene_id} (${r.category}) — True: ${r.true_m.toFixed(2)}m · Pred: ${r.pred_m.toFixed(2)}m · Err: ${(r.rel_err * 100).toFixed(1)}%`);
      svg += `<circle cx="${sx(r.true_m)}" cy="${sy(r.pred_m)}" r="4.8" fill="${r.rel_err <= 0.1 ? "#34d399" : "#fb7185"}" opacity="0.9" data-tip="${tip}" />`;
    });
    document.getElementById("p1ScatterChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;

    const catSel = document.getElementById("p1CatFilter"), senSel = document.getElementById("p1SensorFilter"), searchEl = document.getElementById("p1Search");
    [...new Set(rows.map((r) => r.category))].sort().forEach((c) => catSel.appendChild(el("option", { value: c }, c)));
    [...new Set(rows.map((r) => r.sensor))].sort().forEach((s) => senSel.appendChild(el("option", { value: s }, s)));
    function renderTable() {
      const cf = catSel.value, sf = senSel.value, q = searchEl.value.trim().toLowerCase();
      document.getElementById("p1TableBody").innerHTML = rows
        .filter((r) => (cf === "all" || r.category === cf) && (sf === "all" || r.sensor === sf) && (!q || (r.scene_id || "").toLowerCase().includes(q)))
        .map((r) => `<tr><td class="mono">${r.scene_id}</td><td>${r.category}</td><td class="mono">${r.sensor}</td><td>${r.scene_type}</td><td><span class="pill ${r.status === "ok" ? "emerald" : "rose"}" style="padding:3px 8px;font-size:11px;">${r.status}</span></td><td>${r.true_m != null ? r.true_m.toFixed(3) : "—"}</td><td>${r.pred_m != null ? r.pred_m.toFixed(3) : "—"}</td><td>${r.abs_err_m != null ? r.abs_err_m.toFixed(3) : "—"}</td><td>${r.rel_err != null ? (r.rel_err * 100).toFixed(1) + "%" : "—"}</td><td>${r.confidence != null ? r.confidence.toFixed(3) : "—"}</td><td>${r.box_iou != null ? r.box_iou.toFixed(3) : "—"}</td></tr>`)
        .join("");
    }
    [catSel, senSel].forEach((x) => x.addEventListener("change", renderTable));
    searchEl.addEventListener("input", renderTable);
    renderTable();
  }

  /* ==================== TAB 5: HARDWARE & COMMISSIONING ==================== */
  function renderHardwareCommissioning() {
    const a = DATA.assets;
    document.getElementById("hardwareMediaGrid").innerHTML = [
      { img: a.aurora_rgb, title: "Aurora930 Pro Live RGB Frame", cap: "Connected 640×400 · fx=416.17 · DINO red cube conf 0.8883" },
      { img: a.aurora_depth, title: "SDK-Aligned Metric Depth (uint16 mm)", cap: "Whole-frame 55.15% · Target cube ROI 91.52% valid depth" },
      { img: a.apriltag_overlay, title: "Mounted AprilTag TAG36H11 ID3", cap: "Measured 53 mm black square · 0.169 px mean PnP residual" },
    ].filter((m) => m.img).map((m) => `<div class="media-card"><img src="${m.img}" alt="${m.title}" /><div class="media-cap"><strong>${m.title}</strong>${m.cap}</div></div>`).join("");

    const bus = DATA.hardware.bus_test;
    if (bus && bus.Present_Voltage) {
      const joints = Object.keys(bus.Present_Voltage);
      renderGroupedBarSVG("busTelemetryChart", joints.map((j) => ({ label: j.replace("_", " ").replace("shoulder ", "shld "), volt: bus.Present_Voltage[j] / 10, temp: bus.Present_Temperature[j], vLbl: `${(bus.Present_Voltage[j] / 10).toFixed(1)}V`, tLbl: `${bus.Present_Temperature[j]}°C` })), [{ key: "volt", labelKey: "vLbl", label: "Bus Voltage (V)", color: "#c084fc" }, { key: "temp", labelKey: "tLbl", label: "Servo Temp (°C)", color: "#e879f9" }], { maxVal: 45, height: 225 });
    }

    const lockIcon = `<svg class="ico ico-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>`;
    const checkIcon = `<svg class="ico ico-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`;
    const gates = DATA.hardware.verification_gates || {};
    document.getElementById("hwGatesGrid").innerHTML = Object.entries(gates)
      .map(([name, g]) => `
        <div class="gate-card ${g.verified ? "pass" : "pending"}">
          <div class="mono" style="font-size:11px;color:var(--text-muted)">${name.replace("_", " ")}</div>
          <div class="gate-status-row" style="color:${g.verified ? "#a7f3d0" : "#fde68a"}">
            ${g.verified ? checkIcon : lockIcon}
            <span>${g.verified ? "VERIFIED" : "PENDING HW"}</span>
          </div>
        </div>`)
      .join("");

    const cards = [
      { badge: "VALIDATED SIM", tone: "emerald", title: "Compound-Jaw Paired Validation: 17/28 → 27/28 (96.4%)", body: "Identical 28 randomized poses across 35mm cube (7/7), sphere (7/7), cylinder (7/7), and 50mm cube (6/7). Only G12 fails at the SO-101 kinematic reach limit." },
      { badge: "VALIDATED AI", tone: "violet", title: "SpatialSenseNet v2 Retrained on 1,266 Integrated Samples", body: "Held-out grasp accuracy rose 55.7% → 97.89%, reachability hit 99.16%, 3D error MAE fell to 2.44 mm, and monocular depth calibration cut median error by 64.8%." },
      { badge: "COMMISSIONED", tone: "emerald", title: "Aurora930 Pro RGB-D & SO-101 Read-Only Bus Verified", body: "Direct USB streaming confirmed uint16 mm depth (91.52% target ROI) and 90s @ 60Hz stationary bus health (5,358 reads, 0 faults, 1.207 ms mean latency)." },
      { badge: "NEXT GATE", tone: "amber", title: "Pending Physical Calibration Before Autonomous Motion", body: "Complete 15 fitting + 5 held-out stationary AprilTag ID3 hand-eye poses, verify joint sign/zero FK offsets, and pass all 8 SHA-256 profile gates." },
    ];
    document.getElementById("engineeringSummaryCards").innerHTML = cards.map((c) => `
      <div class="inset-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;">
          <strong style="font-family:var(--font-display);font-size:13px;">${c.title}</strong>
          <span class="pill ${c.tone}" style="padding:3px 9px;font-size:11px;">${c.badge}</span>
        </div>
        <div style="font-size:12px;color:var(--text-muted);">${c.body}</div>
      </div>`).join("");
  }

  /* ==================== INIT & KEYBOARD SHORTCUTS ==================== */
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".nav-tab").forEach((btn) => btn.addEventListener("click", () => window.switchTab(btn.dataset.tab)));
    document.querySelectorAll("#benchSubnav .subnav-btn").forEach((btn) => btn.addEventListener("click", () => switchSubpage(btn.dataset.sub)));

    // Keys 1-5 switch views when not typing in a form field
    document.addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target.isContentEditable) return;
      const idx = Number(e.key) - 1;
      if (idx >= 0 && idx < TAB_ORDER.length && e.key === String(idx + 1)) {
        window.switchTab(TAB_ORDER[idx]);
      }
    });

    window.addEventListener("resize", () => requestAnimationFrame(refreshAllSliders));
    initChartTooltips();

    if (!DATA) {
      document.getElementById("apiModePill").textContent = "Data Bundle Error";
      return;
    }

    renderOverview();
    renderModelSubpage();
    renderPhase2AndDatasetsSubpages();
    renderPhase1Subpage();
    renderHardwareCommissioning();

    const params = new URLSearchParams(window.location.search);
    const reqTab = params.get("tab");
    const reqSub = params.get("sub");
    if (reqTab && document.getElementById(`tab-${reqTab}`)) {
      window.switchTab(reqTab, reqSub, true);
    } else {
      refreshAllSliders(true);
    }
    setTimeout(() => refreshAllSliders(true), 120);

    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        const pill = document.getElementById("apiModePill");
        const dbPill = document.getElementById("dbStatusPill");
        if (j && j.status === "ok") {
          pill.innerHTML = `<span class="dot pulse"></span>API Live · ${j.deployment === "vercel-serverless" ? "Vercel Cloud" : "FastAPI"}`;
          pill.className = "pill violet";
          dbPill.textContent = `DB: ${j.database === "supabase-postgres" ? "Supabase Postgres" : j.database === "cloud-memory" ? "Cloud Active" : "SQLite Persistent"}`;
          dbPill.className = "pill emerald";
        }
      })
      .catch(() => {
        document.getElementById("apiModePill").textContent = "Offline Local Mode";
        document.getElementById("dbStatusPill").textContent = "DB: Browser Local";
      });
  });
})();
