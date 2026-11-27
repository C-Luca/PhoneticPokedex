/* The Phonetic Pokédex — Vanilla ES6 Client Application */

const TYPE_COLORS = {
  normal: "#9099A1",
  fire: "#F07730",
  water: "#3E8BE3",
  electric: "#E8B718",
  grass: "#4FA94C",
  ice: "#5EC5C2",
  fighting: "#C6382E",
  poison: "#9D48A8",
  ground: "#CE9B4B",
  flying: "#8498E6",
  psychic: "#E84B78",
  bug: "#8FB021",
  rock: "#B5A04C",
  ghost: "#67579B",
  dragon: "#5A52CF",
  dark: "#5D4B43",
  steel: "#7B8CA2",
  fairy: "#DC7FA8",
};

const PALETTE = {
  IPA: "#1E9E76",
  Acoustic: "#D96B1B",
  Hybrid: "#6357A6",
  Acoustic_Seq: "#C53076",
  Kiki: "#2B6CB0",
  Bouba: "#C53076",
};

const TELEMETRY_LABELS = [
  { key: "ac_duration_sec", label: "Duration", unit: "s", fmt: (v) => v.toFixed(3) },
  { key: "ac_f0_median", label: "Median F0", unit: "Hz", fmt: (v) => v.toFixed(1) },
  { key: "ac_centroid_mean", label: "Spectral Centroid", unit: "Hz", fmt: (v) => Math.round(v).toString() },
  { key: "ac_harmonic_energy_ratio", label: "Harmonic Ratio", unit: "", fmt: (v) => v.toFixed(3) },
  { key: "ac_bandwidth_mean", label: "Bandwidth", unit: "Hz", fmt: (v) => Math.round(v).toString() },
  { key: "ac_rolloff_mean", label: "Rolloff (85%)", unit: "Hz", fmt: (v) => Math.round(v).toString() },
];

const FALLBACK_SILHOUETTE =
  "data:image/svg+xml;utf8," +
  encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
      <circle cx="48" cy="48" r="36" fill="none" stroke="#9ca3af" stroke-width="4"/>
      <line x1="12" y1="48" x2="84" y2="48" stroke="#9ca3af" stroke-width="4"/>
      <circle cx="48" cy="48" r="10" fill="#efebe0" stroke="#9ca3af" stroke-width="4"/>
    </svg>`
  );

const STATE = {
  overview: null,
  metrics: null,
  pokemonList: [],
  errorCache: {},
  activeMode: "briefing",
  arenaTask: "evolution",
  arenaView: "interactive",
  statScope: "headline",
  labTask: "weight_extreme",
  labChartMode: "interactive",
  errorSubTab: "decoys",
  errorTrack: "Acoustic",
  dexFilter: "all",
  dexType: "all",
  dexSearch: "",
  selectedSid: 143,
  activeDossier: null,
  neighborSpace: "dtw",
  arenaChart: null,
  coefIpaChart: null,
  coefAcChart: null,
};

/* ================= SHARED WEB AUDIO + OSCILLOSCOPE ENGINE ================= */

const AUDIO_ENGINE = {
  audioEl: null,
  ctx: null,
  source: null,
  analyser: null,
  dataArray: null,
  rafId: null,
  activeUrl: null,
  activeCanvas: null,
  activeBtn: null,

  initDom() {
    this.audioEl = document.getElementById("pokedex-audio");
    this.audioEl.addEventListener("ended", () => this.stopVisuals());
    this.audioEl.addEventListener("pause", () => this.stopVisuals());
  },

  ensureGraph() {
    if (!this.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      this.ctx = new Ctx();
      this.source = this.ctx.createMediaElementSource(this.audioEl);
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.source.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
      this.dataArray = new Uint8Array(this.analyser.fftSize);
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
  },

  drawIdleLine(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(37, 210, 242, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
  },

  stopVisuals() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.activeBtn) {
      this.activeBtn.classList.remove("is-playing");
      this.activeBtn.dataset.playing = "0";
      const lbl = this.activeBtn.querySelector(".play-lbl");
      if (lbl) lbl.textContent = this.activeBtn.dataset.idleLabel || "Play TTS";
    }
    if (this.activeCanvas) {
      this.drawIdleLine(this.activeCanvas);
    }
    document.getElementById("scanner-lens").classList.remove("is-playing");
    const pill = document.getElementById("audio-status-pill");
    pill.classList.remove("is-playing");
    pill.textContent = "STANDBY · 982 SPECIMENS";
    this.activeUrl = null;
    this.activeCanvas = null;
    this.activeBtn = null;
  },

  async play(url, label, btnEl, canvasEl) {
    if (!this.audioEl) this.initDom();
    const isSame = this.activeUrl === url && !this.audioEl.paused;
    this.audioEl.pause();
    this.stopVisuals();
    if (isSame) return;

    this.ensureGraph();
    this.activeUrl = url;
    this.activeCanvas = canvasEl || null;
    this.activeBtn = btnEl || null;

    if (btnEl) {
      btnEl.classList.add("is-playing");
      btnEl.dataset.playing = "1";
      const lbl = btnEl.querySelector(".play-lbl");
      if (lbl) lbl.textContent = "Stop";
    }

    document.getElementById("scanner-lens").classList.add("is-playing");
    const pill = document.getElementById("audio-status-pill");
    pill.classList.add("is-playing");
    pill.textContent = `ACTIVE AUDIO · ${label.toUpperCase()}`;

    this.audioEl.src = url;
    try {
      await this.audioEl.play();
      if (canvasEl && this.analyser) {
        this.renderLoop();
      }
    } catch {
      this.stopVisuals();
    }
  },

  renderLoop() {
    if (!this.activeCanvas || !this.analyser || this.audioEl.paused) return;
    const canvas = this.activeCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    this.analyser.getByteTimeDomainData(this.dataArray);

    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    ctx.strokeStyle = "#25D2F2";
    ctx.lineWidth = 2;
    ctx.beginPath();
    const slice = w / this.dataArray.length;
    for (let i = 0; i < this.dataArray.length; i++) {
      const v = this.dataArray[i] / 128.0;
      const y = (v * h) / 2;
      if (i === 0) ctx.moveTo(0, y);
      else ctx.lineTo(i * slice, y);
    }
    ctx.stroke();
    this.rafId = requestAnimationFrame(() => this.renderLoop());
  },
};

/* ================= SHARED UI HELPERS ================= */

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function typePillHtml(typeName) {
  if (!typeName) return "";
  const color = TYPE_COLORS[typeName.toLowerCase()] || "#6b7280";
  return `<span class="type-pill" style="background:${color}">${esc(typeName)}</span>`;
}

function pronunciationBarHtml(ipa, arpabet, source, isOov = false) {
  const tagCls = isOov ? "source-tag is-oov" : "source-tag";
  const tagLabel = isOov
    ? `Estimated via ${source || "g2p_en (OOV)"}`
    : source || "Canonical IPA Database";
  return `
    <div class="pronunciation-bar">
      <span class="ipa-headline"><span class="mono-label" style="margin-right:6px">IPA</span>${esc(ipa)}</span>
      <span class="arpabet-readout">ARPAbet: [${esc(arpabet)}]</span>
      <span class="${tagCls}">${esc(tagLabel)}</span>
    </div>
  `;
}

function phonemeRibbonHtml(tokens) {
  return `<div class="phoneme-ribbon">${tokens
    .map(
      (t) =>
        `<span class="ph-tile lean-${esc(t.bouba_kiki_lean)}" title="${esc(t.token)} /${esc(
          t.ipa_glyph || ""
        )}/ — ${esc(t.articulatory_class)}: ${esc(t.hint)}"><span class="ph-arpa">${esc(
          t.token
        )}</span><span class="ph-ipa">/${esc(t.ipa_glyph || "")}/</span></span>`
    )
    .join("")}</div>`;
}

function playSvg() {
  return `<svg class="inline-svg" viewBox="0 0 20 20" aria-hidden="true"><polygon points="5,3 17,10 5,17" fill="currentColor"/></svg>`;
}

function attachImgFallback(rootEl) {
  rootEl.querySelectorAll("img[data-fallback]").forEach((img) => {
    img.addEventListener(
      "error",
      () => {
        img.src = FALLBACK_SILHOUETTE;
      },
      { once: true }
    );
  });
}

async function fetchJson(url, options = undefined) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function switchMode(mode) {
  STATE.activeMode = mode;
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.mode === mode);
  });
  document.querySelectorAll(".mode-view").forEach((sec) => {
    sec.classList.toggle("is-active", sec.id === `mode-${mode}`);
  });

  if (mode === "arena" && STATE.metrics) renderArena();
  if (mode === "pokedex" && !STATE.activeDossier) loadPokedexDetail(STATE.selectedSid);
  if (mode === "labnotes") ensureLabNotesLoaded();
}

function jumpToPokedex(speciesId) {
  STATE.selectedSid = Number(speciesId);
  switchMode("pokedex");
  loadPokedexDetail(STATE.selectedSid);
  renderDexList();
}

/* ================= MODE 01: FIELD BRIEFING ================= */

function renderBriefing(overview) {
  const f = overview.filtering;
  const feat = overview.features;
  const t1 = f.task_evolution;
  const t2 = f.task_weight_extreme;
  const mClf = overview.manifest.classification;

  document.getElementById("overview-telemetry-rows").innerHTML = `
    <div class="ledger-item">
      <div class="ledger-k">Clean Corpus</div>
      <div class="ledger-v">${f.final_clean_count} / ${f.initial_default_species_count}</div>
      <div class="ledger-sub">${f.unique_evolution_chains_clean} evolutionary chains</div>
    </div>
    <div class="ledger-item">
      <div class="ledger-k">TTS Voice</div>
      <div class="ledger-v">${esc(overview.tts.voice)}</div>
      <div class="ledger-sub">${overview.tts.total_valid}/${overview.tts.total_expected} MP3s valid</div>
    </div>
    <div class="ledger-item">
      <div class="ledger-k">Task 1 · Evolution</div>
      <div class="ledger-v">${t1.n_samples} Pokémon</div>
      <div class="ledger-sub">${t1.class_0_unevolved} Base · ${t1.class_1_evolved} Evolved</div>
    </div>
    <div class="ledger-item">
      <div class="ledger-k">Task 2 · Weight Extremes</div>
      <div class="ledger-v">${t2.n_samples} Pokémon</div>
      <div class="ledger-sub">≤${(t2.q30_weight_hg / 10).toFixed(1)}kg vs ≥${(t2.q70_weight_hg / 10).toFixed(1)}kg</div>
    </div>
    <div class="ledger-item">
      <div class="ledger-k">Top Evolution AUC</div>
      <div class="ledger-v">${mClf.evolution.Hybrid.cv_roc_auc_mean.toFixed(3)}</div>
      <div class="ledger-sub">Hybrid · ${esc(mClf.evolution.Hybrid.model_name)}</div>
    </div>
    <div class="ledger-item">
      <div class="ledger-k">Top Weight AUC</div>
      <div class="ledger-v">${mClf.weight_extreme.Hybrid.cv_roc_auc_mean.toFixed(3)}</div>
      <div class="ledger-sub">Hybrid · ${esc(mClf.weight_extreme.Hybrid.model_name)}</div>
    </div>
  `;

  renderDuelCard("duel-pichu", overview.prototypes.pichu, "kiki", "LIGHT / KIKI PROTOTYPE");
  renderDuelCard("duel-snorlax", overview.prototypes.snorlax, "bouba", "HEAVY / BOUBA PROTOTYPE");
}

function renderDuelCard(containerId, p, lean, badgeText) {
  const el = document.getElementById(containerId);
  const t = p.acoustic_telemetry;
  el.innerHTML = `
    <div class="duel-top">
      <div class="duel-identity">
        <div class="sprite-frame">
          <img src="${esc(p.artwork_url)}" alt="${esc(p.name)}" data-fallback="1" />
        </div>
        <div>
          <span class="duel-role-badge badge-${lean}">${badgeText}</span>
          <div class="duel-name-row">
            <h3 class="duel-name">${esc(p.name)}</h3>
            <span class="dex-num">${esc(p.dex_str)}</span>
          </div>
          <div class="duel-meta-line">
            ${typePillHtml(p.primary_type)}${typePillHtml(p.secondary_type)}
            <span>${p.weight_kg} kg</span>
            <span>· Stage ${p.evolution_stage}</span>
          </div>
        </div>
      </div>
      <button class="btn-hardware btn-secondary btn-xs" type="button" data-jump-sid="${p.species_id}">Open Dex</button>
    </div>

    ${pronunciationBarHtml(p.ipa, p.arpabet, p.pronunciation_source, false)}
    ${phonemeRibbonHtml(p.phoneme_tokens)}

    <div class="audio-scope-row">
      <button class="btn-hardware btn-play" type="button" data-play-url="${esc(p.audio_url)}" data-play-label="${esc(
    p.name
  )}" data-idle-label="Play TTS">
        ${playSvg()} <span class="play-lbl">Play TTS</span>
      </button>
      <canvas class="scope-canvas" width="420" height="46"></canvas>
    </div>

    <div class="telemetry-mini-grid">
      <div class="tele-cell"><div class="tele-k">Duration</div><div class="tele-v">${t.ac_duration_sec.toFixed(3)}s</div></div>
      <div class="tele-cell"><div class="tele-k">Median F0</div><div class="tele-v">${t.ac_f0_median.toFixed(1)} Hz</div></div>
      <div class="tele-cell"><div class="tele-k">Centroid</div><div class="tele-v">${Math.round(t.ac_centroid_mean)} Hz</div></div>
      <div class="tele-cell"><div class="tele-k">Harmonic</div><div class="tele-v">${t.ac_harmonic_energy_ratio.toFixed(3)}</div></div>
    </div>
  `;
  attachImgFallback(el);
  const canvas = el.querySelector(".scope-canvas");
  AUDIO_ENGINE.drawIdleLine(canvas);
  el.querySelector("[data-play-url]").addEventListener("click", (ev) => {
    const btn = ev.currentTarget;
    AUDIO_ENGINE.play(btn.dataset.playUrl, btn.dataset.playLabel, btn, canvas);
  });
  el.querySelector("[data-jump-sid]").addEventListener("click", () => jumpToPokedex(p.species_id));
}

/* ================= MODE 02: BATTLE ARENA ================= */

const errorBarPlugin = {
  id: "errorBarPlugin",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    chart.data.datasets.forEach((ds, dsIdx) => {
      if (!ds.errorBars) return;
      const meta = chart.getDatasetMeta(dsIdx);
      ctx.save();
      ctx.strokeStyle = "#1F242D";
      ctx.lineWidth = 1.4;
      meta.data.forEach((bar, i) => {
        const err = ds.errorBars[i];
        if (err == null) return;
        const val = ds.data[i];
        const yTop = chart.scales.y.getPixelForValue(val + err);
        const yBot = chart.scales.y.getPixelForValue(val - err);
        const x = bar.x;
        ctx.beginPath();
        ctx.moveTo(x, yTop);
        ctx.lineTo(x, yBot);
        ctx.moveTo(x - 4, yTop);
        ctx.lineTo(x + 4, yTop);
        ctx.moveTo(x - 4, yBot);
        ctx.lineTo(x + 4, yBot);
        ctx.stroke();
      });
      ctx.restore();
    });
  },
};

const refLinePlugin = {
  id: "refLinePlugin",
  afterDraw(chart) {
    const cfg = chart.options.plugins?.refLine;
    if (!cfg || cfg.y == null) return;
    const { ctx, chartArea, scales } = chart;
    const yPx = scales.y.getPixelForValue(cfg.y);
    if (yPx < chartArea.top || yPx > chartArea.bottom) return;
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#444B58";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(chartArea.left, yPx);
    ctx.lineTo(chartArea.right, yPx);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#444B58";
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillText(cfg.label || "", chartArea.left + 8, yPx - 6);
    ctx.restore();
  },
};

function renderArena() {
  if (!STATE.metrics) return;
  const isReg = STATE.arenaTask === "regression";
  const interactiveWrap = document.getElementById("arena-interactive-wrap");
  const plotWrap = document.getElementById("arena-plot-wrap");
  const staticPlot = document.getElementById("arena-static-plot");
  const legDtw = document.getElementById("leg-dtw");

  legDtw.style.display = isReg ? "none" : "inline-flex";

  if (STATE.arenaView === "roc") {
    interactiveWrap.hidden = true;
    plotWrap.hidden = false;
    staticPlot.src = isReg
      ? "/api/plots/regression_r2_comparison.png"
      : `/api/plots/roc_curves_${STATE.arenaTask}.png`;
  } else {
    interactiveWrap.hidden = false;
    plotWrap.hidden = true;
    renderArenaChart();
  }

  renderArenaWinners();
  renderStatsTable();
}

function renderArenaChart() {
  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("arena-chart").getContext("2d");
  if (STATE.arenaChart) {
    STATE.arenaChart.destroy();
    STATE.arenaChart = null;
  }

  if (STATE.arenaTask === "regression") {
    document.getElementById("arena-chart-kicker").textContent = "5-FOLD GROUPKFOLD CONTINUOUS REGRESSION (N=982)";
    document.getElementById("arena-chart-title").textContent = "Continuous Weight & Base Stat Total Prediction (R² ± SD)";

    const reg = STATE.metrics.regression_summary;
    const models = ["Ridge", "SVR_RBF", "RandomForestRegressor"];
    const labels = [];
    const ipaData = [];
    const ipaErr = [];
    const acData = [];
    const acErr = [];
    const hybData = [];
    const hybErr = [];

    for (const target of ["log10_weight", "base_stat_total"]) {
      const tShort = target === "log10_weight" ? "Weight" : "BST";
      for (const m of models) {
        labels.push(`${tShort}: ${m.replace("Regressor", "")}`);
        const rI = reg.find((r) => r.target === target && r.feature_set === "IPA" && r.model === m);
        const rA = reg.find((r) => r.target === target && r.feature_set === "Acoustic" && r.model === m);
        const rH = reg.find((r) => r.target === target && r.feature_set === "Hybrid" && r.model === m);
        ipaData.push(rI.r2_mean);
        ipaErr.push(rI.r2_std);
        acData.push(rA.r2_mean);
        acErr.push(rA.r2_std);
        hybData.push(rH.r2_mean);
        hybErr.push(rH.r2_std);
      }
    }

    STATE.arenaChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "IPA", data: ipaData, errorBars: ipaErr, backgroundColor: PALETTE.IPA, borderColor: "#1F242D", borderWidth: 1 },
          { label: "Acoustic", data: acData, errorBars: acErr, backgroundColor: PALETTE.Acoustic, borderColor: "#1F242D", borderWidth: 1 },
          { label: "Hybrid", data: hybData, errorBars: hybErr, backgroundColor: PALETTE.Hybrid, borderColor: "#1F242D", borderWidth: 1 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          refLine: { y: 0.0, label: "Zero R² Baseline" },
          tooltip: {
            callbacks: {
              label: (item) => {
                const sd = item.dataset.errorBars?.[item.dataIndex];
                return `${item.dataset.label}: R² = ${item.raw.toFixed(4)} ± ${sd.toFixed(4)}`;
              },
            },
          },
        },
        scales: {
          y: { min: -0.02, max: 0.21, title: { display: true, text: "Outer CV R²" } },
        },
      },
      plugins: [errorBarPlugin, refLinePlugin],
    });
    return;
  }

  const taskLabel =
    STATE.arenaTask === "evolution"
      ? "Evolution Stage Classification (N=810, ROC-AUC ± SD)"
      : "Weight Extremes Classification (N=591, ROC-AUC ± SD)";
  document.getElementById("arena-chart-kicker").textContent = "5-FOLD STRATIFIEDGROUPKFOLD NESTED CV";
  document.getElementById("arena-chart-title").textContent = taskLabel;

  const tsum = STATE.metrics.classification_summary.filter((r) => r.task === STATE.arenaTask);
  const models = ["LogisticRegression", "GaussianNB", "NCA_KNN", "SVC_RBF", "RandomForest"];
  const labels = [...models, "DTW_KNN"];

  const getVal = (fset, m, field) => {
    const row = tsum.find((r) => r.feature_set === fset && r.model === m);
    return row ? row[field] : null;
  };

  const ipaData = [...models.map((m) => getVal("IPA", m, "roc_auc_mean")), null];
  const ipaErr = [...models.map((m) => getVal("IPA", m, "roc_auc_std")), null];
  const acData = [...models.map((m) => getVal("Acoustic", m, "roc_auc_mean")), null];
  const acErr = [...models.map((m) => getVal("Acoustic", m, "roc_auc_std")), null];
  const hybData = [...models.map((m) => getVal("Hybrid", m, "roc_auc_mean")), null];
  const hybErr = [...models.map((m) => getVal("Hybrid", m, "roc_auc_std")), null];
  const dtwData = [...models.map(() => null), getVal("Acoustic_Seq", "DTW_KNN", "roc_auc_mean")];
  const dtwErr = [...models.map(() => null), getVal("Acoustic_Seq", "DTW_KNN", "roc_auc_std")];

  STATE.arenaChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "IPA", data: ipaData, errorBars: ipaErr, backgroundColor: PALETTE.IPA, borderColor: "#1F242D", borderWidth: 1 },
        { label: "Acoustic", data: acData, errorBars: acErr, backgroundColor: PALETTE.Acoustic, borderColor: "#1F242D", borderWidth: 1 },
        { label: "Hybrid", data: hybData, errorBars: hybErr, backgroundColor: PALETTE.Hybrid, borderColor: "#1F242D", borderWidth: 1 },
        { label: "DTW_KNN", data: dtwData, errorBars: dtwErr, backgroundColor: PALETTE.Acoustic_Seq, borderColor: "#1F242D", borderWidth: 1 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        refLine: { y: 0.5, label: "Dummy Chance (0.500)" },
        tooltip: {
          callbacks: {
            label: (item) => {
              if (item.raw == null) return null;
              const sd = item.dataset.errorBars?.[item.dataIndex];
              return `${item.dataset.label}: AUC = ${item.raw.toFixed(4)} ± ${sd.toFixed(4)}`;
            },
          },
        },
      },
      scales: {
        y: { min: 0.44, max: 0.82, title: { display: true, text: "Outer CV ROC-AUC" } },
      },
    },
    plugins: [errorBarPlugin, refLinePlugin],
  });
}

function renderArenaWinners() {
  const el = document.getElementById("arena-winners-list");
  if (STATE.arenaTask === "regression") {
    const reg = STATE.metrics.regression_summary;
    const rows = [];
    for (const tgt of ["log10_weight", "base_stat_total"]) {
      const top = reg.filter((r) => r.target === tgt).sort((a, b) => b.r2_mean - a.r2_mean)[0];
      rows.push(`
        <div class="winner-row">
          <div>
            <div class="mono-label">${esc(tgt)}</div>
            <strong>${esc(top.feature_set)} · ${esc(top.model)}</strong>
          </div>
          <div class="winner-val">R² ${top.r2_mean.toFixed(4)}</div>
        </div>
      `);
    }
    el.innerHTML = rows.join("");
    return;
  }

  const tsum = STATE.metrics.classification_summary.filter((r) => r.task === STATE.arenaTask);
  const tracks = ["Hybrid", "Acoustic", "IPA", "Acoustic_Seq"];
  el.innerHTML = tracks
    .map((fs) => {
      const top = tsum.filter((r) => r.feature_set === fs).sort((a, b) => b.roc_auc_mean - a.roc_auc_mean)[0];
      return `
        <div class="winner-row">
          <div>
            <div class="mono-label">${esc(fs)}</div>
            <strong>${esc(top.model)}</strong>
          </div>
          <div class="winner-val" style="color:${PALETTE[fs]}">${top.roc_auc_mean.toFixed(4)} ± ${top.roc_auc_std.toFixed(3)}</div>
        </div>
      `;
    })
    .join("");
}

function renderStatsTable() {
  const tbody = document.getElementById("stats-tbody");
  let rows = STATE.metrics.statistical_tests;
  if (STATE.arenaTask !== "regression") {
    rows = rows.filter((r) => r.task === STATE.arenaTask);
  }
  if (STATE.statScope === "headline") {
    rows = rows.filter((r) => r.comparison_group !== "matched_family");
  }

  tbody.innerHTML = rows
    .map((r) => {
      const minP = Math.min(r.delong_p, r.bootstrap_p);
      const isSig = minP < 0.05;
      const sign = r.delta_auc_b_minus_a >= 0 ? "+" : "";
      const fmtP = (p) => (p < 0.0001 ? p.toExponential(2) : p.toFixed(4));
      return `
        <tr>
          <td>${esc(r.task)}</td>
          <td>${esc(r.model_a)} → <strong>${esc(r.model_b)}</strong></td>
          <td>${r.auc_a_oof.toFixed(3)} → ${r.auc_b_oof.toFixed(3)}</td>
          <td>${sign}${r.delta_auc_b_minus_a.toFixed(4)} [${r.bootstrap_ci95_low.toFixed(3)}, ${r.bootstrap_ci95_high.toFixed(3)}]</td>
          <td>${fmtP(r.delong_p)}</td>
          <td>${fmtP(r.bootstrap_p)}</td>
          <td>${fmtP(r.mcnemar_p)}</td>
          <td><span class="sig-badge ${isSig ? "sig-yes" : "sig-no"}">${isSig ? "SIGNIFICANT p < 0.05" : "NOT SIGNIFICANT"}</span></td>
        </tr>
      `;
    })
    .join("");
}

/* ================= MODE 03: PHONETIC POKÉDEX ================= */

function populateTypeSelect() {
  const sel = document.getElementById("dex-type-select");
  const types = [...new Set(STATE.pokemonList.map((p) => p.primary_type))].sort();
  sel.innerHTML =
    `<option value="all">All Types (${types.length})</option>` +
    types.map((t) => `<option value="${esc(t)}">${esc(t.toUpperCase())}</option>`).join("");
}

function getFilteredPokemon() {
  const q = STATE.dexSearch.trim().toLowerCase();
  return STATE.pokemonList.filter((p) => {
    if (STATE.dexType !== "all" && p.primary_type !== STATE.dexType && p.secondary_type !== STATE.dexType) {
      return false;
    }
    if (STATE.dexFilter === "weight" && !p.in_task_weight_extreme) return false;
    if (STATE.dexFilter === "evolution" && !p.in_task_evolution) return false;
    if (STATE.dexFilter === "disagree" && !p.disagree_evo && !p.disagree_wt) return false;
    if (q) {
      const matchName = p.name.toLowerCase().includes(q);
      const matchDex = p.dex_str.toLowerCase().includes(q) || String(p.species_id) === q.replace(/^#0*/, "");
      if (!matchName && !matchDex) return false;
    }
    return true;
  });
}

function renderDexList() {
  const filtered = getFilteredPokemon();
  document.getElementById("dex-count-readout").textContent = `${filtered.length} / ${STATE.pokemonList.length} specimens shown`;
  const listEl = document.getElementById("dex-list");

  const pipHtml = (hit) =>
    `<span class="acc-pip ${hit === true ? "pip-hit" : hit === false ? "pip-miss" : "pip-na"}"></span>`;

  listEl.innerHTML = filtered
    .map((p) => {
      const selected = p.species_id === STATE.selectedSid ? "is-selected" : "";
      const tCol = TYPE_COLORS[p.primary_type] || "#999";
      return `
        <button class="dex-row ${selected}" data-sid="${p.species_id}" type="button">
          <img class="dex-mini-sprite" src="${esc(p.artwork_url)}" alt="" loading="lazy" data-fallback="1" />
          <div class="dex-row-main">
            <div class="dex-row-name">${esc(p.dex_str)} ${esc(p.name)}</div>
            <div class="dex-row-sub">
              <span class="type-dot" style="background:${tCol}"></span>
              <span>${esc(p.primary_type)}</span>
              <span>· ${p.weight_kg} kg</span>
            </div>
          </div>
          <div class="dex-row-badges" title="Hybrid Hits (Evo | Weight)">
            ${pipHtml(p.hybrid_hit_evo)}${pipHtml(p.hybrid_hit_wt)}
          </div>
        </button>
      `;
    })
    .join("");

  attachImgFallback(listEl);
  listEl.querySelectorAll(".dex-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = Number(btn.dataset.sid);
      STATE.selectedSid = sid;
      listEl.querySelectorAll(".dex-row").forEach((r) => r.classList.toggle("is-selected", Number(r.dataset.sid) === sid));
      loadPokedexDetail(sid);
    });
  });
}

async function loadPokedexDetail(sid) {
  const pane = document.getElementById("dex-dossier");
  pane.innerHTML = `<div class="instrument-panel dossier-card">Scanning specimen #${String(sid).padStart(4, "0")}…</div>`;
  try {
    const d = await fetchJson(`/api/pokemon/${sid}`);
    STATE.activeDossier = d;
    renderDossier(d);
  } catch (err) {
    pane.innerHTML = `<div class="instrument-panel dossier-card">Error: ${esc(err.message)}</div>`;
  }
}

function renderTugBox(title, taskData, negLabel, posLabel) {
  if (!taskData.included) {
    return `
      <div class="tug-box">
        <div class="mono-label">${esc(title)}</div>
        <p style="margin:8px 0 0;font-size:12.5px;color:var(--ink-muted)">${esc(taskData.exclusion_reason)}</p>
      </div>
    `;
  }

  const truthBadge =
    taskData.y_true === 1
      ? `<span class="duel-role-badge badge-bouba">${esc(posLabel)} (1)</span>`
      : `<span class="duel-role-badge badge-kiki">${esc(negLabel)} (0)</span>`;

  const rows = ["IPA", "Acoustic", "Hybrid", "Acoustic_Seq"]
    .map((fset) => {
      const m = taskData.models[fset];
      if (!m) return "";
      const pct = Math.round(m.y_prob * 100);
      const col = PALETTE[fset] || "#1F242D";
      return `
        <div class="tug-row">
          <div class="tug-meta">
            <span><strong>${esc(fset === "Acoustic_Seq" ? "DTW_KNN" : fset)}</strong> (${esc(m.model_name)})</span>
            <span>${pct}% <span class="hit-pill ${m.correct ? "hit-ok" : "hit-bad"}">${m.correct ? "HIT" : "MISS"}</span></span>
          </div>
          <div class="tug-track">
            <div class="tug-midline"></div>
            <div class="tug-marker" style="left:${pct}%;background:${col}"></div>
          </div>
        </div>
      `;
    })
    .join("");

  return `
    <div class="tug-box">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <span class="mono-label">${esc(title)} · FOLD ${taskData.fold}</span>
        ${truthBadge}
      </div>
      ${rows}
    </div>
  `;
}

function renderTelemetryBars(telemetry) {
  return `<div class="telemetry-bars-grid">${TELEMETRY_LABELS.map((item) => {
    const val = telemetry[item.key];
    const pct = telemetry.percentiles?.[item.key];
    const valStr = val == null ? "N/A" : `${item.fmt(val)}${item.unit ? " " + item.unit : ""}`;
    const pctStr = pct == null ? "—" : `P${Math.round(pct)}`;
    return `
      <div class="tele-bar-card">
        <div class="tele-bar-top">
          <span>${esc(item.label)}</span>
          <strong>${esc(valStr)} · ${esc(pctStr)}</strong>
        </div>
        <div class="pct-track"><div class="pct-fill" style="width:${pct ?? 0}%"></div></div>
      </div>
    `;
  }).join("")}</div>`;
}

function renderDossier(d) {
  const pane = document.getElementById("dex-dossier");
  const nbList = d.neighbors[STATE.neighborSpace] || [];

  pane.innerHTML = `
    <div class="instrument-panel corner-ticks dossier-card">
      <div class="dossier-header">
        <div class="sprite-frame sprite-frame-lg">
          <img src="${esc(d.artwork_url)}" alt="${esc(d.name)}" data-fallback="1" />
        </div>
        <div>
          <div class="mono-label">GEN ${d.generation_id} · CHAIN #${d.evolution_chain_id} (${d.chain_size} CLEAN)</div>
          <div class="duel-name-row">
            <h2 style="font-size:26px">${esc(d.name)}</h2>
            <span class="dex-num">${esc(d.dex_str)}</span>
          </div>
          <div class="duel-meta-line" style="margin-top:6px">
            ${typePillHtml(d.primary_type)}${typePillHtml(d.secondary_type)}
          </div>
        </div>
        <div class="dossier-stats-grid">
          <div class="stat-chip"><div class="tele-k">Weight</div><div class="tele-v">${d.weight_kg} kg</div></div>
          <div class="stat-chip"><div class="tele-k">Height</div><div class="tele-v">${d.height_m} m</div></div>
          <div class="stat-chip"><div class="tele-k">Stage</div><div class="tele-v">${d.evolution_stage}</div></div>
          <div class="stat-chip"><div class="tele-k">BST</div><div class="tele-v">${d.base_stat_total}</div></div>
        </div>
      </div>

      <div class="mono-label">PHONEME ANATOMY RIBBON (CANONICAL IPA &amp; ARPABET · HOVER TILES FOR CLASS)</div>
      ${pronunciationBarHtml(d.ipa, d.arpabet, d.pronunciation_source, false)}
      ${phonemeRibbonHtml(d.phoneme_tokens)}

      <div class="audio-scope-row">
        <button id="dex-play-btn" class="btn-hardware btn-play" type="button" data-idle-label="Play Pronunciation">
          ${playSvg()} <span class="play-lbl">Play Pronunciation</span>
        </button>
        <canvas id="dex-scope" class="scope-canvas" width="540" height="46"></canvas>
        <button id="dex-spec-toggle" class="btn-hardware btn-secondary btn-xs" type="button" style="color:#fffdf8;background:#262d38;border-color:#444b58">
          Spectrogram
        </button>
      </div>

      <div id="dex-spec-drawer" class="spec-drawer" hidden>
        <img id="dex-spec-img" alt="Mel-spectrogram and centroid" />
      </div>

      <div class="mono-label" style="margin-top:12px">PHYSICAL ACOUSTIC TELEMETRY (WITH DATASET PERCENTILE)</div>
      ${renderTelemetryBars(d.acoustic_telemetry)}
    </div>

    <div class="instrument-panel dossier-card">
      <div class="mono-label" style="margin-bottom:10px">OUT-OF-FOLD BOUBA–KIKI TUG-OF-WAR (UNSEEN FAMILY PREDICTION)</div>
      <div class="oof-grid">
        ${renderTugBox("Task 1 · Evolution Stage", d.oof_predictions.evolution, "Unevolved", "Evolved")}
        ${renderTugBox("Task 2 · Weight Extremes", d.oof_predictions.weight_extreme, "Light / Kiki", "Heavy / Bouba")}
      </div>
    </div>

    <div class="instrument-panel dossier-card">
      <div class="panel-head">
        <div>
          <div class="mono-label">ACOUSTIC SIMILARITY · STRICTLY CROSS-FAMILY</div>
          <h3 style="font-size:16px">Sounds Like… (Top 5 Real Neighbors)</h3>
        </div>
        <div class="view-toggle">
          <button class="toggle-chip ${STATE.neighborSpace === "dtw" ? "is-active" : ""}" data-nb-space="dtw" type="button">DTW MFCC Trajectory</button>
          <button class="toggle-chip ${STATE.neighborSpace === "nca" ? "is-active" : ""}" data-nb-space="nca" type="button">NCA Acoustic Space</button>
        </div>
      </div>
      <div class="neighbors-grid" id="dex-neighbors-grid">
        ${nbList
          .map(
            (n) => `
          <button class="neighbor-card" data-jump-sid="${n.species_id}" type="button">
            <img src="${esc(n.artwork_url)}" alt="${esc(n.name)}" data-fallback="1" />
            <div class="neighbor-name">${esc(n.name)}</div>
            <div class="neighbor-meta">${esc(n.dex_str)} · ${n.similarity_pct}% sim</div>
            <div class="neighbor-meta"><span class="pron-ipa">${esc(n.ipa)}</span></div>
            <div class="neighbor-meta">[${esc(n.arpabet)}]</div>
          </button>
        `
          )
          .join("")}
      </div>
    </div>
  `;

  attachImgFallback(pane);
  const scope = document.getElementById("dex-scope");
  AUDIO_ENGINE.drawIdleLine(scope);
  document.getElementById("dex-play-btn").addEventListener("click", (ev) => {
    AUDIO_ENGINE.play(d.audio_url, d.name, ev.currentTarget, scope);
  });

  document.getElementById("dex-spec-toggle").addEventListener("click", (ev) => {
    const drawer = document.getElementById("dex-spec-drawer");
    const img = document.getElementById("dex-spec-img");
    const opening = drawer.hidden;
    drawer.hidden = !opening;
    ev.currentTarget.textContent = opening ? "Hide Spectrogram" : "Spectrogram";
    if (opening && !img.src) {
      img.src = d.spectrogram_url;
    }
  });

  pane.querySelectorAll("[data-nb-space]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.neighborSpace = btn.dataset.nbSpace;
      renderDossier(STATE.activeDossier);
    });
  });

  pane.querySelectorAll("[data-jump-sid]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToPokedex(Number(btn.dataset.jumpSid)));
  });
}

/* ================= MODE 04: LAB NOTES ================= */

async function ensureLabNotesLoaded() {
  if (STATE.metrics) renderCoefView();
  if (!STATE.errorCache[STATE.labTask]) {
    const data = await fetchJson(`/api/error_analysis/${STATE.labTask}`);
    STATE.errorCache[STATE.labTask] = data;
  }
  renderErrorAnalysis();
}

function renderCoefView() {
  if (!STATE.metrics) return;
  const isWt = STATE.labTask === "weight_extreme";
  document.getElementById("lab-coef-title").textContent = isWt
    ? "Task 2: Light / Kiki (−) vs. Heavy / Bouba (+) Standardized Coefficients"
    : "Task 1: Unevolved / Simple (−) vs. Evolved / Complex (+) Standardized Coefficients";

  const inter = document.getElementById("lab-coef-interactive");
  const stat = document.getElementById("lab-coef-static");

  if (STATE.labChartMode === "static") {
    inter.hidden = true;
    stat.hidden = false;
    document.getElementById("lab-coef-img").src = `/api/plots/logreg_coefficients_${STATE.labTask}.png`;
    return;
  }

  inter.hidden = false;
  stat.hidden = true;
  if (typeof Chart === "undefined") return;

  const drawHBar = (canvasId, prevChart, rows) => {
    if (prevChart) prevChart.destroy();
    const top = rows.slice(0, canvasId.includes("ipa") ? 12 : 14);
    const ctx = document.getElementById(canvasId).getContext("2d");
    return new Chart(ctx, {
      type: "bar",
      data: {
        labels: top.map((r) => r.feature),
        datasets: [
          {
            data: top.map((r) => r.coefficient),
            backgroundColor: top.map((r) => (r.coefficient >= 0 ? PALETTE.Bouba : PALETTE.Kiki)),
            borderColor: "#1F242D",
            borderWidth: 0.8,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (it) => `Coef: ${it.raw.toFixed(4)} (${top[it.dataIndex].direction})`,
            },
          },
        },
        scales: {
          x: { title: { display: true, text: "Standardized Coefficient" } },
          y: { ticks: { font: { family: "'JetBrains Mono', monospace", size: 10.5 } } },
        },
      },
    });
  };

  const coefs = STATE.metrics.coefficients[STATE.labTask];
  STATE.coefIpaChart = drawHBar("coef-chart-ipa", STATE.coefIpaChart, coefs.IPA);
  STATE.coefAcChart = drawHBar("coef-chart-ac", STATE.coefAcChart, coefs.Acoustic);
}

function renderErrorCard(row, sublineHtml) {
  return `
    <div class="error-item">
      <img src="${esc(row.artwork_url)}" alt="${esc(row.name)}" loading="lazy" data-fallback="1" />
      <div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
          <strong>${esc(row.name)}</strong>
          <span class="dex-num">${esc(row.dex_str)}</span>
          ${typePillHtml(row.primary_type)}
        </div>
        <div class="pron-inline">
          <span class="pron-ipa">${esc(row.ipa)}</span>
          <span class="pron-arpa">[${esc(row.arpabet)}]</span>
          <span>· ${row.weight_kg} kg</span>
        </div>
        <div style="font-family:var(--font-mono);font-size:11px">${sublineHtml}</div>
      </div>
      <div class="error-item-actions">
        <button class="btn-hardware btn-play btn-xs" type="button" data-play-url="${esc(row.audio_url)}" data-play-label="${esc(
    row.name
  )}" data-idle-label="Play">
          ${playSvg()} <span class="play-lbl">Play</span>
        </button>
        <button class="btn-hardware btn-secondary btn-xs" type="button" data-jump-sid="${row.species_id}">Dex</button>
      </div>
    </div>
  `;
}

function renderErrorAnalysis() {
  const data = STATE.errorCache[STATE.labTask];
  if (!data) return;
  const body = document.getElementById("error-analysis-body");
  const modelToggle = document.getElementById("error-model-toggle");
  modelToggle.style.display = STATE.errorSubTab === "decoys" ? "inline-flex" : "none";

  if (STATE.errorSubTab === "decoys") {
    const src = STATE.errorTrack === "Acoustic" ? data.errors_acoustic : data.errors_ipa;
    const modelName = data.best_models[STATE.errorTrack];
    body.innerHTML = `
      <div>
        <div class="error-col-head">FALSE POSITIVES · ${esc(STATE.errorTrack)} (${esc(modelName)})</div>
        <div class="error-list">
          ${src.false_positives
            .map((r) =>
              renderErrorCard(
                r,
                `True: 0 | Pred Prob: <strong>${(r.y_prob * 100).toFixed(1)}%</strong>`
              )
            )
            .join("")}
        </div>
      </div>
      <div>
        <div class="error-col-head">FALSE NEGATIVES · ${esc(STATE.errorTrack)} (${esc(modelName)})</div>
        <div class="error-list">
          ${src.false_negatives
            .map((r) =>
              renderErrorCard(
                r,
                `True: 1 | Pred Prob: <strong>${(r.y_prob * 100).toFixed(1)}%</strong>`
              )
            )
            .join("")}
        </div>
      </div>
    `;
  } else {
    const dis = data.disagreements;
    body.innerHTML = `
      <div>
        <div class="error-col-head">ACOUSTIC RIGHT · IPA WRONG</div>
        <div class="error-list">
          ${dis.acoustic_right_ipa_wrong
            .map((r) =>
              renderErrorCard(
                r,
                `True: ${r.y_true} | <span style="color:var(--col-acoustic)">Ac ${(r.y_prob_acoustic * 100).toFixed(
                  0
                )}%</span> vs <span style="color:var(--col-ipa)">IPA ${(r.y_prob_ipa * 100).toFixed(0)}%</span>`
              )
            )
            .join("")}
        </div>
      </div>
      <div>
        <div class="error-col-head">IPA RIGHT · ACOUSTIC WRONG</div>
        <div class="error-list">
          ${dis.ipa_right_acoustic_wrong
            .map((r) =>
              renderErrorCard(
                r,
                `True: ${r.y_true} | <span style="color:var(--col-ipa)">IPA ${(r.y_prob_ipa * 100).toFixed(
                  0
                )}%</span> vs <span style="color:var(--col-acoustic)">Ac ${(r.y_prob_acoustic * 100).toFixed(0)}%</span>`
              )
            )
            .join("")}
        </div>
      </div>
    `;
  }

  attachImgFallback(body);
  body.querySelectorAll("[data-play-url]").forEach((btn) => {
    btn.addEventListener("click", () => AUDIO_ENGINE.play(btn.dataset.playUrl, btn.dataset.playLabel, btn, null));
  });
  body.querySelectorAll("[data-jump-sid]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToPokedex(Number(btn.dataset.jumpSid)));
  });
}

/* ================= MODE 05: FOSSIL LAB ================= */

async function submitFossilName(rawName) {
  const feedback = document.getElementById("fossil-feedback");
  const btn = document.getElementById("fossil-submit-btn");
  const out = document.getElementById("fossil-output");

  feedback.classList.remove("is-error");
  feedback.textContent = `Synthesizing neural TTS and extracting acoustic features for "${rawName}"…`;
  btn.disabled = true;

  try {
    const res = await fetchJson("/api/predict_custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: rawName }),
    });
    feedback.textContent = res.cached_audio
      ? `Loaded cached synthesis & acoustic analysis for "${res.name}".`
      : `Live TTS synthesis & feature inference complete for "${res.name}".`;
    renderFossilResult(res);
    out.hidden = false;
  } catch (err) {
    feedback.classList.add("is-error");
    feedback.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

function renderFossilGauges(title, predMap, negLabel, posLabel) {
  return `
    <div class="tug-box">
      <div class="mono-label">${esc(title)}</div>
      ${["IPA", "Acoustic", "Hybrid"]
        .map((fset) => {
          const p = predMap[fset];
          const pct = Math.round(p.y_prob * 100);
          const leanText = p.y_prob >= 0.5 ? posLabel : negLabel;
          return `
            <div class="tug-row">
              <div class="tug-meta">
                <span><strong>${esc(fset)}</strong> (${esc(p.model_name)})</span>
                <span>${pct}% → ${esc(leanText)}</span>
              </div>
              <div class="tug-track">
                <div class="tug-midline"></div>
                <div class="tug-marker" style="left:${pct}%;background:${PALETTE[fset]}"></div>
              </div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function renderFossilResult(res) {
  const out = document.getElementById("fossil-output");
  const v = res.verdict;
  const cacheBust = `?v=${Date.now()}`;

  out.innerHTML = `
    <div class="instrument-panel corner-ticks fossil-verdict-banner">
      <div>
        <div class="mono-label">PHONETIC ARCHETYPE VERDICT · ${esc(res.name.toUpperCase())}</div>
        <div class="verdict-headline">${esc(v.headline)}</div>
      </div>
      <div class="verdict-stats">
        <div class="stat-chip"><div class="tele-k">Pred Weight</div><div class="tele-v">${v.pred_weight_kg} kg</div></div>
        <div class="stat-chip"><div class="tele-k">Pred BST</div><div class="tele-v">${v.pred_bst}</div></div>
        <div class="stat-chip"><div class="tele-k">Phonemes</div><div class="tele-v">${res.phoneme_tokens.length}</div></div>
      </div>
    </div>

    <div class="instrument-panel dossier-card">
      <div class="mono-label">SYNTHESIZED IPA &amp; ARPABET PHONEME ANATOMY</div>
      ${pronunciationBarHtml(res.ipa, res.arpabet, res.pronunciation_source, true)}
      ${phonemeRibbonHtml(res.phoneme_tokens)}

      <div class="audio-scope-row">
        <button id="fossil-play-btn" class="btn-hardware btn-play" type="button" data-idle-label="Play Synthesis">
          ${playSvg()} <span class="play-lbl">Play Synthesis</span>
        </button>
        <canvas id="fossil-scope" class="scope-canvas" width="540" height="46"></canvas>
      </div>

      <div class="spec-drawer">
        <img src="${esc(res.spectrogram_url + cacheBust)}" alt="Mel-spectrogram for ${esc(res.name)}" />
      </div>

      <div class="mono-label" style="margin-top:12px">ACOUSTIC TELEMETRY (PERCENTILES VS. 982 REAL POKÉMON)</div>
      ${renderTelemetryBars(res.acoustic_telemetry)}
    </div>

    <div class="instrument-panel dossier-card">
      <div class="mono-label" style="margin-bottom:10px">REPRESENTATION COMPARISON (SYMBOLIC IPA VS. PHYSICAL ACOUSTIC VS. HYBRID)</div>
      <div class="oof-grid">
        ${renderFossilGauges("Task 2 · Light/Kiki vs. Heavy/Bouba", res.predictions.weight_extreme, "Light / Kiki", "Heavy / Bouba")}
        ${renderFossilGauges("Task 1 · Unevolved vs. Evolved", res.predictions.evolution, "Unevolved Base", "Evolved Stage")}
      </div>
    </div>

    <div class="instrument-panel dossier-card">
      <div class="mono-label">CLOSEST ACOUSTIC RELATIVES (TOP 3 IN LEARNED NCA SPACE)</div>
      <div class="relatives-grid">
        ${res.closest_relatives
          .map(
            (n) => `
          <button class="neighbor-card" data-jump-sid="${n.species_id}" type="button">
            <img src="${esc(n.artwork_url)}" alt="${esc(n.name)}" data-fallback="1" />
            <div class="neighbor-name">${esc(n.name)} (${esc(n.dex_str)})</div>
            <div class="neighbor-meta">${typePillHtml(n.primary_type)} ${n.weight_kg} kg</div>
            <div class="neighbor-meta">${n.similarity_pct}% acoustic similarity · <span class="pron-ipa">${esc(n.ipa)}</span></div>
            <div class="neighbor-meta">[${esc(n.arpabet)}]</div>
          </button>
        `
          )
          .join("")}
      </div>
    </div>
  `;

  attachImgFallback(out);
  const scope = document.getElementById("fossil-scope");
  AUDIO_ENGINE.drawIdleLine(scope);
  document.getElementById("fossil-play-btn").addEventListener("click", (ev) => {
    AUDIO_ENGINE.play(res.audio_url + cacheBust, res.name, ev.currentTarget, scope);
  });
  out.querySelectorAll("[data-jump-sid]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToPokedex(Number(btn.dataset.jumpSid)));
  });
}

/* ================= EVENT WIRING & BOOTSTRAP ================= */

function bindEvents() {
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });
  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.goto));
  });

  document.getElementById("toggle-case-study-btn").addEventListener("click", (ev) => {
    const drawer = document.getElementById("case-study-drawer");
    const open = drawer.hidden;
    drawer.hidden = !open;
    ev.currentTarget.setAttribute("aria-expanded", String(open));
    ev.currentTarget.textContent = open ? "Hide Full Spectrogram Comparison" : "View Full Spectrogram Comparison";
  });

  document.querySelectorAll("[data-arena-task]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.arenaTask = btn.dataset.arenaTask;
      document.querySelectorAll("[data-arena-task]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderArena();
    });
  });

  document.querySelectorAll("[data-arena-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.arenaView = btn.dataset.arenaView;
      document.querySelectorAll("[data-arena-view]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderArena();
    });
  });

  document.querySelectorAll("[data-stat-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.statScope = btn.dataset.statScope;
      document.querySelectorAll("[data-stat-scope]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderStatsTable();
    });
  });

  document.getElementById("dex-search").addEventListener("input", (ev) => {
    STATE.dexSearch = ev.target.value;
    renderDexList();
  });

  document.querySelectorAll("[data-dex-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.dexFilter = btn.dataset.dexFilter;
      document.querySelectorAll("[data-dex-filter]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderDexList();
    });
  });

  document.getElementById("dex-type-select").addEventListener("change", (ev) => {
    STATE.dexType = ev.target.value;
    renderDexList();
  });

  document.querySelectorAll("[data-lab-task]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.labTask = btn.dataset.labTask;
      document.querySelectorAll("[data-lab-task]").forEach((b) => b.classList.toggle("is-active", b === btn));
      ensureLabNotesLoaded();
    });
  });

  document.querySelectorAll("[data-lab-chart]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.labChartMode = btn.dataset.labChart;
      document.querySelectorAll("[data-lab-chart]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderCoefView();
    });
  });

  document.querySelectorAll("[data-error-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.errorSubTab = btn.dataset.errorTab;
      document.querySelectorAll("[data-error-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderErrorAnalysis();
    });
  });

  document.querySelectorAll("[data-error-track]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.errorTrack = btn.dataset.errorTrack;
      document.querySelectorAll("[data-error-track]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderErrorAnalysis();
    });
  });

  document.getElementById("fossil-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = document.getElementById("fossil-input").value.trim();
    if (val) submitFossilName(val);
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("fossil-input").value = btn.dataset.preset;
      submitFossilName(btn.dataset.preset);
    });
  });
}

async function bootstrap() {
  AUDIO_ENGINE.initDom();
  bindEvents();

  const [overview, metrics, dexData] = await Promise.all([
    fetchJson("/api/overview"),
    fetchJson("/api/metrics"),
    fetchJson("/api/pokemon"),
  ]);

  STATE.overview = overview;
  STATE.metrics = metrics;
  STATE.pokemonList = dexData.pokemon;

  renderBriefing(overview);
  populateTypeSelect();
  renderDexList();
}

document.addEventListener("DOMContentLoaded", () => {
  bootstrap().catch((err) => {
    console.error("Bootstrap error:", err);
  });
});
