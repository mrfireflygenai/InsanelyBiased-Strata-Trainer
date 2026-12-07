(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // Local state & persistence
  // =========================================================================
  const state = {
    discover: null,
    status: null,
    checkpoints: [],
    hydratedServerCfg: false,
    hydratedTrainCfg: false,
    vramBudgetTouched: false,
    selectedHistoryRun: "__live__",
    historyData: null,
    emaAlpha: parseFloat(localStorage.getItem("strata_ema_alpha") || "0.25"),
    abA: loadJSON("strata_ab_a", null),
    abB: loadJSON("strata_ab_b", null),
    lastAbDoneTs: 0,
    lastExportStatus: "idle",
    chatBusy: false,
    lossHoverIdx: -1,
    speedHoverIdx: -1,
  };

  function loadJSON(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJSON(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {
      // ignore storage quota errors
    }
  }

  // =========================================================================
  // Utilities: API, Toasts, Clipboard, Formatting
  // =========================================================================
  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, payload = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function toast(message, kind = "info", durationMs = 4200) {
    const box = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast toast-${kind}`;
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 220);
    }, durationMs);
  }

  async function copyText(text, label = "Copied to clipboard") {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      toast(label, "success");
    } catch (err) {
      toast(`Failed to copy: ${err.message}`, "error");
    }
  }

  function fmtInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function fmtDuration(sec) {
    if (!sec || sec <= 0) return "";
    const s = Math.floor(sec);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}h ${m}m ${r}s`;
    if (m > 0) return `${m}m ${r}s`;
    return `${r}s`;
  }

  function escHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function openScriptModal(title, path, script) {
    $("modal-title").textContent = title;
    $("modal-path").textContent = path;
    $("modal-code").textContent = script;
    $("script-modal").classList.remove("hidden");
  }

  function closeScriptModal() {
    $("script-modal").classList.add("hidden");
  }

  // =========================================================================
  // Native HTML5 <canvas> Chart Renderer (Zero external libs, HiDPI)
  // =========================================================================
  function computeEMA(values, alpha) {
    if (!values.length) return [];
    const out = [values[0]];
    for (let i = 1; i < values.length; i++) {
      out.push(alpha * values[i] + (1 - alpha) * out[i - 1]);
    }
    return out;
  }

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return null;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const w = Math.floor(rect.width * dpr);
    const h = Math.floor(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function drawEmptyChart(ctx, width, height, message) {
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0b0f14";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#64748b";
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(message, width / 2, height / 2);
  }

  function drawLossChart(steps, evals) {
    const canvas = $("chart-loss");
    if (!canvas) return;
    const setup = setupCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    if (!steps || steps.length === 0) {
      drawEmptyChart(ctx, width, height, "No loss data — start training or select a saved run");
      return;
    }

    const pad = { l: 54, r: 16, t: 14, b: 30 };
    const pw = width - pad.l - pad.r;
    const ph = height - pad.t - pad.b;

    const xs = steps.map((s) => Number(s.step));
    const ys = steps.map((s) => Number(s.ce));
    const ema = computeEMA(ys, state.emaAlpha);

    const evalPts = (evals || [])
      .filter((e) => typeof e.nll === "number" && typeof e.step === "number")
      .map((e) => ({ step: Number(e.step), nll: Number(e.nll), ppl: e.ppl }));

    let xMin = Math.min(...xs, ...evalPts.map((e) => e.step));
    let xMax = Math.max(...xs, ...evalPts.map((e) => e.step));
    if (xMin === xMax) { xMin = Math.max(0, xMin - 1); xMax += 1; }

    let yAll = [...ys, ...ema, ...evalPts.map((e) => e.nll)];
    let yMin = Math.min(...yAll);
    let yMax = Math.max(...yAll);
    const ySpan = Math.max(yMax - yMin, 0.05);
    yMin = Math.max(0, yMin - ySpan * 0.1);
    yMax = yMax + ySpan * 0.1;

    const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const sy = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0b0f14";
    ctx.fillRect(0, 0, width, height);

    // Grid & Y labels
    const yTicks = 5;
    ctx.strokeStyle = "#1e2736";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8b98a9";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const val = yMin + (yMax - yMin) * (1 - frac);
      const py = pad.t + ph * frac;
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + pw, py);
      ctx.stroke();
      ctx.fillText(val.toFixed(3), pad.l - 7, py);
    }

    // X labels
    const xTicks = Math.min(6, Math.max(2, Math.floor(pw / 85)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= xTicks; i++) {
      const frac = i / xTicks;
      const val = Math.round(xMin + (xMax - xMin) * frac);
      const px = pad.l + pw * frac;
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.strokeStyle = "rgba(30, 39, 54, 0.55)";
      ctx.stroke();
      ctx.fillStyle = "#8b98a9";
      ctx.fillText(`s${val}`, px, pad.t + ph + 8);
    }

    // Raw CE Loss polyline
    ctx.beginPath();
    xs.forEach((x, i) => {
      const px = sx(x), py = sy(ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "rgba(96, 165, 250, 0.55)";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Small dots for raw points when <= 120 points
    if (xs.length <= 120) {
      ctx.fillStyle = "rgba(96, 165, 250, 0.85)";
      xs.forEach((x, i) => {
        ctx.beginPath();
        ctx.arc(sx(x), sy(ys[i]), 2.4, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // EMA smooth line
    ctx.beginPath();
    xs.forEach((x, i) => {
      const px = sx(x), py = sy(ema[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Eval NLL markers (amber diamonds)
    evalPts.forEach((ev) => {
      const px = sx(ev.step), py = sy(ev.nll);
      ctx.fillStyle = "#fbbf24";
      ctx.strokeStyle = "#0b0f14";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, py - 5);
      ctx.lineTo(px + 5, py);
      ctx.lineTo(px, py + 5);
      ctx.lineTo(px - 5, py);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    });

    // Hover crosshair & tooltip
    if (state.lossHoverIdx >= 0 && state.lossHoverIdx < steps.length) {
      const idx = state.lossHoverIdx;
      const pt = steps[idx];
      const px = sx(xs[idx]);
      const pyLoss = sy(ys[idx]);
      const pyEma = sy(ema[idx]);

      ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#60a5fa";
      ctx.beginPath(); ctx.arc(px, pyLoss, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#c084fc";
      ctx.beginPath(); ctx.arc(px, pyEma, 4.5, 0, Math.PI * 2); ctx.fill();

      const lines = [
        `step ${pt.step}  tok ${fmtInt(pt.tok)}`,
        `CE:  ${Number(pt.ce).toFixed(4)}`,
        `EMA: ${ema[idx].toFixed(4)}`,
        `LR:  ${pt.lr || "—"}  gn: ${pt.gn ?? "—"}`,
      ];
      drawTooltip(ctx, width, pad, px, Math.min(pyLoss, pyEma), lines);
    }

    canvas._chartMeta = { pad, pw, xs, sx };
  }

  function drawSpeedChart(steps) {
    const canvas = $("chart-speed");
    if (!canvas) return;
    const setup = setupCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    const valid = (steps || []).filter((s) => typeof s.lab_tok_s === "number");
    if (!valid.length) {
      drawEmptyChart(ctx, width, height, "No throughput data (lab_tok_s)");
      return;
    }

    const pad = { l: 54, r: 16, t: 14, b: 30 };
    const pw = width - pad.l - pad.r;
    const ph = height - pad.t - pad.b;

    const xs = valid.map((s) => Number(s.step));
    const ys = valid.map((s) => Number(s.lab_tok_s));
    const avgVal = ys.reduce((a, b) => a + b, 0) / ys.length;

    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    if (xMin === xMax) { xMin = Math.max(0, xMin - 1); xMax += 1; }

    let yMin = Math.min(...ys) * 0.85;
    let yMax = Math.max(...ys) * 1.1;
    if (yMax <= yMin) { yMin = 0; yMax = Math.max(100, yMax + 50); }

    const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const sy = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0b0f14";
    ctx.fillRect(0, 0, width, height);

    const yTicks = 5;
    ctx.strokeStyle = "#1e2736";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8b98a9";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const val = yMin + (yMax - yMin) * (1 - frac);
      const py = pad.t + ph * frac;
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + pw, py);
      ctx.stroke();
      ctx.fillText(`${Math.round(val)}`, pad.l - 7, py);
    }

    const xTicks = Math.min(6, Math.max(2, Math.floor(pw / 85)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= xTicks; i++) {
      const frac = i / xTicks;
      const val = Math.round(xMin + (xMax - xMin) * frac);
      const px = pad.l + pw * frac;
      ctx.fillStyle = "#8b98a9";
      ctx.fillText(`s${val}`, px, pad.t + ph + 8);
    }

    // Area gradient fill
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    grad.addColorStop(0, "rgba(52, 211, 153, 0.28)");
    grad.addColorStop(1, "rgba(52, 211, 153, 0.0)");
    ctx.beginPath();
    xs.forEach((x, i) => {
      const px = sx(x), py = sy(ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.lineTo(sx(xs[xs.length - 1]), pad.t + ph);
    ctx.lineTo(sx(xs[0]), pad.t + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Speed line
    ctx.beginPath();
    xs.forEach((x, i) => {
      const px = sx(x), py = sy(ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Average reference dashed line
    const pyAvg = sy(avgVal);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, pyAvg);
    ctx.lineTo(pad.l + pw, pyAvg);
    ctx.stroke();
    ctx.setLineDash([]);

    if (state.speedHoverIdx >= 0 && state.speedHoverIdx < valid.length) {
      const idx = state.speedHoverIdx;
      const pt = valid[idx];
      const px = sx(xs[idx]);
      const py = sy(ys[idx]);

      ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#34d399";
      ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();

      const lines = [
        `step ${pt.step}  epoch ${pt.epoch ?? 0}`,
        `Speed: ${fmtInt(pt.lab_tok_s)} tok/s`,
        `Avg:   ${fmtInt(Math.round(avgVal))} tok/s`,
        `Mem:   ${pt.mem_gb ?? "—"} GB`,
      ];
      drawTooltip(ctx, width, pad, px, py, lines);
    }

    canvas._chartMeta = { pad, pw, xs, sx };
  }

  function drawTooltip(ctx, width, pad, px, py, lines) {
    ctx.font = "11px ui-monospace, monospace";
    const lineH = 15;
    const w = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 16;
    const h = lines.length * lineH + 10;
    let tx = px + 10;
    if (tx + w > width - 6) tx = px - w - 10;
    let ty = Math.max(pad.t + 4, py - h / 2);
    if (ty + h > pad.t + 200) ty = pad.t + 4;

    ctx.fillStyle = "rgba(19, 25, 34, 0.94)";
    ctx.strokeStyle = "#3b4b63";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(tx, ty, w, h, 6);
    } else {
      ctx.rect(tx, ty, w, h);
    }
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#e6edf3";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    lines.forEach((l, i) => {
      ctx.fillText(l, tx + 8, ty + 6 + i * lineH);
    });
  }

  function bindChartHover(canvasId, hoverKey) {
    const canvas = $(canvasId);
    canvas.addEventListener("mousemove", (e) => {
      const meta = canvas._chartMeta;
      if (!meta || !meta.xs.length) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      let best = -1;
      let bestDist = Infinity;
      meta.xs.forEach((x, i) => {
        const d = Math.abs(meta.sx(x) - mx);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      });
      if (bestDist < 42 && state[hoverKey] !== best) {
        state[hoverKey] = best;
        renderTrainingCharts();
      }
    });
    canvas.addEventListener("mouseleave", () => {
      if (state[hoverKey] !== -1) {
        state[hoverKey] = -1;
        renderTrainingCharts();
      }
    });
  }

  function activeTrainingMetrics() {
    if (state.selectedHistoryRun === "__live__") {
      const trn = state.status?.training;
      return trn?.metrics || { steps: [], evals: [], start: null, final: null, done: null };
    }
    return state.historyData || { steps: [], evals: [], start: null, final: null, done: null };
  }

  function renderTrainingCharts() {
    const m = activeTrainingMetrics();
    const steps = m.steps || [];
    const evals = m.evals || [];
    drawLossChart(steps, evals);
    drawSpeedChart(steps);

    // Update KPI cards
    const last = steps.length ? steps[steps.length - 1] : null;
    const ema = steps.length ? computeEMA(steps.map((s) => Number(s.ce)), state.emaAlpha) : [];
    const lastEma = ema.length ? ema[ema.length - 1] : null;
    const budget = Number(m.start?.args?.budget || 0);
    const curTok = m.done?.tok ?? last?.tok ?? 0;
    const curStep = m.done?.step ?? last?.step ?? 0;

    $("kpi-step").textContent = last || m.done ? `${curStep} / ep ${last?.epoch ?? "—"}` : "—";
    if (budget > 0 && curTok > 0) {
      const pct = Math.min(100, (curTok / budget) * 100);
      $("kpi-tok").textContent = `${fmtInt(curTok)} (${pct.toFixed(1)}%)`;
      $("trn-progress-fill").style.width = `${pct.toFixed(1)}%`;
    } else {
      $("kpi-tok").textContent = curTok ? fmtInt(curTok) : "—";
      $("trn-progress-fill").style.width = m.done ? "100%" : "0%";
    }
    $("kpi-loss").textContent = last ? `${Number(last.ce).toFixed(4)} / ${lastEma.toFixed(4)}` : "—";
    const tps = last?.lab_tok_s ?? m.done?.avg_tok_s;
    $("kpi-tps").textContent = tps ? `${fmtInt(tps)} tok/s` : "—";
    $("kpi-lr").textContent = last ? `${last.lr} / ${last.gn}` : "—";

    const lastEval = m.final?.eval || (evals.length ? evals[evals.length - 1] : null);
    if (lastEval && typeof lastEval.nll === "number") {
      const pplStr = typeof lastEval.ppl === "number" ? ` / ppl ${lastEval.ppl.toFixed(2)}` : "";
      $("kpi-eval").textContent = `${lastEval.nll.toFixed(4)}${pplStr}`;
    } else {
      $("kpi-eval").textContent = "—";
    }
  }

  // =========================================================================
  // Discovery & Form Population
  // =========================================================================
  async function loadDiscovery(silent = false) {
    try {
      const d = await apiGet("/api/discover");
      state.discover = d;

      // Populate base GGUF dropdowns
      const fillModelSel = (selId, inputId, defaultPath) => {
        const sel = $(selId);
        const cur = $(inputId).value.trim();
        sel.innerHTML = `<option value="">— Select discovered GGUF (${d.base_ggufs.length}) —</option>`;
        d.base_ggufs.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.path;
          opt.textContent = `${m.parent}/${m.name} (${m.size_gb} GB)`;
          sel.appendChild(opt);
        });
        if (!cur && defaultPath) {
          $(inputId).value = defaultPath;
          sel.value = defaultPath;
        } else if (cur) {
          sel.value = cur;
        }
      };

      fillModelSel("srv-model-select", "srv-model", d.defaults.base_gguf);
      fillModelSel("trn-gguf-select", "trn-gguf", d.defaults.base_gguf);
      fillModelSel("exp-base-select", "exp-base-gguf", d.defaults.base_gguf);

      if (!$("srv-binary").value.trim() && d.defaults.llama_server_bin) {
        $("srv-binary").value = d.defaults.llama_server_bin;
      }

      const binHint = $("srv-binary-hint");
      if (binHint) {
        if (d.defaults.llama_server_bin_exists) {
          const srcLabel = d.defaults.llama_server_bin_source === "env" ? "LLAMA_SERVER_BIN" : "PATH";
          binHint.textContent = `Auto-detected (${srcLabel}): ${d.defaults.llama_server_bin}`;
        } else if (d.defaults.llama_server_bin_source === "env") {
          binHint.textContent = `LLAMA_SERVER_BIN is set (${d.defaults.llama_server_bin}) but was not found or is not executable — verify the path.`;
        } else {
          binHint.textContent = "Not auto-detected in PATH — set LLAMA_SERVER_BIN or enter the path manually.";
        }
      }

      if (!state.vramBudgetTouched && !$("trn-vram-budget").value.trim() && d.defaults.vram_budget_gb) {
        $("trn-vram-budget").value = String(d.defaults.vram_budget_gb);
      }

      // Populate LoRA GGUF dropdown
      const loraSel = $("srv-lora");
      const prevLora = loraSel.value;
      loraSel.innerHTML = `<option value="">No LoRA</option>`;
      d.lora_ggufs.forEach((l) => {
        const opt = document.createElement("option");
        opt.value = l.path;
        opt.textContent = `${l.rel_path} (${l.size_mb} MiB)`;
        loraSel.appendChild(opt);
      });
      if (prevLora && [...loraSel.options].some((o) => o.value === prevLora)) {
        loraSel.value = prevLora;
      }

      // Populate datasets dropdowns
      const fillDataSel = (selId, inputId, defaultVal) => {
        const sel = $(selId);
        const cur = $(inputId).value.trim();
        sel.innerHTML = `<option value="">— Files in data/ (${d.datasets.length}) —</option>`;
        d.datasets.forEach((f) => {
          const opt = document.createElement("option");
          opt.value = f.path;
          opt.textContent = `${f.path} (${f.size_kb} KB)`;
          sel.appendChild(opt);
        });
        if (!cur && defaultVal) $(inputId).value = defaultVal;
        sel.value = $(inputId).value.trim();
      };
      fillDataSel("trn-train-select", "trn-train-txt", d.defaults.train_txt);
      fillDataSel("trn-eval-select", "trn-eval-txt", d.defaults.eval_txt);

      // Populate training history selector
      const histSel = $("trn-history-select");
      const prevHist = state.selectedHistoryRun;
      histSel.innerHTML = `<option value="__live__">Current Run (Live)</option>`;
      d.runs.filter((r) => r.has_log).forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r.name;
        opt.textContent = `runs/${r.name} (step ${r.last_step}, ${fmtInt(r.last_tok)} tok)`;
        histSel.appendChild(opt);
      });

      // If no live training has started yet and there is a completed run, auto-select latest run for instant chart preview
      const liveSteps = state.status?.training?.metrics?.steps || [];
      if (
        prevHist === "__live__" &&
        !state.status?.training?.running &&
        liveSteps.length === 0 &&
        d.runs.some((r) => r.has_log) &&
        !state.historyData
      ) {
        const firstRun = d.runs.find((r) => r.has_log);
        if (firstRun) {
          state.selectedHistoryRun = firstRun.name;
          histSel.value = firstRun.name;
          loadRunHistory(firstRun.name);
        }
      } else if ([...histSel.options].some((o) => o.value === prevHist)) {
        histSel.value = prevHist;
      }

      updateResumeHint();
      if (!silent) toast("Refreshed models, LoRA adapters, and datasets", "info", 2200);
    } catch (err) {
      if (!silent) toast(`Discovery error: ${err.message}`, "error");
    }
  }

  function updateResumeHint() {
    const name = $("trn-run-name").value.trim();
    const hint = $("trn-resume-hint");
    const run = (state.discover?.runs || []).find((r) => r.name === name);
    if (run && run.has_state) {
      hint.innerHTML = `<span style="color:#fbbf24">Note: <code>runs/${escHtml(name)}/state.pt</code> exists — <code>train.py</code> will resume from step ${run.last_step}.</span>`;
    } else if (name) {
      hint.textContent = `Output directory: runs/${name}`;
    } else {
      hint.textContent = "";
    }
  }

  async function loadRunHistory(runName) {
    if (runName === "__live__") {
      state.historyData = null;
      renderTrainingCharts();
      return;
    }
    try {
      const data = await apiGet(`/api/train/history?run=${encodeURIComponent(runName)}`);
      state.historyData = data;
      renderTrainingCharts();
      // If training is not currently active, also preview historical log lines in console
      if (!state.status?.training?.running && data.raw_lines?.length) {
        $("trn-console").textContent = data.raw_lines.join("\n");
      }
    } catch (err) {
      toast(`Failed to load run history for ${runName}: ${err.message}`, "error");
    }
  }

  // =========================================================================
  // Tab 1: Server & A/B Logic
  // =========================================================================
  function readServerConfig() {
    return {
      binary: $("srv-binary").value.trim(),
      model_path: $("srv-model").value.trim(),
      lora_path: $("srv-lora").value.trim(),
      lora_scale: parseFloat($("srv-lora-scale").value),
      override_kv_qwen35: $("srv-override-kv").checked,
      ctx_size: parseInt($("srv-ctx").value, 10) || 8192,
      ngl: parseInt($("srv-ngl").value, 10),
      port: parseInt($("srv-port").value, 10) || 8080,
      ot_flags: $("srv-ot").value.trim(),
      extra_args: $("srv-extra").value.trim(),
    };
  }

  function hydrateServerForm(cfg) {
    if (!cfg || !cfg.model_path) return;
    if (cfg.binary) $("srv-binary").value = cfg.binary;
    if (cfg.model_path) {
      $("srv-model").value = cfg.model_path;
      $("srv-model-select").value = cfg.model_path;
    }
    if (cfg.lora_path !== undefined) $("srv-lora").value = cfg.lora_path;
    if (cfg.lora_scale !== undefined) {
      $("srv-lora-scale").value = String(cfg.lora_scale);
      $("srv-lora-scale-num").value = String(cfg.lora_scale);
    }
    if (cfg.override_kv_qwen35 !== undefined) $("srv-override-kv").checked = Boolean(cfg.override_kv_qwen35);
    if (cfg.ctx_size) $("srv-ctx").value = String(cfg.ctx_size);
    if (cfg.ngl !== undefined) $("srv-ngl").value = String(cfg.ngl);
    if (cfg.port) $("srv-port").value = String(cfg.port);
    if (cfg.ot_flags !== undefined) $("srv-ot").value = cfg.ot_flags;
    if (cfg.extra_args !== undefined) $("srv-extra").value = cfg.extra_args;
  }

  function renderABColumn(slot, res) {
    const s = slot.toLowerCase();
    const metaEl = $(`ab-meta-${s}`);
    const statsEl = $(`ab-stats-${s}`);
    const outEl = $(`ab-output-${s}`);
    const reasonWrap = $(`ab-reason-wrap-${s}`);
    const reasonEl = $(`ab-reason-${s}`);

    if (!res) {
      metaEl.textContent = "No data";
      statsEl.textContent = "—";
      outEl.innerHTML = `<span class="muted">Output will appear here.</span>`;
      reasonWrap.classList.add("hidden");
      return;
    }

    metaEl.textContent = `${res.lora_label || "—"} • seed=${res.seed ?? "rnd"} • ${res.timestamp || ""}`;
    statsEl.textContent = `${res.completion_tokens ?? 0} tok | ${res.tok_s ?? 0} tok/s | ${res.elapsed_s ?? 0}s | prompt=${res.prompt_tokens ?? 0} | stop=${res.finish_reason || "—"}`;
    outEl.textContent = res.content || "(empty response)";

    if (res.reasoning_content) {
      reasonEl.textContent = res.reasoning_content;
      reasonWrap.classList.remove("hidden");
    } else {
      reasonWrap.classList.add("hidden");
    }
  }

  function setABResult(slot, res) {
    if (slot === "A") {
      state.abA = res;
      saveJSON("strata_ab_a", res);
      renderABColumn("A", res);
    } else {
      state.abB = res;
      saveJSON("strata_ab_b", res);
      renderABColumn("B", res);
    }
  }

  function buildChatPayload() {
    return {
      system_prompt: $("ab-system").value,
      prompt: $("ab-prompt").value,
      seed: $("ab-seed").value === "" ? null : parseInt($("ab-seed").value, 10),
      temperature: parseFloat($("ab-temp").value),
      top_p: parseFloat($("ab-top-p").value),
      max_tokens: parseInt($("ab-max-tokens").value, 10) || 512,
      port: parseInt($("srv-port").value, 10) || 8080,
    };
  }

  async function sendChat(targetMode) {
    if (state.chatBusy) return;
    const payload = buildChatPayload();
    if (!payload.prompt.trim()) {
      toast("Please enter a prompt", "warn");
      return;
    }

    state.chatBusy = true;
    const statusBar = $("ab-status-bar");
    const t0 = Date.now();
    statusBar.classList.remove("hidden");
    statusBar.textContent = "Generating response via llama-server...";
    const timer = setInterval(() => {
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      statusBar.textContent = `Generating response via llama-server... (${sec}s)`;
    }, 250);

    updateActionButtons();
    try {
      const res = await apiPost("/api/chat", payload);
      if (targetMode === "shift") {
        if (state.abB) setABResult("A", state.abB);
        setABResult("B", res);
      } else if (targetMode === "A") {
        setABResult("A", res);
      } else {
        setABResult("B", res);
      }
      statusBar.classList.add("hidden");
    } catch (err) {
      statusBar.classList.add("hidden");
      toast(err.message, "error", 6000);
    } finally {
      clearInterval(timer);
      state.chatBusy = false;
      updateActionButtons();
    }
  }

  // =========================================================================
  // Tab 2: Training Logic
  // =========================================================================
  function readTrainConfig() {
    const targets = [];
    if ($("trn-tgt-attn").checked) targets.push("attn");
    if ($("trn-tgt-shared").checked) targets.push("shared");
    const vramRaw = $("trn-vram-budget").value.trim();
    const vramVal = vramRaw === "" ? null : parseFloat(vramRaw);
    return {
      model: $("trn-model").value,
      arm: $("trn-model").value === "qwen4" ? "lora" : $("trn-arm").value,
      run_name: $("trn-run-name").value.trim(),
      gguf: $("trn-gguf").value.trim(),
      tokenizer: $("trn-tokenizer").value.trim(),
      train_txt: $("trn-train-txt").value.trim(),
      eval_txt: $("trn-eval-txt").value.trim(),
      lr: parseFloat($("trn-lr").value),
      epochs: parseFloat($("trn-epochs").value || "0"),
      budget: parseFloat($("trn-budget").value || "2000000"),
      warm: parseFloat($("trn-warm").value || "0.05"),
      pack_len: parseInt($("trn-pack-len").value, 10) || 2048,
      accum: parseInt($("trn-accum").value, 10) || 2,
      lora_rank: parseInt($("trn-lora-rank").value, 10) || 16,
      lora_alpha: parseFloat($("trn-lora-alpha").value || "32"),
      lora_targets: targets.join(",") || "attn,shared",
      vram_budget: Number.isFinite(vramVal) ? vramVal : null,
      moe_kernel: $("trn-moe-kernel").value,
      loss_kernel: $("trn-loss-kernel").value,
      ckpt_every: parseInt($("trn-ckpt-every").value, 10) || 50,
      max_steps: parseInt($("trn-max-steps").value, 10) || 0,
      eval_at: $("trn-eval-at").value.trim(),
      init_seed: parseInt($("trn-init-seed").value, 10) || 1,
      data_seed: parseInt($("trn-data-seed").value, 10) || 1,
      ce_w: parseFloat($("trn-ce-w").value || "1.0"),
      kd_w: parseFloat($("trn-kd-w").value || "1.0"),
      deterministic: $("trn-deterministic").checked,
      rank: parseInt($("trn-rank").value, 10) || 64,
      ctl_rank: parseInt($("trn-ctl-rank").value, 10) || 128,
      router_rank: parseInt($("trn-router-rank").value, 10) || 0,
      site_kind: $("trn-site-kind").value,
      down_lr_mult: parseFloat($("trn-down-lr-mult").value || "4.0"),
      q_lr_mult: parseFloat($("trn-q-lr-mult").value || "1.0"),
      caches: $("trn-caches").value.trim() || "train.pt",
      experts: $("trn-experts").value.trim(),
    };
  }

  function hydrateTrainForm(cfg) {
    if (!cfg || !cfg.run_name) return;
    if (cfg.model) $("trn-model").value = cfg.model;
    toggleModelFields();
    if (cfg.run_name) $("trn-run-name").value = cfg.run_name;
    if (cfg.gguf) {
      $("trn-gguf").value = cfg.gguf;
      $("trn-gguf-select").value = cfg.gguf;
    }
    if (cfg.train_txt !== undefined) $("trn-train-txt").value = cfg.train_txt;
    if (cfg.eval_txt !== undefined) $("trn-eval-txt").value = cfg.eval_txt;
    if (cfg.tokenizer !== undefined) $("trn-tokenizer").value = cfg.tokenizer;
    if (cfg.lr !== undefined) $("trn-lr").value = String(cfg.lr);
    if (cfg.epochs !== undefined) $("trn-epochs").value = String(cfg.epochs);
    if (cfg.budget !== undefined) $("trn-budget").value = String(cfg.budget);
    if (cfg.warm !== undefined) $("trn-warm").value = String(cfg.warm);
    if (cfg.pack_len !== undefined) $("trn-pack-len").value = String(cfg.pack_len);
    if (cfg.accum !== undefined) $("trn-accum").value = String(cfg.accum);
    if (cfg.lora_rank !== undefined) $("trn-lora-rank").value = String(cfg.lora_rank);
    if (cfg.lora_alpha !== undefined) $("trn-lora-alpha").value = String(cfg.lora_alpha);
    if (cfg.lora_targets) {
      const parts = String(cfg.lora_targets).split(",").map((s) => s.trim());
      $("trn-tgt-attn").checked = parts.includes("attn");
      $("trn-tgt-shared").checked = parts.includes("shared");
    }
    if (cfg.vram_budget !== undefined && cfg.vram_budget !== null) {
      $("trn-vram-budget").value = String(cfg.vram_budget);
      state.vramBudgetTouched = true;
    }
    if (cfg.moe_kernel) $("trn-moe-kernel").value = cfg.moe_kernel;
    if (cfg.loss_kernel) $("trn-loss-kernel").value = cfg.loss_kernel;
    if (cfg.ckpt_every !== undefined) $("trn-ckpt-every").value = String(cfg.ckpt_every);
    if (cfg.max_steps !== undefined) $("trn-max-steps").value = String(cfg.max_steps);
    if (cfg.eval_at !== undefined) $("trn-eval-at").value = String(cfg.eval_at);
    if (cfg.deterministic !== undefined) $("trn-deterministic").checked = Boolean(cfg.deterministic);
    updateResumeHint();
  }

  function toggleModelFields() {
    const isQwen4 = $("trn-model").value === "qwen4";
    document.querySelectorAll(".qwen4-only").forEach((el) => el.classList.toggle("hidden", !isQwen4));
    document.querySelectorAll(".ling-only").forEach((el) => el.classList.toggle("hidden", isQwen4));
  }

  // =========================================================================
  // Tab 3: Checkpoints & Export Logic
  // =========================================================================
  async function loadCheckpoints(silent = false) {
    try {
      const data = await apiGet("/api/checkpoints");
      state.checkpoints = data.checkpoints || [];
      renderCheckpointsTable();
      if (!silent) toast(`Found checkpoints: ${state.checkpoints.length}`, "info", 2000);
    } catch (err) {
      if (!silent) toast(`Checkpoint scan error: ${err.message}`, "error");
    }
  }

  function resolveExportPayload(ckpt) {
    const useHint = $("exp-use-run-hint").checked;
    const baseGguf = (useHint && ckpt.base_gguf_hint) ? ckpt.base_gguf_hint : $("exp-base-gguf").value.trim();
    const outtype = $("exp-outtype").value;
    const alphaRaw = $("exp-alpha").value.trim();
    const verify = $("exp-verify").checked;
    return {
      adapter: ckpt.path,
      base_gguf: baseGguf,
      out: ckpt.suggested_out,
      outtype,
      alpha: alphaRaw === "" ? null : parseFloat(alphaRaw),
      no_verify: !verify,
    };
  }

  function renderCheckpointsTable() {
    const tbody = $("ckpt-tbody");
    $("ckpt-count-label").textContent = `${state.checkpoints.length} ${state.checkpoints.length === 1 ? "file" : "files"}`;
    if (!state.checkpoints.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted center">No <code>.safetensors</code> files found in <code>runs/</code>.</td></tr>`;
      return;
    }

    const expRunning = Boolean(state.status?.export?.running);
    tbody.innerHTML = "";
    state.checkpoints.forEach((ck, idx) => {
      const tr = document.createElement("tr");
      const metaParts = [];
      if (ck.lora_rank) metaParts.push(`r=${ck.lora_rank}`);
      if (ck.lora_alpha) metaParts.push(`α=${ck.lora_alpha}`);
      if (ck.lora_targets) metaParts.push(ck.lora_targets);
      const ggufNote = ck.sibling_ggufs.length
        ? `<div class="small muted mt-4">GGUF in folder: <code>${escHtml(ck.sibling_ggufs.join(", "))}</code></div>`
        : "";

      tr.innerHTML = `
        <td>
          <div class="strong mono">${escHtml(ck.run_name || "runs")}/${escHtml(ck.name)}</div>
          <div class="small muted mono">${escHtml(ck.rel_path)}</div>
          ${ggufNote}
        </td>
        <td class="mono">
          <div>step ${ck.step !== null ? ck.step : "—"}</div>
          <div class="small muted">${ck.tok !== null ? fmtInt(ck.tok) + " tok" : ""}</div>
        </td>
        <td class="mono small">${escHtml(metaParts.join(" • ") || ck.model || "—")}</td>
        <td class="mono">${ck.size_mb.toFixed(2)} MiB</td>
        <td class="mono small">${escHtml(ck.mtime)}</td>
        <td>
          <div class="btn-row wrap">
            <button type="button" class="btn btn-sm btn-primary" data-exp-idx="${idx}" ${expRunning ? "disabled" : ""}>Export to GGUF</button>
            <button type="button" class="btn btn-sm btn-secondary" data-cli-idx="${idx}">Copy Export CLI</button>
            <button type="button" class="btn btn-sm btn-secondary" data-cmp-idx="${idx}" title="Copy compare_lora.py command">CLI compare</button>
          </div>
        </td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll("[data-exp-idx]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ck = state.checkpoints[Number(btn.dataset.expIdx)];
        const payload = resolveExportPayload(ck);
        if (!payload.base_gguf) {
          toast("Please specify a base GGUF (--base-gguf) at the top of this tab", "warn");
          return;
        }
        try {
          await apiPost("/api/export/start", payload);
          toast(`Export started → ${payload.out}`, "info");
          pollStatus();
        } catch (err) {
          toast(err.message, "error", 6000);
        }
      });
    });

    tbody.querySelectorAll("[data-cli-idx]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ck = state.checkpoints[Number(btn.dataset.cliIdx)];
        const payload = resolveExportPayload(ck);
        try {
          const res = await apiPost("/api/export/cli", payload);
          await copyText(res.export_cli, "Copied export_lora_gguf.py CLI command");
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });

    tbody.querySelectorAll("[data-cmp-idx]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ck = state.checkpoints[Number(btn.dataset.cmpIdx)];
        const payload = resolveExportPayload(ck);
        payload.compare_scale = parseFloat($("srv-lora-scale").value) || 1.0;
        try {
          const res = await apiPost("/api/export/cli", payload);
          await copyText(res.compare_cli, "Copied compare_lora.py CLI command");
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  // =========================================================================
  // Live Status Polling & UI Synchronization
  // =========================================================================
  function applyGpuTelemetry(gpu) {
    if (!gpu) return;
    const fillClass = gpu.pct >= 88 ? "vram-fill crit" : (gpu.pct >= 65 ? "vram-fill warn" : "vram-fill");
    const widthPct = `${Math.min(100, Math.max(0, gpu.pct || 0))}%`;

    $("hdr-vram-fill").className = fillClass;
    $("hdr-vram-fill").style.width = widthPct;
    $("gpu-vram-fill-lg").className = fillClass;
    $("gpu-vram-fill-lg").style.width = widthPct;

    const guardTotalEls = document.querySelectorAll(".vram-guard-total");

    if (gpu.ok) {
      const txt = `${gpu.used_gb.toFixed(1)} / ${gpu.total_gb.toFixed(1)} GB`;
      const hasTemp = gpu.temp_c !== null && gpu.temp_c !== undefined;
      const tempTxt = hasTemp ? `${gpu.temp_c} °C` : "— °C";
      $("hdr-vram-text").textContent = txt;
      $("hdr-temp-text").textContent = tempTxt;
      $("gpu-vram-big").textContent = `${txt} (${gpu.pct.toFixed(1)}%)`;
      $("gpu-temp-big").textContent = tempTxt;
      $("gpu-temp-big").style.color = hasTemp && gpu.temp_c >= 80 ? "#ef4444" : (hasTemp && gpu.temp_c >= 70 ? "#f59e0b" : "#38bdf8");
      $("gpu-panel-status").textContent = "nvidia-smi • 1.5s cache";

      const gpuName = gpu.name ? String(gpu.name).trim() : "";
      $("hdr-brand-vram").textContent = `${gpuName ? gpuName + " • " : ""}${gpu.total_gb.toFixed(1)} GB VRAM Guard`;
      $("gpu-panel-title").textContent = gpuName ? `GPU Telemetry — ${gpuName}` : "GPU Telemetry (nvidia-smi)";
      const totalVramLabel = `${gpu.total_gb.toFixed(1)} GB VRAM`;
      guardTotalEls.forEach((el) => { el.textContent = totalVramLabel; });

      if (gpu.total_gb > 0) {
        const vramInput = $("trn-vram-budget");
        const maxBudget = Math.max(1, Math.floor(gpu.total_gb * 2) / 2);
        vramInput.max = maxBudget.toFixed(1);
        if (!state.vramBudgetTouched && !vramInput.value.trim()) {
          const recommended = Math.max(1, Math.floor(gpu.total_gb * 0.8 * 2) / 2);
          vramInput.value = recommended.toFixed(1);
        }
      }
    } else {
      $("hdr-vram-text").textContent = "GPU N/A";
      $("hdr-temp-text").textContent = "— °C";
      $("gpu-vram-big").textContent = "nvidia-smi unavailable";
      $("gpu-temp-big").textContent = "— °C";
      $("gpu-panel-status").textContent = gpu.error || "no data";
      $("hdr-brand-vram").textContent = "VRAM Guard";
      $("gpu-panel-title").textContent = "GPU Telemetry (nvidia-smi)";
      guardTotalEls.forEach((el) => { el.textContent = "VRAM"; });
    }
  }

  function updateActionButtons() {
    const s = state.status;
    const srvRunning = Boolean(s?.server?.running);
    const srvReady = Boolean(s?.server?.health_ok);
    const trnRunning = Boolean(s?.training?.running);
    const abRunning = Boolean(s?.ab_job?.running);

    // OOM Guard banners
    $("oom-banner-inference").classList.toggle("hidden", !trnRunning);
    $("oom-train-pid").textContent = trnRunning ? `PID ${s.training.pid}` : "";

    $("oom-banner-training").classList.toggle("hidden", !(srvRunning || abRunning));
    $("oom-srv-pid").textContent = srvRunning ? `PID ${s.server.pid}` : "Auto A/B";

    // Server buttons
    $("btn-srv-start").disabled = srvRunning || trnRunning || abRunning;
    $("btn-srv-stop").disabled = !srvRunning;
    $("btn-srv-restart").disabled = trnRunning || abRunning;

    // Chat & A/B buttons
    const canChat = srvRunning && srvReady && !state.chatBusy && !abRunning;
    $("btn-chat-send").disabled = !canChat;
    $("btn-chat-to-a").disabled = !canChat;
    $("btn-chat-to-b").disabled = !canChat;
    $("btn-auto-ab").disabled = trnRunning || abRunning || state.chatBusy;
    $("btn-auto-ab-cancel").classList.toggle("hidden", !abRunning);

    // Training buttons
    $("btn-trn-start").disabled = trnRunning || srvRunning || abRunning;
    $("btn-trn-stop").disabled = !trnRunning;
  }

  function applyStatus(s) {
    state.status = s;
    applyGpuTelemetry(s.gpu);

    // --- Header pills & Tab 1 server status ---
    const srv = s.server;
    const dotSrv = $("dot-server");
    const srvBadge = $("srv-status-badge");
    if (srv.running && srv.health_ok) {
      dotSrv.className = "dot dot-ready";
      $("pill-server-text").textContent = `llama-server: ready (:${srv.port}, PID ${srv.pid})`;
      srvBadge.className = "badge badge-success";
      srvBadge.textContent = `Ready :${srv.port}`;
    } else if (srv.running) {
      dotSrv.className = "dot dot-starting";
      $("pill-server-text").textContent = `llama-server: loading... (PID ${srv.pid})`;
      srvBadge.className = "badge badge-warning";
      srvBadge.textContent = "Loading model...";
    } else if (srv.status === "error") {
      dotSrv.className = "dot dot-error";
      $("pill-server-text").textContent = "llama-server: error";
      srvBadge.className = "badge badge-danger";
      srvBadge.textContent = "Error";
    } else {
      dotSrv.className = "dot dot-idle";
      $("pill-server-text").textContent = "llama-server: stopped";
      srvBadge.className = "badge badge-neutral";
      srvBadge.textContent = "Stopped";
    }
    $("srv-pid-label").textContent = srv.pid ? `PID ${srv.pid}` : "";
    $("srv-uptime-label").textContent = srv.running ? `• uptime ${fmtDuration(srv.uptime_s)}` : "";

    const srvErrBox = $("srv-error-box");
    if (srv.last_error && !srv.running) {
      srvErrBox.textContent = srv.last_error;
      srvErrBox.classList.remove("hidden");
    } else {
      srvErrBox.classList.add("hidden");
    }

    if (srv.logs && srv.logs.length) {
      const box = $("srv-console");
      const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 36;
      box.textContent = srv.logs.join("\n");
      if (atBottom) box.scrollTop = box.scrollHeight;
    }

    if (!state.hydratedServerCfg && srv.config && srv.config.model_path) {
      hydrateServerForm(srv.config);
      state.hydratedServerCfg = true;
    }

    // --- Auto A/B status ---
    const ab = s.ab_job;
    const abBar = $("ab-status-bar");
    if (ab && ab.running) {
      abBar.className = "alert alert-info mt-12";
      abBar.textContent = ab.phase || "Running sequential A/B test...";
      if (ab.result_a) setABResult("A", ab.result_a);
    } else if (ab && ab.updated_at && ab.updated_at > state.lastAbDoneTs && !state.chatBusy) {
      state.lastAbDoneTs = ab.updated_at;
      if (ab.result_a) setABResult("A", ab.result_a);
      if (ab.result_b) setABResult("B", ab.result_b);
      if (ab.error) {
        abBar.className = "alert alert-danger mt-12";
        abBar.textContent = `Auto A/B: ${ab.error}`;
      } else if (ab.phase) {
        abBar.className = "alert alert-info mt-12";
        abBar.textContent = ab.phase;
        setTimeout(() => {
          if (!state.status?.ab_job?.running && !state.chatBusy) abBar.classList.add("hidden");
        }, 5000);
      }
    }

    // --- Header pill & Tab 2 training status ---
    const trn = s.training;
    const dotTrn = $("dot-train");
    const trnBadge = $("trn-status-badge");
    const liveSteps = trn.metrics?.steps || [];
    const lastStep = liveSteps.length ? liveSteps[liveSteps.length - 1].step : 0;

    if (trn.running) {
      dotTrn.className = "dot dot-running";
      $("pill-train-text").textContent = `train.py: ${trn.run_name || "run"} (step ${lastStep}, PID ${trn.pid})`;
      trnBadge.className = "badge badge-info";
      trnBadge.textContent = trn.status === "stopping" ? "Stopping (SIGINT)..." : `Training (step ${lastStep})`;
      if (state.selectedHistoryRun !== "__live__") {
        state.selectedHistoryRun = "__live__";
        $("trn-history-select").value = "__live__";
      }
    } else if (trn.status === "done") {
      dotTrn.className = "dot dot-ready";
      $("pill-train-text").textContent = `train.py: done (${trn.run_name})`;
      trnBadge.className = "badge badge-success";
      trnBadge.textContent = "Completed";
    } else if (trn.status === "stopped") {
      dotTrn.className = "dot dot-idle";
      $("pill-train-text").textContent = "train.py: stopped";
      trnBadge.className = "badge badge-warning";
      trnBadge.textContent = "Stopped";
    } else if (trn.status === "error") {
      dotTrn.className = "dot dot-error";
      $("pill-train-text").textContent = "train.py: error";
      trnBadge.className = "badge badge-danger";
      trnBadge.textContent = "Error";
    } else {
      dotTrn.className = "dot dot-idle";
      $("pill-train-text").textContent = "train.py: idle";
      trnBadge.className = "badge badge-neutral";
      trnBadge.textContent = "Idle";
    }

    $("trn-pid-label").textContent = trn.pid
      ? `PID ${trn.pid} • ${fmtDuration(trn.uptime_s)}`
      : (trn.run_name ? `run: ${trn.run_name}` : "");

    const trnErrBox = $("trn-error-box");
    if (trn.last_error && !trn.running) {
      trnErrBox.textContent = trn.last_error;
      trnErrBox.classList.remove("hidden");
    } else {
      trnErrBox.classList.add("hidden");
    }

    if (trn.logs && trn.logs.length && (trn.running || state.selectedHistoryRun === "__live__")) {
      const box = $("trn-console");
      box.textContent = trn.logs.join("\n");
      if ($("trn-autoscroll").checked) {
        box.scrollTop = box.scrollHeight;
      }
    }

    if (!state.hydratedTrainCfg && trn.config && trn.config.run_name) {
      hydrateTrainForm(trn.config);
      state.hydratedTrainCfg = true;
    }

    if (state.selectedHistoryRun === "__live__") {
      renderTrainingCharts();
    }

    // --- Tab 3 export status & delta_err ---
    const exp = s.export;
    const expBadge = $("exp-status-badge");
    const deltaBadge = $("exp-delta-badge");
    if (exp.running) {
      expBadge.className = "badge badge-info";
      expBadge.textContent = `Exporting... (PID ${exp.pid})`;
    } else if (exp.status === "done") {
      expBadge.className = "badge badge-success";
      expBadge.textContent = exp.output_size_mb ? `Done (${exp.output_size_mb.toFixed(2)} MiB)` : "Done";
    } else if (exp.status === "error") {
      expBadge.className = "badge badge-danger";
      expBadge.textContent = "Export Failed";
    } else {
      expBadge.className = "badge badge-neutral";
      expBadge.textContent = "Idle";
    }

    if (exp.out_path) {
      $("exp-target-info").textContent = `${exp.adapter}  →  ${exp.out_path}`;
    }

    const expErrBox = $("exp-error-box");
    if (exp.last_error && !exp.running) {
      expErrBox.textContent = exp.last_error;
      expErrBox.classList.remove("hidden");
    } else {
      expErrBox.classList.add("hidden");
    }

    if (exp.delta_errors && exp.delta_errors.length) {
      $("exp-delta-wrap").classList.remove("hidden");
      const tbody = $("exp-delta-tbody");
      tbody.innerHTML = exp.delta_errors
        .map(
          (row) => `
          <tr>
            <td class="mono">${escHtml(row.tensor)}</td>
            <td class="mono">${row.gguf_rank}</td>
            <td class="mono">${escHtml(row.delta_err_str)}</td>
            <td class="mono">${escHtml(row.full_mm_err_str || "—")}</td>
            <td><span class="badge badge-success">OK</span></td>
          </tr>`
        )
        .join("");

      deltaBadge.classList.remove("hidden");
      deltaBadge.className = "badge badge-success";
      deltaBadge.textContent = `max delta_err = ${exp.max_delta_err.toExponential(2)}`;
    } else {
      $("exp-delta-wrap").classList.add("hidden");
      deltaBadge.classList.add("hidden");
    }

    if (exp.logs && exp.logs.length) {
      const box = $("exp-console");
      box.textContent = exp.logs.join("\n");
      box.scrollTop = box.scrollHeight;
    }

    // Refresh LoRA dropdown & checkpoints table automatically when export completes
    if (state.lastExportStatus === "running" && exp.status !== "running") {
      loadDiscovery(true);
      loadCheckpoints(true);
      if (exp.status === "done") {
        toast("GGUF export finished! Adapter added to the LoRA dropdown on Tab 1.", "success", 5000);
      }
    }
    state.lastExportStatus = exp.status;

    updateActionButtons();
  }

  async function pollStatus() {
    try {
      const s = await apiGet("/api/status");
      applyStatus(s);
    } catch {
      // transient disconnect while backend restarts
    }
  }

  // =========================================================================
  // Event Wiring & Init
  // =========================================================================
  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${tab}`);
        });
        localStorage.setItem("strata_active_tab", tab);
        if (tab === "training") {
          setTimeout(renderTrainingCharts, 20);
        } else if (tab === "checkpoints") {
          loadCheckpoints(true);
        }
      });
    });

    // Restore active tab
    const savedTab = localStorage.getItem("strata_active_tab");
    if (savedTab) {
      const tbtn = document.querySelector(`.tab-btn[data-tab="${savedTab}"]`);
      if (tbtn) tbtn.click();
    }

    // Dropdown -> text input syncs
    const syncSelectToInput = (selId, inputId) => {
      $(selId).addEventListener("change", () => {
        if ($(selId).value) $(inputId).value = $(selId).value;
      });
    };
    syncSelectToInput("srv-model-select", "srv-model");
    syncSelectToInput("trn-gguf-select", "trn-gguf");
    syncSelectToInput("trn-train-select", "trn-train-txt");
    syncSelectToInput("trn-eval-select", "trn-eval-txt");
    syncSelectToInput("exp-base-select", "exp-base-gguf");

    // LoRA scale slider <-> number sync
    $("srv-lora-scale").addEventListener("input", () => {
      $("srv-lora-scale-num").value = $("srv-lora-scale").value;
    });
    $("srv-lora-scale-num").addEventListener("input", () => {
      const v = Math.max(0, Math.min(2, parseFloat($("srv-lora-scale-num").value) || 0));
      $("srv-lora-scale").value = String(v);
    });

    // Track manual edits to VRAM budget
    $("trn-vram-budget").addEventListener("input", () => {
      state.vramBudgetTouched = true;
    });

    // Rescan buttons
    $("btn-rescan-models").addEventListener("click", () => loadDiscovery(false));
    $("btn-rescan-lora").addEventListener("click", () => loadDiscovery(false));

    // Server buttons
    $("btn-srv-start").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/server/start", readServerConfig());
        toast(`llama-server started (PID ${res.pid}, port ${res.port})`, "success");
        pollStatus();
      } catch (err) {
        toast(err.message, "error", 6000);
      }
    });

    $("btn-srv-stop").addEventListener("click", async () => {
      try {
        await apiPost("/api/server/stop");
        toast("llama-server stopped", "info");
        pollStatus();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btn-srv-restart").addEventListener("click", async () => {
      try {
        toast("Restarting llama-server with updated settings...", "info", 2800);
        const res = await apiPost("/api/server/restart", readServerConfig());
        toast(`llama-server restarted (PID ${res.pid})`, "success");
        pollStatus();
      } catch (err) {
        toast(err.message, "error", 6000);
      }
    });

    $("btn-srv-script").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/server/generate-script", readServerConfig());
        toast(`Saved script ${res.rel_path}`, "success");
        openScriptModal("Generated run_server.sh", res.path, res.script);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Playground & A/B buttons
    $("btn-random-seed").addEventListener("click", () => {
      $("ab-seed").value = String(Math.floor(Math.random() * 1_000_000));
    });

    $("btn-chat-send").addEventListener("click", () => sendChat("shift"));
    $("btn-chat-to-a").addEventListener("click", () => sendChat("A"));
    $("btn-chat-to-b").addEventListener("click", () => sendChat("B"));

    $("ab-prompt").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        sendChat("shift");
      }
    });

    $("btn-auto-ab").addEventListener("click", async () => {
      const payload = {
        ...buildChatPayload(),
        server_config: readServerConfig(),
      };
      try {
        await apiPost("/api/ab/run", payload);
        toast("Started sequential A/B test (1 server): Base → LoRA", "info");
        pollStatus();
      } catch (err) {
        toast(err.message, "error", 6000);
      }
    });

    $("btn-auto-ab-cancel").addEventListener("click", async () => {
      try {
        await apiPost("/api/ab/cancel");
        toast("A/B cancellation requested", "warn");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btn-ab-swap").addEventListener("click", () => {
      const oldA = state.abA;
      setABResult("A", state.abB);
      setABResult("B", oldA);
    });

    $("btn-ab-clear").addEventListener("click", () => {
      setABResult("A", null);
      setABResult("B", null);
    });

    $("btn-copy-a").addEventListener("click", () => {
      if (state.abA?.content) copyText(state.abA.content, "Column A copied");
    });
    $("btn-copy-b").addEventListener("click", () => {
      if (state.abB?.content) copyText(state.abB.content, "Column B copied");
    });

    // Tab 2 Training controls
    $("trn-model").addEventListener("change", toggleModelFields);
    $("trn-run-name").addEventListener("input", updateResumeHint);

    $("btn-trn-start").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/train/start", readTrainConfig());
        state.selectedHistoryRun = "__live__";
        $("trn-history-select").value = "__live__";
        toast(`Training started: ${res.run_name} (PID ${res.pid})`, "success");
        pollStatus();
        setTimeout(() => loadDiscovery(true), 1200);
      } catch (err) {
        toast(err.message, "error", 6500);
      }
    });

    $("btn-trn-stop").addEventListener("click", async () => {
      try {
        await apiPost("/api/train/stop", { force: false });
        toast("Training stopped (SIGINT)", "warn");
        pollStatus();
        loadCheckpoints(true);
        loadDiscovery(true);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btn-trn-script").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/train/generate-script", readTrainConfig());
        toast(`Saved script ${res.rel_path}`, "success");
        openScriptModal("Generated train.sh", res.path, res.script);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("trn-history-select").addEventListener("change", () => {
      state.selectedHistoryRun = $("trn-history-select").value;
      loadRunHistory(state.selectedHistoryRun);
    });

    $("ema-alpha-slider").value = String(state.emaAlpha);
    $("ema-alpha-val").textContent = state.emaAlpha.toFixed(2);
    $("ema-alpha-slider").addEventListener("input", () => {
      state.emaAlpha = parseFloat($("ema-alpha-slider").value);
      $("ema-alpha-val").textContent = state.emaAlpha.toFixed(2);
      localStorage.setItem("strata_ema_alpha", String(state.emaAlpha));
      renderTrainingCharts();
    });

    // Tab 3
    $("btn-refresh-ckpts").addEventListener("click", () => loadCheckpoints(false));

    // Modal
    $("modal-close").addEventListener("click", closeScriptModal);
    $("modal-backdrop").addEventListener("click", closeScriptModal);
    $("modal-copy").addEventListener("click", () => copyText($("modal-code").textContent, "Script copied to clipboard"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeScriptModal();
    });

    // Canvas hover + resize
    bindChartHover("chart-loss", "lossHoverIdx");
    bindChartHover("chart-speed", "speedHoverIdx");
    const ro = new ResizeObserver(() => renderTrainingCharts());
    ro.observe($("chart-loss").parentElement);
    ro.observe($("chart-speed").parentElement);
  }

  async function init() {
    bindEvents();
    renderABColumn("A", state.abA);
    renderABColumn("B", state.abB);
    toggleModelFields();

    await pollStatus();
    await Promise.all([loadDiscovery(true), loadCheckpoints(true)]);
    renderTrainingCharts();

    setInterval(pollStatus, 1500);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
