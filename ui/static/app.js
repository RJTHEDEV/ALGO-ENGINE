/* Algo-Engine Read-Only Institutional Web Cockpit Client */
(() => {
  "use strict";

  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  const state = {
    snapshot: null,
    selectedSymbol: null,
    selectedTf: "1h",
    activeFilter: "all",
    searchQuery: "",
    sortCol: 1,
    sortType: "number",
    sortDir: "ascending",
    nextHourSec: 0,
    lastCandleFetchMs: 0,
    candlePayload: null,
    tvChart: null,
    tvCandleSeries: null,
    tvStSeries: null,
    tvEmaSeries: null,
    tvPriceLines: [],
    rowBySymbol: new Map(),
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtUsd(v, digits = 2) {
    const n = Number(v || 0);
    const sign = n < 0 ? "-" : "";
    return `${sign}$${Math.abs(n).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
  }

  function fmtSignedUsd(v, digits = 2) {
    const n = Number(v || 0);
    const sign = n >= 0 ? "+" : "-";
    return `${sign}$${Math.abs(n).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
  }

  function fmtPx(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    const n = Number(v);
    if (n === 0) return "0";
    if (Math.abs(n) >= 1000) return n.toFixed(2);
    if (Math.abs(n) >= 1) return n.toFixed(4);
    return n.toPrecision(4);
  }

  function setPillTone(el, tone) {
    el.className = `pill pill-${tone}`;
  }

  /* -----------------------------------------------------------------------
     1. Hero KPIs & System Header
     ----------------------------------------------------------------------- */
  function renderHeaderAndKpis(snap) {
    const sys = snap.system || {};
    const k = snap.kpis || {};

    const modeBadge = $("sys-mode-badge");
    modeBadge.textContent = sys.mode || "PAPER";
    setPillTone(modeBadge, sys.mode === "LIVE" ? "danger" : "live");

    const stBadge = $("sys-status-badge");
    const ageStr = sys.heartbeat_age_s >= 0 ? ` • ${sys.heartbeat_age_s}s` : "";
    $("sys-status-text").textContent = `${sys.status || "IDLE"}${ageStr}`;
    setPillTone(stBadge, sys.status === "OK" || sys.status === "STARTED" ? "ok" : "warn");

    state.nextHourSec = Number(sys.next_hour_seconds || 0);
    renderCountdown();

    $("sys-strategy").textContent = sys.strategy || "MultiPod v2";
    $("sys-universe").textContent = sys.hot_pairs > 0
      ? `${sys.total_pairs} (${sys.core_pairs}+${sys.hot_pairs}🔥)`
      : `${sys.total_pairs} Pairs`;
    $("sys-tg").textContent = sys.telegram_on ? "ON" : "OFF";
    $("sys-tg").className = `chip-val ${sys.telegram_on ? "text-cyan" : "text-muted"}`;
    $("sys-db-age").textContent = sys.db_last_write || "N/A";

    const banner = $("alert-banner");
    const alerts = snap.alerts || [];
    if (alerts.length > 0) {
      banner.textContent = alerts.join("   |   ");
      banner.hidden = false;
    } else {
      banner.hidden = true;
    }

    // Card 1: Equity & Goal
    $("kpi-equity").textContent = fmtUsd(k.equity, 2);
    const chg24 = Number(k.equity_change_24h_pct || 0);
    const eqPill = $("kpi-eq-24h");
    eqPill.textContent = `${chg24 >= 0 ? "+" : ""}${chg24.toFixed(2)}% / 24h`;
    setPillTone(eqPill, chg24 >= 0 ? "ok" : "danger");

    const uplEl = $("kpi-upl");
    uplEl.textContent = fmtSignedUsd(k.open_upl, 2);
    uplEl.className = `sub-val mono ${Number(k.open_upl || 0) >= 0 ? "text-pos" : "text-neg"}`;

    $("kpi-goal-usd").textContent = `$${Number(k.goal_usd || 250).toFixed(0)}`;
    $("kpi-goal-pct").textContent = `${Number(k.goal_progress_pct || 0).toFixed(1)}%`;
    $("kpi-goal-fill").style.inlineSize = `${Math.min(100, Math.max(0, Number(k.goal_progress_pct || 0)))}%`;

    // Card 2: Risk Slots & Kill Switch
    $("kpi-slots").textContent = `${k.open_slots} / ${k.max_open_slots}`;
    const dirCap = k.max_dir_slots ? `/${k.max_dir_slots}` : "";
    $("kpi-dir-split").textContent = `${k.long_count}L / ${k.short_count}S${dirCap} • Pend ${k.pending_orders}`;
    $("kpi-leverage").textContent = `Lev ${Number(k.used_leverage || 0).toFixed(2)}x / ${Number(k.max_leverage || 3).toFixed(1)}x`;

    const rMode = $("kpi-risk-mode");
    rMode.textContent = `${k.risk_mode} (${Number(k.risk_scale_pct || 100).toFixed(0)}%)`;
    setPillTone(rMode, k.risk_mode === "PAUSED" ? "danger" : (k.risk_mode === "THROTTLED" ? "warn" : "ok"));

    const ksRatio = Math.min(100, (Number(k.daily_drawdown_pct || 0) / Math.max(0.1, Number(k.kill_switch_limit_pct || 10))) * 100);
    $("kpi-ks-label").textContent = `${Number(k.daily_drawdown_pct || 0).toFixed(1)}% / ${Number(k.kill_switch_limit_pct || 10).toFixed(0)}% (PeakDD ${Number(k.peak_drawdown_pct || 0).toFixed(1)}%)`;
    const ksFill = $("kpi-ks-fill");
    ksFill.style.inlineSize = `${ksRatio}%`;
    ksFill.className = `meter-fill ${ksRatio >= 75 ? "fill-danger" : (ksRatio >= 40 ? "fill-warn" : "fill-safe")}`;

    // Card 3: HMM Regime & BTC
    const regPill = $("kpi-regime-pill");
    regPill.textContent = k.regime || "WAITING";
    setPillTone(regPill, k.regime === "CASCADE" ? "danger" : (k.regime === "TREND" ? "info" : "warn"));

    $("kpi-btc-price").textContent = k.btc_price ? `BTC $${Number(k.btc_price).toLocaleString()}` : "BTC --";
    const bChg = Number(k.btc_change_24h_pct || 0);
    const bEl = $("kpi-btc-chg");
    bEl.textContent = k.btc_price ? `${bChg >= 0 ? "+" : ""}${bChg.toFixed(2)}%` : "--";
    bEl.className = `sub-val mono ${bChg >= 0 ? "text-pos" : "text-neg"}`;

    const pt = Number(k.p_trend_pct || 0);
    const pc = Number(k.p_chop_pct || 0);
    const px = Number(k.p_cascade_pct || 0);
    $("kpi-hmm-breakdown").textContent = `TREND ${pt.toFixed(0)}% • CHOP ${pc.toFixed(0)}% • CASC ${px.toFixed(0)}%`;
    $("kpi-cocked-count").textContent = `${sys.cocked_pairs || 0} Cocked`;
    const sumP = pt + pc + px;
    if (sumP > 0) {
      $("hmm-bar-trend").style.inlineSize = `${(pt / sumP) * 100}%`;
      $("hmm-bar-chop").style.inlineSize = `${(pc / sumP) * 100}%`;
      $("hmm-bar-casc").style.inlineSize = `${(px / sumP) * 100}%`;
    }

    // Card 4: L2 & Maker Execution
    const l2Badge = $("kpi-l2-badge");
    l2Badge.textContent = k.l2_stale > 0
      ? `${k.l2_live}/${k.l2_total} (${k.l2_stale} STALE)`
      : `${k.l2_live}/${k.l2_total} LIVE`;
    setPillTone(l2Badge, k.l2_stale > 0 ? "danger" : "ok");

    $("kpi-maker-pct").textContent = `${Number(k.maker_fill_pct || 0).toFixed(0)}%`;
    $("kpi-amends-pulls").textContent = `${k.amends} Amnd • ${k.pulls} Pull`;
    $("kpi-micro-obi").textContent = `OBI ${Number(k.avg_obi || 0) >= 0 ? "+" : ""}${Number(k.avg_obi || 0).toFixed(2)}`;
    $("kpi-micro-ofi").textContent = `OFI ${Number(k.avg_ofi || 0) >= 0 ? "+" : ""}${Number(k.avg_ofi || 0).toFixed(2)}`;
    $("kpi-micro-tox").textContent = `Tox ${Number(k.avg_toxicity || 0).toFixed(2)}`;
    $("kpi-micro-lat").textContent = `p50 ${Number(k.lat_p50_ms || 0).toFixed(1)}ms`;
  }

  function renderCountdown() {
    const s = Math.max(0, state.nextHourSec);
    const m = Math.floor(s / 60);
    const rem = s % 60;
    const el = $("sys-countdown");
    if (el) el.textContent = `${String(m).padStart(2, "0")}m ${String(rem).padStart(2, "0")}s`;
  }

  /* -----------------------------------------------------------------------
     2. Open Position R-Multiple Cards
     ----------------------------------------------------------------------- */
  function rToPercent(rVal) {
    // Map R in [-1.0, +7.0] -> [0%, 100%]
    return Math.min(100, Math.max(0, ((Number(rVal) + 1.0) / 8.0) * 100.0));
  }

  function renderPositions(positions) {
    $("positions-count-pill").textContent = String(positions.length);
    const wrap = $("positions-container");
    wrap.replaceChildren();

    if (!positions.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "No open positions — scanning 55-pair radar for top-conviction breakouts.";
      wrap.appendChild(empty);
      return;
    }

    for (const p of positions) {
      const card = document.createElement("article");
      card.className = `pos-card ${state.selectedSymbol === p.symbol ? "selected" : ""}`;
      card.addEventListener("click", () => selectSymbol(p.symbol));

      const isLong = p.side === "LONG";
      const curPct = rToPercent(p.current_r);
      const curColor = p.upl_usd >= 0 ? "var(--accent-emerald)" : "var(--accent-rose)";
      const liqBadge = p.is_liq_safe
        ? `<span class="pill pill-ok">Liq SAFE</span>`
        : `<span class="pill ${p.liq_dist_pct < 12 ? "pill-danger" : "pill-warn"}">Liq ${fmtPx(p.liq_price)} (${p.liq_dist_pct}%)</span>`;

      card.innerHTML = `
        <div class="pos-top">
          <div class="pos-ident">
            <span class="pos-sym mono">${esc(p.short_symbol)}</span>
            <span class="pill ${isLong ? "pill-ok" : "pill-danger"}">${esc(p.side)} ${esc(p.quantity)}</span>
            <span class="pill pill-neutral">${esc(p.owner_pod)}</span>
            ${p.be_locked ? '<span class="pill pill-info">BE LOCKED ✓</span>' : ""}
            ${p.tp1_done ? '<span class="pill pill-ok">TP1 ✓</span>' : ""}
            ${p.tp2_done ? '<span class="pill pill-ok">TP2 ✓</span>' : ""}
            ${p.is_hot ? '<span class="hot-badge">🔥 HOT</span>' : ""}
            ${liqBadge}
          </div>
          <div class="pos-pnl-box mono">
            <div class="pos-upl ${p.upl_usd >= 0 ? "text-pos" : "text-neg"}">
              ${fmtSignedUsd(p.upl_usd, 2)} (${p.upl_pct >= 0 ? "+" : ""}${p.upl_pct.toFixed(2)}%)
            </div>
          </div>
        </div>
        <div class="pos-meta-row mono">
          <span>Entry ${fmtPx(p.entry_price)} → Mark ${fmtPx(p.mark_price)}</span>
          <span>SL ${p.stop_loss ? fmtPx(p.stop_loss) : "NONE"}</span>
          <span>Size $${p.notional_usd.toFixed(2)} (${p.equity_share_pct.toFixed(0)}% Eq)</span>
          <span>Age ${p.age_label}</span>
        </div>
        <div class="r-track-wrap">
          <div class="r-track-bar">
            <span class="r-tick" style="inset-inline-start: 12.5%" title="0R Entry"></span>
            <span class="r-tick" style="inset-inline-start: 31.25%" title="+1.5R Breakeven"></span>
            <span class="r-tick" style="inset-inline-start: 62.5%" title="+4.0R Stage-1 TP"></span>
            <span class="r-cursor" style="inset-inline-start: ${curPct}%; background: ${curColor}; color: ${curColor}"></span>
          </div>
          <div class="r-track-labels mono">
            <span>-1R SL</span>
            <span>0R</span>
            <span>+1.5R BE</span>
            <span class="${p.current_r >= 0 ? "text-pos" : "text-neg"}">Now ${p.current_r >= 0 ? "+" : ""}${p.current_r.toFixed(2)}R</span>
            <span>+4R TP1</span>
            <span>+7R TP2</span>
          </div>
        </div>
      `;
      wrap.appendChild(card);
    }
  }

  /* -----------------------------------------------------------------------
     3. Responsive & Keyed Sortable 55-Pair Radar Table (Modern Web Guidance)
     ----------------------------------------------------------------------- */
  function formatStateBadge(row) {
    if (row.stale) return `<span class="pill pill-danger">FEED STALE</span>`;
    if (row.note === "CATALYST") return `<span class="pill pill-danger">🛡 CAT VETO</span>`;
    const st = row.scan_state;
    if (st === "IN_LONG") return `<span class="pill pill-ok">● IN LONG</span>`;
    if (st === "IN_SHORT") return `<span class="pill pill-danger">● IN SHORT</span>`;
    if (st === "READY_LONG") return `<span class="pill pill-ok">⚡ RDY LONG</span>`;
    if (st === "READY_SHORT") return `<span class="pill pill-danger">⚡ RDY SHRT</span>`;
    if (st === "WAIT_LONG") return `<span class="pill pill-info">WAIT 1h L</span>`;
    if (st === "WAIT_SHORT") return `<span class="pill pill-info">WAIT 1h S</span>`;
    if (row.is_hot && (st === "MID_TREND" || st === "-" || st === "CHOP")) {
      const chg = Number(row.chg_24h_pct || 0);
      const tone = row.hot_tag.includes("SURGE") ? "ok" : (row.hot_tag.includes("DUMP") ? "danger" : "warn");
      return `<span class="pill pill-${tone}">${esc(row.hot_tag)} ${chg >= 0 ? "+" : ""}${chg.toFixed(0)}%</span>`;
    }
    if (st === "CHOP") return `<span class="text-muted">CHOP(&lt;${row.adx_threshold.toFixed(0)})</span>`;
    if (st === "MID_TREND") return `<span class="text-muted">MID-TREND</span>`;
    return `<span class="text-muted">${esc(row.note || "-")}</span>`;
  }

  function formatFlowBar(val) {
    if (val === null || val === undefined) return `<span class="text-muted">-</span>`;
    const v = Math.max(-1, Math.min(1, Number(val)));
    const pct = Math.abs(v) * 50;
    const left = v >= 0 ? 50 : 50 - pct;
    const col = v > 0.15 ? "var(--accent-emerald)" : (v < -0.15 ? "var(--accent-rose)" : "var(--text-muted)");
    return `
      <span class="flow-cell mono">
        <span style="color:${col}">${v >= 0 ? "+" : ""}${v.toFixed(2)}</span>
        <span class="flow-track" aria-hidden="true">
          <span class="flow-fill" style="inset-inline-start:${left}%; inline-size:${pct}%; background:${col}"></span>
        </span>
      </span>
    `;
  }

  function updateWatchlistTable(rows) {
    const tbody = $("watchlist-tbody");
    const openCount = rows.filter((r) => r.scan_state === "IN_LONG" || r.scan_state === "IN_SHORT").length;
    const hotCount = rows.filter((r) => r.is_hot).length;
    const cockedCount = rows.filter((r) => ["READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"].includes(r.scan_state)).length;

    $("flt-cnt-all").textContent = String(rows.length);
    $("flt-cnt-hot").textContent = String(hotCount);
    $("flt-cnt-cocked").textContent = String(cockedCount);
    $("flt-cnt-open").textContent = String(openCount);

    const activeSymbols = new Set();
    for (const r of rows) {
      activeSymbols.add(r.symbol);
      let tr = state.rowBySymbol.get(r.symbol);
      if (!tr) {
        tr = document.createElement("tr");
        tr.dataset.symbol = r.symbol;
        const th = document.createElement("th");
        th.scope = "row";
        tr.appendChild(th);
        for (let i = 0; i < 7; i++) tr.appendChild(document.createElement("td"));
        tr.addEventListener("click", () => selectSymbol(r.symbol));
        state.rowBySymbol.set(r.symbol, tr);
        tbody.appendChild(tr);
      }

      tr.classList.toggle("selected", state.selectedSymbol === r.symbol);

      // Filter visibility
      const matchesSearch = !state.searchQuery || r.symbol.toLowerCase().includes(state.searchQuery);
      let matchesFilter = true;
      if (state.activeFilter === "hot") matchesFilter = r.is_hot;
      else if (state.activeFilter === "cocked") matchesFilter = ["READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"].includes(r.scan_state);
      else if (state.activeFilter === "open") matchesFilter = r.scan_state === "IN_LONG" || r.scan_state === "IN_SHORT";
      tr.hidden = !(matchesSearch && matchesFilter);

      const cells = tr.cells;
      // Col 0: Pair
      cells[0].dataset.value = r.short_symbol;
      cells[0].innerHTML = `<span class="mono">${esc(r.short_symbol)}</span>${r.is_hot ? '<span class="hot-badge">🔥</span>' : ""}`;

      // Col 1: State (composite priority score so ascending puts Open & RDY at top)
      const stateSortVal = r.priority * 100 + Math.min(99, r.flip_pct);
      cells[1].dataset.value = String(stateSortVal);
      cells[1].innerHTML = formatStateBadge(r);

      // Col 2: 4h ADX
      cells[2].dataset.value = String(r.htf_adx);
      const adxPass = r.htf_adx >= r.adx_threshold;
      const adxCol = !adxPass ? "text-muted" : (r.htf_trend === "BULL" ? "text-pos" : "text-neg");
      cells[2].innerHTML = `<span class="mono ${adxCol}">${r.htf_trend !== "-" ? r.htf_trend.slice(0, 4) : ""} ${r.htf_adx > 0 ? r.htf_adx.toFixed(0) : "-"}</span>`;

      // Col 3: Flip delta
      cells[3].dataset.value = String(r.flip_pct);
      cells[3].innerHTML = `<span class="mono ${r.flip_pct <= 1.5 ? "text-warn" : ""}">${r.flip_pct < 99 ? `${r.flip_pct.toFixed(2)}%` : "-"}</span>`;

      // Col 4: OBI
      cells[4].dataset.value = String(r.obi ?? -99);
      cells[4].innerHTML = formatFlowBar(r.obi);

      // Col 5: OFI
      cells[5].dataset.value = String(r.ofi ?? -99);
      cells[5].innerHTML = formatFlowBar(r.ofi);

      // Col 6: Toxicity
      cells[6].dataset.value = String(r.toxicity ?? -1);
      const tox = r.toxicity;
      const toxCol = tox === null ? "text-muted" : (tox >= 0.65 ? "text-neg" : (tox >= 0.45 ? "text-warn" : "text-muted"));
      cells[6].innerHTML = `<span class="mono ${toxCol}">${tox !== null ? tox.toFixed(2) : "-"}</span>`;

      // Col 7: Spread bps
      cells[7].dataset.value = String(r.spread_bps ?? 999);
      cells[7].innerHTML = `<span class="mono text-muted">${r.spread_bps !== null ? `${r.spread_bps.toFixed(1)}` : "-"}</span>`;
    }

    // Remove rows for evicted dynamic pairs
    for (const [sym, tr] of state.rowBySymbol.entries()) {
      if (!activeSymbols.has(sym)) {
        tr.remove();
        state.rowBySymbol.delete(sym);
      }
    }

    applyTableSort(false);
  }

  function applyTableSort(announce = true) {
    const tbody = $("watchlist-tbody");
    const rows = [...tbody.rows];
    const idx = state.sortCol;
    const type = state.sortType;
    const factor = state.sortDir === "ascending" ? 1 : -1;

    const keyed = rows.map((row) => ({
      row,
      val: row.cells[idx]?.dataset.value ?? row.cells[idx]?.textContent.trim() ?? "",
    }));

    keyed.sort((a, b) => {
      if (type === "number") {
        return factor * (Number(a.val) - Number(b.val));
      }
      return factor * collator.compare(String(a.val), String(b.val));
    });

    const canMoveBefore = typeof tbody.moveBefore === "function";
    for (const item of keyed) {
      if (canMoveBefore) tbody.moveBefore(item.row, null);
      else tbody.appendChild(item.row);
    }

    if (announce) {
      const table = $("watchlist-table");
      const activeTh = table.tHead.rows[0].cells[idx];
      const colName = activeTh ? activeTh.textContent.trim() : "column";
      $("sort-announcer").textContent = `Sorted by ${colName}, ${state.sortDir}, ${rows.filter((r) => !r.hidden).length} visible pairs`;
    }
  }

  function setupSortableTable() {
    const table = $("watchlist-table");
    const handleSortButton = (button) => {
      const th = button.closest("th");
      if (!th) return;
      const colIdx = Number(th.dataset.col ?? th.cellIndex);
      const nextDir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", nextDir);
      state.sortCol = colIdx;
      state.sortType = th.dataset.type || "text";
      state.sortDir = nextDir;
      applyTableSort(true);
    };

    table.addEventListener("command", (ev) => {
      if (ev.command === "--sort") handleSortButton(ev.source);
    });

    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
        btn.addEventListener("click", () => handleSortButton(btn));
      }
    }
  }

  /* -----------------------------------------------------------------------
     4. TradingView Lightweight Charts + Offline Canvas Fallback
     ----------------------------------------------------------------------- */
  function ensureTvChart() {
    if (state.tvChart || typeof window.LightweightCharts === "undefined") return;
    const container = $("tv-chart");
    const LW = window.LightweightCharts;
    const chart = LW.createChart(container, {
      layout: {
        background: { type: "solid", color: "#080d16" },
        textColor: "#94a3b8",
        fontFamily: "JetBrains Mono, Consolas, monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(148, 163, 184, 0.06)" },
        horzLines: { color: "rgba(148, 163, 184, 0.06)" },
      },
      rightPriceScale: { borderColor: "rgba(148, 163, 184, 0.14)" },
      timeScale: { borderColor: "rgba(148, 163, 184, 0.14)", timeVisible: true },
      crosshair: { mode: 0 },
    });

    state.tvCandleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#f43f5e",
      borderUpColor: "#10b981",
      borderDownColor: "#f43f5e",
      wickUpColor: "#10b981",
      wickDownColor: "#f43f5e",
    });
    state.tvEmaSeries = chart.addLineSeries({
      color: "#38bdf8",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    state.tvStSeries = chart.addLineSeries({
      color: "#10b981",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    state.tvChart = chart;

    const ro = new ResizeObserver(() => {
      if (state.tvChart && container.clientWidth > 0) {
        state.tvChart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
      }
    });
    ro.observe(container);
  }

  async function loadCandles(symbol, tf) {
    if (!symbol) return;
    state.lastCandleFetchMs = Date.now();
    $("chart-heading").textContent = `${symbol} • ${tf}`;
    try {
      const resp = await fetch(`/api/candles?symbol=${encodeURIComponent(symbol)}&tf=${encodeURIComponent(tf)}`);
      if (!resp.ok) return;
      const payload = await resp.json();
      state.candlePayload = payload;
      renderCandles(payload);
    } catch (_) {
      // Non-fatal read-only poll miss
    }
  }

  function renderCandles(payload) {
    const candles = payload.candles || [];
    const pos = payload.position;
    const posBadge = $("chart-pos-badge");
    if (pos) {
      posBadge.hidden = false;
      posBadge.textContent = `${pos.side} ${pos.current_r >= 0 ? "+" : ""}${pos.current_r.toFixed(2)}R`;
      setPillTone(posBadge, pos.upl_usd >= 0 ? "ok" : "danger");
    } else {
      posBadge.hidden = true;
    }

    if (!candles.length) {
      $("chart-overlay-info").textContent = "No historical bars cached yet for this symbol.";
      return;
    }
    const last = candles[candles.length - 1];
    $("chart-overlay-info").textContent = `O ${fmtPx(last.open)}   H ${fmtPx(last.high)}   L ${fmtPx(last.low)}   C ${fmtPx(last.close)}   ATR14 ${fmtPx(payload.atr14)}`;

    ensureTvChart();
    if (state.tvChart && state.tvCandleSeries) {
      $("tv-chart").hidden = false;
      $("fallback-canvas").hidden = true;
      state.tvCandleSeries.setData(candles);
      state.tvEmaSeries.setData(payload.ema20 || []);
      const stPts = (payload.supertrend || []).map((pt) => ({
        time: pt.time,
        value: pt.value,
        color: pt.dir >= 0 ? "#10b981" : "#f43f5e",
      }));
      state.tvStSeries.setData(stPts);

      for (const ln of state.tvPriceLines) {
        try { state.tvCandleSeries.removePriceLine(ln); } catch (_) {}
      }
      state.tvPriceLines = [];

      if (pos) {
        const addLine = (price, title, color, lineStyle = 2) => {
          if (!price || price <= 0) return;
          state.tvPriceLines.push(
            state.tvCandleSeries.createPriceLine({
              price: Number(price),
              color,
              lineWidth: 1,
              lineStyle,
              axisLabelVisible: true,
              title,
            })
          );
        };
        addLine(pos.entry_price, `ENTRY (${pos.side})`, "#38bdf8", 0);
        if (pos.stop_loss) addLine(pos.stop_loss, pos.be_locked ? "SL (BE✓)" : "SERVER SL", "#f43f5e", 0);
        if (!pos.be_locked) addLine(pos.be_trigger_price, "+1.5R BE", "#fbbf24", 2);
        if (!pos.tp1_done) addLine(pos.tp1_price, "+4.0R TP1", "#10b981", 2);
        if (!pos.tp2_done) addLine(pos.tp2_price, "+7.0R TP2", "#a78bfa", 2);
      }
      return;
    }

    // Offline fallback HTML5 canvas candlestick renderer
    $("tv-chart").hidden = true;
    const cvs = $("fallback-canvas");
    cvs.hidden = false;
    drawFallbackCandles(cvs, candles.slice(-80), pos);
  }

  function drawFallbackCandles(canvas, bars, pos) {
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(320, rect.width);
    canvas.height = Math.max(240, rect.height);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!bars.length) return;

    let hi = -Infinity;
    let lo = Infinity;
    for (const b of bars) {
      if (b.high > hi) hi = b.high;
      if (b.low < lo) lo = b.low;
    }
    if (pos) {
      hi = Math.max(hi, pos.entry_price, pos.tp1_price || hi);
      if (pos.stop_loss) lo = Math.min(lo, pos.stop_loss);
    }
    const pad = (hi - lo) * 0.08 || 1;
    hi += pad;
    lo -= pad;
    const yOf = (p) => 16 + ((hi - p) / Math.max(hi - lo, 1e-9)) * (canvas.height - 32);
    const step = (canvas.width - 64) / bars.length;

    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const x = 14 + i * step + step * 0.5;
      const up = b.close >= b.open;
      ctx.strokeStyle = up ? "#10b981" : "#f43f5e";
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.moveTo(x, yOf(b.high));
      ctx.lineTo(x, yOf(b.low));
      ctx.stroke();
      const y1 = yOf(Math.max(b.open, b.close));
      const y2 = yOf(Math.min(b.open, b.close));
      ctx.fillRect(x - Math.max(1.5, step * 0.32), y1, Math.max(3, step * 0.64), Math.max(1.5, y2 - y1));
    }
  }

  function selectSymbol(symbol) {
    if (!symbol) return;
    state.selectedSymbol = symbol;
    if (state.snapshot) {
      renderPositions(state.snapshot.positions || []);
      for (const [sym, tr] of state.rowBySymbol.entries()) {
        tr.classList.toggle("selected", sym === symbol);
      }
    }
    loadCandles(symbol, state.selectedTf);
  }

  /* -----------------------------------------------------------------------
     5. Bottom Tabbed Intelligence, Shadow Arena, Equity Curve & Audit
     ----------------------------------------------------------------------- */
  function renderBottomDrawer(snap) {
    // Panel 1: Shields
    const sGrid = $("shields-grid");
    sGrid.replaceChildren();
    for (const s of snap.shields || []) {
      const card = document.createElement("div");
      card.className = "shield-card";
      card.innerHTML = `
        <div class="shield-top">
          <span class="shield-name">${esc(s.name)}</span>
          <span class="pill pill-${esc(s.tone)}">${esc(s.status)}</span>
        </div>
        <div class="shield-detail">${esc(s.detail)}</div>
      `;
      sGrid.appendChild(card);
    }

    // Panel 2: Shadow Arena & Thompson Bandit
    const shGrid = $("shadow-grid");
    shGrid.replaceChildren();
    const pods = snap.shadow_arena || [];
    if (!pods.length) {
      shGrid.innerHTML = `<div class="empty-state">Waiting for Shadow Arena &amp; Bandit heartbeat telemetry...</div>`;
    } else {
      for (const p of pods) {
        const wtPct = Math.min(100, Math.max(8, ((Number(p.bandit_mult) - 0.6) / 0.75) * 100));
        const card = document.createElement("div");
        card.className = "pod-card";
        card.innerHTML = `
          <div class="pod-top">
            <strong>${esc(p.label)}</strong>
            <span class="pill ${p.cusum_throttled ? "pill-danger" : (p.bandit_mult >= 1.05 ? "pill-ok" : "pill-info")} mono">
              Wt ${Number(p.bandit_mult).toFixed(2)}x${p.cusum_throttled ? " • CUSUM" : ""}
            </span>
          </div>
          <div class="pod-stats mono">
            <span class="${p.return_pct >= 0 ? "text-pos" : "text-neg"}">Ret ${p.return_pct >= 0 ? "+" : ""}${p.return_pct.toFixed(2)}%</span>
            <span>DD ${p.max_dd_pct.toFixed(1)}%</span>
            <span>PF ${p.profit_factor.toFixed(2)}</span>
            <span>Opn ${p.open_positions} / Tr ${p.trades}</span>
          </div>
          <div class="meter-track">
            <div class="meter-fill fill-accent" style="inline-size: ${wtPct}%"></div>
          </div>
        `;
        shGrid.appendChild(card);
      }
    }

    // Panel 3: Equity Curve & Closed Scorecard
    const cs = snap.closed_summary || {};
    $("closed-kpis").innerHTML = `
      <span class="pill pill-neutral">Trades: ${cs.trades || 0} (${cs.wins || 0}W / ${cs.losses || 0}L)</span>
      <span class="pill ${(cs.win_rate_pct || 0) >= 45 ? "pill-ok" : "pill-info"}">Win: ${Number(cs.win_rate_pct || 0).toFixed(1)}%</span>
      <span class="pill ${(cs.profit_factor || 0) >= 1.2 ? "pill-ok" : "pill-warn"}">PF: ${Number(cs.profit_factor || 0).toFixed(2)}</span>
      <span class="pill ${(cs.net_pnl_usd || 0) >= 0 ? "pill-ok" : "pill-danger"}">Realized: ${fmtSignedUsd(cs.net_pnl_usd || 0, 2)}</span>
    `;
    drawEquityCurve($("equity-canvas"), snap.equity_history || []);

    const closedList = $("closed-trades-list");
    closedList.replaceChildren();
    const recClosed = cs.recent || [];
    if (!recClosed.length) {
      closedList.innerHTML = `<div class="empty-state">No closed PnL rows in current window.</div>`;
    } else {
      for (const t of recClosed) {
        const row = document.createElement("div");
        row.className = "audit-row";
        row.innerHTML = `
          <span>${esc(t.time_utc)} • <strong>${esc(t.symbol.replace("USDT", ""))}</strong> ${esc(t.side)}</span>
          <span>${fmtPx(t.entry_price)} → ${fmtPx(t.exit_price)}</span>
          <strong class="${t.pnl_usd >= 0 ? "text-pos" : "text-neg"}">${fmtSignedUsd(t.pnl_usd, 2)}</strong>
        `;
        closedList.appendChild(row);
      }
    }

    // Panel 4: Orders & Risk Events
    const ordList = $("orders-list");
    ordList.replaceChildren();
    for (const o of snap.orders || []) {
      const isShield = String(o.status).startsWith("SHIELD:");
      const isFilled = o.status.toUpperCase() === "FILLED";
      const tone = isShield ? "info" : (isFilled ? "ok" : "neutral");
      const row = document.createElement("div");
      row.className = "audit-row";
      row.innerHTML = `
        <span>${esc(o.time)} • <strong>${esc(o.symbol)}</strong> ${esc(o.side)} ${esc(o.qty)} @ ${fmtPx(o.price)}</span>
        <span class="pill pill-${tone}">${esc(o.status)}</span>
      `;
      ordList.appendChild(row);
    }
    if (!(snap.orders || []).length) {
      ordList.innerHTML = `<div class="empty-state">No execution orders recorded yet.</div>`;
    }

    const rkList = $("risk-events-list");
    rkList.replaceChildren();
    for (const ev of snap.risk_events || []) {
      const row = document.createElement("div");
      row.className = "audit-row";
      row.innerHTML = `
        <span>${esc(ev.time)} • <strong>${esc(ev.symbol)}</strong> • ${esc(ev.detail.slice(0, 62))}</span>
        <span class="pill pill-${ev.severity === "ok" ? "ok" : (ev.severity === "info" ? "info" : "warn")}">${esc(ev.badge)}</span>
      `;
      rkList.appendChild(row);
    }
    if (!(snap.risk_events || []).length) {
      rkList.innerHTML = `<div class="empty-state">No risk gate events yet.</div>`;
    }
  }

  function drawEquityCurve(canvas, pts) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!pts.length) return;

    const eqs = pts.map((p) => Number(p.equity));
    let minE = Math.min(...eqs);
    let maxE = Math.max(...eqs);
    if (Math.abs(maxE - minE) < 0.05) {
      maxE += 0.5;
      minE = Math.max(0, minE - 0.5);
    }
    const padX = 18;
    const padY = 22;
    const xOf = (i) => padX + (pts.length === 1 ? (w - 2 * padX) / 2 : (i / (pts.length - 1)) * (w - 2 * padX));
    const yOf = (v) => padY + ((maxE - v) / (maxE - minE)) * (h - 2 * padY);

    const grad = ctx.createLinearGradient(0, padY, 0, h - padY);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.34)");
    grad.addColorStop(1, "rgba(56, 189, 248, 0.01)");

    ctx.beginPath();
    ctx.moveTo(xOf(0), h - padY);
    for (let i = 0; i < pts.length; i++) ctx.lineTo(xOf(i), yOf(eqs[i]));
    ctx.lineTo(xOf(pts.length - 1), h - padY);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = xOf(i);
      const y = yOf(eqs[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px JetBrains Mono, Consolas, monospace";
    ctx.fillText(`Peak ${fmtUsd(maxE)}`, padX, 14);
    ctx.fillText(`Low ${fmtUsd(minE)}`, padX + 115, 14);
    ctx.fillText(`Latest ${fmtUsd(eqs[eqs.length - 1])}`, w - 135, 14);
  }

  /* -----------------------------------------------------------------------
     6. Accessible Tabs (Selection-Follows-Focus + hidden="until-found")
     ----------------------------------------------------------------------- */
  function setupTabs() {
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const panels = tabs.map((t) => $(t.dataset.panel));

    function activateTab(selectedTab, moveFocus = false) {
      for (let i = 0; i < tabs.length; i++) {
        const isSel = tabs[i] === selectedTab;
        tabs[i].setAttribute("aria-selected", isSel ? "true" : "false");
        tabs[i].tabIndex = isSel ? 0 : -1;
        const panel = panels[i];
        if (isSel) {
          panel.removeAttribute("hidden");
          panel.tabIndex = 0;
        } else {
          panel.setAttribute("hidden", "until-found");
          panel.removeAttribute("tabindex");
        }
      }
      if (moveFocus) selectedTab.focus();
      if (selectedTab.id === "tab-equity" && state.snapshot) {
        drawEquityCurve($("equity-canvas"), state.snapshot.equity_history || []);
      }
    }

    for (let i = 0; i < tabs.length; i++) {
      const tab = tabs[i];
      tab.addEventListener("click", () => activateTab(tab, false));
      tab.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          ev.preventDefault();
          const dir = ev.key === "ArrowRight" ? 1 : -1;
          const next = tabs[(i + dir + tabs.length) % tabs.length];
          activateTab(next, true);
        } else if (ev.key === "Home") {
          ev.preventDefault();
          activateTab(tabs[0], true);
        } else if (ev.key === "End") {
          ev.preventDefault();
          activateTab(tabs[tabs.length - 1], true);
        }
      });
      panels[i].addEventListener("beforematch", () => activateTab(tab, false));
    }
  }

  /* -----------------------------------------------------------------------
     7. Live SSE Stream + Controls Bootstrap
     ----------------------------------------------------------------------- */
  function applySnapshot(snap) {
    state.snapshot = snap;
    if (!state.selectedSymbol) {
      state.selectedSymbol = snap.default_chart_symbol || "SOLUSDT";
      loadCandles(state.selectedSymbol, state.selectedTf);
    } else if (Date.now() - state.lastCandleFetchMs >= 15000) {
      loadCandles(state.selectedSymbol, state.selectedTf);
    } else if (state.candlePayload) {
      const updatedPos = (snap.positions || []).find((p) => p.symbol === state.selectedSymbol) || null;
      state.candlePayload.position = updatedPos;
      renderCandles(state.candlePayload);
    }

    renderHeaderAndKpis(snap);
    renderPositions(snap.positions || []);
    updateWatchlistTable(snap.watchlist || []);
    renderBottomDrawer(snap);
  }

  async function fetchSnapshotOnce() {
    try {
      const r = await fetch("/api/snapshot");
      if (r.ok) applySnapshot(await r.json());
    } catch (_) {}
  }

  function connectStream() {
    if (typeof EventSource === "undefined") {
      setInterval(fetchSnapshotOnce, 3000);
      return;
    }
    const es = new EventSource("/api/stream");
    es.onmessage = (ev) => {
      try {
        applySnapshot(JSON.parse(ev.data));
      } catch (_) {}
    };
    es.onerror = () => {
      $("sys-status-text").textContent = "RECONNECTING...";
    };
  }

  function initControls() {
    setupSortableTable();
    setupTabs();

    for (const pill of document.querySelectorAll(".filter-pill")) {
      pill.addEventListener("click", () => {
        for (const p of document.querySelectorAll(".filter-pill")) p.classList.remove("active");
        pill.classList.add("active");
        state.activeFilter = pill.dataset.filter || "all";
        if (state.snapshot) updateWatchlistTable(state.snapshot.watchlist || []);
      });
    }

    const searchInput = $("watchlist-search");
    searchInput.addEventListener("input", () => {
      state.searchQuery = searchInput.value.trim().toLowerCase();
      if (state.snapshot) updateWatchlistTable(state.snapshot.watchlist || []);
    });

    for (const btn of document.querySelectorAll(".tf-btn")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll(".tf-btn")) {
          b.classList.remove("active");
          b.removeAttribute("aria-pressed");
        }
        btn.classList.add("active");
        btn.setAttribute("aria-pressed", "true");
        state.selectedTf = btn.dataset.tf || "1h";
        if (state.selectedSymbol) loadCandles(state.selectedSymbol, state.selectedTf);
      });
    }

    $("btn-refresh").addEventListener("click", () => {
      fetchSnapshotOnce();
      if (state.selectedSymbol) loadCandles(state.selectedSymbol, state.selectedTf);
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.target && ["INPUT", "TEXTAREA"].includes(ev.target.tagName)) return;
      if (ev.key === "/") {
        ev.preventDefault();
        searchInput.focus();
      } else if (ev.key === "r" || ev.key === "R") {
        fetchSnapshotOnce();
        if (state.selectedSymbol) loadCandles(state.selectedSymbol, state.selectedTf);
      }
    });

    setInterval(() => {
      if (state.nextHourSec > 0) {
        state.nextHourSec -= 1;
        renderCountdown();
      }
    }, 1000);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    fetchSnapshotOnce();
    connectStream();
  });
})();
