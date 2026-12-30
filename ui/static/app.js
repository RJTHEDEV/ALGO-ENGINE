/* Algo-Engine Institutional Web Cockpit Client (All 7 Pro Desk Upgrades) */
(() => {
  "use strict";

  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  const state = {
    snapshot: null,
    actionToken: "",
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
    soundEnabled: localStorage.getItem("agy_cockpit_sound") !== "off",
    seenOrderIds: null,
    pendingConfirmCommand: "",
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
     0. Sound Chime & Accessible Persistent Toasts (Modern Web Guidance)
     ----------------------------------------------------------------------- */
  function playChime(kind = "fill") {
    if (!state.soundEnabled) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    try {
      const ctx = new AudioCtx();
      const now = ctx.currentTime;
      const freqs = kind === "warn" ? [420, 340] : [587.33, 880];
      freqs.forEach((f, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(f, now + idx * 0.11);
        gain.gain.setValueAtTime(0.06, now + idx * 0.11);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + idx * 0.11 + 0.16);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.11);
        osc.stop(now + idx * 0.11 + 0.17);
      });
    } catch (_) {}
  }

  function showToast(message, kind = "info") {
    const dlg = $("confirm-dialog");
    // Suppress background toasts while a modal dialog is open per Modern Web Guidance
    if (dlg && dlg.open) return;

    const region = $("toast-region");
    if (!region) return;
    const item = document.createElement("div");
    item.className = "toast-item";
    item.setAttribute("popover", "manual");

    const txtSpan = document.createElement("span");
    txtSpan.textContent = message;

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "toast-close";
    closeBtn.textContent = "Close";
    closeBtn.setAttribute("aria-label", "Close notification");

    const dismiss = () => {
      try {
        if (typeof item.hidePopover === "function") item.hidePopover();
      } catch (_) {}
      item.remove();
    };
    closeBtn.addEventListener("click", dismiss);

    item.appendChild(txtSpan);
    item.appendChild(closeBtn);
    region.appendChild(item);
    try {
      if (typeof item.showPopover === "function") item.showPopover();
    } catch (_) {}

    if (typeof document.ariaNotify === "function") {
      document.ariaNotify(message);
    } else {
      const live = $("a11y-live-alert");
      if (live) live.textContent = message;
    }

    playChime(kind);
    setTimeout(() => {
      if (!item.contains(document.activeElement)) dismiss();
    }, 6500);
  }

  /* -----------------------------------------------------------------------
     1. Native Modal Dialog & Safe StateDB Operator Actions
     ----------------------------------------------------------------------- */
  function setupOperatorControls() {
    const dlg = $("confirm-dialog");
    if (!dlg) return;

    // Light-dismiss fallback for browsers without native `closedBy`
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
      dlg.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e)) dlg.close(); });
    }

    dlg.addEventListener("close", async () => {
      const choice = dlg.returnValue;
      dlg.returnValue = "";
      const cmd = state.pendingConfirmCommand;
      state.pendingConfirmCommand = "";
      if (choice === "confirm" && cmd) {
        await sendOperatorCommand(cmd);
      }
    });

    const soundBtn = $("btn-sound-toggle");
    const syncSoundBtn = () => {
      soundBtn.textContent = state.soundEnabled ? "🔔 Sound ON" : "🔕 Sound OFF";
      soundBtn.setAttribute("aria-pressed", state.soundEnabled ? "true" : "false");
    };
    syncSoundBtn();
    soundBtn.addEventListener("click", () => {
      state.soundEnabled = !state.soundEnabled;
      localStorage.setItem("agy_cockpit_sound", state.soundEnabled ? "on" : "off");
      syncSoundBtn();
      if (state.soundEnabled) playChime("fill");
    });

    $("btn-pause-resume").addEventListener("click", () => {
      const paused = Boolean(state.snapshot?.system?.entries_paused);
      const cmd = paused ? "/resume" : "/pause";
      openConfirmDialog(
        paused ? "Resume New Strategy Entries?" : "Pause New Strategy Entries?",
        paused
          ? "LiveRunner will resume taking new breakout & scalper entries immediately."
          : "New entries will pause while server-side Stop-Losses, trailing stops, Partial TPs, and exits remain 100% active.",
        cmd,
        false
      );
    });

    $("btn-flatten-all").addEventListener("click", () => {
      openConfirmDialog(
        "🚨 EMERGENCY FLATTEN ALL POSITIONS",
        "This cancels all working orders, market-closes EVERY open position through RiskManager, and pauses new entries.",
        "/flatten CONFIRM",
        true
      );
    });
  }

  function openConfirmDialog(title, description, command, destructive = true) {
    const dlg = $("confirm-dialog");
    if (!dlg) return;
    state.pendingConfirmCommand = command;
    $("confirm-dialog-title").textContent = title;
    $("confirm-dialog-desc").textContent = description;
    const submitBtn = $("confirm-dialog-submit");
    submitBtn.textContent = command;
    submitBtn.className = `btn-action ${destructive ? "btn-danger" : ""}`;
    dlg.showModal();
  }

  async function sendOperatorCommand(command) {
    try {
      const resp = await fetch("/api/action", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Cockpit-Token": state.actionToken,
        },
        body: JSON.stringify({ command }),
      });
      const data = await resp.json();
      showToast(data.message || `${command}: ${data.status}`, data.ok ? "fill" : "warn");
      fetchSnapshotOnce();
    } catch (err) {
      showToast(`Operator command failed: ${err}`, "warn");
    }
  }

  /* -----------------------------------------------------------------------
     2. Hero KPIs & System Header
     ----------------------------------------------------------------------- */
  function renderHeaderAndKpis(snap) {
    const sys = snap.system || {};
    const k = snap.kpis || {};
    if (snap.action_token) state.actionToken = snap.action_token;

    const modeBadge = $("sys-mode-badge");
    modeBadge.textContent = sys.mode || "PAPER";
    setPillTone(modeBadge, sys.mode === "LIVE" ? "danger" : "live");

    const stBadge = $("sys-status-badge");
    const ageStr = sys.heartbeat_age_s >= 0 ? ` • ${sys.heartbeat_age_s}s` : "";
    $("sys-status-text").textContent = `${sys.entries_paused ? "PAUSED" : (sys.status || "IDLE")}${ageStr}`;
    setPillTone(stBadge, sys.entries_paused ? "warn" : (sys.status === "OK" || sys.status === "STARTED" ? "ok" : "warn"));

    const prBtn = $("btn-pause-resume");
    prBtn.textContent = sys.entries_paused ? "▶ Resume Entries" : "⏸ Pause Entries";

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

    // Card 2: Risk Slots, Net SL Risk Floor & Server-Side Stop Verification
    $("kpi-slots").textContent = `${k.open_slots} / ${k.max_open_slots}`;
    const dirCap = k.max_dir_slots ? `/${k.max_dir_slots}` : "";
    $("kpi-dir-split").textContent = `${k.long_count}L / ${k.short_count}S${dirCap} • Quotes ${k.pending_orders}`;

    const slFloor = Number(k.portfolio_stop_pnl_usd || 0);
    const slFloorEl = $("kpi-sl-floor");
    slFloorEl.textContent = k.open_slots > 0
      ? `Net SL ${fmtSignedUsd(slFloor, 2)}`
      : "Net SL $0.00";
    slFloorEl.className = `sub-val mono ${slFloor >= 0 ? "text-pos" : "text-warn"}`;

    $("kpi-sl-verified").textContent = `SL ${k.protected_positions}/${k.open_slots} ✓ • Lev ${Number(k.used_leverage || 0).toFixed(2)}x/${Number(k.max_leverage || 3).toFixed(1)}x`;

    const rMode = $("kpi-risk-mode");
    rMode.textContent = `${k.risk_mode} (${Number(k.risk_scale_pct || 100).toFixed(0)}%)`;
    setPillTone(rMode, k.risk_mode === "PAUSED" ? "danger" : (k.risk_mode === "THROTTLED" ? "warn" : "ok"));

    const ksRatio = Math.min(100, (Number(k.daily_drawdown_pct || 0) / Math.max(0.1, Number(k.kill_switch_limit_pct || 10))) * 100);
    $("kpi-ks-label").textContent = `KS ${Number(k.daily_drawdown_pct || 0).toFixed(1)}%/${Number(k.kill_switch_limit_pct || 10).toFixed(0)}% (Pk ${Number(k.peak_drawdown_pct || 0).toFixed(1)}%)`;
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
     3. Open Position R-Multiple Cards (with SL Lock Diamond Pin & Operator Buttons)
     ----------------------------------------------------------------------- */
  function rToPercent(rVal) {
    return Math.min(100, Math.max(0, ((Number(rVal) + 1.0) / 8.0) * 100.0));
  }

  function renderPositions(positions, exposure) {
    $("positions-count-pill").textContent = String(positions.length);
    const wrap = $("positions-container");
    wrap.replaceChildren();

    const expEl = $("exposure-summary-strip");
    const exp = exposure || {};
    if (expEl) {
      if (positions.length) {
        expEl.hidden = false;
        const fund8h = Number(exp.est_funding_8h_usd || 0);
        const netLev = Number(exp.net_lev || 0);
        expEl.innerHTML = `
          <span class="pill pill-ok">LONG $${Number(exp.long_notional_usd || 0).toFixed(2)} (${Number(exp.long_lev || 0).toFixed(2)}x)</span>
          <span class="pill pill-danger">SHORT $${Number(exp.short_notional_usd || 0).toFixed(2)} (${Number(exp.short_lev || 0).toFixed(2)}x)</span>
          <span class="pill ${netLev >= 0 ? "pill-info" : "pill-warn"}">Net ${netLev >= 0 ? "+" : ""}${netLev.toFixed(2)}x (${fmtSignedUsd(exp.net_notional_usd || 0, 2)})</span>
          <span class="pill ${fund8h >= 0 ? "pill-ok" : "pill-warn"}">8h Funding Carry: ${fund8h >= 0 ? "+" : "-"}$${Math.abs(fund8h).toFixed(4)}</span>
        `;
      } else {
        expEl.hidden = true;
      }
    }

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
      const slPct = rToPercent(p.sl_r);
      const curColor = p.upl_usd >= 0 ? "var(--accent-emerald)" : "var(--accent-rose)";
      const slPinColor = p.be_locked ? "var(--accent-emerald)" : "var(--accent-amber)";

      const liqBadge = p.is_liq_safe
        ? `<span class="pill pill-ok">Liq SAFE</span>`
        : `<span class="pill ${p.liq_dist_pct < 12 ? "pill-danger" : "pill-warn"}">Liq ${fmtPx(p.liq_price)} (${p.liq_dist_pct}%)</span>`;

      let floorBadge = `<span class="pill pill-danger">NO SL!</span>`;
      if (p.stop_pnl_usd !== null && p.stop_pnl_usd !== undefined) {
        if (p.stop_pnl_usd >= 0) {
          floorBadge = `<span class="pill pill-ok" title="Guaranteed net profit at current trailing SL">Locked ${fmtSignedUsd(p.stop_pnl_usd, 2)} (${p.sl_r >= 0 ? "+" : ""}${p.sl_r.toFixed(1)}R)</span>`;
        } else {
          floorBadge = `<span class="pill pill-warn" title="Dollar risk if initial stop-loss triggers">Risk ${fmtSignedUsd(p.stop_pnl_usd, 2)} (1R=${p.stop_1r_pct.toFixed(1)}%)</span>`;
        }
      }

      const canLockBe = !p.be_locked && p.upl_usd > 0;

      card.innerHTML = `
        <div class="pos-top">
          <div class="pos-ident">
            <span class="pos-sym mono">${esc(p.short_symbol)}</span>
            <span class="pill ${isLong ? "pill-ok" : "pill-danger"}">${esc(p.side)} ${esc(p.quantity)}</span>
            <span class="pill pill-neutral">${esc(p.owner_pod)}</span>
            ${floorBadge}
            ${p.tp1_done ? '<span class="pill pill-ok">TP1 ✓</span>' : ""}
            ${p.tp2_done ? '<span class="pill pill-ok">TP2 ✓</span>' : ""}
            ${p.is_hot ? '<span class="hot-badge">🔥 HOT</span>' : ""}
            ${liqBadge}
          </div>
          <div class="pos-right-cluster">
            <div class="pos-actions">
              <button type="button" class="btn-mini" data-act="lockbe" ${canLockBe ? "" : "disabled"} title="Move server-side SL to fee-covered breakeven">🔒 BE</button>
              <button type="button" class="btn-mini" data-act="close50" title="Reduce position by 50%">½ 50%</button>
              <button type="button" class="btn-mini btn-mini-danger" data-act="close" title="Close 100% of position">✖ Close</button>
            </div>
            <div class="pos-upl mono ${p.upl_usd >= 0 ? "text-pos" : "text-neg"}">
              ${fmtSignedUsd(p.upl_usd, 2)} (${p.upl_pct >= 0 ? "+" : ""}${p.upl_pct.toFixed(2)}%)
            </div>
          </div>
        </div>
        <div class="pos-meta-row mono">
          <span>Entry ${fmtPx(p.entry_price)} → Mark ${fmtPx(p.mark_price)}</span>
          <span>SL ${p.stop_loss ? fmtPx(p.stop_loss) : "NONE"}${p.sl_verified ? " ✓" : ""}</span>
          <span>Size $${p.notional_usd.toFixed(2)} (${p.equity_share_pct.toFixed(0)}% Eq)</span>
          ${p.funding_8h_pct !== null && p.funding_8h_pct !== undefined
            ? `<span class="${(isLong ? -p.funding_8h_pct : p.funding_8h_pct) >= 0 ? "text-pos" : "text-warn"}">Fund8h ${p.funding_8h_pct >= 0 ? "+" : ""}${Number(p.funding_8h_pct).toFixed(4)}%</span>`
            : ""}
          <span>Age ${esc(p.age_label)}</span>
        </div>
        <div class="r-track-wrap">
          <div class="r-track-bar">
            <span class="r-tick" style="inset-inline-start: 12.5%" title="0R Entry"></span>
            <span class="r-tick" style="inset-inline-start: 31.25%" title="+1.5R Breakeven"></span>
            <span class="r-tick" style="inset-inline-start: 62.5%" title="+4.0R Stage-1 TP"></span>
            ${p.stop_loss ? `<span class="r-sl-pin" style="inset-inline-start: ${slPct}%; background: ${slPinColor}" title="Server-Side Stop-Loss (${p.sl_r.toFixed(2)}R)"></span>` : ""}
            <span class="r-cursor" style="inset-inline-start: ${curPct}%; background: ${curColor}; color: ${curColor}" title="Live Mark (${p.current_r.toFixed(2)}R)"></span>
          </div>
          <div class="r-track-labels mono">
            <span>SL ${p.sl_r >= 0 ? "+" : ""}${p.sl_r.toFixed(1)}R</span>
            <span>0R</span>
            <span>+1.5R BE</span>
            <span class="${p.current_r >= 0 ? "text-pos" : "text-neg"}">Now ${p.current_r >= 0 ? "+" : ""}${p.current_r.toFixed(2)}R</span>
            <span>+4R TP1</span>
            <span>+7R TP2</span>
          </div>
        </div>
      `;

      for (const btn of card.querySelectorAll("button[data-act]")) {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const act = btn.dataset.act;
          if (act === "lockbe") {
            openConfirmDialog(
              `Lock Breakeven on ${p.symbol}?`,
              `Ratchets server-side Stop-Loss on ${p.symbol} (${p.side}) above entry + fee buffer.`,
              `/lockbe ${p.short_symbol}`,
              false
            );
          } else if (act === "close50") {
            openConfirmDialog(
              `Close 50% of ${p.symbol}?`,
              `Submits a RiskManager-gated reduce-only order closing 50% of ${p.symbol} (${p.side}).`,
              `/close50 ${p.short_symbol}`,
              true
            );
          } else if (act === "close") {
            openConfirmDialog(
              `Close 100% of ${p.symbol}?`,
              `Submits a RiskManager-gated reduce-only order closing 100% of ${p.symbol} (${p.side}).`,
              `/close ${p.short_symbol}`,
              true
            );
          }
        });
      }
      wrap.appendChild(card);
    }
  }

  /* -----------------------------------------------------------------------
     4. Responsive & Keyed Sortable 55-Pair Radar Table (Price + 24h% + Vol24h)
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
      const tone = row.hot_tag.includes("SURGE") ? "ok" : (row.hot_tag.includes("DUMP") ? "danger" : "warn");
      return `<span class="pill pill-${tone}">${esc(row.hot_tag)}</span>`;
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
        for (let i = 0; i < 9; i++) tr.appendChild(document.createElement("td"));
        tr.addEventListener("click", () => selectSymbol(r.symbol));
        state.rowBySymbol.set(r.symbol, tr);
        tbody.appendChild(tr);
      }

      tr.classList.toggle("selected", state.selectedSymbol === r.symbol);

      const matchesSearch = !state.searchQuery || r.symbol.toLowerCase().includes(state.searchQuery);
      let matchesFilter = true;
      if (state.activeFilter === "hot") matchesFilter = r.is_hot;
      else if (state.activeFilter === "cocked") matchesFilter = ["READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"].includes(r.scan_state);
      else if (state.activeFilter === "open") matchesFilter = r.scan_state === "IN_LONG" || r.scan_state === "IN_SHORT";
      tr.hidden = !(matchesSearch && matchesFilter);

      const cells = tr.cells;
      // Col 0: Pair
      cells[0].dataset.value = r.short_symbol;
      cells[0].innerHTML = `<span class="mono">${esc(r.short_symbol)}</span>${r.is_hot ? `<span class="hot-badge" title="${esc(r.hot_tag)}">🔥</span>` : ""}`;
      tr.title = `${r.symbol}${r.hot_tag ? ` • ${r.hot_tag}` : ""}${r.oi_m > 0 ? ` • OI $${r.oi_m.toFixed(1)}M` : ""}${r.funding_8h_pct !== null && r.funding_8h_pct !== undefined ? ` • Fund8h ${r.funding_8h_pct >= 0 ? "+" : ""}${Number(r.funding_8h_pct).toFixed(4)}%` : ""}`;

      // Col 1: State
      const stateSortVal = r.priority * 100 + Math.min(99, r.flip_pct);
      cells[1].dataset.value = String(stateSortVal);
      cells[1].innerHTML = formatStateBadge(r);

      // Col 2: Live Price
      cells[2].dataset.value = String(r.price ?? 0);
      cells[2].innerHTML = `<span class="mono">${r.price ? fmtPx(r.price) : "-"}</span>`;

      // Col 3: 24h %
      const chg = Number(r.chg_24h_pct || 0);
      cells[3].dataset.value = String(chg);
      const chgCol = chg > 0.05 ? "text-pos" : (chg < -0.05 ? "text-neg" : "text-muted");
      cells[3].innerHTML = `<span class="mono ${chgCol}">${chg >= 0 ? "+" : ""}${chg.toFixed(1)}%</span>`;

      // Col 4: Vol 24h ($M)
      const volM = Number(r.vol_24h_m || 0);
      cells[4].dataset.value = String(volM);
      cells[4].innerHTML = `<span class="mono text-muted">${volM > 0 ? `$${volM >= 100 ? volM.toFixed(0) : volM.toFixed(1)}M` : "-"}</span>`;

      // Col 5: 4h ADX
      cells[5].dataset.value = String(r.htf_adx);
      const adxPass = r.htf_adx >= r.adx_threshold;
      const adxCol = !adxPass ? "text-muted" : (r.htf_trend === "BULL" ? "text-pos" : "text-neg");
      cells[5].innerHTML = `<span class="mono ${adxCol}">${r.htf_trend !== "-" ? r.htf_trend.slice(0, 4) : ""} ${r.htf_adx > 0 ? r.htf_adx.toFixed(0) : "-"}</span>`;

      // Col 6: Flip delta
      cells[6].dataset.value = String(r.flip_pct);
      cells[6].innerHTML = `<span class="mono ${r.flip_pct <= 1.5 ? "text-warn" : ""}">${r.flip_pct < 99 ? `${r.flip_pct.toFixed(2)}%` : "-"}</span>`;

      // Col 7: OBI
      cells[7].dataset.value = String(r.obi ?? -99);
      cells[7].innerHTML = formatFlowBar(r.obi);

      // Col 8: OFI
      cells[8].dataset.value = String(r.ofi ?? -99);
      cells[8].innerHTML = formatFlowBar(r.ofi);

      // Col 9: Toxicity
      cells[9].dataset.value = String(r.toxicity ?? -1);
      const tox = r.toxicity;
      const toxCol = tox === null ? "text-muted" : (tox >= 0.65 ? "text-neg" : (tox >= 0.45 ? "text-warn" : "text-muted"));
      cells[9].innerHTML = `<span class="mono ${toxCol}">${tox !== null ? tox.toFixed(2) : "-"}</span>`;
    }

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
      if (type === "number") return factor * (Number(a.val) - Number(b.val));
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
     5. TradingView Candlesticks + L2 Depth Wall + Sizing Inspector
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
      renderSizingInspector(payload.inspector, payload.position);
      renderDepthBook(payload.depth);
    } catch (_) {}
  }

  function renderSizingInspector(insp, pos) {
    const strip = $("sizing-inspector-strip");
    if (!insp || !insp.last_price) {
      strip.textContent = "Warming up causal ER72, Hurst H, and Vol-Parity sizing metrics...";
      return;
    }
    const erBad = insp.er72 > insp.er72_limit;
    const sizeTxt = pos
      ? `Live Size <strong>$${pos.notional_usd.toFixed(2)} (${pos.equity_share_pct.toFixed(0)}% Eq)</strong>`
      : `Est Slot Size <strong>$${insp.est_notional_usd.toFixed(2)} (${insp.est_equity_share_pct.toFixed(0)}% Eq)</strong>`;

    strip.innerHTML = `
      <span class="insp-kv">Tier <strong class="${erBad ? "text-warn" : "text-cyan"}">${esc(insp.tier)}</strong></span>
      <span class="insp-kv">ER72 <strong class="${erBad ? "text-neg" : "text-pos"}">${insp.er72.toFixed(3)}</strong>/${insp.er72_limit}</span>
      <span class="insp-kv">Hurst H <strong>${insp.hurst.toFixed(2)}</strong></span>
      <span class="insp-kv">1R Stop <strong>${insp.stop_1r_pct.toFixed(2)}%</strong></span>
      <span class="insp-kv">AnnVol <strong>${insp.ann_vol_pct.toFixed(0)}%</strong> (Parity <strong>${insp.vol_parity_mult.toFixed(2)}x</strong>)</span>
      <span class="insp-kv">${sizeTxt}</span>
    `;
  }

  function renderDepthBook(depth) {
    const asksEl = $("depth-asks");
    const bidsEl = $("depth-bids");
    if (!depth || (!depth.bids?.length && !depth.asks?.length)) {
      $("depth-spread-lbl").textContent = "Sprd --";
      $("depth-mid").textContent = "L2 Snapshot Offline";
      asksEl.replaceChildren();
      bidsEl.replaceChildren();
      $("depth-walls").textContent = "";
      return;
    }

    $("depth-spread-lbl").textContent = `${depth.spread_bps.toFixed(1)} bps`;
    const bTot = Number(depth.bid_total_usd || 0);
    const aTot = Number(depth.ask_total_usd || 0);
    const sumTot = Math.max(1, bTot + aTot);
    $("depth-bid-tot").textContent = `Bid $${(bTot / 1000).toFixed(1)}k`;
    $("depth-ask-tot").textContent = `Ask $${(aTot / 1000).toFixed(1)}k`;
    $("depth-imb-bid-fill").style.inlineSize = `${((bTot / sumTot) * 100).toFixed(1)}%`;
    $("depth-mid").textContent = `Mid ${fmtPx(depth.mid_price)}`;

    asksEl.replaceChildren();
    const topAsks = [...(depth.asks || [])].slice(0, 7).reverse();
    for (const a of topAsks) {
      const row = document.createElement("div");
      row.className = "depth-row";
      row.innerHTML = `
        <div class="depth-bg depth-bg-ask" style="inline-size: ${a.depth_pct}%"></div>
        <span class="text-neg">${fmtPx(a.price)}</span>
        <span class="text-muted">$${a.usd >= 1000 ? `${(a.usd / 1000).toFixed(1)}k` : a.usd.toFixed(0)}</span>
      `;
      asksEl.appendChild(row);
    }

    bidsEl.replaceChildren();
    for (const b of (depth.bids || []).slice(0, 7)) {
      const row = document.createElement("div");
      row.className = "depth-row";
      row.innerHTML = `
        <div class="depth-bg depth-bg-bid" style="inline-size: ${b.depth_pct}%"></div>
        <span class="text-pos">${fmtPx(b.price)}</span>
        <span class="text-muted">$${b.usd >= 1000 ? `${(b.usd / 1000).toFixed(1)}k` : b.usd.toFixed(0)}</span>
      `;
      bidsEl.appendChild(row);
    }

    const bw = depth.bid_wall ? `Sup ${fmtPx(depth.bid_wall.price)}` : "Sup -";
    const aw = depth.ask_wall ? `Res ${fmtPx(depth.ask_wall.price)}` : "Res -";
    $("depth-walls").innerHTML = `<span class="text-pos">${bw}</span><span class="text-neg">${aw}</span>`;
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
        if (pos.stop_loss) addLine(pos.stop_loss, pos.be_locked ? `SL (${pos.sl_r >= 0 ? "+" : ""}${pos.sl_r.toFixed(1)}R✓)` : "SERVER SL", "#f43f5e", 0);
        if (!pos.be_locked) addLine(pos.be_trigger_price, "+1.5R BE", "#fbbf24", 2);
        if (!pos.tp1_done) addLine(pos.tp1_price, "+4.0R TP1", "#10b981", 2);
        if (!pos.tp2_done) addLine(pos.tp2_price, "+7.0R TP2", "#a78bfa", 2);
      }
      return;
    }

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
     6. Bottom Tabbed Intelligence, Shadow Arena, Per-Pod Scorecard & Triggers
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

    renderEtfFlows(snap.etf_flows || null);

    // Panel 2: Nightly Evolution + Shadow Arena & Thompson Bandit
    const evoEl = $("evolution-banner");
    const evo = snap.evolution || null;
    if (evoEl) {
      if (evo) {
        evoEl.hidden = false;
        evoEl.innerHTML = `
          <strong class="text-secondary">Nightly Evolution Lab:</strong>
          <span class="pill ${evo.promote ? "pill-warn" : "pill-ok"}">${esc(evo.status)}</span>
          <span class="pill pill-info">3Y: ${evo.full_return_pct >= 0 ? "+" : ""}${evo.full_return_pct.toFixed(1)}%</span>
          <span class="pill pill-info">OOS: ${evo.oos_return_pct >= 0 ? "+" : ""}${evo.oos_return_pct.toFixed(1)}%</span>
          <span class="pill pill-neutral">Sharpe ${evo.full_sharpe.toFixed(2)}</span>
          <span class="pill ${evo.deflated_sharpe >= 0.75 ? "pill-ok" : "pill-neutral"}">DSR ${evo.deflated_sharpe.toFixed(3)}</span>
        `;
      } else {
        evoEl.hidden = true;
      }
    }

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
            <span>DD ${Number(p.max_dd_pct || 0).toFixed(1)}%</span>
            <span>Win ${Number(p.win_rate_pct || 0).toFixed(0)}%</span>
            <span>PF ${p.profit_factor.toFixed(2)}</span>
            <span>Opn ${p.open_positions}/${p.trades}</span>
          </div>
          <div class="meter-track">
            <div class="meter-fill fill-accent" style="inline-size: ${wtPct}%"></div>
          </div>
        `;
        shGrid.appendChild(card);
      }
    }

    // Panel 3: Equity Curve & Per-Pod / Directional Scorecard
    const cs = snap.closed_summary || {};
    $("closed-kpis").innerHTML = `
      <span class="pill pill-neutral">Trades: ${cs.trades || 0} (${cs.wins || 0}W / ${cs.losses || 0}L)</span>
      <span class="pill ${(cs.win_rate_pct || 0) >= 45 ? "pill-ok" : "pill-info"}">Win: ${Number(cs.win_rate_pct || 0).toFixed(1)}%</span>
      <span class="pill ${(cs.profit_factor || 0) >= 1.2 ? "pill-ok" : "pill-warn"}">PF: ${Number(cs.profit_factor || 0).toFixed(2)}</span>
      <span class="pill ${(cs.net_pnl_usd || 0) >= 0 ? "pill-ok" : "pill-danger"}">Net: ${fmtSignedUsd(cs.net_pnl_usd || 0, 2)}</span>
    `;

    const bdParts = [];
    for (const b of cs.by_pod || []) {
      bdParts.push(
        `<span class="pill ${b.net_pnl_usd >= 0 ? "pill-ok" : "pill-neutral"}">${esc(b.label)}: ${b.trades}tr • ${b.win_rate_pct.toFixed(0)}%W • PF ${b.profit_factor.toFixed(2)} • ${fmtSignedUsd(b.net_pnl_usd, 2)}</span>`
      );
    }
    for (const s of cs.by_side || []) {
      bdParts.push(
        `<span class="pill pill-info">${esc(s.label)}: ${s.trades}tr • ${s.win_rate_pct.toFixed(0)}%W • ${fmtSignedUsd(s.net_pnl_usd, 2)}</span>`
      );
    }
    $("closed-breakdowns").innerHTML = bdParts.join("");

    drawEquityCurve($("equity-canvas"), snap.equity_history || []);
    drawDailyPnlChart($("daily-pnl-canvas"), cs.daily_pnl || []);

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
          <span>${esc(t.time_utc)} • <strong>${esc(t.symbol.replace("USDT", ""))}</strong> ${esc(t.side)} <span class="text-muted">(${esc(t.pod || "MultiPod")})</span></span>
          <span>${fmtPx(t.entry_price)} → ${fmtPx(t.exit_price)}</span>
          <strong class="${t.pnl_usd >= 0 ? "text-pos" : "text-neg"}">${fmtSignedUsd(t.pnl_usd, 2)}</strong>
        `;
        closedList.appendChild(row);
      }
    }

    // Panel 4: Live Exchange Working Quotes & Server-Side Stop Triggers + Orders + Risk Gate
    const trigStrip = $("exchange-triggers-strip");
    const wOrders = snap.working_orders || [];
    const sStops = snap.server_stops || [];
    const trigPills = [
      `<strong class="text-secondary">Exchange Active:</strong>`,
      `<span class="pill ${wOrders.length > 0 ? "pill-info" : "pill-neutral"}">Working Limit Quotes: ${wOrders.length}</span>`,
    ];
    for (const wo of wOrders) {
      trigPills.push(
        `<span class="pill pill-info">${esc(wo.short_symbol)} ${esc(wo.side)} ${wo.qty} @ ${fmtPx(wo.price)} (${esc(wo.tif)})</span>`
      );
    }
    for (const so of sStops) {
      trigPills.push(
        `<span class="pill pill-ok">🛡 ${esc(so.short_symbol)} SL @ ${fmtPx(so.trigger_price)} (${so.qty}) ✓</span>`
      );
    }
    trigStrip.innerHTML = trigPills.join("");

    const hotStrip = $("hot-movers-strip");
    const hMovers = snap.hot_movers || [];
    if (hotStrip) {
      if (hMovers.length) {
        hotStrip.hidden = false;
        const hPills = [`<strong class="text-secondary">🔥 Hot-Mover Radar (${hMovers.length}):</strong>`];
        for (const hm of hMovers.slice(0, 12)) {
          const hTone = hm.tag.includes("SURGE") ? "pill-ok" : (hm.tag.includes("DUMP") ? "pill-danger" : "pill-warn");
          hPills.push(
            `<span class="pill ${hTone}">${esc(hm.short_symbol)} ${esc(hm.tag)} (${hm.chg_24h_pct >= 0 ? "+" : ""}${hm.chg_24h_pct.toFixed(1)}% • $${hm.vol_24h_m.toFixed(0)}M)</span>`
          );
        }
        hotStrip.innerHTML = hPills.join("");
      } else {
        hotStrip.hidden = true;
      }
    }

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
        <span>${esc(ev.time)} • <strong>${esc(ev.symbol)}</strong> • ${esc(ev.detail.slice(0, 66))}</span>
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

  function drawDailyPnlChart(canvas, days) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const metaEl = $("daily-pnl-meta");
    if (!days.length) {
      if (metaEl) metaEl.textContent = "No closed daily trades yet";
      ctx.fillStyle = "#64748b";
      ctx.font = "12px JetBrains Mono, Consolas, monospace";
      ctx.fillText("Waiting for closed trades to populate daily PnL bars...", 18, Math.round(h / 2));
      return;
    }

    const totalDaily = days.reduce((acc, d) => acc + Number(d.pnl_usd || 0), 0);
    const greenDays = days.filter((d) => Number(d.pnl_usd || 0) >= 0).length;
    if (metaEl) {
      metaEl.textContent = `${days.length}d • ${greenDays}/${days.length} green • ${fmtSignedUsd(totalDaily, 2)}`;
      metaEl.className = `mono ${totalDaily >= 0 ? "text-pos" : "text-neg"}`;
    }

    const vals = days.map((d) => Number(d.pnl_usd || 0));
    const maxAbs = Math.max(0.5, ...vals.map((v) => Math.abs(v)));
    const padX = 22;
    const padTop = 22;
    const padBot = 24;
    const plotH = h - padTop - padBot;
    const zeroY = padTop + plotH / 2;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, zeroY);
    ctx.lineTo(w - padX, zeroY);
    ctx.stroke();

    const slotW = (w - 2 * padX) / days.length;
    const barW = Math.max(10, Math.min(44, slotW * 0.62));

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < days.length; i++) {
      const d = days[i];
      const v = Number(d.pnl_usd || 0);
      const cx = padX + slotW * i + slotW / 2;
      const barH = Math.max(2, (Math.abs(v) / maxAbs) * (plotH * 0.44));
      const y = v >= 0 ? zeroY - barH : zeroY;

      ctx.fillStyle = v >= 0 ? "rgba(34, 197, 94, 0.85)" : "rgba(239, 68, 68, 0.85)";
      ctx.fillRect(cx - barW / 2, y, barW, barH);

      ctx.fillStyle = v >= 0 ? "#86efac" : "#fca5a5";
      const valY = v >= 0 ? Math.max(12, y - 4) : Math.min(h - padBot - 2, y + barH + 11);
      ctx.fillText(`${v >= 0 ? "+" : ""}${v.toFixed(2)}`, cx, valY);

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${d.label}`, cx, h - 7);
    }
    ctx.textAlign = "left";
  }

  function fmtFlowM(val) {
    const n = Number(val || 0);
    return `${n >= 0 ? "+" : "-"}$${Math.abs(n).toFixed(1)}M`;
  }

  function renderEtfFlows(etf) {
    const pillsEl = $("etf-flow-pills");
    const canvas = $("etf-flows-canvas");
    if (!pillsEl || !canvas) return;

    if (!etf || !etf.btc) {
      pillsEl.innerHTML = `<span class="pill pill-neutral">Waiting for Farside ETF data...</span>`;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#64748b";
      ctx.font = "12px JetBrains Mono, Consolas, monospace";
      ctx.fillText("US Spot BTC & ETH ETF daily flow table will load on next live refresh.", 18, 84);
      return;
    }

    const btc = etf.btc || {};
    const eth = etf.eth || {};
    const btcLast = btc.latest_reported || {};
    const ethLast = eth.latest_reported || {};
    const btcM = Number(btcLast.total_m || 0);
    const ethM = Number(ethLast.total_m || 0);
    const btc5d = Number(btc.net_5d_m || 0);
    const eth5d = Number(eth.net_5d_m || 0);
    const regTone = etf.regime === "INFLOW" ? "pill-ok" : (etf.regime === "OUTFLOW" ? "pill-danger" : "pill-neutral");

    const topFundHtml = btcLast.top_inflow
      ? `<span class="pill pill-info">Top BTC: ${esc(btcLast.top_inflow.ticker)} ${fmtFlowM(btcLast.top_inflow.m)}</span>`
      : (btcLast.top_outflow ? `<span class="pill pill-warn">Drag BTC: ${esc(btcLast.top_outflow.ticker)} ${fmtFlowM(btcLast.top_outflow.m)}</span>` : "");
    const pendHtml = btc.pending_today
      ? `<span class="pill pill-neutral">${esc(btc.pending_today)} Pending</span>`
      : "";

    pillsEl.innerHTML = `
      <span class="pill ${regTone}">${esc(etf.regime || "MIXED")}</span>
      <span class="pill ${btcM >= 0 ? "pill-ok" : "pill-danger"}">BTC (${esc(btcLast.label || "--")}): ${fmtFlowM(btcM)}</span>
      <span class="pill ${ethM >= 0 ? "pill-ok" : "pill-danger"}">ETH (${esc(ethLast.label || "--")}): ${fmtFlowM(ethM)}</span>
      <span class="pill ${btc5d >= 0 ? "pill-ok" : "pill-warn"}">BTC 5D: ${fmtFlowM(btc5d)}</span>
      <span class="pill ${eth5d >= 0 ? "pill-ok" : "pill-warn"}">ETH 5D: ${fmtFlowM(eth5d)}</span>
      ${topFundHtml}
      ${pendHtml}
    `;

    const byDate = new Map();
    for (const d of btc.daily || []) {
      byDate.set(d.date, { date: d.date, label: d.label, btc: Number(d.total_m || 0), eth: 0 });
    }
    for (const d of eth.daily || []) {
      const cur = byDate.get(d.date) || { date: d.date, label: d.label, btc: 0, eth: 0 };
      cur.eth = Number(d.total_m || 0);
      byDate.set(d.date, cur);
    }
    const rows = [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date)).slice(-14);

    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!rows.length) return;

    const maxAbs = Math.max(25, ...rows.flatMap((r) => [Math.abs(r.btc), Math.abs(r.eth)]));
    const padX = 28;
    const padTop = 24;
    const padBot = 24;
    const plotH = h - padTop - padBot;
    const zeroY = padTop + plotH / 2;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, zeroY);
    ctx.lineTo(w - padX, zeroY);
    ctx.stroke();

    const slotW = (w - 2 * padX) / rows.length;
    const barW = Math.max(7, Math.min(24, slotW * 0.34));

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const cx = padX + slotW * i + slotW / 2;

      const hBtc = Math.max(2, (Math.abs(r.btc) / maxAbs) * (plotH * 0.44));
      const yBtc = r.btc >= 0 ? zeroY - hBtc : zeroY;
      ctx.fillStyle = r.btc >= 0 ? "rgba(34, 197, 94, 0.88)" : "rgba(239, 68, 68, 0.88)";
      ctx.fillRect(cx - barW - 1.5, yBtc, barW, hBtc);

      const hEth = Math.max(2, (Math.abs(r.eth) / maxAbs) * (plotH * 0.44));
      const yEth = r.eth >= 0 ? zeroY - hEth : zeroY;
      ctx.fillStyle = r.eth >= 0 ? "rgba(56, 189, 248, 0.88)" : "rgba(249, 115, 22, 0.88)";
      ctx.fillRect(cx + 1.5, yEth, barW, hEth);

      const tot = r.btc + r.eth;
      ctx.fillStyle = tot >= 0 ? "#86efac" : "#fca5a5";
      const lblY = tot >= 0
        ? Math.max(12, Math.min(yBtc, yEth) - 4)
        : Math.min(h - padBot - 3, Math.max(yBtc + hBtc, yEth + hEth) + 11);
      ctx.fillText(`${tot >= 0 ? "+" : ""}${tot.toFixed(0)}M`, cx, lblY);

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(r.label, cx, h - 7);
    }

    ctx.textAlign = "left";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Bars: BTC (Green/Red) | ETH (Cyan/Orange) • Labels = Combined Net ($M)", padX, 13);
  }

  /* -----------------------------------------------------------------------
     7. Accessible Tabs & Live Fill/TP Event Toast Detector
     ----------------------------------------------------------------------- */
  function detectNewFillsForToast(snap) {
    const orders = snap.orders || [];
    if (state.seenOrderIds === null) {
      state.seenOrderIds = new Set(orders.map((o) => o.id).filter(Boolean));
      return;
    }
    for (const o of orders) {
      if (o.id && !state.seenOrderIds.has(o.id)) {
        state.seenOrderIds.add(o.id);
        if (String(o.status).toUpperCase() === "FILLED") {
          showToast(`FILLED: ${o.symbol} ${o.side} ${o.qty} @ ${fmtPx(o.price)}`, "fill");
        } else if (String(o.status).startsWith("SHIELD:")) {
          showToast(`${o.symbol}: ${o.status} saved passive quote`, "warn");
        }
      }
    }
  }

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
      if (selectedTab.id === "tab-shields" && state.snapshot) {
        renderEtfFlows(state.snapshot.etf_flows || null);
      }
      if (selectedTab.id === "tab-equity" && state.snapshot) {
        drawEquityCurve($("equity-canvas"), state.snapshot.equity_history || []);
        drawDailyPnlChart($("daily-pnl-canvas"), (state.snapshot.closed_summary || {}).daily_pnl || []);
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

  function applySnapshot(snap) {
    state.snapshot = snap;
    detectNewFillsForToast(snap);

    if (!state.selectedSymbol) {
      state.selectedSymbol = snap.default_chart_symbol || "SOLUSDT";
      loadCandles(state.selectedSymbol, state.selectedTf);
    } else if (Date.now() - state.lastCandleFetchMs >= 10000) {
      loadCandles(state.selectedSymbol, state.selectedTf);
    } else if (state.candlePayload) {
      const updatedPos = (snap.positions || []).find((p) => p.symbol === state.selectedSymbol) || null;
      state.candlePayload.position = updatedPos;
      renderCandles(state.candlePayload);
    }

    renderHeaderAndKpis(snap);
    renderPositions(snap.positions || [], snap.exposure || {});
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
    setupOperatorControls();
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
      const dlg = $("confirm-dialog");
      if (dlg && dlg.open) return;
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
