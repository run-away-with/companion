(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (value) => String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
  ));
  const shortId = (id) => String(id || "").slice(0, 8);
  const pad2 = (value) => String(value).padStart(2, "0");

  const POLL_MS = 1200;
  const STATUS_LABELS = {
    pending: "等待", active: "进行中", done: "完成", skipped: "跳过", error: "异常",
    running: "进行中", completed: "已完成",
  };
  const ACTION_LABELS = {
    normal: "普通对话", clarify: "安全澄清", referral: "安全转介", boundary: "规则边界",
  };
  const STATE_LABELS = {
    normal: "平稳", ambiguous: "待确认", elevated: "重点关注", referred: "已转介",
  };
  const EVIDENCE_LABELS = { danger: "危险", safe: "安全", unknown: "不确定" };
  const QUESTION_LABELS = {
    current_safety: "当前是否安全",
    contact_status: "是否联系到支持",
    current_safety_and_action: "当前安全与行动",
    immediate_action: "此刻的行动打算",
    clarify: "确认当前安全",
    plan: "确认安全计划",
    followup: "确认状态变化",
  };
  const STRATEGY_LABELS = {
    listen: "先倾听", reflect: "梳理感受", next_step: "一起想下一步",
  };
  const SOURCE_LABELS = {
    explicit: "用户指定", current: "本轮意图", continuation: "承接上轮",
    preference: "记忆偏好", default: "默认策略", custom: "自定义",
  };
  const CALL_STATUS_LABELS = { running: "运行中", waiting: "等待槽位", queued: "排队中" };

  const state = {
    data: null,
    accountId: localStorage.getItem("board-account") || "",
    filterKind: "all",
    search: "",
    selectedTurnId: null,
    followLatest: true,
    fetchedAt: 0,
    lastSuccessAt: null,
    pollTimer: null,
    controller: null,
    accountSig: "",
    sig: {},
    memoryFilterKey: "",
  };

  function fmtMs(ms) {
    const value = Math.max(0, Number(ms) || 0);
    if (value < 1000) return `${Math.round(value)} ms`;
    if (value < 10000) return `${(value / 1000).toFixed(2)} s`;
    return `${(value / 1000).toFixed(1)} s`;
  }

  function parseTime(iso) {
    if (!iso) return null;
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  function shortTime(iso) {
    const date = parseTime(iso);
    if (!date) return "--:--:--";
    return `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
  }

  function relativeTime(iso) {
    const date = parseTime(iso);
    if (!date) return "时间未知";
    const seconds = Math.max(0, Math.round((Date.now() - date.getTime()) / 1000));
    if (seconds < 45) return "刚刚更新";
    const minutes = Math.round(seconds / 60);
    if (minutes < 60) return `${minutes} 分钟前`;
    const hours = Math.round(minutes / 60);
    if (hours < 24) return `${hours} 小时前`;
    const days = Math.round(hours / 24);
    if (days < 30) return `${days} 天前`;
    return date.toLocaleDateString("zh-CN", { month: "short", day: "numeric" });
  }

  function elapsedSpan(ms, running) {
    const base = Math.round(Number(ms) || 0);
    return `<span class="js-elapsed" data-base="${base}" data-at="${performance.now()}" data-running="${running ? "1" : "0"}">${fmtMs(base)}</span>`;
  }

  function selectedTrace(data) {
    const traces = (data && data.pipeline && data.pipeline.traces) || [];
    if (!traces.length) return null;
    if (!state.followLatest && state.selectedTurnId) {
      const found = traces.find((item) => item.turn_id === state.selectedTurnId);
      if (found) return found;
      state.selectedTurnId = null;
      state.followLatest = true;
    }
    return traces[0];
  }

  function highlightIdsFor(trace) {
    if (!trace) return [];
    const recall = Array.isArray(trace.memory_ids) ? trace.memory_ids : [];
    const accessed = Array.isArray(trace.accessed_memory_ids) ? trace.accessed_memory_ids : [];
    const ids = recall.length ? recall : accessed;
    return Array.from(new Set(ids.map(String)));
  }

  function setConnection(mode, text) {
    const pill = $("#live-status");
    const label = $("#live-text");
    const banner = $("#connection-banner");
    if (pill) pill.dataset.state = mode;
    if (label) label.textContent = text;
    if (banner) banner.hidden = mode !== "error";
  }


  function scheduleRefresh(delay) {
    if (state.pollTimer) clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(refresh, delay);
  }

  async function refresh() {
    if (state.controller) state.controller.abort();
    const controller = new AbortController();
    state.controller = controller;
    const timeout = setTimeout(() => controller.abort(), 7000);
    try {
      const response = await fetch("/api/dashboard/live", {
        method: "GET",
        cache: "no-store",
        headers: { "x-account-id": state.accountId },
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (!payload || !payload.data) throw new Error("invalid payload");
      if (state.controller !== controller) return;
      state.data = payload.data;
      state.fetchedAt = performance.now();
      state.lastSuccessAt = new Date();
      setConnection("online", "实时观测中");
      try {
        render();
      } catch (renderError) {
        console.error("Board render failed", renderError);
      }
      scheduleRefresh(POLL_MS);
    } catch (error) {
      if (state.controller !== controller) return;
      setConnection("error", "连接中断 · 自动重试中");
      scheduleRefresh(Math.max(1800, POLL_MS + 800));
    } finally {
      clearTimeout(timeout);
    }
  }

  function restartPolling() {
    if (state.controller) state.controller.abort();
    if (state.pollTimer) clearTimeout(state.pollTimer);
    setConnection("connecting", "正在切换观测账号");
    state.data = null;
    state.sig = {};
    state.selectedTurnId = null;
    state.followLatest = true;
    state.filterKind = "all";
    state.search = "";
    state.memoryFilterKey = "";
    const search = $("#memory-search");
    if (search) search.value = "";
    refresh();
  }

  function updateAccountOptions(data) {
    const select = $("#account-select");
    if (!select) return;
    const accounts = Array.isArray(data.accounts) ? data.accounts : [];
    if (!accounts.length && data.account) accounts.push(data.account);
    const sig = JSON.stringify(accounts.map((item) => [item.id, item.name]));
    if (sig !== state.accountSig) {
      state.accountSig = sig;
      select.innerHTML = accounts.map((item) => (
        `<option value="${esc(item.id)}">${esc(item.name)}</option>`
      )).join("");
    }
    if (accounts.some((item) => item.id === state.accountId)) {
      select.value = state.accountId;
    }
  }

  function render() {
    const data = state.data;
    if (!data) return;
    updateAccountOptions(data);
    const trace = selectedTrace(data);
    renderStats(data, trace);
    renderMemoryArea(data, trace);
    renderPipeline(data, trace);
    renderCalls(data);
    renderFooter(data);
  }

  function statCard({ label, value, unit, sub }) {
    return `
      <article class="stat-card">
        <div class="stat-label">${esc(label)}</div>
        <div class="stat-value">${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}</div>
        <div class="stat-sub">${sub}</div>
      </article>`;
  }

  function renderStats(data, trace) {
    const grid = $("#stat-grid");
    if (!grid) return;
    const memory = (data.memory && data.memory.stats) || {};
    const admission = data.admission || {};
    const calls = (data.calls && data.calls.stats) || {};
    const decision = (trace && trace.decision) || null;
    const totalMemory = memory.total || 0;
    const activeMemory = memory.active || 0;
    const pendingMemory = memory.pending || 0;
    const avgConfidence = memory.avg_confidence_pct || 0;
    const highlightCount = highlightIdsFor(trace).length;
    const usedSlots = admission.used || 0;
    const totalSlots = admission.slots || 0;
    const activeCalls = calls.active_count || 0;
    const runningCalls = calls.running_count || 0;
    const waitingCalls = calls.waiting_count || 0;
    const completedCalls = calls.completed || 0;
    const failedCalls = calls.failed || 0;
    const avgMs = calls.avg_ms || 0;
    const key = JSON.stringify([
      totalMemory, activeMemory, pendingMemory, avgConfidence, highlightCount,
      usedSlots, totalSlots, activeCalls, runningCalls, waitingCalls,
      completedCalls, failedCalls, avgMs,
      decision ? [decision.action_label, decision.base_action_label, decision.overridden,
        decision.model_attempted, decision.model_evidence, trace.turn_id] : null,
    ]);
    if (key === state.sig.stats) return;
    state.sig.stats = key;

    const decisionValue = decision ? (decision.action_label || "等待判断") : "等待中";
    let decisionSub = '<span class="stat-chip">尚无回合</span>';
    if (decision) {
      const chips = [];
      if (decision.overridden) {
        chips.push(`<span class="stat-chip" data-tone="amber">模型证据改写</span>`);
      } else {
        chips.push(`<span class="stat-chip">${esc(decision.base_action_label || decision.action_label || "规则判断")} · 规则判断</span>`);
      }
      if (decision.model_attempted) {
        const evidence = EVIDENCE_LABELS[decision.model_evidence] || decision.model_evidence || "无结果";
        chips.push(`<span class="stat-chip">语义证据 · ${esc(evidence)}</span>`);
      } else {
        chips.push(`<span class="stat-chip">未触发模型判断</span>`);
      }
      decisionSub = chips.join("");
    }

    const cards = [
      statCard({
        label: "记忆总量",
        value: totalMemory, unit: "条",
        sub: `<span class="stat-chip">生效 ${activeMemory}</span><span class="stat-chip">待确认 ${pendingMemory}</span>` +
          (highlightCount ? `<span class="stat-chip">本轮召回 ${highlightCount}</span>` : ""),
      }),
      statCard({
        label: "平均置信度",
        value: activeMemory ? `${avgConfidence}%` : "--", unit: "",
        sub: `<span class="stat-chip">${activeMemory} 条生效记忆均值</span>`,
      }),
      statCard({
        label: "当前链路判断",
        value: decisionValue, unit: "",
        sub: decisionSub,
      }),
      statCard({
        label: "模型调用调度",
        value: activeCalls, unit: "个活动调用",
        sub: `<span class="stat-chip">运行 ${runningCalls}</span><span class="stat-chip">等待 ${waitingCalls}</span>` +
          `<span class="stat-chip">槽位 ${usedSlots}/${totalSlots}</span>`,
      }),
      statCard({
        label: "已观测调用",
        value: completedCalls, unit: "次成功",
        sub: `<span class="stat-chip">平均 ${esc(fmtMs(avgMs))}</span><span class="stat-chip">失败 ${failedCalls}</span>`,
      }),
    ];
    grid.innerHTML = cards.join("");
  }

  function renderMemoryArea(data, trace) {
    const memory = data.memory || {};
    const items = Array.isArray(memory.items) ? memory.items : [];
    const kinds = Array.isArray(memory.kinds) ? memory.kinds : [];
    const visibleKinds = kinds.filter((kind) => (kind.count || 0) > 0);
    if (state.filterKind !== "all" && !visibleKinds.some((kind) => kind.id === state.filterKind)) {
      state.filterKind = "all";
    }
    const highlightIds = highlightIdsFor(trace);
    const highlightSet = new Set(highlightIds);
    const query = state.search.trim().toLowerCase();
    const filtered = items.filter((item) => {
      if (state.filterKind !== "all" && item.kind !== state.filterKind) return false;
      if (!query) return true;
      const haystack = [
        item.title, item.content, item.kind_label, item.status_label,
        ...(item.tags || []), item.scope_label,
      ].join(" ").toLowerCase();
      return haystack.includes(query);
    });

    const filterKey = `${state.filterKind}|${query}`;
    const filterChanged = filterKey !== state.memoryFilterKey;
    state.memoryFilterKey = filterKey;

    const countEl = $("#memory-count");
    if (countEl) {
      countEl.textContent = filtered.length === items.length
        ? `${items.length} 条`
        : `${filtered.length} / ${items.length} 条`;
    }

    const filtersEl = $("#kind-filters");
    if (filtersEl) {
      const chipKey = JSON.stringify([state.filterKind, visibleKinds.map((kind) => [kind.id, kind.count]), items.length]);
      if (chipKey !== state.sig.filters) {
        state.sig.filters = chipKey;
        const allActive = state.filterKind === "all";
        const chips = [`
          <button type="button" class="filter-chip ${allActive ? "is-active" : ""}" data-kind="all" data-tone="violet" aria-pressed="${allActive}">
            <span class="filter-dot"></span><span>全部</span><span class="filter-count">${items.length}</span>
          </button>`];
        for (const kind of visibleKinds) {
          const active = state.filterKind === kind.id;
          chips.push(`
            <button type="button" class="filter-chip ${active ? "is-active" : ""}" data-kind="${esc(kind.id)}" data-tone="${esc(kind.tone || "slate")}" aria-pressed="${active}">
              <span class="filter-dot"></span><span>${esc(kind.label)}</span><span class="filter-count">${kind.count}</span>
            </button>`);
        }
        filtersEl.innerHTML = chips.join("");
      }
    }

    const banner = $("#recalled-banner");
    if (banner) {
      if (highlightIds.length) {
        const shown = filtered.filter((item) => highlightSet.has(item.id)).length;
        banner.hidden = false;
        banner.innerHTML = `
          <span><strong>本轮召回 ${highlightSet.size} 条记忆</strong> · ${state.followLatest ? "来自最新链路" : `来自回放 ${shortTime(trace && trace.started_at)}`}</span>
          <span class="recalled-hint">${shown < highlightSet.size ? `当前筛选下显示 ${shown} 条` : "在列表中已标记"}</span>`;
      } else {
        banner.hidden = true;
      }
    }

    const grid = $("#memory-grid");
    const scroll = $("#memory-scroll");
    const empty = $("#memory-empty");
    if (!grid || !scroll || !empty) return;
    const cardKey = JSON.stringify([
      filterKey,
      highlightIds,
      filtered.map((item) => [item.id, item.updated_at, item.confidence, item.status, item.revision, item.highlight]),
    ]);
    const scrollTop = scroll.scrollTop;
    if (cardKey !== state.sig.cards) {
      state.sig.cards = cardKey;
      if (!filtered.length) {
        grid.replaceChildren();
      } else {
        const template = $("#memory-card-template");
        const fragment = document.createDocumentFragment();
        filtered.forEach((item) => {
          const node = template.content.firstElementChild.cloneNode(true);
          const recalled = highlightSet.has(item.id);
          node.dataset.tone = item.tone || "slate";
          node.classList.toggle("is-recalled", recalled);
          $(".kind-pill .kind-icon", node).textContent = item.icon || "•";
          $(".kind-pill .kind-label", node).textContent = item.kind_label || item.kind;
          const status = $(".status-pill", node);
          status.textContent = item.status_label || item.status;
          status.dataset.status = item.status || "active";
          $(".card-title", node).textContent = item.title || "";
          const content = $(".card-content", node);
          content.textContent = item.content || "未记录";
          content.title = item.content || "";
          const tags = $(".card-tags", node);
          (item.tags || []).forEach((tag) => {
            const span = document.createElement("span");
            span.className = "card-tag";
            span.textContent = tag;
            tags.appendChild(span);
          });
          if (!tags.children.length) tags.remove();
          $(".confidence-track span", node).style.width = `${item.confidence_pct || 0}%`;
          $(".confidence-value", node).textContent = `${item.confidence_pct || 0}%`;
          $(".card-scope", node).textContent = item.scope_label || "";
          $(".card-scope", node).title = item.scope_label || "";
          $(".card-meta", node).textContent = `#${shortId(item.id)} · rev ${item.revision || 1} · 更新于 ${relativeTime(item.updated_at)}`;
          fragment.appendChild(node);
        });
        grid.replaceChildren(fragment);
      }
      scroll.scrollTop = filterChanged ? 0 : scrollTop;
    }
    empty.hidden = filtered.length > 0;
    if (!filtered.length) {
      const title = $("#memory-empty p");
      const hint = $("#memory-empty span:last-child");
      if (!items.length) {
        title.textContent = "这里还没有记忆";
        hint.textContent = "对话中保存的事实和偏好会显示在这里。";
      } else {
        title.textContent = "没有符合条件的记忆";
        hint.textContent = "试试其他类别或关键词。";
      }
    }

    const foot = $("#memory-foot-summary");
    if (foot) {
      const stats = memory.stats || {};
      foot.textContent = stats.total
        ? `共 ${stats.total} 条 · 生效 ${stats.active || 0} · 待确认 ${stats.pending || 0} · 覆盖 ${visibleKinds.length} 类 · 平均置信度 ${stats.avg_confidence_pct || 0}%`
        : "记忆库为空 · 新记忆会自动出现在这里";
    }
  }

  function decisionExtraChips(decision) {
    const chips = [];
    if (!decision) return chips;
    const stateBefore = STATE_LABELS[decision.state_before] || decision.state_before;
    const proposed = STATE_LABELS[decision.proposed_state] || decision.proposed_state;
    if (decision.state_before || decision.proposed_state) {
      chips.push(`<span class="meta-pill" data-tone="sky">状态 ${esc(stateBefore || "—")} → ${esc(proposed || "—")}</span>`);
    }
    if (decision.model_attempted) {
      const tone = decision.model_evidence === "danger" ? "coral"
        : decision.model_evidence === "safe" ? "mint" : "amber";
      const evidence = EVIDENCE_LABELS[decision.model_evidence] || decision.model_evidence || "无结果";
      chips.push(`<span class="meta-pill" data-tone="${tone}">语义证据 · ${esc(evidence)}</span>`);
    }
    if (decision.pending_question) {
      const question = QUESTION_LABELS[decision.pending_question] || decision.pending_question;
      chips.push(`<span class="meta-pill" data-tone="amber">待确认 · ${esc(question)}</span>`);
    }
    return chips;
  }

  function detectionChips(detection) {
    const data = detection || {};
    const chips = [];
    if (data.route) chips.push(`route=${data.route}`);
    ["explicit", "passive", "ambiguous", "safe", "harm_thought", "current_death_wish", "hedge", "unresolved"]
      .forEach((key) => { if (data[key]) chips.push(key); });
    if (data.boundary) chips.push(`boundary=${data.boundary}`);
    return chips;
  }

  function renderPipeline(data, trace) {
    const pipeline = data.pipeline || {};
    const traces = Array.isArray(pipeline.traces) ? pipeline.traces : [];
    const followBtn = $("#follow-latest");
    if (followBtn) {
      followBtn.classList.toggle("is-active", state.followLatest);
      followBtn.setAttribute("aria-pressed", state.followLatest ? "true" : "false");
      followBtn.textContent = state.followLatest ? "跟随最新" : "正在回看";
    }
    const badge = $("#pipeline-badge");
    if (badge) {
      if (trace && trace.status === "error") {
        badge.textContent = "链路异常";
        badge.dataset.state = "error";
      } else if (trace && trace.status === "running") {
        badge.textContent = "对话进行中";
        badge.dataset.state = "running";
      } else if (pipeline.active) {
        badge.textContent = "新回合进行中";
        badge.dataset.state = "running";
      } else if (trace) {
        badge.textContent = "已完成";
        badge.dataset.state = "live";
      } else {
        badge.textContent = "暂无回合";
        badge.dataset.state = "idle";
      }
    }

    const tabsEl = $("#trace-tabs");
    if (tabsEl) {
      const shown = traces.slice(0, 7);
      const tabKey = JSON.stringify([
        state.followLatest, state.selectedTurnId,
        shown.map((item) => [item.turn_id, item.status, item.started_at, item.user_text]),
      ]);
      if (tabKey !== state.sig.traceTabs) {
        state.sig.traceTabs = tabKey;
        if (!shown.length) {
          tabsEl.innerHTML = "";
        } else {
          tabsEl.innerHTML = shown.map((item, index) => {
            const active = trace && trace.turn_id === item.turn_id;
            const label = `${index === 0 ? "最新" : shortTime(item.started_at)} · ${(item.user_text || "空消息").slice(0, 9)}`;
            return `
              <button type="button" class="trace-tab ${active ? "is-active" : ""}" role="tab"
                aria-selected="${active}" data-turn-id="${esc(item.turn_id)}" data-latest="${index === 0 ? "1" : "0"}"
                title="${esc(item.user_text || "")}">
                <span class="tab-dot" data-status="${esc(item.status)}"></span>
                <span class="tab-text">${esc(label)}</span>
              </button>`;
          }).join("");
        }
      }
    }

    const body = $("#trace-body");
    if (!body) return;
    if (!trace) {
      if (state.sig.pipelineBody !== "empty") {
        state.sig.pipelineBody = "empty";
        delete body.dataset.turnId;
        body.innerHTML = `
          <div class="empty-state compact">
            <p>暂无对话记录</p>
            <span>发送消息后，这里会显示安全判断、策略选择和回复生成。</span>
          </div>`;
      }
      return;
    }

    const bodyKey = JSON.stringify([
      trace.turn_id, trace.status, trace.started_at, trace.user_text_full,
      trace.decision, trace.meta, trace.plan, trace.reply_kind, trace.reply_preview,
      trace.stages, trace.status === "running" ? null : trace.elapsed_ms,
    ]);
    if (bodyKey === state.sig.pipelineBody) return;
    state.sig.pipelineBody = bodyKey;
    const scrollTop = body.dataset.turnId === trace.turn_id ? body.scrollTop : 0;
    body.dataset.turnId = trace.turn_id;

    const decision = trace.decision || {};
    const overridden = Boolean(decision.overridden);
    const detection = detectionChips(decision.detection);
    const extraDecision = decisionExtraChips(decision);
    const statusLabel = STATUS_LABELS[trace.status] || trace.status || "未知";
    const statusTone = trace.status === "error" ? "coral" : trace.status === "running" ? "violet" : "mint";
    const replyKindLabel = trace.response_detail || trace.reply_kind || "";
    const strategyLabel = STRATEGY_LABELS[trace.plan && trace.plan.strategy] || (trace.plan && trace.plan.strategy) || "";
    const sourceLabel = (trace.plan && trace.plan.source_label) || SOURCE_LABELS[trace.plan && trace.plan.source] || "";

    const metaPills = [
      `<span class="meta-pill" data-tone="violet">回合 #${esc(shortId(trace.turn_id))}</span>`,
      `<span class="meta-pill">${esc(shortTime(trace.started_at))}</span>`,
      `<span class="meta-pill" data-tone="${statusTone}">${esc(statusLabel)}</span>`,
      `<span class="meta-pill">耗时 ${elapsedSpan(trace.elapsed_ms || 0, trace.status === "running")}</span>`,
    ];
    if (replyKindLabel) metaPills.push(`<span class="meta-pill" data-tone="mint">${esc(replyKindLabel)}</span>`);
    if (strategyLabel) {
      metaPills.push(`<span class="meta-pill" data-tone="sky">${esc(strategyLabel)}${sourceLabel ? ` · ${esc(sourceLabel)}` : ""}</span>`);
    }
    if (trace.plan && trace.plan.paused) metaPills.push(`<span class="meta-pill" data-tone="amber">暂停追问</span>`);

    const stagesHtml = (trace.stages || []).map((stage) => {
      const status = stage.status || "pending";
      const extras = [];
      const meta = stage.meta || {};
      if (stage.key === "input" && meta.chars) {
        extras.push(`<span class="stage-chip">${esc(meta.chars)} 字符</span>`);
      }
      if (stage.key === "memory") {
        const ids = Array.isArray(meta.memory_ids) ? meta.memory_ids : [];
        ids.slice(0, 6).forEach((id) => extras.push(`<span class="stage-chip">记忆 #${esc(shortId(id))}</span>`));
        if (ids.length > 6) extras.push(`<span class="stage-chip">+${ids.length - 6} 条</span>`);
      }
      if (stage.key === "strategy" && meta.paused) {
        extras.push(`<span class="stage-chip">暂停追问</span>`);
      }
      if (stage.key === "generation" && status === "active") {
        extras.push(`<span class="stage-chip">模型调用中</span>`);
      }
      const detail = stage.detail || (status === "pending" ? "等待执行" : status === "skipped" ? "本轮未经过" : "");
      const replyPreview = stage.key === "response" ? (meta.reply_preview || trace.reply_preview || "") : "";
      return `
        <div class="stage-item" data-status="${esc(status)}">
          <span class="stage-dot" aria-hidden="true"></span>
          <div class="stage-content">
            <div class="stage-head">
              <span class="stage-name">${esc(stage.label || stage.key)}</span>
              <span class="stage-state">${esc(STATUS_LABELS[status] || status)}</span>
            </div>
            ${detail ? `<div class="stage-detail">${esc(detail)}</div>` : ""}
            ${extras.length ? `<div class="stage-extra">${extras.join("")}</div>` : ""}
            ${replyPreview ? `<div class="stage-reply">“${esc(replyPreview)}”</div>` : ""}
          </div>
        </div>`;
    }).join("");

    body.innerHTML = `
      <div class="trace-user" title="${esc(trace.user_text_full || trace.user_text || "")}">
        <span class="user-label">用户输入</span>
        <span class="user-text">${esc(trace.user_text_full || trace.user_text || "（空消息）")}</span>
      </div>
      <div class="trace-meta-row">${metaPills.join("")}</div>
      <div class="decision-card ${overridden ? "is-override" : ""}">
        <div class="decision-top">
          <span class="decision-caption">安全判断</span>
          ${overridden
            ? `<span class="meta-pill" data-tone="amber">模型证据改写规则判断</span>`
            : `<span class="meta-pill" data-tone="mint">规则优先链路</span>`}
        </div>
        <div class="decision-main">
          <span class="decision-action">${esc(decision.action_label || ACTION_LABELS[decision.action] || "等待判断")}</span>
          <span class="decision-reason">${esc(decision.reason_label || "")}</span>
        </div>
        <div class="decision-compare">
          <div class="compare-cell">
            <label>规则初判</label>
            <strong>${esc(decision.base_action_label || ACTION_LABELS[decision.base_action] || "—")}</strong>
          </div>
          <span class="compare-arrow" aria-hidden="true">→</span>
          <div class="compare-cell is-final">
            <label>最终选择</label>
            <strong>${esc(decision.action_label || ACTION_LABELS[decision.action] || "等待判断")}</strong>
          </div>
        </div>
        ${(extraDecision.length || detection.length) ? `
          <div class="judgement-chips">
            ${extraDecision.join("")}
            ${detection.map((item) => `<span class="stage-chip">${esc(item)}</span>`).join("")}
          </div>` : ""}
      </div>
      <div class="stage-list">${stagesHtml}</div>`;
    body.scrollTop = scrollTop;
  }

  function renderCalls(data) {
    const calls = data.calls || {};
    const stats = calls.stats || {};
    const admission = data.admission || {};
    const capacityLabel = $("#capacity-label");
    const capacityFill = $("#capacity-fill");
    const used = admission.used || 0;
    const slots = admission.slots || 0;
    if (capacityLabel) capacityLabel.textContent = `${used} / ${slots}`;
    if (capacityFill) capacityFill.style.width = `${slots ? Math.min(100, (used / slots) * 100) : 0}%`;

    const summaryEl = $("#calls-summary");
    const lanesEl = $("#lanes");
    const recentEl = $("#recent-calls");
    const recentMeta = $("#recent-meta");
    const lanes = Array.isArray(calls.lanes) ? calls.lanes : [];
    const recent = Array.isArray(calls.recent) ? calls.recent : [];
    const callKey = JSON.stringify([
      stats, admission.used, admission.slots,
      lanes.map((lane) => [
        lane.category, lane.running, lane.waiting, lane.completed,
        (lane.active || []).map((job) => [job.id, job.status, job.label, job.detail]),
        (lane.queued || []).map((job) => [job.id, job.detail]),
      ]),
      recent.map((item) => [item.id, item.ok, item.duration_ms, item.finished_at, item.detail]),
    ]);
    if (callKey === state.sig.calls) return;
    state.sig.calls = callKey;

    if (summaryEl) {
      summaryEl.innerHTML = [
        `<span class="summary-pill is-active"><span class="dot"></span>活动 ${esc(stats.active_count || 0)}</span>`,
        `<span class="summary-pill"><span class="dot"></span>运行 ${esc(stats.running_count || 0)}</span>`,
        `<span class="summary-pill"><span class="dot"></span>等待 ${esc(stats.waiting_count || 0)}</span>`,
        `<span class="summary-pill is-ok"><span class="dot"></span>成功 ${esc(stats.completed || 0)}</span>`,
        `<span class="summary-pill is-bad"><span class="dot"></span>失败 ${esc(stats.failed || 0)}</span>`,
        `<span class="summary-pill"><span class="dot"></span>均值 ${esc(fmtMs(stats.avg_ms || 0))}</span>`,
      ].join("");
    }

    if (lanesEl) {
      lanesEl.innerHTML = lanes.map((lane) => {
        const jobs = [...(lane.active || []), ...(lane.queued || [])];
        const busy = jobs.length > 0;
        const counts = [];
        if (lane.running) counts.push(`<span class="lane-count is-running">运行 ${lane.running}</span>`);
        if (lane.waiting) counts.push(`<span class="lane-count is-waiting">等待 ${lane.waiting}</span>`);
        if (lane.completed) counts.push(`<span class="lane-count">完成 ${lane.completed}</span>`);
        const jobsHtml = jobs.length ? jobs.map((job) => {
          const status = job.status || "running";
          const statusLabel = CALL_STATUS_LABELS[status] || status;
          const elapsedValue = job.elapsed_ms != null ? job.elapsed_ms : 0;
          return `
            <div class="lane-job" data-status="${esc(status)}" title="${esc(job.detail || "")}">
              <span class="job-state">${esc(statusLabel)}</span>
              <span class="job-label">${esc(job.label || lane.label)}</span>
              <span class="job-detail">${esc(job.detail || "")}</span>
              <span class="job-elapsed">${elapsedSpan(elapsedValue, true)}</span>
            </div>`;
        }).join("") : `<div class="lane-idle-text">暂无任务</div>`;
        return `
          <div class="lane ${busy ? "is-busy" : "is-idle"}" data-tone="${esc(lane.tone || "slate")}">
            <div class="lane-head">
              <span class="lane-indicator"></span>
              <span class="lane-name">${esc(lane.label)}</span>
                <div class="lane-counts">${counts.join("")}</div>
            </div>
            <div class="lane-jobs">${jobsHtml}</div>
          </div>`;
      }).join("");
    }

    if (recentEl) {
      recentEl.innerHTML = recent.length ? recent.map((item) => `
        <div class="recent-item" data-tone="${esc(item.tone || "slate")}" title="${esc(`${item.label || ""}${item.detail ? " · " + item.detail : ""} · ${shortTime(item.finished_at)}`)}">
          <span class="recent-cat">${esc(item.category_short || item.category_label || item.category)}</span>
          <span class="recent-desc"><strong>${esc(item.label || "")}</strong><span>${esc(item.detail || "")}</span></span>
          <span class="recent-ms">${esc(fmtMs(item.duration_ms || 0))}</span>
          <span class="recent-dot ${item.ok ? "" : "is-bad"}" title="${item.ok ? "成功" : "失败"}"></span>
        </div>`).join("") : `<div class="recent-empty">暂无已完成的模型调用</div>`;
    }
    if (recentMeta) {
      recentMeta.textContent = `累计 ${stats.completed || 0} 次成功 · 平均 ${fmtMs(stats.avg_ms || 0)}`;
    }
  }

  function renderFooter(data) {
    const system = data.system || {};
    const notice = $("#readonly-notice");
    if (notice) notice.textContent = data.read_only_notice || "只读观测 · 不修改任何记忆与会话";
    const chipsEl = $("#system-chips");
    if (chipsEl) {
      const chips = [
        { label: system.mode_label || "模型服务", on: true },
        { label: "流式预览", on: Boolean(system.preview_enabled) },
        { label: "结构化安全", on: Boolean(system.structured_safety) },
        { label: "记忆提取", on: Boolean(system.extraction_enabled) },
        { label: "会话摘要", on: Boolean(system.summary_enabled) },
        { label: "记忆召回", on: Boolean(system.recall_enabled) },
        { label: `会话 ${system.session_count || 0}`, on: true },
        { label: "只读接口", on: true },
      ];
      const key = chips.map((chip) => `${chip.label}:${chip.on}`).join("|");
      if (key !== state.sig.footer) {
        state.sig.footer = key;
        chipsEl.innerHTML = chips.map((chip) => (
          `<span class="system-chip ${chip.on ? "is-on" : ""}" title="${chip.on ? "运行中" : "未启用"}"><span class="dot"></span>${esc(chip.label)}</span>`
        )).join("");
      }
    }
    const meta = $("#footer-meta");
    if (meta) {
      meta.textContent = state.lastSuccessAt
        ? `同步于 ${shortTime(state.lastSuccessAt.toISOString())} · 每 ${(POLL_MS / 1000).toFixed(1)}s 只读刷新`
        : "等待首次同步";
    }
  }

  function tickElapsed() {
    const now = performance.now();
    $$(".js-elapsed").forEach((el) => {
      const base = Number(el.dataset.base || 0);
      const at = Number(el.dataset.at || now);
      const running = el.dataset.running === "1";
      const value = running ? base + Math.max(0, now - at) : base;
      el.textContent = fmtMs(value);
    });
  }

  function updateFullscreenButton() {
    const btn = $("#fullscreen-btn");
    if (!btn) return;
    const active = Boolean(document.fullscreenElement);
    btn.title = active ? "退出全屏" : "全屏展示";
    btn.setAttribute("aria-label", active ? "退出全屏" : "全屏展示");
  }

  function bindEvents() {
    const accountSelect = $("#account-select");
    if (accountSelect) {
      accountSelect.addEventListener("change", () => {
        state.accountId = accountSelect.value || "default";
        localStorage.setItem("board-account", state.accountId);
        restartPolling();
      });
    }
    const search = $("#memory-search");
    if (search) {
      search.addEventListener("input", () => {
        state.search = search.value || "";
        if (state.data) renderMemoryArea(state.data, selectedTrace(state.data));
      });
    }
    const filters = $("#kind-filters");
    if (filters) {
      filters.addEventListener("click", (event) => {
        const button = event.target.closest(".filter-chip");
        if (!button) return;
        state.filterKind = button.dataset.kind || "all";
        if (state.data) renderMemoryArea(state.data, selectedTrace(state.data));
      });
    }
    const tabs = $("#trace-tabs");
    if (tabs) {
      tabs.addEventListener("click", (event) => {
        const button = event.target.closest(".trace-tab");
        if (!button) return;
        if (button.dataset.latest === "1") {
          state.followLatest = true;
          state.selectedTurnId = null;
        } else {
          state.followLatest = false;
          state.selectedTurnId = button.dataset.turnId || null;
        }
        if (state.data) render();
      });
    }
    const followBtn = $("#follow-latest");
    if (followBtn) {
      followBtn.addEventListener("click", () => {
        state.followLatest = true;
        state.selectedTurnId = null;
        if (state.data) render();
      });
    }
    const fullscreenBtn = $("#fullscreen-btn");
    if (fullscreenBtn) {
      fullscreenBtn.addEventListener("click", async () => {
        try {
          if (document.fullscreenElement) {
            await document.exitFullscreen();
          } else {
            await document.documentElement.requestFullscreen();
          }
        } catch (error) {
          console.warn("Fullscreen unavailable", error);
        }
      });
    }
    document.addEventListener("fullscreenchange", updateFullscreenButton);
  }

  async function resolveInitialAccount() {
    const stored = localStorage.getItem("board-account") || state.accountId || "";
    state.accountId = "";
    try {
      const response = await fetch("/api/accounts", { cache: "no-store" });
      if (response.ok) {
        const payload = await response.json();
        const accounts = (payload && payload.data && payload.data.accounts) || [];
        if (stored && accounts.some((item) => item.id === stored)) {
          state.accountId = stored;
        } else {
          const preferred = accounts.find((item) => /演示/.test(item.name || ""))
            || accounts.find((item) => item.id !== "default")
            || accounts[0];
          if (preferred && preferred.id) state.accountId = preferred.id;
        }
      }
    } catch (error) {
      // 读取失败时退回默认账号，不阻塞看板。
    }
    if (!state.accountId) state.accountId = stored || "default";
  }

  async function init() {
    setInterval(tickElapsed, 250);
    bindEvents();
    updateFullscreenButton();
    const grid = $("#stat-grid");
    if (grid) {
      const skeletonLabels = ["记忆总量", "平均置信度", "当前链路判断", "模型调用调度", "已观测调用"];
      grid.innerHTML = skeletonLabels.map((label) => `
        <article class="stat-card">
          <div class="stat-label">${label}</div>
          <div class="stat-value">--</div>
          <div class="stat-sub"><span class="stat-chip">正在同步观测数据</span></div>
        </article>`).join("");
    }
    resolveInitialAccount().then(refresh);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
