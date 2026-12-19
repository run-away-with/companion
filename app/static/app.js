"use strict";

const byId = (id) => document.getElementById(id);
const chatInput = byId("message");
const messages = byId("messages");
const thread = element("div", "", "thread");
messages.append(thread);
const narrowScreen = matchMedia("(max-width: 640px)");
const compactScreen = matchMedia("(max-width: 960px)");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const graphemes = typeof Intl.Segmenter === "function" ? new Intl.Segmenter("zh", {granularity: "grapheme"}) : null;
const inFlight = new Map();
const drafts = new Map();
const failedRequests = new Map();
const views = new Map();
const retryUntil = new Map();
const memoryDrawer = byId("memory-drawer");
let connected = false;
let reconnecting = false;
let reconnectTimer;
let reconnectAttempts = 0;
let inputLimit = 12000;
let inputLength = 0;
let healthMode = "";
let memoryBusy = false;
let memoryLoad = 0;
let activeSession = null;
let chatLoad = 0;
let sessionChange = 0;
let sessions = [];
let turns = [];
let starting = false;
let loadingChat = false;
let strategyChoice = "auto";
let completeTyping = null;
window.__xiaobanMetrics = {latest: null};

async function api(path, method = "GET", body, headers = {}) {
  const options = {method, headers};
  if (body !== undefined) {
    options.headers = {...headers, "Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  let response;
  let result;
  try {
    response = await fetch("/api" + path, options);
    result = await response.json();
  } catch {
    setConnection("offline");
    queueReconnect();
    throw new Error("暂时连不上小伴。连接恢复后，可以继续这段对话。");
  }
  if (!response.ok) {
    const error = result?.error;
    throw Object.assign(new Error(error?.message ?? "本地请求失败，可以稍后重试。"), {code: error?.code});
  }
  if (!result?.data) throw new Error("小伴收到的服务响应不完整，可以重试。");
  return result.data;
}

function setConnection(state) {
  connected = state === "ok";
  const mode = byId("mode");
  mode.dataset.state = state;
  mode.textContent = connected ? healthMode : state === "connecting" ? "正在连接" : "连接中断";
  byId("reconnect").hidden = state !== "offline";
  byId("new-session").disabled = !connected || starting;
  syncComposer();
}

function queueReconnect() {
  if (reconnecting || reconnectTimer || reconnectAttempts >= 3) return;
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = undefined;
    reconnectAttempts += 1;
    connect();
  }, 5000);
}

function createRequestId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // The page can still work if browser storage is disabled.
  }
}

function setSidebar(collapsed, persist = false) {
  byId("layout").classList.toggle("sidebar-collapsed", collapsed);
  const toggle = byId("sidebar-toggle");
  const label = collapsed ? "展开历史会话" : "收起历史会话";
  toggle.setAttribute("aria-expanded", String(!collapsed));
  toggle.setAttribute("aria-label", label);
  toggle.title = label;
  byId("history-content").inert = collapsed;
  if (persist) remember("companion-sidebar", collapsed ? "collapsed" : "expanded");
}

function sidebarCollapsed() {
  return byId("layout").classList.contains("sidebar-collapsed");
}

function notice(text = "", error = false) {
  const node = byId("chat-status");
  node.textContent = text;
  node.hidden = !text;
  node.dataset.error = String(error);
}

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function icon(className) {
  const node = element("span", "", className);
  node.setAttribute("aria-hidden", "true");
  return node;
}

function setStrategyChoice(value) {
  strategyChoice = value;
  for (const button of byId("strategy-choice").querySelectorAll("[data-strategy]")) {
    button.setAttribute("aria-pressed", String(button.dataset.strategy === value));
  }
}

function syncComposer() {
  byId("send").disabled = !connected || !activeSession || starting || loadingChat || inFlight.has(activeSession) ||
    inputLength > inputLimit ||
    !chatInput.value.trim() || turns.some((turn) => turn.status === "pending");
}

function resizeComposer() {
  inputLength = Array.from(chatInput.value.trim()).length;
  const count = byId("input-count");
  count.hidden = inputLength < inputLimit * .8;
  count.dataset.error = String(inputLength > inputLimit);
  count.textContent = `${inputLength.toLocaleString("zh-CN")} / ${inputLimit.toLocaleString("zh-CN")}` +
    (inputLength > inputLimit ? " · 超出单条长度，可以分段发送" : "");
  chatInput.style.height = "auto";
  chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + "px";
  syncComposer();
}

function renderSessions() {
  const nav = byId("session-list");
  nav.replaceChildren();
  for (const session of sessions) {
    const button = element("button", "", "session-button");
    button.type = "button";
    button.title = session.title;
    if (session.id === activeSession) button.setAttribute("aria-current", "true");
    button.append(icon("icon icon-chat"), element("span", session.title, "session-label"));
    button.addEventListener("click", () => {
      if (narrowScreen.matches) setSidebar(true, true);
      selectSession(session.id);
    });
    nav.append(button);
  }
}

function setTitle(title) {
  const node = byId("chat-title");
  node.textContent = title ?? "";
  node.hidden = !title || title === "新对话";
  byId("chat").setAttribute("aria-label", node.hidden ? "小伴对话" : title);
}

function nearBottom() {
  return messages.scrollHeight - messages.clientHeight - messages.scrollTop < 64;
}

function typeReply(bubble, reply) {
  const parts = graphemes ? Array.from(graphemes.segment(reply), (part) => part.segment) : Array.from(reply);
  const duration = Math.min(2600, parts.length * 26);
  const visual = element("span");
  visual.setAttribute("aria-hidden", "true");
  const caret = icon("typing-caret");
  const reveal = element("button", "显示全文", "quiet-button reveal");
  reveal.type = "button";
  bubble.after(reveal);
  bubble.append(visual, caret);
  visual.textContent = parts[0];
  const start = performance.now();
  let frame;
  const finish = () => {
    cancelAnimationFrame(frame);
    bubble.textContent = reply;
    if (document.activeElement === reveal) {
      bubble.tabIndex = -1;
      bubble.focus({preventScroll: true});
    }
    reveal.remove();
    completeTyping = null;
  };
  reveal.addEventListener("click", finish);
  completeTyping = finish;

  function advance(now) {
    const follow = nearBottom();
    const offset = Math.max(1, Math.floor((now - start) * parts.length / duration));
    if (offset >= parts.length) {
      finish();
    } else {
      visual.textContent = parts.slice(0, offset).join("");
      frame = requestAnimationFrame(advance);
    }
    if (follow) messages.scrollTop = messages.scrollHeight;
  }
  frame = requestAnimationFrame(advance);
}

function assistantMessage(turn, isLast, animateRequestId) {
  const safety = turn.reply_kind === "referral" || turn.reply_kind === "clarify";
  const boundary = turn.reply_kind === "boundary";
  const row = element("div", "", "message-row assistant-row");
  const card = element("div", "", "assistant-card");
  if (safety) card.classList.add("safety-card");
  if (boundary) card.classList.add("boundary-card");
  row.append(icon("brand-mark"), card);
  if (turn.memory_receipt) card.append(element("p", turn.memory_receipt, "turn-status"));

  if (turn.reply_text) {
    if (safety) card.append(element("span", "安全支持", "turn-status safety-label"));
    if (boundary) card.append(element("span", "边界提醒", "turn-status boundary-label"));
    const animate = turn.client_request_id === animateRequestId && turn.reply_kind === "normal" &&
      !reducedMotion.matches;
    const bubble = element("div", animate ? "" : turn.reply_text, "bubble assistant");
    card.append(bubble);
    return {row, bubble, animate};
  } else if (turn.status === "failed") {
    const line = element("p", "未收到回复。", "turn-status");
    if (isLast) {
      const retry = element("button", "重试", "retry-button");
      const session = activeSession;
      retry.type = "button";
      retry.addEventListener("click", () => sendTurn(session, {
        client_request_id: turn.client_request_id,
        user_text: turn.user_text,
        strategy_choice: turn.strategy_choice ?? "auto",
      }));
      line.append(retry);
    }
    card.append(line);
  } else {
    const waiting = element("p", "小伴正在回复", "turn-status waiting");
    const dots = icon("waiting-dots");
    dots.textContent = "…";
    waiting.append(dots);
    card.append(waiting);
  }
  return {row};
}

function renderChat(animateRequestId = null, jumpToLatest = false, startedAt = null) {
  const follow = jumpToLatest || nearBottom();
  const top = messages.scrollTop;
  const pending = inFlight.get(activeSession);
  const displayed = [...turns];
  const local = pending ? {...pending, status: "pending"} : failedRequests.get(activeSession);
  if (local) {
    const index = displayed.findIndex((turn) => turn.client_request_id === local.client_request_id);
    if (index === -1) displayed.push(local);
    else if (pending || displayed[index].status === "failed") displayed[index] = local;
  }
  byId("chat-body").classList.toggle("is-empty", displayed.length === 0);
  const live = new Set(displayed.map((turn) => turn.client_request_id));
  for (const [id, view] of views) {
    if (!live.has(id)) {
      view.pair.remove();
      views.delete(id);
    }
  }
  let arrival = null;
  for (const [index, turn] of displayed.entries()) {
    const id = turn.client_request_id;
    let view = views.get(id);
    if (!view) {
      const pair = element("div", "", "turn-pair");
      const user = element("div", "", "message-row from-user");
      user.append(element("div", turn.user_text, "bubble user"));
      pair.append(user);
      view = {pair};
      views.set(id, view);
    }
    if (turn.id) view.pair.dataset.turnId = turn.id;
    const isLast = index === displayed.length - 1;
    const revision = JSON.stringify([turn.reply_text, turn.memory_receipt, turn.status, turn.reply_kind, turn.status === "failed" && isLast]);
    if (revision !== view.revision) {
      const next = assistantMessage(turn, isLast, animateRequestId);
      if (view.row) view.row.replaceWith(next.row);
      else view.pair.append(next.row);
      view.row = next.row;
      view.revision = revision;
      if (id === animateRequestId && next.bubble) arrival = {...next, turn};
    }
    const retry = view.row.querySelector(".retry-button");
    if (retry) retry.disabled = !connected || inFlight.has(activeSession) || performance.now() < (retryUntil.get(id) ?? 0);
    if (thread.children[index] !== view.pair) thread.insertBefore(view.pair, thread.children[index] ?? null);
  }
  messages.scrollTop = follow ? messages.scrollHeight : top;
  if (arrival) {
    completeTyping?.();
    byId("reply-announcement").textContent = arrival.turn.reply_text;
    if (arrival.animate) typeReply(arrival.bubble, arrival.turn.reply_text);
    if (startedAt !== null) {
      requestAnimationFrame((now) => {
        if (arrival.bubble.isConnected && arrival.bubble.textContent.trim() && arrival.bubble.getClientRects().length) {
          window.__xiaobanMetrics.latest = {
            request_id: animateRequestId, first_visible_ms: Math.max(0, now - startedAt),
          };
        }
      });
    }
  }
  syncComposer();
}

async function refreshSessions() {
  ({sessions} = await api("/sessions"));
  renderSessions();
}

function pollPending(id, revision) {
  if (id !== activeSession || inFlight.has(id) || !turns.some((turn) => turn.status === "pending")) return;
  window.setTimeout(() => {
    if (id === activeSession && revision === chatLoad && !inFlight.has(id)) {
      loadChat(id).catch((error) => {
        if (id === activeSession) notice(error.message, true);
      });
    }
  }, 800);
}

async function loadChat(id, animateRequestId = null, jumpToLatest = false) {
  const revision = ++chatLoad;
  const data = await api("/sessions/" + id);
  if (id !== activeSession || revision !== chatLoad) return;
  const latest = new Map(turns.map((turn) => [turn.client_request_id, turn]));
  for (const turn of data.turns) {
    const current = latest.get(turn.client_request_id);
    if (!current || current.updated_at <= turn.updated_at) latest.set(turn.client_request_id, turn);
  }
  turns = Array.from(latest.values()).sort((left, right) => left.seq - right.seq);
  const failed = failedRequests.get(id);
  if (failed && turns.some((turn) => turn.client_request_id === failed.client_request_id)) failedRequests.delete(id);
  setTitle(data.session.title === "新对话" && turns.length
    ? sessions.find((session) => session.id === id)?.title ?? data.session.title
    : data.session.title);
  renderChat(animateRequestId, jumpToLatest);
  pollPending(id, revision);
}

async function selectSession(id, throwOnFailure = false) {
  if (activeSession === id) return;
  if (activeSession) drafts.set(activeSession, chatInput.value);
  completeTyping?.();
  thread.replaceChildren();
  views.clear();
  const change = ++sessionChange;
  activeSession = id;
  loadingChat = true;
  turns = [];
  chatInput.value = drafts.get(id) ?? "";
  resizeComposer();
  remember("companion-session", id);
  setTitle(sessions.find((session) => session.id === id)?.title);
  notice();
  renderSessions();
  renderChat();
  try {
    await loadChat(id, null, true);
  } catch (error) {
    if (throwOnFailure) throw error;
    if (change === sessionChange) notice(error.message, true);
  } finally {
    if (change === sessionChange) {
      loadingChat = false;
      syncComposer();
    }
  }
}

async function newSession(throwOnFailure = false) {
  if (starting || !connected || loadingChat) return;
  if (activeSession && !turns.length && !inFlight.has(activeSession) && !failedRequests.has(activeSession)) {
    chatInput.focus();
    return;
  }
  starting = true;
  byId("new-session").disabled = true;
  syncComposer();
  try {
    const {session} = await api("/sessions", "POST", {});
    sessions.unshift(session);
    await selectSession(session.id, throwOnFailure);
  } catch (error) {
    if (throwOnFailure) throw error;
    notice(error.message, true);
  } finally {
    starting = false;
    byId("new-session").disabled = !connected;
    syncComposer();
  }
}

async function sendTurn(id, body, startedAt = performance.now()) {
  if (!connected || !id || inFlight.has(id)) return;
  completeTyping?.();
  failedRequests.delete(id);
  inFlight.set(id, body);
  if (id === activeSession) {
    notice();
    byId("reply-announcement").textContent = "小伴正在回复。";
    renderChat(null, true);
  }

  let failure;
  let savedTurn;
  try {
    ({turn: savedTurn} = await api("/sessions/" + id + "/turns", "POST", body));
    if (!savedTurn) throw new Error("小伴暂未收到这轮回复，可以重试。");
  } catch (error) {
    failure = error;
  }
  inFlight.delete(id);
  if (failure) {
    failedRequests.set(id, {...body, status: "failed"});
    retryUntil.set(body.client_request_id, performance.now() + 2000);
    window.setTimeout(() => {
      retryUntil.delete(body.client_request_id);
      if (id === activeSession) renderChat();
    }, 2000);
  }
  if (id === activeSession) {
    if (savedTurn) {
      turns = [...turns.filter((turn) => turn.client_request_id !== body.client_request_id), savedTurn]
        .sort((left, right) => left.seq - right.seq);
      if (savedTurn.seq === 1) setTitle(Array.from(savedTurn.user_text).slice(0, 20).join(""));
      renderChat(savedTurn.client_request_id, false, startedAt);
    } else {
      notice(failure.message, true);
      renderChat();
      if (connected) loadChat(id).catch(() => {});
    }
  }
  if (connected) refreshSessions().catch(() => {});
}

const strategyLabels = {listen: "先听我说", reflect: "帮我梳理感受", next_step: "一起想下一步"};
const dimensions = {style: "交流风格", interests: "兴趣", personality_traits: "性格倾向"};

function memoryNotice(text = "", error = false) {
  const status = byId("memory-status");
  status.textContent = text;
  status.hidden = !text;
  status.dataset.error = String(error);
}

function memoryButton(label, action) {
  const button = element("button", label, "quiet-button");
  button.type = "button";
  button.addEventListener("click", action);
  return button;
}

function memoryOptions(values, selected, label) {
  const select = element("select");
  select.setAttribute("aria-label", label);
  for (const [value, text] of Object.entries(values)) select.add(new Option(text, value, false, value === selected));
  return select;
}

async function changeMemory(path, method, body, message, headers) {
  if (memoryBusy) return;
  memoryBusy = true;
  const content = byId("memory-content");
  content.inert = true;
  try {
    await api(path, method, body, headers);
    await loadMemories(message);
  } catch (error) {
    memoryNotice(error.message, true);
  } finally {
    memoryBusy = false;
    content.inert = false;
  }
}

function appendSource(container, entry) {
  if (!entry.source_session_id || !entry.source_turn_id) return;
  container.append(memoryButton("查看来源", async () => {
    memoryDrawer.close();
    await selectSession(entry.source_session_id);
    const origin = views.size && thread.querySelector(`[data-turn-id="${entry.source_turn_id}"]`);
    if (!origin) return;
    origin.tabIndex = -1;
    origin.focus({preventScroll: true});
    origin.scrollIntoView({block: "center"});
  }));
}

function appendDelete(container, path, label = "删除", headers) {
  const button = memoryButton(label, () => {
    const remove = memoryButton("确认删除", () => changeMemory(path, "DELETE", undefined, "已删除。", headers));
    const cancel = memoryButton("取消", () => {
      prompt.replaceWith(button);
      button.focus();
    });
    const prompt = element("span", "", "delete-confirm");
    prompt.append(remove, cancel);
    button.replaceWith(prompt);
    remove.focus();
  });
  container.append(button);
}

const memoryTypes = {
  user_profile: ["用户画像", "value"],
  companionship_preference: ["陪伴偏好", "preference_value"],
  personal_fact: ["个人事实", "fact_value"],
  interaction_boundary: ["互动边界", "boundary_value"],
};

function appendStructuredMemories(groups, items, extractions, labels = {}) {
  const extractionLabels = {
    waiting: "等待整理", running: "正在整理",
    accumulated: "已自动整理，候选会按证据积累并自动生效",
    empty: "没有找到可保存的内容", interrupted: "整理未完成",
  };
  if (extractions.length) {
    const progress = element("section", "", "memory-group");
    progress.append(element("h3", "记忆整理进度"));
    for (const task of extractions) {
      progress.append(element("p", extractionLabels[task.status] ?? "整理未完成", "memory-meta"));
    }
    progress.append(memoryButton("刷新进度", () => loadMemories()));
    groups.push(progress);
  }
  const states = {
    active: "已生效记忆",
    pending: "积累中的候选记忆（达到阈值自动生效）",
    conflict_pending: "竞争中的候选记忆（分数更高时自动切换）",
  };
  for (const [state, title] of Object.entries(states)) {
    const visible = items.filter((item) => item.status === state && memoryTypes[item.kind]);
    if (!visible.length) continue;
    const group = element("section", "", "memory-group");
    group.append(element("h3", title));
    for (const item of visible) {
      const [type, valueField] = memoryTypes[item.kind];
      const row = element("div", "", "memory-entry");
      const actions = element("div", "", "memory-actions");
      const path = "/memory-items/" + item.id;
      if (item.controls_storage) {
        row.append(element("p", item.payload[valueField]));
        appendSource(actions, item);
        appendDelete(actions, path, "解除限制", {"If-Match": String(item.revision)});
        row.append(actions);
        group.append(row);
        continue;
      }
      const scopedLength = item.kind === "companionship_preference"
        && item.payload.preference_type === "communication_style"
        && item.scope_key !== "global";
      const scopedLabel = item.scope_key === "technical" ? "技术话题的回复篇幅" : "倾诉时的回复篇幅";
      const profileLabels = item.kind === "user_profile" ? labels[item.payload.dimension] : null;
      const optionValues = profileLabels ?? (scopedLength ? {brief: "简短", detailed: "详细"} : null);
      const title = scopedLength ? scopedLabel
        : item.kind === "user_profile" ? (dimensions[item.payload.dimension] ?? (labels && Object.keys(profileLabels ?? {}).length ? type : type))
        : type;
      row.append(element("p", title));
      if (typeof item.confidence === "number") {
        row.append(element("p", `当前可信度 ${item.confidence.toFixed(2)}`, "memory-meta"));
      }
      if (state !== "active") {
        row.append(element("p", item.payload[valueField]));
        appendSource(actions, item);
        appendDelete(actions, path, "丢弃", {"If-Match": String(item.revision)});
        row.append(actions);
        group.append(row);
        continue;
      }
      const value = optionValues ? memoryOptions(optionValues, item.payload[valueField], "更正" + title) : element("input");
      if (!optionValues) {
        value.type = "text";
        value.value = item.payload[valueField];
        value.maxLength = item.semantic ? 16 : 80;
        value.setAttribute("aria-label", "更正" + title);
      }
      actions.append(value);
      actions.append(memoryButton("更新", () => {
        const text = value.value.trim();
        const changed = text !== item.payload[valueField];
        const body = {action: changed ? "correct" : "confirm", revision: item.revision};
        if (changed) body.payload = {...item.payload, [valueField]: text};
        return changeMemory(path, "PATCH", body, "已保存。");
      }));
      appendSource(actions, item);
      appendDelete(actions, path, "删除", {"If-Match": String(item.revision)});
      row.append(actions);
      group.append(row);
    }
    groups.push(group);
  }
}

async function loadMemories(message) {
  const revision = ++memoryLoad;
  const content = byId("memory-content");
  memoryNotice("正在读取记忆…");
  try {
    const [{preferences}, {items = [], labels = {}, extractions = []}] =
      await Promise.all([api("/preferences"), api("/memory-items")]);
    if (!memoryDrawer.open || revision !== memoryLoad) return;
    const preference = preferences.preferred_strategy;
    const strategy = element("section", "", "memory-group");
    strategy.append(element("h3", "陪伴方式"));
    const row = element("div", "", "memory-entry");
    if (!preference) row.append(element("p", "还没有保存长期陪伴偏好。", "memory-meta"));
    const select = memoryOptions(strategyLabels, preference?.value ?? "listen", "长期陪伴方式");
    const actions = element("div", "", "memory-actions");
    const path = "/preferences/preferred_strategy";
    actions.append(select, memoryButton(preference ? "更新" : "保存", () => changeMemory(
      path, "PUT", {value: select.value},
      "已保存。下一轮对话将使用更新后的偏好。",
    )));
    if (preference) {
      appendSource(actions, preference);
      appendDelete(actions, path);
    }
    row.append(actions);
    strategy.append(row);

    const groups = [strategy];
    appendStructuredMemories(groups, items, extractions, labels);
    content.replaceChildren(...groups);
    memoryNotice(message);
  } catch (error) {
    if (memoryDrawer.open && revision === memoryLoad) {
      content.replaceChildren(memoryButton("重新读取", () => loadMemories()));
      memoryNotice(error.message, true);
    }
  }
}

byId("open-memory").addEventListener("click", () => {
  if (memoryDrawer.open) return;
  byId("memory-content").replaceChildren();
  memoryDrawer.showModal();
  loadMemories();
});
memoryDrawer.addEventListener("click", (event) => {
  if (event.target !== memoryDrawer) return;
  const box = memoryDrawer.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) {
    memoryDrawer.close();
  }
});

byId("sidebar-toggle").addEventListener("click", () => setSidebar(!sidebarCollapsed(), true));
byId("sidebar-scrim").addEventListener("click", () => setSidebar(true, true));
narrowScreen.addEventListener("change", (event) => {
  if (event.matches) setSidebar(true);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !memoryDrawer.open && narrowScreen.matches && !sidebarCollapsed()) {
    setSidebar(true, true);
    byId("sidebar-toggle").focus();
  }
});
byId("new-session").addEventListener("click", () => {
  if (narrowScreen.matches) setSidebar(true, true);
  newSession();
});
byId("starter-list").addEventListener("click", (event) => {
  const starter = event.target.closest("[data-prompt]");
  if (!starter) return;
  chatInput.value = starter.dataset.prompt;
  resizeComposer();
  chatInput.focus();
});
byId("strategy-choice").addEventListener("click", (event) => {
  const option = event.target.closest("[data-strategy]");
  if (!option) return;
  setStrategyChoice(option.dataset.strategy);
});
chatInput.addEventListener("input", resizeComposer);
chatInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
byId("composer").addEventListener("submit", (event) => {
  const startedAt = performance.now();
  event.preventDefault();
  const text = chatInput.value.trim();
  if (!text || byId("send").disabled) return;
  let requestId;
  try {
    requestId = createRequestId();
  } catch {
    notice("此浏览器无法创建发送请求。请用其他浏览器打开小伴。", true);
    return;
  }
  const body = {client_request_id: requestId, user_text: text, strategy_choice: strategyChoice};
  setStrategyChoice("auto");
  chatInput.value = "";
  resizeComposer();
  sendTurn(activeSession, body, startedAt);
});

async function connect() {
  if (reconnecting) return;
  reconnecting = true;
  clearTimeout(reconnectTimer);
  reconnectTimer = undefined;
  setConnection("connecting");
  try {
    const health = await api("/health");
    healthMode = health.model_provider === "mock" ? "本地模拟" : "本地模型";
    inputLimit = health.max_user_text_chars ?? inputLimit;
    await refreshSessions();
    const previous = stored("companion-session");
    const first = sessions.find((session) => session.id === previous) ?? sessions[0];
    notice();
    if (first && first.id === activeSession) await loadChat(first.id);
    else if (first) await selectSession(first.id, true);
    setConnection("ok");
    if (!first) await newSession(true);
    reconnectAttempts = 0;
    resizeComposer();
  } catch (error) {
    setConnection("offline");
    notice(error.message, true);
  } finally {
    reconnecting = false;
    if (!connected) queueReconnect();
    renderChat();
  }
}

byId("reconnect").addEventListener("click", () => {
  reconnectAttempts = 0;
  connect();
});
const savedSidebar = stored("companion-sidebar");
setSidebar(savedSidebar === null ? compactScreen.matches : savedSidebar === "collapsed");
connect();
