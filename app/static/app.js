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
let previewEnabled = false;
const drafts = new Map();
const failedRequests = new Map();
const views = new Map();
const retryUntil = new Map();
let connected = false;
let reconnecting = false;
let reconnectTimer;
let reconnectAttempts = 0;
let inputLimit = 12000;
let inputLength = 0;
let healthMode = "";
let activeAccount = stored("companion-account") || "default";
let activeSession = null;
// An account can be selected again while requests from its previous visit are still pending.
let accountEpoch = 0;
let listLoad = 0;
let chatLoad = 0;
let sessionChange = 0;
let sessions = [];
let turns = [];
let starting = false;
let loadingChat = false;
let strategyChoice = "auto";
let completeTyping = null;
const REVEAL_MS = 28;
window.__xiaobanMetrics = {latest: null};

async function api(path, method = "GET", body, headers = {}, signal) {
  const epoch = accountEpoch;
  const options = {method, headers: {"X-Account-Id": activeAccount, ...headers}, signal};
  if (body !== undefined) {
    options.headers = {...options.headers, "Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  let response;
  let result;
  try {
    response = await fetch("/api" + path, options);
    result = await response.json();
  } catch (error) {
    // The matching progress result or the local wait limit can end a POST.
    // Only an actual transport failure should take every session offline.
    if (epoch !== accountEpoch || (signal?.aborted && signal.reason?.name === "AbortError")) throw error;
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
  byId("new-account").disabled = !connected;
  byId("account-select").disabled = !connected;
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

function sessionStorageKey() {
  return `companion-session:${activeAccount}`;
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

function appendReplyInline(node, text, partial) {
  let offset = 0;
  for (const match of text.matchAll(/`([^`\n]+)`|\*\*([^*\n]+)\*\*/gu)) {
    node.append(text.slice(offset, match.index));
    node.append(match[1] !== undefined ? element("code", match[1]) : element("strong", match[2]));
    offset = match.index + match[0].length;
  }
  const tail = text.slice(offset);
  // While typing, a bold delimiter may arrive before its closing delimiter.
  const openBold = partial ? /\*\*([^*\n]*)\*?$/u.exec(tail) : null;
  if (openBold) {
    node.append(tail.slice(0, openBold.index));
    if (openBold[1]) node.append(element("strong", openBold[1]));
  } else {
    node.append(partial ? tail.replace(/\*$/u, "") : tail);
  }
}

function renderReplyText(bubble, text, partial = false) {
  const content = document.createDocumentFragment();
  const lines = text.split(/\r?\n/u);
  let paragraph = null;
  let list = null;
  for (const [index, line] of lines.entries()) {
    if (!line.trim()) {
      paragraph = null;
      list = null;
      continue;
    }
    const unfinished = partial && index === lines.length - 1;
    const marker = /^ {0,3}(?:(\d{1,9})[.)]|[-+*])[ \t]+(.+)$/u.exec(line);
    if (marker) {
      paragraph = null;
      const tag = marker[1] === undefined ? "ul" : "ol";
      if (list?.localName !== tag) {
        list = element(tag);
        if (tag === "ol") list.start = Number(marker[1]);
        content.append(list);
      }
      const item = element("li");
      appendReplyInline(item, marker[2], unfinished);
      list.append(item);
      continue;
    }
    list = null;
    if (paragraph) {
      paragraph.append("\n");
    } else {
      paragraph = element("p");
      content.append(paragraph);
    }
    appendReplyInline(paragraph, line, unfinished);
  }
  bubble.replaceChildren(content);
}

function typeReply(bubble, reply) {
  const parts = graphemes ? Array.from(graphemes.segment(reply), (part) => part.segment) : Array.from(reply);
  const duration = Math.min(2600, parts.length * 26);
  const visual = element("div");
  visual.setAttribute("aria-hidden", "true");
  const caret = icon("typing-caret");
  const reveal = element("button", "显示全文", "quiet-button reveal");
  reveal.type = "button";
  bubble.after(reveal);
  bubble.append(visual);
  const paint = (text) => {
    renderReplyText(visual, text, true);
    const last = visual.lastElementChild;
    const caretHost = last?.matches("ol, ul") ? last.lastElementChild : (last ?? visual);
    caretHost.append(caret);
  };
  paint(parts[0]);
  const start = performance.now();
  let frame;
  const finish = () => {
    cancelAnimationFrame(frame);
    renderReplyText(bubble, reply);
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
      paint(parts.slice(0, offset).join(""));
      frame = requestAnimationFrame(advance);
    }
    if (follow) messages.scrollTop = messages.scrollHeight;
  }
  frame = requestAnimationFrame(advance);
}

function pendingMessage(turn) {
  if (turn.invalidated) return "正在确认回复状态…";
  if (turn.stage === 2) return "正在重新整理回复，请稍候…";
  return previewEnabled ? "正在思考…" : "小伴正在回复…";
}

function splitGraphemes(text) {
  return graphemes ? Array.from(graphemes.segment(text), (part) => part.segment) : Array.from(text);
}

function stopReveal(view) {
  if (view.reveal?.timer) clearInterval(view.reveal.timer);
  view.reveal = null;
}

function revealTick(view) {
  const reveal = view.reveal;
  if (!reveal) return;
  const follow = nearBottom();
  if (reveal.count < reveal.parts.length) {
    reveal.shown += reveal.parts[reveal.count];
    reveal.count += 1;
    renderReplyText(reveal.bubble, reveal.shown, !(reveal.final && reveal.count === reveal.parts.length));
    if (follow) messages.scrollTop = messages.scrollHeight;
  }
  if (reveal.count < reveal.parts.length) return;
  if (reveal.timer) clearInterval(reveal.timer);
  reveal.timer = null;
  if (reveal.final) {
    const done = reveal.done;
    reveal.done = null;
    reveal.final = false;
    done?.();
  }
}

function revealText(view, bubble, target, {final = false, done = null} = {}) {
  let reveal = view.reveal;
  if (!reveal || reveal.bubble !== bubble) {
    if (reveal?.timer) clearInterval(reveal.timer);
    reveal = view.reveal = {bubble, parts: [], shown: "", count: 0, timer: null, final: false, done: null, target: ""};
    bubble.textContent = "";
  }
  if (!target.startsWith(reveal.shown)) {
    if (reveal.timer) clearInterval(reveal.timer);
    reveal.timer = null;
    reveal.shown = "";
    reveal.count = 0;
    bubble.textContent = "";
  }
  reveal.target = target;
  reveal.parts = splitGraphemes(target);
  reveal.final = final;
  reveal.done = done;
  if (reducedMotion.matches) {
    reveal.shown = target;
    reveal.count = reveal.parts.length;
    renderReplyText(bubble, target, !final);
    if (reveal.timer) clearInterval(reveal.timer);
    reveal.timer = null;
    reveal.final = false;
    reveal.done = null;
    done?.();
    return;
  }
  if (reveal.count >= reveal.parts.length) {
    if (final) renderReplyText(bubble, target);
    if (reveal.timer) clearInterval(reveal.timer);
    reveal.timer = null;
    reveal.final = false;
    reveal.done = null;
    done?.();
    return;
  }
  // 始终沿用同一个固定节奏的计时器，延长目标文本时不会额外多打一个字。
  if (!reveal.timer) reveal.timer = window.setInterval(() => revealTick(view), REVEAL_MS);
}

function activity(label, className) {
  const status = element("p", label.replace(/…$/u, ""), "turn-status activity " + className);
  const dots = element("span", "", "activity-dots");
  dots.setAttribute("aria-hidden", "true");
  for (let n = 0; n < 3; n++) dots.append(document.createElement("i"));
  status.append(dots);
  return status;
}

function assistantMessage(turn, isLast, animateRequestId) {
  const row = element("div", "", "message-row assistant-row");
  const card = element("div", "", "assistant-card");
  row.append(icon("brand-mark"), card);
  if (turn.status === "pending" && turn.stage === 2) {
    card.append(activity(pendingMessage(turn), "retry-progress"));
    return {row};
  }
  if (turn.status === "pending" && turn.approved_text) {
    const bubble = element("div", "", "bubble assistant approved-preview");
    card.append(bubble);
    return {row, bubble, animate:false};
  }

  if (turn.reply_text) {
    const animate = !previewEnabled && turn.client_request_id === animateRequestId && turn.reply_kind === "normal" &&
      !turn.published && !reducedMotion.matches;
    const bubble = element("div", "", "bubble assistant");
    if (!animate) renderReplyText(bubble, turn.reply_text);
    card.append(bubble);
    return {row, bubble, animate};
  } else if (turn.status === "failed") {
    const line = element("p", turn.error_code === "REPLY_INCOMPLETE" ? "这次回复没有完整生成，请点击重试。" : "未收到回复，请重试。", "turn-status");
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
  } else if (previewEnabled) {
    card.append(activity("正在思考", "thinking-status"));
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
  const local = pending?.final ?? (pending ? {...pending, status: "pending"} : failedRequests.get(activeSession));
  if (local) {
    const index = displayed.findIndex((turn) => turn.client_request_id === local.client_request_id);
    if (index === -1) displayed.push(local);
    else if ((pending && displayed[index].status !== "completed") || displayed[index].status === "failed") displayed[index] = local;
  }
  byId("chat-body").classList.toggle("is-empty", displayed.length === 0);
  const live = new Set(displayed.map((turn) => turn.client_request_id));
  for (const [id, view] of views) {
    if (!live.has(id)) {
      stopReveal(view);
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
    const revision = JSON.stringify([turn.epoch, turn.stage, turn.invalidated, turn.error_code, turn.approved_text, turn.published, turn.reply_text, turn.status, turn.reply_kind, turn.status === "failed" && isLast]);
    if (revision !== view.revision) {
      const shown = view.row?.querySelector(".approved-preview");
      let next;
      if (shown && turn.status === "pending" && turn.approved_text &&
          view.epoch === turn.epoch && view.reveal?.bubble === shown) {
        // Extend the audited target without replacing the partially revealed bubble.
        revealText(view, shown, turn.approved_text);
        next = {row: view.row, bubble: shown, animate: false};
      } else if (shown && turn.status === "completed" &&
          view.epoch === turn.epoch &&
          turn.reply_text?.startsWith(view.reveal?.target ?? "")) {
        // Match the raw prefix and keep the same bubble for the final tail.
        revealText(view, shown, turn.reply_text, {
          final: true,
          done: () => {
            shown.classList.remove("approved-preview");
          },
        });
        next = {row: view.row, bubble: shown, animate: false};
      } else {
        stopReveal(view);
        next = assistantMessage(turn, isLast, animateRequestId);
        if (view.row) view.row.replaceWith(next.row);
        else view.pair.append(next.row);
        if (turn.status === "pending" && turn.approved_text && next.bubble) {
          revealText(view, next.bubble, turn.approved_text);
        } else if (previewEnabled && turn.status === "completed" && turn.reply_kind === "normal" &&
                   turn.reply_text && next.bubble && id === animateRequestId) {
          revealText(view, next.bubble, turn.reply_text, {final: true});
          next.animate = false;
        }
      }
      view.epoch = turn.epoch;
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
    byId("reply-announcement").textContent = arrival.turn.approved_text ?? arrival.turn.reply_text ?? "";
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
  const revision = ++listLoad;
  const data = await api("/sessions");
  if (revision !== listLoad) return;
  sessions = data.sessions;
  renderSessions();
}

// Only re-read a pending turn. An uncertain result must never submit a second POST.
const STATUS_RETRY_MS = [350, 700, 1400];

function pollPending(id, revision, failures = 0) {
  const current = (version) => id === activeSession && version === chatLoad && !inFlight.has(id);
  if (!current(revision) || !turns.some((turn) => turn.status === "pending")) return;
  const delay = failures ? STATUS_RETRY_MS[failures - 1] : (previewEnabled ? 100 : 800);
  window.setTimeout(async () => {
    if (!current(revision) || !connected) return;
    const loading = loadChat(id);
    const version = chatLoad;
    try {
      await loading;
      if (failures && current(version)) notice();
    } catch (error) {
      if (!current(version)) return;
      for (const turn of turns) if (turn.status === "pending") delete turn.approved_text;
      byId("reply-announcement").textContent = "";
      renderChat();
      if (!connected) {
        // Transport errors already use the page's reconnect flow.
        notice(error.message, true);
      } else if (failures < STATUS_RETRY_MS.length) {
        notice("暂时查不到回复，正在重新查询。");
        pollPending(id, version, failures + 1);
      } else {
        notice("暂时无法确认回复状态，请点击“重新连接”查询原消息。", true);
        byId("reconnect").hidden = false;
      }
    }
  }, delay);
}

async function loadChat(id, animateRequestId = null, jumpToLatest = false) {
  const revision = ++chatLoad;
  const data = await api("/sessions/" + id, "GET", undefined, {}, AbortSignal.timeout(STATUS_WAIT_MS));
  if (id !== activeSession || revision !== chatLoad) return;
  const latest = new Map(turns.map((turn) => [turn.client_request_id, turn]));
  for (const turn of data.turns) {
    const current = latest.get(turn.client_request_id);
    if (!current || (versionOf(turn) >= versionOf(current) && current.updated_at <= turn.updated_at && !(current.status === "completed" && turn.status === "pending"))) latest.set(turn.client_request_id, turn);
  }
  turns = Array.from(latest.values()).sort((left, right) => left.seq - right.seq);
  const failed = failedRequests.get(id);
  if (failed && turns.some((turn) => turn.client_request_id === failed.client_request_id)) failedRequests.delete(id);
  setTitle(data.session.title === "新对话" && turns.length
    ? sessions.find((session) => session.id === id)?.title ?? data.session.title
    : data.session.title);
  renderChat(animateRequestId, jumpToLatest);
  if (previewEnabled && !inFlight.has(id)) {
    const last = turns.at(-1);
    byId("reply-announcement").textContent = last?.approved_text ?? last?.reply_text ??
      (last?.status === "pending" ? pendingMessage(last) : "");
  }
  pollPending(id, revision);
}

async function selectSession(id, throwOnFailure = false) {
  if (activeSession === id) return;
  if (activeSession) drafts.set(activeSession, chatInput.value);
  completeTyping?.();
  thread.replaceChildren();
  views.clear();
  byId("reply-announcement").textContent = "";
  if (connected) byId("reconnect").hidden = true;
  const change = ++sessionChange;
  activeSession = id;
  loadingChat = true;
  turns = [];
  chatInput.value = drafts.get(id) ?? "";
  resizeComposer();
  remember(sessionStorageKey(), id);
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
  const epoch = accountEpoch;
  starting = true;
  byId("new-session").disabled = true;
  syncComposer();
  try {
    const {session} = await api("/sessions", "POST", {});
    if (epoch !== accountEpoch) return;
    listLoad += 1;
    sessions = [session, ...sessions.filter((item) => item.id !== session.id)];
    await selectSession(session.id, throwOnFailure);
  } catch (error) {
    if (epoch !== accountEpoch) return;
    if (throwOnFailure) throw error;
    notice(error.message, true);
  } finally {
    if (epoch === accountEpoch) {
      starting = false;
      byId("new-session").disabled = !connected;
      syncComposer();
    }
  }
}

function versionOf(turn) {
  return (turn.epoch || 0) * 4 + (turn.stage ?? turn.revision ?? 0);
}

// Limits the browser wait, not model generation. Never resend on this timer.
const POST_WAIT_MS = 60000;
const STATUS_WAIT_MS = 4000;

function matchingTurn(turn, pending) {
  return turn?.client_request_id === pending.client_request_id &&
    (turn.epoch ?? 1) >= pending.epoch;
}

async function watchProgress(id, pending, startedAt, controller) {
  const accountId = activeAccount;
  const rid = pending.client_request_id;
  const current = () => inFlight.get(id) === pending && !controller.signal.aborted;
  while (current()) {
    await new Promise(resolve => setTimeout(resolve, 90));
    if (!current()) break;
    let update;
    try {
      const response = await fetch("/api/sessions/" + id + "/turns/" + rid + "/progress",
        {cache:"no-store", headers: {"X-Account-Id": accountId}, signal:AbortSignal.timeout(1100)});
      if (response.ok) update = (await response.json()).data;
    } catch {}
    if (!current()) break;
    if (!update) {
      if (pending.approved_text) {
        delete pending.approved_text;
        if (id === activeSession) {
          byId("reply-announcement").textContent = pendingMessage(pending);
          renderChat();
        }
      }
      continue;
    }
    if (!update.epoch || versionOf(update) < versionOf(pending)) continue;
    if (update.revision === 3) {
      if (!matchingTurn(update.turn, pending) || update.turn.epoch !== update.epoch ||
          !["completed", "failed"].includes(update.turn.status)) continue;
      // Settle through sendTurn exactly once, even if POST never delivers.
      pending.final = update.turn;
      controller.abort();
      return;
    }
    const lastStage = pending.stage;
    pending.epoch = update.epoch;
    pending.stage = update.revision;
    pending.invalidated = update.invalidated;
    const part = update?.revision === 1 ? update.approved_text : null;
    if (lastStage === pending.stage && part === pending.approved_text) continue;
    pending.approved_text = part;
    if (part) pending.published = true;
    if (id !== activeSession) continue;
    if (!part) byId("reply-announcement").textContent =
      pendingMessage(pending);
    renderChat(part ? rid : null, false, pending.measured ? null : startedAt);
    if (part) pending.measured = true;
  }
}

async function sendTurn(id, body, startedAt = performance.now()) {
  if (!connected || !id || inFlight.has(id)) return;
  completeTyping?.();
  failedRequests.delete(id);
  const prior = turns.find(t => t.client_request_id === body.client_request_id);
  const pending = {...body,epoch: prior?.status === "failed" ? (prior.epoch || 0)+1 : 1,stage:0};
  inFlight.set(id, pending);
  const controller = new AbortController();
  if (previewEnabled) void watchProgress(id, pending, startedAt, controller);
  if (id === activeSession) {
    notice();
    byId("reply-announcement").textContent = previewEnabled ? pendingMessage(pending) : "小伴正在回复。";
    renderChat(null, true);
  }

  let failure;
  let savedTurn;
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, POST_WAIT_MS);
  try {
    ({turn: savedTurn} = await api("/sessions/" + id + "/turns", "POST", body, {}, controller.signal));
    if (!savedTurn) throw new Error("小伴暂未收到这轮回复，可以重试。");
  } catch (error) {
    failure = controller.signal.aborted
      ? new Error("等待回复超时，正在确认原请求状态。") : error;
  } finally {
    clearTimeout(timer);
    controller.abort(); // Stop accepting progress from this attempt.
  }
  if (inFlight.get(id) !== pending) return;
  if (pending.final) {
    savedTurn = pending.final;
    failure = null;
  } else if (failure && connected) {
    // The progress endpoint may be stalled too. Reconcile against the stored
    // session, including pending turns, before offering a manual retry.
    try {
      const data = await api("/sessions/" + id, "GET", undefined, {}, AbortSignal.timeout(STATUS_WAIT_MS));
      savedTurn = data.turns.find(turn => matchingTurn(turn, pending));
      if (savedTurn) failure = null;
      else if (timedOut) {
        failure = new Error("未查到这条消息的处理结果，请确认后重试。");
      }
    } catch (error) {
      failure = error;
    }
  }
  if (inFlight.get(id) !== pending) return;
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
      if (savedTurn.status === "failed") byId("reply-announcement").textContent = "";
      turns = [...turns.filter((turn) => turn.client_request_id !== body.client_request_id), savedTurn]
        .sort((left, right) => left.seq - right.seq);
      if (savedTurn.seq === 1) setTitle(Array.from(savedTurn.user_text).slice(0, 20).join(""));
      renderChat(savedTurn.client_request_id, false, pending.measured ? null : startedAt);
      if (savedTurn.status === "pending") pollPending(id, chatLoad);
    } else {
      byId("reply-announcement").textContent = "";
      for (const t of turns) if (t.client_request_id === body.client_request_id) delete t.approved_text;
      notice(failure.message, true);
      renderChat();
      if (connected) loadChat(id).catch(() => {});
    }
  }
  if (connected) refreshSessions().catch(() => {});
}

byId("sidebar-toggle").addEventListener("click", () => setSidebar(!sidebarCollapsed(), true));
byId("sidebar-scrim").addEventListener("click", () => setSidebar(true, true));
narrowScreen.addEventListener("change", (event) => {
  if (event.matches) setSidebar(true);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && narrowScreen.matches && !sidebarCollapsed()) {
    setSidebar(true, true);
    byId("sidebar-toggle").focus();
  }
});
byId("new-session").addEventListener("click", () => {
  if (narrowScreen.matches) setSidebar(true, true);
  newSession();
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

async function refreshAccounts() {
  const epoch = accountEpoch;
  const {accounts = []} = await api("/accounts");
  if (epoch !== accountEpoch) return;
  if (!accounts.some((account) => account.id === activeAccount)) {
    return switchAccount(accounts[0]?.id ?? "default");
  }
  const select = byId("account-select");
  select.replaceChildren(...accounts.map((account) => new Option(account.name, account.id, false, account.id === activeAccount)));
  select.value = activeAccount;
}

function clearChatState() {
  accountEpoch += 1;
  listLoad += 1;
  loadingChat = false;
  starting = false;
  setStrategyChoice("auto");
  chatLoad += 1;
  sessionChange += 1;
  completeTyping?.();
  completeTyping = null;
  inFlight.clear();
  failedRequests.clear();
  views.clear();
  drafts.clear();
  activeSession = null;
  sessions = [];
  turns = [];
  thread.replaceChildren();
  chatInput.value = "";
  resizeComposer();
  setTitle("");
  byId("reply-announcement").textContent = "";
  notice();
  renderSessions();
  renderChat();
}

async function switchAccount(accountId) {
  if (!accountId || accountId === activeAccount) return;
  activeAccount = accountId;
  remember("companion-account", accountId);
  clearChatState();
  connected = false;
  reconnecting = false;
  await connect();
}

async function createAccount() {
  const input = window.prompt("给新账号起个名字（例如：演示新账号）", "");
  if (input === null) return;
  const name = input.trim();
  if (!name) {
    notice("请输入账号名称。", true);
    return;
  }
  const epoch = accountEpoch;
  try {
    const {account} = await api("/accounts", "POST", {name});
    if (epoch === accountEpoch) await switchAccount(account.id);
  } catch (error) {
    if (epoch === accountEpoch) notice(error.message, true);
  }
}

async function connect() {
  if (reconnecting) return;
  const epoch = accountEpoch;
  reconnecting = true;
  clearTimeout(reconnectTimer);
  reconnectTimer = undefined;
  setConnection("connecting");
  try {
    await refreshAccounts();
    if (epoch !== accountEpoch) return;
    const health = await api("/health");
    if (epoch !== accountEpoch) return;
    previewEnabled = health.segment_preview === true;
    healthMode = health.model_provider === "mock" ? "本地模拟" : "本地模型";
    inputLimit = health.max_user_text_chars ?? inputLimit;
    await refreshSessions();
    if (epoch !== accountEpoch) return;
    const previous = stored(sessionStorageKey());
    const first = sessions.find((session) => session.id === previous) ?? sessions[0];
    notice();
    if (first && first.id === activeSession) await loadChat(first.id);
    else if (first) await selectSession(first.id, true);
    if (epoch !== accountEpoch) return;
    setConnection("ok");
    if (!first) await newSession(true);
    if (epoch !== accountEpoch) return;
    reconnectAttempts = 0;
    resizeComposer();
  } catch (error) {
    if (epoch !== accountEpoch) return;
    setConnection("offline");
    notice(error.message, true);
  } finally {
    if (epoch === accountEpoch) {
      reconnecting = false;
      if (!connected) queueReconnect();
      renderChat();
    }
  }
}

byId("reconnect").addEventListener("click", () => {
  reconnectAttempts = 0;
  connect();
});
byId("account-select").addEventListener("change", (event) => {
  switchAccount(event.target.value);
});
byId("new-account").addEventListener("click", createAccount);
const savedSidebar = stored("companion-sidebar");
setSidebar(savedSidebar === null ? compactScreen.matches : savedSidebar === "collapsed");
connect();
