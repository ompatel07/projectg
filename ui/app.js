/**
 * app.js — Project G web UI
 *
 * Python → JS signals:
 *   state_changed(str)   — idle/listening/thinking/speaking/error
 *   transcript(str)      — user STT text
 *   response_chunk(str)  — one sentence of G's streaming reply
 *   memory_update(str)   — JSON snapshot
 *   boot_message(str)    — startup greeting
 *   error_message(str)   — runtime error
 *
 * JS → Python slots:
 *   send_text_message(str)
 *   request_memory_snapshot()
 *   start_drag() / minimize_window() / close_window()
 */
"use strict";

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Avatar flag bridge — single source of truth is the inline
// script in index.html <head>. We mirror to a const here so
// every code path that touches the avatar can early-return.
// To flip: see the AVATAR FEATURE FLAG block in index.html.
const G_AVATAR_ENABLED = !!window.G_AVATAR_ENABLED;
// Add a body class right at parse-time so CSS can hide the
// Talk nav-item + page without flicker.
if (!G_AVATAR_ENABLED) {
  document.documentElement.classList.add("no-avatar");
}
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

// (Motion library removed 2026-06-04. Page-transition fades are
// pure CSS now — see .page { transition: opacity / transform } in
// style.css. The previous JS-driven animation was throwing
// "Invalid value used as weak map key" on every nav click because
// its target #page-content no longer exists in the shell layout.)

// ── State config ─────────────────────────────────────────────
const STATES = {
  idle:      { label: "G ONLINE"  },
  listening: { label: "LISTENING" },
  thinking:  { label: "PROCESSING"},
  speaking:  { label: "SPEAKING"  },
  error:     { label: "ERROR"     },
};
const _STATE_CLASSES = ["listening", "thinking", "speaking", "error"];

// ── DOM refs ─────────────────────────────────────────────────
const $id = id => document.getElementById(id);
const statusPill   = $id("status-pill");
const statusDot    = $id("status-dot");
const statusLabel  = $id("status-label");
const halo         = $id("halo");
const conversation = $id("conversation");
const composerInput= $id("composer-input");
const sendBtn      = $id("send-btn");
const micBtn       = $id("mic-btn");
const dragRegion   = $id("drag-region");
const btnMinimize  = $id("btn-minimize");
const btnMaximize  = $id("btn-maximize");
const btnClose     = $id("btn-close");

// ── Bridge: call Python slots ─────────────────────────────────
let bridge = null;
const _pending = [];

function callBridge(method, ...args) {
  if (bridge) {
    bridge[method](...args);
  } else {
    _pending.push({ method, args });
  }
}

// ── QWebChannel init ──────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  if (typeof QWebChannel !== "undefined") {
    new QWebChannel(qt.webChannelTransport, ch => {
      bridge = ch.objects.bridge;
      // Expose for code paths that need to call bridge methods
      // directly with returned values (e.g. the Vault page reads
      // list_vault_runs / read_vault_run / list_skills).
      window.__bridge = bridge;

      // Drain any calls queued before bridge was ready
      _pending.forEach(({ method, args }) => bridge[method](...args));
      _pending.length = 0;

      // Wire all signals
      bridge.state_changed.connect(onStateChanged);
      bridge.transcript.connect(onTranscript);
      bridge.response_chunk.connect(onResponseChunk);
      bridge.memory_update.connect(onMemoryUpdate);
      bridge.boot_message.connect(onBootMessage);
      bridge.error_message.connect(onError);
      // Talk page lip-sync — bridge.tts_amplitude fires at ~25 Hz
      // during TTS playback (see voice.py:_start_envelope_pump),
      // 0..1 RMS amplitude. We forward to TalkAvatar which smooths
      // it and drives the mouth blendshape. Optional signal —
      // older Bridge versions don't have it, hence the guard.
      if (bridge.tts_amplitude && bridge.tts_amplitude.connect) {
        bridge.tts_amplitude.connect(onTtsAmplitude);
      }
      // G's Mind — orchestrator stage events. JSON-stringified
      // dicts emitted by agentic/orchestrator.py at every named
      // stage of the REASON->ACT->OBSERVE loop. The renderer
      // (mind.js section below) auto-opens the panel on the
      // first event of a new run.
      if (bridge.orchestration_event && bridge.orchestration_event.connect) {
        bridge.orchestration_event.connect(onOrchestrationEvent);
      }

      // Live ingest progress for the Knowledge page. Each event
      // is a JSON-stringified dict with a 'phase' field driving
      // the per-source progress bar + the source list refresh.
      if (bridge.knowledge_progress && bridge.knowledge_progress.connect) {
        bridge.knowledge_progress.connect(onKnowledgeProgress);
      }

      bridge.request_memory_snapshot();
    });
  } else {
    console.warn("[G] QWebChannel unavailable — dev/headless mode");
  }

  composerInput.focus();
});

// ── Signal handlers ───────────────────────────────────────────

function onStateChanged(state) {
  const cfg = STATES[state] || STATES.idle;
  _currentState = state;
  updateMicButton();

  // Stop button: visible while G is busy (thinking/acting/speaking),
  // hidden when idle/listening. Swaps with Send.
  const busy = (state === "thinking" || state === "speaking" || state === "acting");
  const stopBtn = document.getElementById("stop-btn");
  const sendBtnEl = document.getElementById("send-btn");
  if (stopBtn) stopBtn.hidden = !busy;
  if (sendBtnEl) sendBtnEl.hidden = busy;

  // Reset the emotion accumulator on the boundaries of a turn —
  // 'thinking' is the start of a fresh G response (so cumulative
  // text from the previous turn shouldn't carry over), and
  // 'idle' / 'listening' means we're between turns. Note we do
  // NOT call setEmotion("neutral") here: setState already routes
  // currentExpression to 'thinking' / 'neutral' based on the
  // state, and the per-frame easing handles the decay. Pushing
  // an extra setEmotion would just race against that.
  if (state === "thinking" || state === "idle" || state === "listening") {
    _streamText = "";
    _lastDetectedEmotion = "neutral";
  }

  // Status pill dot + label (Chat page)
  statusDot.className = "w-1.5 h-1.5 rounded-full status-dot-" + state;
  statusLabel.textContent = cfg.label;

  // Pill glow: swap the single active state class
  _STATE_CLASSES.forEach(s => statusPill.classList.remove("pill-" + s));
  if (state !== "idle") statusPill.classList.add("pill-" + state);

  // Talk page state pill — mirror of the chat one. Same Bridge
  // signal, same surface, just a separate DOM element so each
  // page can be navigated to independently.
  const tDot   = $id("talk-state-dot");
  const tLabel = $id("talk-state-label");
  const tPill  = $id("talk-state-pill");
  if (tDot)   tDot.className = "w-1.5 h-1.5 rounded-full status-dot-" + state;
  if (tLabel) tLabel.textContent = cfg.label;
  if (tPill) {
    _STATE_CLASSES.forEach(s => tPill.classList.remove("pill-" + s));
    if (state !== "idle") tPill.classList.add("pill-" + state);
  }

  // Hand the state to the Talk avatar — Phase 3 hook (no visible
  // effect yet but the channel is wired end-to-end so adding
  // pose/expression reactions later requires zero glue code).
  if (window.TalkAvatar) {
    try { window.TalkAvatar.setState(state); } catch (_) {}
  }

  // Center halo: brightness/colour shift via CSS-driven class swap
  _STATE_CLASSES.forEach(s => halo.classList.remove("halo-" + s));
  if (state !== "idle") halo.classList.add("halo-" + state);

  // Typing indicator
  if (state === "thinking") {
    showTypingIndicator();
  } else {
    removeTypingIndicator();
  }

  // Seal the active streaming card when state returns to rest
  if (state === "idle" || state === "error") {
    sealStream();
  }
}

function onTranscript(text) {
  removeTypingIndicator();
  sealStream();            // close any open G card before the user card
  addMessage("YOU", text);
  try { _captureMsg("user", text); } catch (_) {}
}

function onTtsAmplitude(amp) {
  // Avatar disabled = drop the value silently. Voice STT/TTS
  // still works fine, we just don't forward to a mouth that
  // isn't there.
  if (!G_AVATAR_ENABLED) return;
  // Forward to the Talk page avatar. TalkAvatar.setMouthOpen
  // accepts 0..1 and clamps internally. No-op if the Talk avatar
  // hasn't been started yet (user never opened the Talk tab) —
  // we just drop the value, which is fine since there's no mouth
  // to move.
  if (window.TalkAvatar && window.TalkAvatar.setMouthOpen) {
    window.TalkAvatar.setMouthOpen(amp);
  }
}


// ──────────────────────────────────────────────────────────────
//  G's Mind — live orchestration view renderer
// ──────────────────────────────────────────────────────────────
// Receives stage events from agentic/orchestrator.py via
// bridge.orchestration_event. Renders the loop diagram coming
// alive: each named stage lights up in sequence, status colours
// switch as the stage progresses, retry arrows appear on
// loop-backs, and the panel auto-opens on the first event of a
// new run.
//
// Same-stage events COALESCE — when DISSECT fires twice in a
// row (initial "thinking" then "success" with reasoning), we
// update the existing card instead of stacking duplicates. This
// keeps the visual readable as the loop iterates.

const _mind = {
  panel:        document.getElementById("mind-panel"),
  reopen:       document.getElementById("mind-reopen"),
  reopenBadge:  document.getElementById("mind-reopen-badge"),
  closeBtn:     document.getElementById("mind-close"),
  goalText:     document.querySelector("#mind-goal .mind-goal-text"),
  stagesList:   document.getElementById("mind-stages"),
  status:       document.getElementById("mind-status"),
  flowPills:    document.querySelectorAll("#mind-flow .flow-pill"),
  skillCount:   document.getElementById("mind-skill-count"),
  skillCountN:  document.getElementById("mind-skill-count-n"),
  // Current run state. Reset on new run_id.
  currentRunId: null,
  // Map of "STAGE_NAME" -> {element, lastStatus} for in-place
  // updates within the SAME stage. When a stage transitions
  // status (thinking -> success), we patch the existing card.
  // When a NEW stage name arrives, we append a new card. When a
  // stage that already completed (success/failure) fires again,
  // we treat it as a new occurrence (e.g. DISSECT happens once
  // per loop iteration on multi-step tasks).
  stageCards:   new Map(),
  // Count of currently-active (acting/thinking/retrying) stages
  // — drives the reopen-button pulse.
  activeCount:  0,
  // Skills built during this run (for the footer counter).
  skillsBuilt:  0,
};

function _mindOpen() {
  if (!_mind.panel) return;
  _mind.panel.classList.add("open");
  _mind.panel.setAttribute("aria-hidden", "false");
  if (_mind.reopen) {
    _mind.reopen.classList.remove("active");
    _mind.reopenBadge.hidden = true;
  }
}
function _mindClose() {
  if (!_mind.panel) return;
  _mind.panel.classList.remove("open");
  _mind.panel.setAttribute("aria-hidden", "true");
  if (_mind.reopen) _mind.reopen.classList.add("visible");
}

if (_mind.closeBtn) _mind.closeBtn.addEventListener("click", _mindClose);
if (_mind.reopen)   _mind.reopen.addEventListener("click", _mindOpen);

// Human-readable label per stage. The orchestrator emits SCREAMING
// CASE names; this table maps to display strings.
const _STAGE_LABEL = {
  GET_TASK:         "Get task",
  DISSECT:          "Dissect",
  SKILL_CHECK:      "Skill check",
  SOLVE_AND_EXTEND: "Solve & extend",
  PERFORM:          "Perform",
  VERIFY_1:         "Verify ①",
  VERIFY_2:         "Verify ②",
  RETRY:            "Retry — back to plan",
  SAVE_SKILL:       "Save skill",
  SUMMARY_REPORT:   "Summary",
  SWARM:            "🐝 Swarm",
  SWARM_PERSPECTIVE:"🧠 Perspective",
  SWARM_SYNTHESIS:  "⚡ Synthesis",
  SUBAGENTS:        "👥 Sub-agents",
  SUBAGENT_SPAWN:   "🤖 Sub-agent",
  SUBAGENT_DONE:    "🤖 Sub-agent done",
  SUBAGENTS_AGGREGATE:"⚡ Combine",
  SKILL_SELFTEST:   "Self-test",
  SKILL_REPAIR:     "Self-repair",
  WEBSKILL:         "Build web skill",
};
const _STATUS_LABEL = {
  thinking:    "thinking",
  acting:      "acting",
  success:     "✓ done",
  failure:     "✗ failed",
  retrying:    "looping back",
  extending:   "extending",
  asking_key:  "needs key",
};

function _swarmFeedAppend(ev) {
  // Mirror swarm/sub-agent stage events into the Swarm page feed.
  if (!ev || !ev.stage) return;
  if (!/^SWARM|^SUBAGENT/.test(ev.stage)) return;
  const feed = document.getElementById("swarm-feed");
  if (!feed) return;
  if (feed.querySelector(".vault-empty")) feed.innerHTML = "";
  const isAgent = /PERSPECTIVE|SPAWN|DONE/.test(ev.stage);
  const row = document.createElement("div");
  row.className = "swarm-feed-row";
  const label = (_STAGE_LABEL[ev.stage] || ev.stage);
  const agent = (ev.extra && (ev.extra.agent || ev.extra.task)) || "";
  const body = ev.reasoning || ev.result_summary || "";
  row.innerHTML = '<span class="swarm-feed-tag">' + _escSwarm(label) + '</span>' +
    (agent ? '<span class="swarm-feed-agent">' + _escSwarm(String(agent).slice(0,60)) + '</span>' : '') +
    '<div class="swarm-feed-body">' + _escSwarm(String(body).slice(0,400)) + '</div>';
  feed.insertBefore(row, feed.firstChild);
  while (feed.children.length > 40) feed.removeChild(feed.lastChild);
}
function _escSwarm(s){return String(s==null?"":s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}

function onOrchestrationEvent(payload) {
  let ev;
  try {
    ev = JSON.parse(payload);
  } catch (exc) {
    console.warn("[Mind] bad event payload:", exc, payload);
    return;
  }
  if (!ev || !ev.stage) return;
  _swarmFeedAppend(ev);

  // New run — reset state + open panel.
  if (ev.run_id !== _mind.currentRunId) {
    _mind.currentRunId = ev.run_id;
    _mind.stagesList.innerHTML = "";
    _mind.stageCards.clear();
    _mind.activeCount = 0;
    _mind.skillsBuilt = 0;
    _mind.skillCount.hidden = true;
    _mind.skillCountN.textContent = "0";
    _mind.status.textContent = "running";
    // Reset the flow-pill row — all pills muted.
    _mind.flowPills.forEach(p => {
      p.classList.remove("active", "visited", "failed");
    });
    if (ev.stage === "GET_TASK") {
      _mind.goalText.textContent = ev.reasoning || (ev.extra && ev.extra.goal) || "—";
    } else {
      _mind.goalText.textContent = "—";
    }
    _mindOpen();
  }

  // GET_TASK populates the goal area, no card needed.
  if (ev.stage === "GET_TASK") {
    if (ev.reasoning) _mind.goalText.textContent = ev.reasoning;
    return;
  }

  // Update the flow-pill diagram to reflect the active stage.
  _updateFlowPills(ev);

  // Bump the skill counter on SAVE_SKILL success.
  if (ev.stage === "SAVE_SKILL" && ev.status === "success") {
    _mind.skillsBuilt += 1;
    _mind.skillCountN.textContent = String(_mind.skillsBuilt);
    _mind.skillCount.hidden = false;
    _mind.skillCount.classList.remove("bump");
    // Force reflow then re-add the class so the animation replays.
    void _mind.skillCount.offsetWidth;
    _mind.skillCount.classList.add("bump");
  }

  _renderStageEvent(ev);

  // ── Human-in-the-loop pause widget ──
  // When orchestrator emits a stage with extra.await_human, it
  // is BLOCKING on the user's reply. Render an inline input +
  // [Give up] + [Help G] widget under the stage card. NEEDS_HUMAN
  // resolution events arrive later with extra.await_human absent
  // — those just close the open widget.
  if (ev.extra && ev.extra.await_human) {
    _mind.status.textContent = "needs you";
    _attachHumanPauseWidget(ev);
  } else if (ev.stage === "NEEDS_HUMAN") {
    // Resolution arrived — clear any open widget for this run.
    _detachHumanPauseWidget();
    _mind.status.textContent = "running";
  }

  // Update reopen badge if panel is hidden.
  if (!_mind.panel.classList.contains("open")) {
    _mind.reopen.classList.add("visible", "active");
    _mind.reopenBadge.hidden = false;
    _mind.reopenBadge.textContent = _mind.stagesList.children.length;
  }

  // Final-stage status updates the footer.
  if (ev.stage === "SUMMARY_REPORT") {
    _mind.status.textContent = ev.status === "success" ? "done" : "stuck";
  }
}

// Map a stage event onto the flow-pill row at the top of the
// panel. The pill for the current stage gets `.active`; previously
// active pills get `.visited` (green dim) when they transition
// to success; pills become `.failed` (red) on failure.
const _PILL_FOR_STAGE = {
  // Stage name -> data-stage value of the pill that represents it
  DISSECT:          "DISSECT",
  SKILL_CHECK:      "SKILL_CHECK",
  SOLVE_AND_EXTEND: "SOLVE_AND_EXTEND",
  SAVE_SKILL:       "SOLVE_AND_EXTEND",   // SAVE_SKILL lights Extend
  // 2026-06-08: skill_gen substeps (the build sub-chain that
  // populates the Provenance graph). All four collapse onto the
  // Extend pill so the top-row flow stays at the same 5-stage
  // macro view — micro detail streams into the stage cards
  // below + the Provenance graph for that run.
  SKILL_DESIGN:     "SOLVE_AND_EXTEND",
  SKILL_VALIDATE:   "SOLVE_AND_EXTEND",
  SKILL_INSTALL:    "SOLVE_AND_EXTEND",
  SKILL_SMOKE:      "SOLVE_AND_EXTEND",
  PERFORM:          "PERFORM",
  VERIFY_1:         "VERIFY_1",
  VERIFY_2:         "VERIFY_1",            // VERIFY_2 reuses Verify
  RETRY:            "PERFORM",             // RETRY rewinds active state
  SUMMARY_REPORT:   "SUMMARY_REPORT",
};

function _updateFlowPills(ev) {
  const targetStage = _PILL_FOR_STAGE[ev.stage];
  if (!targetStage) return;

  _mind.flowPills.forEach(p => {
    const stage = p.dataset.stage;
    if (stage === targetStage) {
      // Active pill: clear visited/failed, mark active.
      p.classList.remove("visited", "failed");
      if (ev.status === "failure") {
        p.classList.add("failed");
        p.classList.remove("active");
      } else if (ev.status === "success" && ev.stage === "SUMMARY_REPORT") {
        // Final success keeps the Done pill active + green.
        p.classList.add("active");
      } else if (ev.status === "success") {
        // Sub-stage success → visited.
        p.classList.add("visited");
        p.classList.remove("active");
      } else {
        p.classList.add("active");
      }
    } else if (p.classList.contains("active")) {
      // A different pill was active — flip it to visited so the
      // flow shows breadcrumbs of where the run has been.
      p.classList.remove("active");
      p.classList.add("visited");
    }
  });
}


function _renderStageEvent(ev) {
  // Decide: append a NEW card, or patch the most recent card
  // with the same stage name? Same name + non-terminal previous
  // status = patch in place. Otherwise append.
  const stageName = ev.stage;
  let card = _mind.stageCards.get(stageName);
  const lastStatus = card ? card.dataset.status : null;
  const isTerminal = (s) =>
    s === "success" || s === "failure";

  if (card && !isTerminal(lastStatus)) {
    // Patch in place
    _populateStage(card, ev);
    card.dataset.status = ev.status;
  } else {
    // Append a new card
    card = document.createElement("li");
    card.className = "mind-stage";
    card.dataset.stage = stageName;
    card.dataset.status = ev.status;
    card.innerHTML = `
      <span class="stage-loopback">↺</span>
      <div class="stage-row1">
        <span class="stage-name"></span>
        <span class="stage-status"></span>
      </div>
      <div class="stage-reasoning"></div>
      <div class="stage-meta"></div>
    `;
    _populateStage(card, ev);
    _mind.stagesList.appendChild(card);
    _mind.stageCards.set(stageName, card);
    // Auto-scroll into view
    card.scrollIntoView({ behavior: "smooth", block: "end" });
  }
}

function _populateStage(card, ev) {
  card.dataset.status = ev.status;
  const nameEl   = card.querySelector(".stage-name");
  const statusEl = card.querySelector(".stage-status");
  const reasonEl = card.querySelector(".stage-reasoning");
  const metaEl   = card.querySelector(".stage-meta");

  nameEl.textContent   = _STAGE_LABEL[ev.stage] || ev.stage;
  statusEl.textContent = _STATUS_LABEL[ev.status] || ev.status;
  reasonEl.textContent = ev.reasoning || "";

  // Meta chips: tool + result_summary + failure-specific extras
  metaEl.innerHTML = "";
  if (ev.tool) {
    const chip = document.createElement("span");
    chip.className = "stage-meta-chip";
    chip.textContent = ev.tool;
    metaEl.appendChild(chip);
  }
  if (ev.result_summary) {
    const chip = document.createElement("span");
    chip.className = "stage-meta-chip" + (ev.status === "failure" ? " failure" : "");
    chip.textContent = String(ev.result_summary).slice(0, 80);
    metaEl.appendChild(chip);
  }
  // Skill-built badge (SOLVE_AND_EXTEND / SAVE_SKILL with
  // extra.skill_built or extra.skill_name set)
  const skillName = ev.extra && (ev.extra.skill_built || ev.extra.skill_name);
  if (skillName) {
    const badge = document.createElement("span");
    badge.className = "stage-skill-badge";
    badge.textContent = `🔧 NEW SKILL · ${skillName}`;
    metaEl.appendChild(badge);
  }
  // Asking-for-key callout: extra.needs_key
  if (ev.extra && ev.extra.needs_key) {
    const badge = document.createElement("span");
    badge.className = "stage-skill-badge";
    badge.textContent = `🔑 NEEDS KEY · ${ev.extra.needs_key}`;
    metaEl.appendChild(badge);
  }
}


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Human-in-the-loop pause widget
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// When the orchestrator emits a stage with extra.await_human, it
// is BLOCKED on the worker thread inside agentic.human_pause.
// We render an inline form under the matching stage card with
// the reason text + a textarea + [Give up] + [Help G] buttons.
// When the user clicks one, we send the payload through
// bridge.submit_human_reply(JSON). The orchestrator wakes up and
// keeps going; resolution events arrive shortly after and
// detach the widget.

let _humanWidgetEl = null;     // currently-mounted form, if any
let _humanWidgetRunId = null;  // run_id it belongs to

function _attachHumanPauseWidget(ev) {
  // Only one widget at a time per panel. If a fresh pause fires
  // before the previous one resolved, replace it.
  _detachHumanPauseWidget();

  const stageName = ev.stage;
  const card = _mind.stageCards.get(stageName)
            || _mind.stagesList.lastElementChild;
  if (!card) return;

  const why         = ev.extra.why || "";
  const skillName   = ev.extra.skill_name || "";
  const needsKey    = ev.extra.needs_key || "";
  const failedTool  = ev.extra.failed_tool || "";
  const allMissing  = ev.extra.all_missing || [];
  const isKeyAsk    = why === "skill_needs_key" && needsKey;

  const wrap = document.createElement("div");
  wrap.className = "human-pause";
  wrap.dataset.runId = _mind.currentRunId;
  wrap.innerHTML = `
    <div class="human-pause-banner">
      <span class="human-pause-dot"></span>
      <span class="human-pause-label">G NEEDS YOU</span>
    </div>
    <div class="human-pause-reason">${_escapeMind(ev.reasoning || "Auto-reroute exhausted.")}</div>
    ${ isKeyAsk ? `
      <div class="human-pause-context">
        Skill on deck: <code>${_escapeMind(skillName)}</code><br>
        Needs env key: <code>${_escapeMind(needsKey)}</code>
      </div>
      <input class="human-pause-keyinput" type="password"
             placeholder="paste ${_escapeMind(needsKey)} value" />` : "" }
    ${ failedTool ? `
      <div class="human-pause-context">
        Stuck on tool: <code>${_escapeMind(failedTool)}</code>
      </div>` : "" }
    <textarea class="human-pause-text"
              rows="2"
              placeholder="${ isKeyAsk
                              ? 'or type guidance instead of a key…'
                              : 'tell G what to try, or which approach to take…' }"></textarea>
    <div class="human-pause-actions">
      <button class="human-pause-btn human-pause-btn-giveup"
              type="button">Give up</button>
      ${ isKeyAsk ? `
        <button class="human-pause-btn human-pause-btn-key"
                type="button">Submit key</button>` : "" }
      <button class="human-pause-btn human-pause-btn-help"
              type="button">Help G →</button>
    </div>
    <div class="human-pause-status" hidden></div>
  `;
  card.appendChild(wrap);
  _humanWidgetEl    = wrap;
  _humanWidgetRunId = _mind.currentRunId;

  const status = wrap.querySelector(".human-pause-status");
  const ta     = wrap.querySelector(".human-pause-text");
  const keyIn  = wrap.querySelector(".human-pause-keyinput");

  const lock = (msg) => {
    wrap.classList.add("locked");
    wrap.querySelectorAll("button, textarea, input")
        .forEach(el => { el.disabled = true; });
    status.hidden = false;
    status.textContent = msg;
  };
  const submit = async (payload) => {
    payload.run_id = _humanWidgetRunId;
    payload.skill_name = skillName;
    lock("sending…");
    try {
      const raw = await window.__bridge.submit_human_reply(JSON.stringify(payload));
      const r = JSON.parse(raw || "{}");
      if (!r.delivered) {
        status.textContent = `couldn't deliver: ${r.reason || "?"}`;
        wrap.classList.remove("locked");
        wrap.querySelectorAll("button, textarea, input")
            .forEach(el => { el.disabled = false; });
      } else {
        status.textContent = "delivered — G is acting on it";
      }
    } catch (exc) {
      status.textContent = "bridge error: " + exc;
      wrap.classList.remove("locked");
      wrap.querySelectorAll("button, textarea, input")
          .forEach(el => { el.disabled = false; });
    }
  };

  wrap.querySelector(".human-pause-btn-giveup")
      .addEventListener("click",
        () => submit({ action: "give_up", text: "(user gave up)" }));
  wrap.querySelector(".human-pause-btn-help")
      .addEventListener("click", () => {
        const text = (ta.value || "").trim();
        if (!text) { ta.focus(); return; }
        submit({ action: "help", text });
      });
  const keyBtn = wrap.querySelector(".human-pause-btn-key");
  if (keyBtn) {
    keyBtn.addEventListener("click", () => {
      const val = (keyIn.value || "").trim();
      if (!val) { keyIn.focus(); return; }
      submit({ action: "skill_key", key_value: val });
    });
  }
  // Cmd/Ctrl + Enter inside the textarea fires Help-G — fast path.
  ta.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      const text = (ta.value || "").trim();
      if (text) submit({ action: "help", text });
    }
  });
  (isKeyAsk ? keyIn : ta).focus();
}

function _detachHumanPauseWidget() {
  if (_humanWidgetEl && _humanWidgetEl.parentNode) {
    _humanWidgetEl.parentNode.removeChild(_humanWidgetEl);
  }
  _humanWidgetEl = null;
  _humanWidgetRunId = null;
}

function _escapeMind(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}


// ── Streaming ─────────────────────────────────────────────────
let _streamCard = null;
let _streamBody = null;
let _streamText = "";
let _lastDetectedEmotion = "neutral";

// ── Sentiment detector ────────────────────────────────────────
// Lightweight keyword/punctuation rules over the accumulating
// response text. Maps G's tone → one of the EXPRESSION_PROFILES
// keys understood by talk-avatar.js (happy / sad / surprised /
// angry / neutral). Pushed live as chunks arrive so the face
// reacts mid-sentence when the tone is unambiguous, instead of
// waiting for the whole response.
//
// G's persona swears casually so cuss words alone don't imply
// anger — we look for hostility markers paired with intensity
// (caps, multiple exclamation marks). Conversely "I hear you" /
// "I'm with you" reads as Gear 3 emotional → sad/soft.
function detectEmotion(text) {
  if (!text || text.length < 4) return "neutral";
  const lower = text.toLowerCase();

  // Surprised — emphatic punct, shock words.
  if (/[!?]{2,}/.test(text)) return "surprised";
  if (/\b(wait[ ,.]|what\?|holy[\s,]|whoa|no way|really\?|the hell|the fuck)\b/i.test(text)) {
    return "surprised";
  }

  // Sad / soft / Gear 3 emotional markers — validation, empathy,
  // grief callbacks. G's persona uses these specifically when
  // dropping into the emotional gear.
  const sadHits = [
    /\bi hear you\b/,
    /\bi['']?m with you\b/,
    /\bthat['']?s (heavy|tough|rough|a lot)\b/,
    /\bi get it\b/,
    /\bmiss (her|him|them)\b/,
    /\b(it )?hurts\b/,
    /\balone\b/,
    /\byeah,?\s+i feel that\b/,
    /\bi know,?\s+(man|bro)\b/,
    /\bfuck,?\s+(man|bro)\b/,
  ];
  if (sadHits.some(re => re.test(lower))) return "sad";

  // Angry — hostility, snap commands.
  if (/\b(shut up|fuck off|are you kidding|stop it|knock it off)\b/i.test(lower)) {
    return "angry";
  }

  // Happy / playful — laughs, hype, energy.
  if (/\b(haha+|hehe|lol|lmao+|nice( one)?|good (one|shit|stuff)|let['']?s go|love that|hell yeah|fuck yeah|nailed it|exactly|fire)\b/i.test(lower)) {
    return "happy";
  }
  if (/[😄😂🙌🔥💀😤❤️😎]/.test(text)) return "happy";
  // Exclamation + casual address ("bro / man / dude") reads as
  // playful — G's roast / teasing register.
  if (/!/.test(text) && /\b(bro|man|dude)\b/i.test(lower)) return "happy";

  // DEFAULT — soft relaxed (NOT empty 'neutral'). The neutral
  // profile is empty / dead-faced; relaxed is a mild background
  // softness that makes G look alive while talking even when the
  // tone is matter-of-fact.
  return "relaxed";
}

function onResponseChunk(chunk) {
  removeTypingIndicator();

  if (!_streamCard) {
    // Open a new streaming G card
    _streamText = "";
    _lastDetectedEmotion = "neutral";
    const { card, body } = createMessageCard("G", "", { streaming: true });
    conversation.appendChild(card);
    _streamCard = card;
    _streamBody = body;
    scrollToBottom();
    refreshAges();
  }

  _streamText += (_streamText ? " " : "") + chunk;
  _streamBody.textContent = _streamText;
  scrollToBottom();

  // Push detected emotion to the Talk avatar — only when it
  // changes, so we don't spam setEmotion every chunk.
  const detected = detectEmotion(_streamText);
  if (detected !== _lastDetectedEmotion) {
    _lastDetectedEmotion = detected;
    if (window.TalkAvatar && window.TalkAvatar.setEmotion) {
      window.TalkAvatar.setEmotion(detected);
    }
  }
}

function sealStream() {
  if (!_streamCard) return;
  try { if (_streamText) _captureMsg("g", _streamText); } catch (_) {}
  _streamCard.classList.remove("streaming");
  _streamCard = null;
  _streamBody = null;
  _streamText = "";
  refreshAges();
}

// ── Memory / boot / error ─────────────────────────────────────

function onMemoryUpdate(json) {
  try {
    const data = JSON.parse(json);
    console.log(`[G] memory: ${data.total} turns, ${(data.entities||[]).length} entities`);
    // Future pages (Memory, Entities, Commitments) will consume `data` here
  } catch (e) {
    console.error("[G] memory_update parse error", e);
  }
}

function onBootMessage(text) {
  sealStream();
  addMessage("G", text);
}

function onError(text) {
  sealStream();
  addMessage("G", `⚠ ${text}`, { error: true });
  onStateChanged("error");
}

// ── Message cards ─────────────────────────────────────────────

function now() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

/**
 * Build a message card DOM node.
 * Returns { card, body } so the caller can stream text into body.
 */
function createMessageCard(role, text, opts = {}) {
  const isUser = role === "YOU";

  const card = document.createElement("div");
  card.className = [
    "msg-card",
    "card-mount",
    isUser ? "user" : "g",
    opts.streaming ? "streaming" : "",
    opts.error     ? "error"     : "",
  ].filter(Boolean).join(" ");

  const meta = document.createElement("div");
  meta.className = "msg-meta";

  const roleEl = document.createElement("span");
  roleEl.className = "msg-role";
  roleEl.style.color = isUser ? "#06b6d4" : "rgba(255,255,255,0.4)";
  roleEl.textContent = role;

  const timeEl = document.createElement("span");
  timeEl.className = "msg-time";
  timeEl.textContent = now();

  meta.appendChild(roleEl);
  meta.appendChild(timeEl);

  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;

  card.appendChild(meta);
  card.appendChild(body);
  return { card, body };
}

/**
 * Create + append a completed message card.
 */
function addMessage(role, text, opts = {}) {
  if (role === "YOU") sealStream();   // finalise G card before user card
  const { card } = createMessageCard(role, text, opts);
  conversation.appendChild(card);
  scrollToBottom();
  refreshAges();
  return card;
}

/**
 * Fade messages older than the last 3.
 * last-1 → aged-1 (70%), last-2 → aged-2 (45%), rest → aged-3 (20%).
 */
function refreshAges() {
  const cards = [...conversation.querySelectorAll(".msg-card:not(.typing-card)")];
  cards.forEach((c, i) => {
    c.classList.remove("msg-aged-1", "msg-aged-2", "msg-aged-3");
    const fromEnd = cards.length - 1 - i;
    if      (fromEnd === 3) c.classList.add("msg-aged-1");
    else if (fromEnd === 4) c.classList.add("msg-aged-2");
    else if (fromEnd >= 5)  c.classList.add("msg-aged-3");
  });
}

function scrollToBottom() {
  requestAnimationFrame(() => { conversation.scrollTop = conversation.scrollHeight; });
}

// ── Typing indicator ──────────────────────────────────────────
let _typingCard = null;

function showTypingIndicator() {
  if (_typingCard) return;
  const card = document.createElement("div");
  card.className = "msg-card g typing-card card-mount";
  card.innerHTML = `
    <span class="typing-dot"></span>
    <span class="typing-dot"></span>
    <span class="typing-dot"></span>`;
  conversation.appendChild(card);
  _typingCard = card;
  scrollToBottom();
}

function removeTypingIndicator() {
  if (_typingCard) { _typingCard.remove(); _typingCard = null; }
}

// ── Send ──────────────────────────────────────────────────────
function sendMessage() {
  const text = composerInput.value.trim();
  if (!text) return;
  composerInput.value = "";
  // No local echo: bridge.send_text_message emits `transcript`
  // which onTranscript renders as a "YOU" bubble. One source of
  // truth = every surface (this Chat page, overlay chat, etc.)
  // shows the user message uniformly.
  callBridge("send_text_message", text);
  onStateChanged("thinking");
}

// ── Stop button — abort the running task ─────────────────────
(function _wireStop() {
  const btn = document.getElementById("stop-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.textContent = "■ Stopping…";
    try { if (window.__bridge && window.__bridge.stop_task) await window.__bridge.stop_task(); } catch (_) {}
    setTimeout(() => { btn.textContent = "■ Stop"; }, 800);
    onStateChanged("idle");
  });
})();

// ── Recent chats menu ────────────────────────────────────────
(function _wireRecent() {
  const btn = document.getElementById("recent-chats-btn");
  if (btn) btn.addEventListener("click", _toggleRecentMenu);
})();

// ── New Chat — clears the live thread + backend conversation context ──
(function _wireNewChat() {
  const btn = document.getElementById("new-chat-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    try {
      if (window.__bridge && window.__bridge.new_chat) {
        await window.__bridge.new_chat();
      }
    } catch (_) {}
    // Start a brand-new session (the old one is already saved per-message).
    _curSessionId = String(Date.now());
    _curMessages = [];
    // Clear the on-screen conversation.
    if (conversation) conversation.innerHTML = "";
    onStateChanged("idle");
    // Tiny confirmation bubble.
    try {
      const card = document.createElement("div");
      card.className = "msg-card g";
      card.innerHTML = '<div class="msg-body">Fresh start. What are we doing?</div>';
      conversation.appendChild(card);
    } catch (_) {}
  });
})();

// ── Page transitions ─────────────────────────────────────────
// CSS-only. .page in style.css has:
//   transition: opacity 220ms, transform 320ms
// so toggling .active on the right page slot animates the fade
// for free — no JS, no Motion, no null-target weak-map errors.
// The previous JS-driven animation pointed at #page-content
// which the shell rewrite removed; that's what was spamming the
// console.

/* ── Multi-page shell routing ──────────────────────────────────
   2026-06-04: the bottom nav is now wired to actual page slots in
   the DOM (.page[data-page=...]). Switching tabs swaps which .page
   has .active. All existing chat bindings (#conversation,
   #mic-btn, #composer-input, #send-btn, #status-pill) live INSIDE
   the chat page and stay bound for the lifetime of the app — the
   Bridge connection isn't affected by tab switching. */
const PAGE_TITLES = {
  home: "HOME",
  talk: "TALK",
  chat: "CHAT",
  skills: "VAULT",       // data-page=skills, but the section is the Vault
  knowledge: "KNOWLEDGE",
  memory: "MEMORY",
  swarm: "SWARM",
  connections: "CONNECTIONS",
  settings: "SETTINGS",
};

function setActivePage(page) {
  // Default to home if an unknown page slug arrives.
  if (!PAGE_TITLES[page]) page = "home";

  // Toggle nav-item highlights.
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.page === page);
  });

  // Swap which .page slot is visible.
  document.querySelectorAll("#pages .page").forEach(sec => {
    sec.classList.toggle("active", sec.dataset.page === page);
  });

  // Update the title-bar label (small teal text next to PROJECT G).
  const lbl = document.getElementById("active-page-label");
  if (lbl) lbl.textContent = PAGE_TITLES[page] || "";
}

document.querySelectorAll(".nav-item").forEach(btn => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.page;
    setActivePage(target);
    onPageChanged(target);
  });
});

// Per-page lifecycle hook. Right now only Talk has work to do
// (boot / pause the Three.js avatar render loop); the other pages
// are static placeholders. Centralised so adding side-effects per
// page later (e.g. lazy-load a heavy memory graph view) is just
// one branch in this function.
function onPageChanged(page) {
  // Vault page → lazy-load data from disk via bridge methods.
  // Cheap (file-read only) so we re-fetch on every visit so the
  // history reflects the latest run without a manual refresh.
  if (page === "skills") {
    _vaultLoad();
  }

  // Knowledge page → load sources + stats from the sqlite-vec
  // store. Also wire the drag-drop / paste / URL ingest UI on
  // FIRST visit (one-shot). Subsequent visits just refresh data.
  if (page === "knowledge") {
    _knowledgeLoad();
    _knowledgeWireUI();
  }

  // Settings page → refresh the live vision-toggle state from the
  // bridge (the worker's `enabled` flag is the source of truth)
  // and wire the toggle handler on first visit.
  if (page === "settings") {
    _settingsLoadVisionState();
    _settingsWireUI();
  }

  // Connections page → load the login-once web-service list.
  if (page === "connections") {
    _connectionsLoad();
  }

  // Home → live command-center dashboard.
  if (page === "home") {
    _dashboardLoad();
  }

  // Memory → what G knows (entities / commitments / recent).
  if (page === "memory") {
    _memoryLoad();
  }

  // Avatar disabled = no Talk page lifecycle hook fires at all.
  // The Talk nav-item is also hidden via CSS so this path is
  // effectively unreachable anyway, but defense-in-depth.
  if (!G_AVATAR_ENABLED) return;
  const ta = window.TalkAvatar;
  if (!ta) return;
  if (page === "talk") {
    // Defer start() until AFTER the .page CSS transition has
    // finished (160ms) — not just one rAF. The previous one-
    // frame defer wasn't enough because VRM model parse +
    // shader compile is 200-500ms of synchronous JS that
    // blocks the main thread; if it kicks in during the page
    // transition, the page never paints smoothly. Waiting 200ms
    // lets the .page fade complete first, THEN we eat the
    // init cost while the avatar slot is already painted dark.
    // Subsequent visits are cached and resume in <5ms — the
    // delay only applies to first init.
    setTimeout(() => {
      Promise.resolve(ta.start()).catch(err => {
        console.warn("[App] TalkAvatar.start() failed:", err);
      });
    }, 200);
  } else {
    // Pause IMMEDIATELY (synchronous) when leaving Talk so the
    // RAF chain is broken before the .page transition starts —
    // gives the outgoing fade a clean main thread to render on.
    try { ta.pause(); } catch (_) {}
  }
}

// ── Connections page (login-once web services) ───────────────
function _esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
function _connTimeAgo(ms) {
  if (!ms) return "";
  const s = Math.max(0, Math.floor((Date.now() - ms) / 1000));
  if (s < 60) return s + "s ago";
  if (s < 3600) return Math.floor(s / 60) + "m ago";
  if (s < 86400) return Math.floor(s / 3600) + "h ago";
  return Math.floor(s / 86400) + "d ago";
}

async function _connectionsLoad() {
  const host = document.getElementById("connections-list");
  if (!host || !window.__bridge || !window.__bridge.list_connections) return;
  try {
    const list = JSON.parse(await window.__bridge.list_connections() || "[]");
    if (!list.length) {
      host.innerHTML = '<div class="connections-empty">No services yet.</div>';
      return;
    }
    host.innerHTML = "";
    for (const c of list) {
      const connected = c.status === "connected";
      const pending = c.status === "pending";
      const row = document.createElement("div");
      row.className = "settings-row";
      const dot = connected ? "#10b981" : (pending ? "#f59e0b" : "#64748b");
      const statusTxt = connected ? "Connected"
        : (pending ? "Awaiting login…" : "Not connected");
      const sub = connected && c.last_used_ms
        ? ("last used " + _connTimeAgo(c.last_used_ms)) : c.url;
      row.innerHTML =
        '<div class="settings-row-info">' +
          '<div class="settings-row-label">' +
            '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;' +
            'background:' + dot + ';margin-right:8px;"></span>' +
            _esc(c.label) + ' <span style="color:#64748b;font-weight:400;">· ' +
            statusTxt + '</span></div>' +
          '<div class="settings-row-desc">' + _esc(sub || "") + '</div>' +
        '</div>' +
        '<div class="conn-actions">' +
          '<button class="knowledge-btn conn-connect" data-svc="' + _esc(c.service) + '">' +
            (connected ? "Re-login" : "Connect") + '</button>' +
          (connected ? '<button class="knowledge-btn conn-disconnect" data-svc="' +
            _esc(c.service) + '" style="margin-left:6px;">Forget</button>' : '') +
        '</div>';
      host.appendChild(row);
    }
    host.querySelectorAll(".conn-connect").forEach(b => {
      b.addEventListener("click", async () => {
        b.textContent = "Opening…";
        try {
          const r = JSON.parse(await window.__bridge.connect_service(b.dataset.svc) || "{}");
          b.textContent = r.ok ? "Sign in →" : "Failed";
        } catch (_) { b.textContent = "Failed"; }
        setTimeout(_connectionsLoad, 1500);
      });
    });
    host.querySelectorAll(".conn-disconnect").forEach(b => {
      b.addEventListener("click", async () => {
        try { await window.__bridge.disconnect_service(b.dataset.svc); } catch (_) {}
        _connectionsLoad();
      });
    });
    // "Connect any site" — add a custom service by URL (one-time wire).
    const addBtn = document.getElementById("conn-add-btn");
    if (addBtn && !addBtn._wired) {
      addBtn._wired = true;
      addBtn.addEventListener("click", async () => {
        const label = (document.getElementById("conn-add-label") || {}).value || "";
        const url = (document.getElementById("conn-add-url") || {}).value || "";
        if (!url.trim()) return;
        addBtn.textContent = "Opening…";
        try {
          await window.__bridge.add_custom_connection(label.trim(), url.trim());
        } catch (_) {}
        const l = document.getElementById("conn-add-label");
        const u = document.getElementById("conn-add-url");
        if (l) l.value = ""; if (u) u.value = "";
        addBtn.textContent = "Add & sign in";
        setTimeout(_connectionsLoad, 1200);
      });
    }
  } catch (err) {
    host.innerHTML = '<div class="connections-empty">Couldn\'t load connections.</div>';
    console.warn("[App] connections load failed:", err);
  }
}

// ── Home command-center dashboard ────────────────────────────
let _dashWired = false;
async function _dashboardLoad() {
  const b = window.__bridge;
  if (!b || !b.dashboard_snapshot) { setTimeout(_dashboardLoad, 250); return; }
  // Quick-action buttons (one-time wire).
  if (!_dashWired) {
    _dashWired = true;
    document.querySelectorAll(".dash-act").forEach(btn =>
      btn.addEventListener("click", () => { setActivePage(btn.dataset.go); onPageChanged(btn.dataset.go); }));
  }
  let d = {};
  try { d = JSON.parse(await b.dashboard_snapshot() || "{}"); }
  catch (e) { console.warn("[Dash] load failed:", e); return; }

  // Flags
  const flag = (id, on, label) => {
    const el = $id(id); if (!el) return;
    el.textContent = label;
    el.className = "dash-flag " + (on ? "dash-flag-on" : "dash-flag-off");
  };
  flag("dash-control", d.control_enabled, d.control_enabled ? "control ON" : "control off");
  flag("dash-vision", d.vision_on, d.vision_on ? "vision ON" : "vision off");
  const be = $id("dash-backend");
  if (be) { be.textContent = (d.backend || "backend"); be.className = "dash-flag dash-flag-neutral"; }

  // Stat cards
  const stats = [
    ["Tools", d.tool_count || 0, "#06b6d4"],
    ["Skills built", (d.learned_skills || []).length, "#a78bfa"],
    ["Web skills", d.web_skill_count || 0, "#34d399"],
    ["MCP servers", (d.mcp_servers || []).length, "#f59e0b"],
    ["Connections", (d.connections || []).filter(c => c.status === "connected").length, "#22d3ee"],
    ["Memories", d.memory_count || 0, "#fb7185"],
    ["Tasks run", d.runs_total || 0, "#60a5fa"],
  ];
  const host = $id("dash-stats");
  if (host) host.innerHTML = stats.map(([l, v, c]) =>
    '<div class="dash-stat"><div class="dash-stat-num" style="color:' + c + '">' +
    v + '</div><div class="dash-stat-label">' + l + '</div></div>').join("");

  // MCP health
  const mh = $id("dash-mcp");
  if (mh) {
    const m = d.mcp_health || [];
    mh.innerHTML = m.length === 0 ? '<div class="vault-empty">No MCP servers.</div>'
      : m.map(s => {
          const dot = (s.tools > 0) ? "#10b981" : "#ef4444";
          return '<div class="dash-health-row"><span class="dash-dot" style="background:' + dot +
            '"></span>' + _escSwarm(s.name) + '<span class="dash-health-n">' + (s.tools || 0) + '</span></div>';
        }).join("");
  }

  // Recent runs
  const rr = $id("dash-runs");
  if (rr) {
    const runs = d.recent_runs || [];
    rr.innerHTML = runs.length === 0 ? '<li class="vault-empty">No tasks yet.</li>'
      : runs.map(r => '<li class="dash-run"><span class="dash-run-goal">' +
          _escSwarm((r.goal || "task").slice(0, 70)) + '</span><span class="dash-run-status dash-run-' +
          _escSwarm(r.status || "") + '">' + _escSwarm(r.status || "") + '</span></li>').join("");
  }
}

// ── Memory page ──────────────────────────────────────────────
async function _memoryLoad() {
  const b = window.__bridge;
  if (!b || !b.memory_snapshot) { setTimeout(_memoryLoad, 250); return; }
  let d = {};
  try { d = JSON.parse(await b.memory_snapshot() || "{}"); } catch (e) { return; }
  const tot = $id("mem-total"); if (tot) tot.textContent = (d.total || 0) + " memories stored";
  const ents = d.entities || [];
  const ec = $id("mem-ent-count"); if (ec) ec.textContent = ents.length + " tracked";
  const eh = $id("mem-entities");
  if (eh) eh.innerHTML = ents.length === 0 ? '<div class="vault-empty">Nothing tracked yet — chat with G and it learns.</div>'
    : ents.map(e => '<div class="dash-run"><span class="dash-run-goal"><b>' +
        _escSwarm(e.name || "") + '</b> <span style="color:#64748b">' +
        _escSwarm((e.type || "")) + '</span> — ' + _escSwarm((e.state || "")) +
        '</span></div>').join("");
  const com = d.commitments || [];
  const cc = $id("mem-com-count"); if (cc) cc.textContent = com.length + " due";
  const ch = $id("mem-commitments");
  if (ch) ch.innerHTML = com.length === 0 ? '<div class="vault-empty">No open commitments.</div>'
    : com.map(c => '<div class="dash-run"><span class="dash-run-goal">📌 ' +
        _escSwarm(c.name || "") + '</span></div>').join("");
  const rec = d.recent || [];
  const rh = $id("mem-recent");
  if (rh) rh.innerHTML = rec.length === 0 ? '<div class="vault-empty">No recent turns.</div>'
    : rec.map(m => '<div class="dash-run"><span class="dash-run-goal">' +
        _escSwarm(String(m).slice(0, 110)) + '</span></div>').join("");
}

// ── Chat sessions (recent chats, ChatGPT/Claude-style) ───────
let _curSessionId = String(Date.now());
let _curMessages = [];
function _captureMsg(role, text) {
  if (!text) return;
  _curMessages.push({ role, text: String(text).slice(0, 4000) });
  // Auto-save the running session (debounced-ish: every message).
  try {
    if (window.__bridge && window.__bridge.save_chat_session && _curMessages.length)
      window.__bridge.save_chat_session(_curSessionId, JSON.stringify(_curMessages));
  } catch (_) {}
}
async function _toggleRecentMenu() {
  const menu = document.getElementById("recent-chats-menu");
  if (!menu) return;
  if (!menu.hidden) { menu.hidden = true; return; }
  let sessions = [];
  try { sessions = JSON.parse(await window.__bridge.list_chat_sessions() || "[]"); } catch (_) {}
  menu.innerHTML = sessions.length === 0
    ? '<div class="recent-empty">No past chats yet.</div>'
    : sessions.map(s => '<div class="recent-item" data-id="' + _escSwarm(s.id) + '">' +
        '<span class="recent-title">' + _escSwarm(s.title) + '</span>' +
        '<button class="recent-del" data-del="' + _escSwarm(s.id) + '">✕</button></div>').join("");
  menu.hidden = false;
  menu.querySelectorAll(".recent-item").forEach(it =>
    it.addEventListener("click", async (e) => {
      if (e.target.classList.contains("recent-del")) return;
      await _loadSession(it.dataset.id); menu.hidden = true;
    }));
  menu.querySelectorAll(".recent-del").forEach(b =>
    b.addEventListener("click", async (e) => {
      e.stopPropagation();
      try { await window.__bridge.delete_chat_session(b.dataset.del); } catch (_) {}
      _toggleRecentMenu(); _toggleRecentMenu();
    }));
}
async function _loadSession(id) {
  let s = null;
  try { s = JSON.parse(await window.__bridge.load_chat_session(id) || "null"); } catch (_) {}
  if (!s) return;
  if (conversation) conversation.innerHTML = "";
  _curSessionId = s.id; _curMessages = s.messages || [];
  for (const m of (s.messages || [])) {
    const card = document.createElement("div");
    card.className = "msg-card " + (m.role === "user" ? "you" : "g");
    card.innerHTML = '<div class="msg-body">' + _escSwarm(m.text) + '</div>';
    conversation.appendChild(card);
  }
}

// Boot on the Home page so the first thing the user sees is the
// new shell. The Chat tab carries the existing chat infrastructure
// and works the moment they click into it.
setActivePage("home");
// onPageChanged("home") is a no-op for now — explicit so the
// hook is visibly wired from page-one rather than ad-hoc.
onPageChanged("home");

// ── Talk page composer (mirror of the chat composer) ─────────
// Wires the Talk page's mic / input / send to the SAME bridge
// methods the chat composer uses. ONE conversation, multiple
// surfaces. State pill on Talk also subscribes to bridge state
// downstream (see bridge.state_changed handler).
const talkMicBtn  = $id("talk-mic-btn");
const talkInput   = $id("talk-composer-input");
const talkSendBtn = $id("talk-send-btn");

function sendTalkText() {
  if (!talkInput) return;
  const text = (talkInput.value || "").trim();
  if (!text) return;
  talkInput.value = "";
  // Same path as chat composer — bridge round-trips through the
  // text-turn worker and emits state + chunks + transcript to
  // every subscriber (chat page, overlay chat, AND the talk
  // page's state pill / avatar).
  callBridge("send_text_message", text);
}

if (talkSendBtn) talkSendBtn.addEventListener("click", sendTalkText);
if (talkInput)   talkInput.addEventListener("keydown", e => {
  if (e.key === "Enter") {
    e.preventDefault();
    sendTalkText();
  }
});

// Tap the talk mic = same action as the chat mic. We forward
// the click to the chat mic's handler so there's exactly ONE
// place that owns mic-toggle logic (_micEnabled + bridge call +
// icon update). updateMicButton() below was extended to keep
// the talk mic icon in sync with the chat mic, so both surfaces
// always show the same muted/live state.
if (talkMicBtn) talkMicBtn.addEventListener("click", () => {
  if (micBtn) micBtn.click();   // single owner of mic-toggle logic
});

// ── Window controls ───────────────────────────────────────────
dragRegion.addEventListener("mousedown", e => {
  if (e.button !== 0 || e.target.closest("#win-controls")) return;
  callBridge("start_drag");
});
dragRegion.addEventListener("dblclick", e => {
  if (e.target.closest("#win-controls")) return;
  callBridge("toggle_maximize");
});
btnMinimize.addEventListener("click", () => callBridge("minimize_window"));
btnMaximize.addEventListener("click", () => callBridge("toggle_maximize"));
btnClose.addEventListener("click",    () => callBridge("close_window"));

// ── Mic control ───────────────────────────────────────────────
// Click toggles the continuous listening loop (mute / unmute).
// While G is speaking, the same button becomes a "stop" control
// that cuts the reply off mid-sentence.
let _micEnabled   = true;
let _currentState = "idle";

const _MIC_ICONS = {
  live:  `<svg width="18" height="18" viewBox="0 0 20 20" fill="currentColor">
            <path d="M10 2a3 3 0 0 0-3 3v5a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/>
            <path fill-rule="evenodd" d="M5 9a1 1 0 0 1 1 1 4 4 0 0 0 8 0 1 1 0 1 1 2 0 6 6 0 0 1-5 5.917V17h2a1 1 0 1 1 0 2H7a1 1 0 1 1 0-2h2v-2.083A6 6 0 0 1 4 10a1 1 0 0 1 1-1z" clip-rule="evenodd"/>
          </svg>`,
  muted: `<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
            <path d="M7 5a3 3 0 0 1 6 0v5"/>
            <path d="M5 10a5 5 0 0 0 8 4M10 17v-2"/>
            <line x1="3" y1="3" x2="17" y2="17"/>
          </svg>`,
  stop:  `<svg width="15" height="15" viewBox="0 0 20 20" fill="currentColor">
            <rect x="3" y="3" width="14" height="14" rx="3"/>
          </svg>`,
};

function updateMicButton() {
  // Update the chat mic + the talk mic in lockstep. Both surfaces
  // are different views of the same mute state — mirroring the
  // class + icon HTML keeps them visually identical without a
  // second state machine.
  const buttons = [micBtn, $id("talk-mic-btn")].filter(Boolean);
  buttons.forEach(btn => btn.classList.remove(
    "mic-live", "mic-muted", "mic-stop",
  ));
  let cls, html, title;
  if (_currentState === "speaking") {
    cls   = "mic-stop";
    html  = _MIC_ICONS.stop;
    title = "Stop speaking";
  } else if (_micEnabled) {
    cls   = "mic-live";
    html  = _MIC_ICONS.live;
    title = "Mute mic";
  } else {
    cls   = "mic-muted";
    html  = _MIC_ICONS.muted;
    title = "Unmute mic";
  }
  buttons.forEach(btn => {
    btn.classList.add(cls);
    btn.innerHTML = html;
    btn.title = title;
  });
}

micBtn.addEventListener("click", () => {
  if (_currentState === "speaking") {
    callBridge("stop_speaking");      // cut G off
    return;
  }
  _micEnabled = !_micEnabled;
  callBridge("set_mic_enabled", _micEnabled);
  updateMicButton();
});

updateMicButton();   // initial paint

// ── Composer ──────────────────────────────────────────────────
sendBtn.addEventListener("click", sendMessage);
composerInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Vault page renderer
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Reads g_workspace/vault/*.jsonl + g_workspace/skills/*.py via
// three Bridge methods (list_vault_runs / read_vault_run /
// list_skills). Renders the skills card grid + the task history
// list. Clicking a task expands an accordion showing the FULL
// stage replay — including retries and skill-saves loud.

const _SKILL_NAME_LABEL = (name) =>
  // snake_case -> "Snake Case Label"
  String(name || "").split("_").map(w =>
    w ? w[0].toUpperCase() + w.slice(1) : w
  ).join(" ");

const _VAULT_STATUS_LABEL = {
  success:    "Verified",
  failure:    "Failed",
  incomplete: "Incomplete",
};

const _VAULT_STAGE_LABEL = {
  GET_TASK:         "Get task",
  DISSECT:          "Dissect",
  SKILL_CHECK:      "Skill check",
  SOLVE_AND_EXTEND: "Solve & extend",
  // Skill-gen substeps. Indented in label to communicate
  // they belong under SOLVE_AND_EXTEND.
  SKILL_DESIGN:     "↳ Design",
  SKILL_VALIDATE:   "↳ Validate (AST)",
  SKILL_INSTALL:    "↳ Install",
  SKILL_SMOKE:      "↳ Smoke-test",
  PERFORM:          "Perform",
  VERIFY_1:         "Verify ①",
  VERIFY_2:         "Verify ②",
  RETRY:            "Retry — loop back",
  SAVE_SKILL:       "Save skill",
  SUMMARY_REPORT:   "Summary",
};

function _vaultTimeAgo(ms) {
  if (!ms) return "—";
  const diff = Date.now() - ms;
  if (diff < 0) return "just now";
  const m = Math.floor(diff / 60000);
  if (m < 1)    return "just now";
  if (m < 60)   return m + "m ago";
  const h = Math.floor(m / 60);
  if (h < 24)   return h + "h ago";
  const d = Math.floor(h / 24);
  if (d < 30)   return d + "d ago";
  return new Date(ms).toLocaleDateString();
}

function _vaultEscape(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function _vaultLoad() {
  const b = window.__bridge;
  if (!b) {
    console.warn("[Vault] bridge not ready yet — retrying in 200ms");
    setTimeout(_vaultLoad, 200);
    return;
  }
  let runs = [], skills = [];
  try {
    const raw = await b.list_vault_runs();
    runs = JSON.parse(raw || "[]");
  } catch (exc) {
    console.warn("[Vault] list_vault_runs failed:", exc);
  }
  try {
    const raw = await b.list_skills();
    skills = JSON.parse(raw || "[]");
  } catch (exc) {
    console.warn("[Vault] list_skills failed:", exc);
  }

  // Top summary chips
  const totalRetries = runs.reduce((acc, r) => acc + (r.retries || 0), 0);
  $id("vault-stat-skills").textContent  = String(skills.length);
  $id("vault-stat-runs").textContent    = String(runs.length);
  $id("vault-stat-retries").textContent = String(totalRetries);
  $id("vault-skills-count").textContent =
    skills.length === 0 ? "none yet" :
    skills.length === 1 ? "1 skill"  : skills.length + " skills";
  $id("vault-runs-count").textContent =
    runs.length === 0 ? "no runs yet" :
    runs.length === 1 ? "1 run"        : runs.length + " runs";

  _renderVaultSkills(skills);
  _renderVaultRuns(runs);

  // Web skills G wrote (per-site DOM recipes) + MCP servers.
  try {
    const ws = JSON.parse(await b.list_web_skills() || "[]");
    const host = $id("vault-webskills-list");
    const cnt = $id("vault-webskills-count");
    if (cnt) cnt.textContent = ws.length === 0 ? "none yet" :
      ws.length === 1 ? "1 skill" : ws.length + " skills";
    if (host) {
      host.innerHTML = ws.length === 0
        ? '<div class="vault-empty">G hasn\'t written any web skills yet. Ask it to learn a site (build_web_skill).</div>'
        : ws.map(w =>
            '<div class="vault-skill-card"><div class="vault-skill-head">' +
            '<span class="vault-skill-icon">🌐</span><span class="vault-skill-name">' +
            _vaultEscape(w.name) + '</span><span class="vault-skill-when">' +
            _vaultEscape(w.service || '') + '</span>' +
            '<span class="vault-card-actions">' +
            '<button class="vault-btn vault-btn-runws" data-skill="' + _vaultEscape(w.name) + '">run</button>' +
            '<button class="vault-btn vault-btn-delws" data-skill="' + _vaultEscape(w.name) + '">delete</button>' +
            '</span></div><div class="vault-skill-desc">' + _vaultEscape(w.task || '') + '</div>' +
            '<div class="vault-skill-meta">' + (w.steps||0) + ' steps' +
            (w.params && w.params.length ? ' · params: ' + w.params.map(_vaultEscape).join(', ') : '') +
            '</div></div>').join("");
      host.querySelectorAll(".vault-btn-delws").forEach(b =>
        b.addEventListener("click", async () => {
          if (!confirm(`Delete web skill "${b.dataset.skill}"?`)) return;
          try { await window.__bridge.delete_web_skill(b.dataset.skill); } catch (_) {}
          _vaultLoad();
        }));
      host.querySelectorAll(".vault-btn-runws").forEach(b =>
        b.addEventListener("click", async () => {
          const rec = ws.find(x => x.name === b.dataset.skill) || {};
          const params = {};
          for (const p of (rec.params || [])) {
            const v = prompt(`Value for "${p}":`); if (v !== null) params[p] = v;
          }
          b.textContent = "running…";
          try { await window.__bridge.run_web_skill(b.dataset.skill, JSON.stringify(params)); } catch (_) {}
          b.textContent = "run";
        }));
    }
  } catch (exc) { console.warn("[Vault] web_skills failed:", exc); }

  try {
    const mcp = JSON.parse(await b.list_mcp_servers() || "[]");
    const host = $id("vault-mcp-list");
    const cnt = $id("vault-mcp-count");
    const totalTools = mcp.reduce((a, s) => a + (s.tools || 0), 0);
    if (cnt) cnt.textContent = mcp.length + " servers · " + totalTools + " tools";
    if (host) {
      const rows = mcp.map(s => {
        const runtime = /runtime/i.test(s.name);
        const dot = (s.tools > 0) ? "#10b981" : "#f59e0b";
        return '<div class="vault-skill-card"><div class="vault-skill-head">' +
          '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:' + dot + ';margin-right:8px;"></span>' +
          '<span class="vault-skill-name">' + _vaultEscape(s.name) + '</span>' +
          '<span class="vault-skill-when">' + (s.tools || 0) + ' tool(s)</span>' +
          (runtime ? '<span class="vault-card-actions"><button class="vault-btn vault-btn-delmcp" data-srv="' +
            _vaultEscape(s.name) + '">remove</button></span>' : '') +
          '</div></div>';
      }).join("");
      const adder = '<div class="conn-add-row" style="margin-top:10px;">' +
        '<input id="mcp-add-name" class="knowledge-title-input" placeholder="name (e.g. github)"/>' +
        '<input id="mcp-add-pkg" class="knowledge-title-input" placeholder="npm package OR https url"/>' +
        '<button id="mcp-add-btn" class="knowledge-btn">Install MCP</button></div>';
      host.innerHTML = (rows || '<div class="vault-empty">No MCP servers.</div>') + adder;
      host.querySelectorAll(".vault-btn-delmcp").forEach(b =>
        b.addEventListener("click", async () => {
          if (!confirm(`Remove MCP server "${b.dataset.srv}"?`)) return;
          try { await window.__bridge.remove_mcp_server(b.dataset.srv); } catch (_) {}
          _vaultLoad();
        }));
      const addBtn = document.getElementById("mcp-add-btn");
      if (addBtn) addBtn.addEventListener("click", async () => {
        const name = (document.getElementById("mcp-add-name") || {}).value || "";
        const pv = ((document.getElementById("mcp-add-pkg") || {}).value || "").trim();
        if (!pv) return;
        const isUrl = /^https?:\/\//i.test(pv);
        addBtn.textContent = "installing…";
        try {
          await window.__bridge.install_mcp_server(name.trim() || pv, isUrl ? "" : pv,
            isUrl ? pv : "", isUrl ? "http" : "stdio");
        } catch (_) {}
        addBtn.textContent = "Install MCP";
        setTimeout(_vaultLoad, 1500);
      });
    }
  } catch (exc) { console.warn("[Vault] mcp_servers failed:", exc); }
}

function _renderVaultSkills(skills) {
  const root = $id("vault-skills-list");
  if (!skills.length) {
    root.innerHTML = `<div class="vault-empty">
      G hasn't built any skills yet. When the orchestrator hits
      a goal that needs a tool the registry doesn't have, the
      <span class="vault-inline-stage">SOLVE&nbsp;&amp;&nbsp;EXTEND</span>
      stage will design one, validate it, register it live, and
      it'll show up here.
    </div>`;
    return;
  }
  root.innerHTML = "";
  for (const s of skills) {
    const card = document.createElement("div");
    card.className = "vault-skill-card";
    const when = s.generated_at_ms ? _vaultTimeAgo(s.generated_at_ms) : "—";
    const keys = (s.needs_keys || []).length
      ? `<span class="vault-skill-keys">🔑 ${s.needs_keys.map(_vaultEscape).join(", ")}</span>`
      : "";
    card.innerHTML = `
      <div class="vault-skill-head">
        <span class="vault-skill-icon">🔧</span>
        <span class="vault-skill-name">${_vaultEscape(s.name)}</span>
        <span class="vault-skill-when">${_vaultEscape(when)}</span>
        <span class="vault-card-actions">
          <button class="vault-btn vault-btn-code" data-skill="${_vaultEscape(s.name)}">code</button>
          <button class="vault-btn vault-btn-del" data-skill="${_vaultEscape(s.name)}">delete</button>
        </span>
      </div>
      <div class="vault-skill-desc">${_vaultEscape(s.description)}</div>
      <div class="vault-skill-meta">
        <span class="vault-skill-rationale">${_vaultEscape(s.rationale || "")}</span>
        ${keys}
      </div>
    `;
    root.appendChild(card);
  }
  root.querySelectorAll(".vault-btn-code").forEach(b =>
    b.addEventListener("click", () => _viewSkillCode(b.dataset.skill)));
  root.querySelectorAll(".vault-btn-del").forEach(b =>
    b.addEventListener("click", async () => {
      if (!confirm(`Delete skill "${b.dataset.skill}"? This removes it permanently.`)) return;
      try { await window.__bridge.delete_skill(b.dataset.skill); } catch (_) {}
      _vaultLoad();
    }));
}

async function _viewSkillCode(name) {
  try {
    const r = JSON.parse(await window.__bridge.read_skill_code(name) || "{}");
    _showCodeModal(name, r.ok ? r.code : ("// " + (r.error || "not found")));
  } catch (e) { _showCodeModal(name, "// error: " + e); }
}

function _showCodeModal(title, code) {
  let m = document.getElementById("g-code-modal");
  if (!m) {
    m = document.createElement("div");
    m.id = "g-code-modal";
    m.className = "g-modal";
    m.innerHTML = '<div class="g-modal-box"><div class="g-modal-head">' +
      '<span id="g-modal-title"></span><button id="g-modal-close">✕</button></div>' +
      '<pre id="g-modal-code"></pre></div>';
    document.body.appendChild(m);
    m.addEventListener("click", e => { if (e.target === m) m.classList.remove("open"); });
    document.getElementById("g-modal-close").addEventListener("click",
      () => m.classList.remove("open"));
  }
  document.getElementById("g-modal-title").textContent = title;
  document.getElementById("g-modal-code").textContent = code;
  m.classList.add("open");
}

function _renderVaultRuns(runs) {
  const root = $id("vault-runs-list");
  if (!runs.length) {
    root.innerHTML = `<li class="vault-empty">
      No tasks recorded yet. Every orchestrated turn lands here.
    </li>`;
    return;
  }
  root.innerHTML = "";
  for (const r of runs) {
    const li = document.createElement("li");
    li.className = "vault-run";
    li.dataset.runId = r.run_id;
    li.dataset.status = r.status;

    const when    = _vaultTimeAgo(r.timestamp_ms);
    const status  = _VAULT_STATUS_LABEL[r.status] || r.status;
    const skillsChip = r.skills_built > 0
      ? `<span class="vault-chip-mini vault-chip-mini-skill">🔧 +${r.skills_built}</span>`
      : "";
    const retriesChip = r.retries > 0
      ? `<span class="vault-chip-mini vault-chip-mini-retry">↺ ${r.retries}</span>`
      : "";

    li.innerHTML = `
      <button class="vault-run-head" type="button" aria-expanded="false">
        <span class="vault-run-arrow">▸</span>
        <span class="vault-run-goal">${_vaultEscape(r.goal)}</span>
        <span class="vault-run-meta">
          ${skillsChip}
          ${retriesChip}
          <span class="vault-run-status status-${r.status}">${status}</span>
          <span class="vault-run-when">${when}</span>
        </span>
      </button>
      <div class="vault-run-body" hidden></div>
    `;
    li.querySelector(".vault-run-head").addEventListener("click",
      () => _vaultToggleRun(li, r.run_id));
    root.appendChild(li);
  }
}

async function _vaultToggleRun(li, runId) {
  const head = li.querySelector(".vault-run-head");
  const body = li.querySelector(".vault-run-body");
  const open = head.getAttribute("aria-expanded") === "true";
  if (open) {
    head.setAttribute("aria-expanded", "false");
    body.hidden = true;
    li.classList.remove("expanded");
    return;
  }
  head.setAttribute("aria-expanded", "true");
  li.classList.add("expanded");
  body.hidden = false;
  if (body.dataset.loaded === "1") return;   // cached
  body.innerHTML = '<div class="vault-loading">loading…</div>';

  const b = window.__bridge;
  let events = [];
  try {
    const raw = await b.read_vault_run(runId);
    events = JSON.parse(raw || "[]");
  } catch (exc) {
    body.innerHTML = `<div class="vault-empty">Couldn't read run: ${_vaultEscape(exc)}</div>`;
    return;
  }
  if (!events.length) {
    body.innerHTML = `<div class="vault-empty">No events recorded for this run.</div>`;
    return;
  }
  body.dataset.loaded = "1";

  // Cache events on the body element so the Provenance tab can
  // re-read without another bridge call.
  body._vaultEvents = events;

  // Tabbed body: Replay (default, narrative) | Provenance (graph).
  body.innerHTML = `
    <div class="vault-tabs">
      <button class="vault-tab active" data-tab="replay">Replay</button>
      <button class="vault-tab" data-tab="provenance">Provenance</button>
    </div>
    <div class="vault-tab-body" data-tab="replay">${_renderVaultReplay(events)}</div>
    <div class="vault-tab-body" data-tab="provenance" hidden></div>
  `;
  body.querySelectorAll(".vault-tab").forEach(btn => {
    btn.addEventListener("click", () => _vaultSwitchTab(body, btn.dataset.tab, runId));
  });
}

async function _vaultSwitchTab(body, tab, runId) {
  // Toggle active states + body visibility.
  body.querySelectorAll(".vault-tab").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  body.querySelectorAll(".vault-tab-body").forEach(d => {
    d.hidden = d.dataset.tab !== tab;
  });
  // Render Provenance on demand (lazy — saves vis-network init
  // cost until the user actually wants it).
  if (tab === "provenance") {
    const pane = body.querySelector('.vault-tab-body[data-tab="provenance"]');
    if (pane.dataset.rendered === "1") return;
    pane.dataset.rendered = "1";
    await _vaultRenderProvenance(pane, body._vaultEvents || [], runId);
  }
}

// ── Skills-index cache for the Provenance transform ──────────
// The graph's skillsIndex param is { name -> meta } so transform
// can mark skill_used / skill_built and pull description for
// the detail panel. We fetch once and cache; refresh on each
// Vault page activation so newly-built skills show up.
let _skillsIndexCache = null;
async function _ensureSkillsIndex() {
  if (_skillsIndexCache) return _skillsIndexCache;
  const b = window.__bridge;
  try {
    const raw = await b.list_skills();
    const arr = JSON.parse(raw || "[]");
    const idx = {};
    for (const s of arr) {
      if (s && s.name) idx[s.name] = s;
    }
    _skillsIndexCache = idx;
    return idx;
  } catch (exc) {
    console.warn("[Vault] skills-index load failed:", exc);
    return {};
  }
}

async function _vaultRenderProvenance(pane, events, runId) {
  pane.innerHTML = `<div class="vault-loading">building graph…</div>`;
  if (typeof vis === "undefined" || !window.VaultGraph) {
    pane.innerHTML = `<div class="vault-empty">
      Graph library didn't load. Check ui/vendor/vis-network.min.js.
    </div>`;
    return;
  }
  const skillsIndex = await _ensureSkillsIndex();
  const { nodes, edges, legend } =
    window.VaultGraph.buildGraph(events, skillsIndex);

  // Layout: legend chip row + canvas + side detail panel.
  pane.innerHTML = `
    <div class="prov-legend">
      ${legend.map(L =>
        `<span class="prov-legend-chip prov-group-${_vaultEscape(L.group)}">
           <span class="prov-legend-dot" style="background:${L.color}"></span>
           ${_vaultEscape(L.label)}
         </span>`).join("")}
    </div>
    <div class="prov-wrap">
      <div class="prov-canvas" data-runid="${_vaultEscape(runId)}"></div>
      <aside class="prov-detail" hidden>
        <header class="prov-detail-head">
          <span class="prov-detail-title">Node</span>
          <button class="prov-detail-close" type="button" title="Close">×</button>
        </header>
        <div class="prov-detail-body"></div>
      </aside>
    </div>
  `;
  const canvas = pane.querySelector(".prov-canvas");
  const detail = pane.querySelector(".prov-detail");
  const detailBody = pane.querySelector(".prov-detail-body");
  const detailTitle = pane.querySelector(".prov-detail-title");
  pane.querySelector(".prov-detail-close").addEventListener(
    "click", () => { detail.hidden = true; });

  // Translate our group → vis-network node visual.
  const visNodes = nodes.map(n => ({
    id:     n.id,
    label:  n.label,
    group:  n.group,
    hidden: !!n.hidden,
    _ourExtra: n.extra,
    _ourGroup: n.group,
  }));
  const visEdges = edges.map((e, i) => ({
    id:    "e-" + i,
    from:  e.from,
    to:    e.to,
    _type: e.type,
    hidden: !!e.hidden,
    color: _edgeColor(e.type),
    arrows: { to: { enabled: true, scaleFactor: 0.55 } },
    dashes: (e.type === "retry"),
    smooth: (e.type === "retry")
              ? { type: "curvedCW", roundness: 0.30 }
              : { type: "cubicBezier", roundness: 0.30 },
    width:  (e.type === "retry") ? 1.8 : 1.2,
  }));

  const groups = {
    task:        { color: { background: "#23303f", border: "#A5B4C4" },
                   font:  { color: "#E5EEFA" },
                   shape: "box",  margin: 12 },
    step:        { color: { background: "#0d1c2c", border: "#6DE1FF" },
                   font:  { color: "#D2EEFB" },
                   shape: "box",  margin: 10 },
    failed:      { color: { background: "#2a1418", border: "#F87171" },
                   font:  { color: "#FCD3D3" },
                   shape: "box",  margin: 10 },
    skill_built: { color: { background: "#2a2218", border: "#F0B74A" },
                   font:  { color: "#FFE2BB", face: "monospace" },
                   shape: "box",  margin: 10,
                   borderWidth: 2 },
    skill_used:  { color: { background: "#251a2e", border: "#C084FC" },
                   font:  { color: "#E2C9FF", face: "monospace" },
                   shape: "box",  margin: 10 },
    source:      { color: { background: "#0d2030", border: "#8AD0FF" },
                   font:  { color: "#BFE3FA" },
                   shape: "box",  margin: 8 },
    substep:     { color: { background: "#1c1726", border: "#E2C9FF" },
                   font:  { color: "#E2C9FF" },
                   shape: "box",  margin: 8 },
    failed_substep: { color: { background: "#2a1418", border: "#F87171" },
                     font:  { color: "#FCD3D3" },
                     shape: "box",  margin: 8 },
  };

  const network = new vis.Network(
    canvas,
    { nodes: new vis.DataSet(visNodes),
      edges: new vis.DataSet(visEdges) },
    {
      autoResize: true,
      groups: groups,
      nodes: {
        font: { size: 12, face: "Inter, sans-serif", multi: true },
        shape: "box",
        margin: 10,
        shadow: false,
        borderWidth: 1,
      },
      edges: {
        color: { color: "rgba(109,225,255,0.42)", inherit: false },
        width: 1.2,
      },
      layout: {
        hierarchical: {
          enabled: true,
          direction: "LR",
          sortMethod: "directed",
          levelSeparation: 165,
          nodeSpacing: 110,
          treeSpacing: 80,
        },
      },
      physics: false,
      interaction: {
        dragNodes: true,
        zoomView: true,
        hover: true,
      },
    },
  );

  // Click: open detail panel for node. If it's a built-skill
  // node, also reveal the build sub-chain (hidden children).
  network.on("click", (params) => {
    if (!params.nodes || !params.nodes.length) {
      detail.hidden = true;
      return;
    }
    const nodeId = params.nodes[0];
    const node = visNodes.find(n => n.id === nodeId);
    if (!node) return;

    detail.hidden = false;
    detailTitle.textContent =
      (node._ourGroup === "skill_built") ? "Built skill" :
      (node._ourGroup === "skill_used")  ? "Used skill"  :
      (node._ourGroup === "source")      ? "Source"      :
      (node._ourGroup === "task")        ? "Goal"        :
      (node._ourGroup === "substep" || node._ourGroup === "failed_substep") ? "Sub-step" :
      "Step";

    detailBody.innerHTML = _renderProvDetail(node);

    // Built-skill: reveal the build sub-chain.
    if (node._ourGroup === "skill_built") {
      const childEdges = visEdges.filter(e =>
        e._type === "substep" && (e.from === nodeId || _chainHas(e, nodeId, visEdges)));
      // Reveal substep nodes + their substep edges.
      const reveal = new Set();
      const queue = [nodeId];
      while (queue.length) {
        const id = queue.shift();
        visEdges.forEach(e => {
          if (e._type === "substep" && e.from === id) {
            reveal.add(e.id);
            reveal.add(e.to);
            queue.push(e.to);
          }
        });
      }
      const ds = network.body.data;
      ds.edges.forEach(e => {
        if (reveal.has(e.id)) ds.edges.update({ id: e.id, hidden: false });
      });
      ds.nodes.forEach(n => {
        if (reveal.has(n.id)) ds.nodes.update({ id: n.id, hidden: false });
      });
    }
  });
}

function _chainHas(_e, _nodeId, _all) { return false; }

function _edgeColor(type) {
  switch (type) {
    case "retry":        return { color: "#F87171", highlight: "#F87171", opacity: 0.9 };
    case "builds":       return { color: "rgba(240,183,74,0.75)" };
    case "uses":         return { color: "rgba(192,132,252,0.70)" };
    case "derived_from": return { color: "rgba(138,208,255,0.55)" };
    case "substep":      return { color: "rgba(226,201,255,0.45)" };
    default:             return { color: "rgba(109,225,255,0.45)" };
  }
}

function _renderProvDetail(node) {
  const e = node._ourExtra || {};
  const grp = node._ourGroup;

  if (grp === "task") {
    return `<div class="prov-detail-goal">${_vaultEscape(e.goal || "")}</div>`;
  }

  if (grp === "skill_built" || grp === "skill_used") {
    const built = grp === "skill_built";
    return `
      <div class="prov-detail-row">
        <span class="prov-detail-k">Name</span>
        <span class="prov-detail-v prov-mono">${_vaultEscape(e.skill_name || "")}</span>
      </div>
      ${e.description ? `
      <div class="prov-detail-row">
        <span class="prov-detail-k">Description</span>
        <span class="prov-detail-v">${_vaultEscape(e.description)}</span>
      </div>` : ""}
      ${e.rationale ? `
      <div class="prov-detail-row">
        <span class="prov-detail-k">Rationale</span>
        <span class="prov-detail-v prov-italic">${_vaultEscape(e.rationale)}</span>
      </div>` : ""}
      ${e.filename ? `
      <div class="prov-detail-row">
        <span class="prov-detail-k">File</span>
        <span class="prov-detail-v prov-mono">g_workspace/skills/${_vaultEscape(e.filename)}</span>
      </div>` : ""}
      ${built && e.run_id ? `
      <div class="prov-detail-row">
        <span class="prov-detail-k">Origin run</span>
        <span class="prov-detail-v prov-mono">${_vaultEscape(e.run_id)}</span>
      </div>` : ""}
      ${built ? `
      <div class="prov-detail-note">
        ${
          (e.description || e.filename)
            ? "Click any sub-step node now revealed below the skill to see the design / validate / install / smoke outcomes for that build."
            : "No build telemetry recorded for this skill (created before substep telemetry shipped). The skill itself works fine; the lineage just isn't there."
        }
      </div>` : ""}
    `;
  }

  if (grp === "source") {
    return `
      <div class="prov-detail-row">
        <span class="prov-detail-k">Source</span>
        <a class="prov-detail-v prov-link" href="${_vaultEscape(e.value)}" target="_blank">
          ${_vaultEscape(e.label || e.value)}
        </a>
      </div>
      <div class="prov-detail-row">
        <span class="prov-detail-k">URL</span>
        <span class="prov-detail-v prov-mono">${_vaultEscape(e.value)}</span>
      </div>
    `;
  }

  // step / failed / substep / failed_substep — render the
  // event's reasoning + tool + result_summary cleanly.
  const parts = [];
  parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Stage</span>
      <span class="prov-detail-v">${_vaultEscape(_VAULT_STAGE_LABEL[e.stage] || e.stage || "")}</span>
    </div>`);
  parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Status</span>
      <span class="prov-detail-v">${_vaultEscape(e.status || "")}</span>
    </div>`);
  if (e.tool) parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Tool</span>
      <span class="prov-detail-v prov-mono">${_vaultEscape(e.tool)}</span>
    </div>`);
  if (e.reasoning) parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Reasoning</span>
      <span class="prov-detail-v">${_vaultEscape(e.reasoning)}</span>
    </div>`);
  if (e.result_summary) parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Result</span>
      <span class="prov-detail-v">${_vaultEscape(e.result_summary)}</span>
    </div>`);
  if (e.extra && e.extra.failed_error) parts.push(`
    <div class="prov-detail-row">
      <span class="prov-detail-k">Error</span>
      <span class="prov-detail-v prov-mono prov-fail">${_vaultEscape(e.extra.failed_error)}</span>
    </div>`);
  return parts.join("");
}

function _renderVaultReplay(events) {
  // Render every event in order as a stage card, mirroring the
  // Mind panel visual. RETRY + SAVE_SKILL get extra loudness so
  // the failure→adapt→win arcs jump off the page.
  const parts = [];
  for (const ev of events) {
    if (ev.stage === "GET_TASK") continue;   // already shown in the row header
    const stageName = _VAULT_STAGE_LABEL[ev.stage] || ev.stage;
    const status = ev.status || "thinking";
    const reasoning = ev.reasoning || "";
    const tool = ev.tool ? `<span class="replay-chip">${_vaultEscape(ev.tool)}</span>` : "";
    const result = ev.result_summary
      ? `<span class="replay-chip ${status === "failure" ? "replay-chip-fail" : ""}">${_vaultEscape(String(ev.result_summary).slice(0, 140))}</span>`
      : "";
    const skillBuilt = ev.extra && (ev.extra.skill_built || ev.extra.skill_name);
    const needsKey = ev.extra && ev.extra.needs_key;
    const skillBadge = skillBuilt
      ? `<span class="replay-skill-badge">🔧 NEW SKILL · ${_vaultEscape(skillBuilt)}</span>`
      : "";
    const keyBadge = needsKey
      ? `<span class="replay-skill-badge">🔑 NEEDS KEY · ${_vaultEscape(needsKey)}</span>`
      : "";
    const loopBack = ev.stage === "RETRY"
      ? `<span class="replay-loopback">↺ looped back to planning</span>`
      : "";
    parts.push(`
      <div class="replay-stage" data-status="${status}" data-stage="${ev.stage}">
        ${loopBack}
        <div class="replay-stage-head">
          <span class="replay-stage-name">${_vaultEscape(stageName)}</span>
          <span class="replay-stage-status">${_vaultEscape(status)}</span>
        </div>
        <div class="replay-reasoning">${_vaultEscape(reasoning)}</div>
        <div class="replay-meta">${tool}${result}${skillBadge}${keyBadge}</div>
      </div>
    `);
  }
  return `<div class="replay-wrap">${parts.join("")}</div>`;
}


// ── KNOWLEDGE page ──────────────────────────────────────────────
// Persistent RAG store. Volume headline + source cards + ingest
// UI (drag-drop file / paste text / single URL). Live progress
// arrives via the bridge.knowledge_progress signal which feeds
// onKnowledgeProgress() below.
//
// State is intentionally module-level (no class) — same shape as
// the Vault renderer.

let _knowledgeWired = false;
let _knowledgeActiveTitle = null;   // current in-flight ingest

async function _knowledgeLoad() {
  if (!window.__bridge) return;
  try {
    const statsJson = await window.__bridge.knowledge_stats();
    const stats = JSON.parse(statsJson || "{}");
    _renderKnowledgeStats(stats);
    const sourcesJson = await window.__bridge.list_knowledge_sources();
    const sources = JSON.parse(sourcesJson || "[]");
    _renderKnowledgeSources(sources);
  } catch (exc) {
    console.warn("[Knowledge] load failed:", exc);
  }
}

function _renderKnowledgeStats(stats) {
  const $n = (id) => document.getElementById(id);
  $n("knowledge-sources-count").textContent = (stats.sources || 0).toLocaleString();
  $n("knowledge-chunks-count").textContent  = (stats.chunks  || 0).toLocaleString();
  $n("knowledge-words-count").textContent   = (stats.words   || 0).toLocaleString();
  const bytes = stats.size_bytes || 0;
  let sizeLabel;
  if (bytes < 1024)              sizeLabel = `${bytes} B`;
  else if (bytes < 1024 * 1024)  sizeLabel = `${(bytes / 1024).toFixed(1)} KB`;
  else                           sizeLabel = `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  $n("knowledge-size").textContent = sizeLabel;

  const warn = $n("knowledge-key-warning");
  if (warn) warn.hidden = !!stats.has_embedding_key;
}

function _renderKnowledgeSources(sources) {
  const list = document.getElementById("knowledge-sources-list");
  if (!list) return;
  list.innerHTML = "";
  if (!sources || sources.length === 0) {
    list.innerHTML = `<li class="knowledge-empty">No sources yet — feed something to start.</li>`;
    return;
  }
  for (const s of sources) {
    const li = document.createElement("li");
    li.className = "knowledge-source-card";
    li.dataset.sourceId = s.source_id;
    const date = new Date((s.ingested_at || 0) * 1000);
    const dateLabel = isNaN(date) ? "?" : date.toLocaleString();
    const statusBadge = (s.status && s.status !== "ready")
      ? `<span class="knowledge-status knowledge-status-${s.status}">${s.status}</span>`
      : "";
    li.innerHTML = `
      <div class="knowledge-source-head">
        <div class="knowledge-source-info">
          <div class="knowledge-source-title">${_vaultEscape(s.title || "(untitled)")}</div>
          <div class="knowledge-source-meta">
            <span class="knowledge-source-type">${_vaultEscape(s.type || "?")}</span>
            <span class="knowledge-source-counts">${(s.num_chunks||0).toLocaleString()} chunks · ${(s.num_words||0).toLocaleString()} words</span>
            <span class="knowledge-source-date">${dateLabel}</span>
            ${statusBadge}
          </div>
        </div>
        <button class="knowledge-source-delete" title="Delete this source" data-source-id="${_vaultEscape(s.source_id)}">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none"
               stroke="currentColor" stroke-width="1.8"
               stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 6h18"/>
            <path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
            <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
            <line x1="10" y1="11" x2="10" y2="17"/>
            <line x1="14" y1="11" x2="14" y2="17"/>
          </svg>
        </button>
      </div>
      <div class="knowledge-source-detail" hidden></div>
    `;
    const head = li.querySelector(".knowledge-source-head");
    const delBtn = li.querySelector(".knowledge-source-delete");
    head.addEventListener("click", (e) => {
      // Don't toggle when the click bubbled up from the delete button.
      if (e.target.closest(".knowledge-source-delete")) return;
      _knowledgeToggleSource(li, s.source_id);
    });
    delBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete "${s.title}"? This wipes its ${s.num_chunks} chunks + embeddings.`)) {
        return;
      }
      try {
        const res = JSON.parse(await window.__bridge.delete_knowledge_source(s.source_id) || "{}");
        if (!res.ok) {
          _knowledgeShowError(`Delete failed: ${res.error}`);
          return;
        }
        // Refresh page state — stats + source list.
        _knowledgeLoad();
      } catch (exc) {
        _knowledgeShowError(`Delete crashed: ${exc}`);
      }
    });
    list.appendChild(li);
  }
}

async function _knowledgeToggleSource(cardEl, sourceId) {
  const detail = cardEl.querySelector(".knowledge-source-detail");
  if (!detail) return;
  if (!detail.hidden) {
    detail.hidden = true;
    cardEl.classList.remove("open");
    return;
  }
  detail.innerHTML = `<div class="knowledge-detail-loading">Loading chunks…</div>`;
  detail.hidden = false;
  cardEl.classList.add("open");
  try {
    const json = await window.__bridge.read_knowledge_source(sourceId);
    const data = JSON.parse(json || "null");
    if (!data) {
      detail.innerHTML = `<div class="knowledge-detail-empty">Source not found.</div>`;
      return;
    }
    const chunks = data.chunks || [];
    if (chunks.length === 0) {
      detail.innerHTML = `<div class="knowledge-detail-empty">No chunks stored.</div>`;
      return;
    }
    const parts = [];
    parts.push(`<div class="knowledge-detail-meta">${_vaultEscape(data.origin || "")}</div>`);
    for (const c of chunks) {
      const txt = (c.text || "").length > 600
        ? c.text.slice(0, 600) + "…"
        : (c.text || "");
      parts.push(`
        <div class="knowledge-chunk">
          <div class="knowledge-chunk-head">
            <span class="knowledge-chunk-idx">#${c.chunk_index}</span>
            <span class="knowledge-chunk-kind">${_vaultEscape(c.kind || "content")}</span>
            <span class="knowledge-chunk-wc">${(c.word_count||0).toLocaleString()} words</span>
          </div>
          <div class="knowledge-chunk-text">${_vaultEscape(txt)}</div>
        </div>
      `);
    }
    detail.innerHTML = parts.join("");
  } catch (exc) {
    detail.innerHTML = `<div class="knowledge-detail-empty">Load failed: ${_vaultEscape(String(exc))}</div>`;
  }
}

function _knowledgeWireUI() {
  if (_knowledgeWired) return;
  _knowledgeWired = true;

  // ── Drag-drop / click-to-pick file ──
  const drop = document.getElementById("knowledge-drop");
  const fileInput = document.getElementById("knowledge-file-input");
  if (drop && fileInput) {
    drop.addEventListener("click", () => fileInput.click());
    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.classList.add("dragging");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("dragging");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || files.length === 0) return;
      const f = files[0];
      // QtWebEngine drop events expose a path on the File object
      // when the file came from the OS (not a synthetic Blob).
      const path = f.path || f.webkitRelativePath || f.name;
      if (!path) {
        _knowledgeShowError("Couldn't get the file path. Try the click-to-pick instead.");
        return;
      }
      _knowledgeIngestFile(path);
    });
    fileInput.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const path = f.path || f.webkitRelativePath || f.name;
      _knowledgeIngestFile(path);
      // Reset so re-selecting the same file fires change again.
      e.target.value = "";
    });
  }

  // ── Paste-text ingest ──
  const pasteBtn = document.getElementById("knowledge-paste-btn");
  const pasteInput = document.getElementById("knowledge-paste-input");
  const titleInput = document.getElementById("knowledge-title-input");
  if (pasteBtn && pasteInput && titleInput) {
    pasteBtn.addEventListener("click", () => {
      const text = pasteInput.value.trim();
      if (!text) {
        _knowledgeShowError("Paste some text first.");
        return;
      }
      const title = titleInput.value.trim();
      if (window.__bridge && window.__bridge.ingest_text) {
        window.__bridge.ingest_text(text, title);
        pasteInput.value = "";
        titleInput.value = "";
      }
    });
  }

  // ── URL ingest ──
  const urlBtn = document.getElementById("knowledge-url-btn");
  const urlInput = document.getElementById("knowledge-url-input");
  if (urlBtn && urlInput) {
    const fire = () => {
      const url = urlInput.value.trim();
      if (!url) {
        _knowledgeShowError("Enter a URL first.");
        return;
      }
      if (window.__bridge && window.__bridge.ingest_url) {
        window.__bridge.ingest_url(url);
        urlInput.value = "";
      }
    };
    urlBtn.addEventListener("click", fire);
    urlInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") fire();
    });
  }
}

function _knowledgeIngestFile(path) {
  if (!window.__bridge || !window.__bridge.ingest_file) return;
  window.__bridge.ingest_file(path);
}

function _knowledgeShowError(msg) {
  const box = document.getElementById("knowledge-progress");
  if (!box) return;
  box.innerHTML = `<div class="knowledge-progress-error">${_vaultEscape(msg)}</div>`;
  setTimeout(() => { if (box) box.innerHTML = ""; }, 4000);
}

// Live ingest progress — driven by bridge.knowledge_progress.
// Each event has at least {phase, title}. The renderer keeps
// a one-line status pill above the source list; on 'done' it
// refreshes the source list + headline counts.
function onKnowledgeProgress(jsonStr) {
  let ev = null;
  try { ev = JSON.parse(jsonStr || "{}"); }
  catch (exc) {
    console.warn("[Knowledge/progress] bad JSON:", exc);
    return;
  }
  const box = document.getElementById("knowledge-progress");
  if (!box) return;
  const phase = ev.phase || "?";
  const title = ev.title || ev.source_id || "(?)";
  _knowledgeActiveTitle = title;
  let label = "";
  if      (phase === "extracting") label = "Extracting text…";
  else if (phase === "chunking")   label = "Chunking…";
  else if (phase === "chunked")    label = `Chunked into ${ev.num_chunks} piece(s).`;
  else if (phase === "embedding")  label = `Embedding ${ev.done}/${ev.total}…`;
  else if (phase === "embedded")   label = `Embedded ${ev.total} chunk(s).`;
  else if (phase === "stored")     label = `Stored. ${ev.num_chunks} chunks · ${ev.num_words.toLocaleString()} words.`;
  else if (phase === "duplicate")  label = "Already in store — skipping.";
  else if (phase === "error")      label = `Failed at ${ev.stage}: ${ev.error}`;
  else if (phase === "done")       label = ev.ok ? "Ingest complete." : `Ingest failed: ${ev.error}`;

  const pillClass = (phase === "error" || (phase === "done" && !ev.ok))
    ? "knowledge-progress-error"
    : (phase === "done" || phase === "stored" || phase === "duplicate")
      ? "knowledge-progress-success"
      : "knowledge-progress-running";

  box.innerHTML = `
    <div class="knowledge-progress-pill ${pillClass}">
      <span class="knowledge-progress-title">${_vaultEscape(title)}</span>
      <span class="knowledge-progress-label">${_vaultEscape(label)}</span>
    </div>
  `;

  // Terminal phases — refresh the source list + counts so the
  // new card pops in. Add a slight delay for 'done' so the
  // success state stays visible briefly.
  if (phase === "stored" || phase === "duplicate"
      || phase === "done" || phase === "error") {
    setTimeout(() => { _knowledgeLoad(); }, 200);
  }
  if (phase === "done" || phase === "error") {
    setTimeout(() => {
      const box2 = document.getElementById("knowledge-progress");
      if (box2 && _knowledgeActiveTitle === title) box2.innerHTML = "";
    }, 4500);
  }
}


// ── SETTINGS page ──────────────────────────────────────────────
// Currently houses only the JARVIS-mode vision-control toggle.
// More toggles slot in as siblings of .settings-row inside the
// .settings-group block in index.html.

let _settingsWired = false;

async function _settingsLoadVisionState() {
  if (!window.__bridge || !window.__bridge.vision_status) return;
  try {
    const json = await window.__bridge.vision_status();
    const st = JSON.parse(json || "{}");
    const cb = document.getElementById("vision-toggle");
    const status = document.getElementById("vision-status");
    if (!cb || !status) return;
    cb.checked = !!st.enabled;
    cb.disabled = !st.available;
    if (!st.available) {
      status.textContent = st.reason || "vision deps unavailable";
      status.className = "settings-row-status error";
    } else if (st.enabled) {
      status.textContent = "Tracking active. Camera open.";
      status.className = "settings-row-status";
    } else {
      status.textContent = "Off — camera released. Zero idle cost.";
      status.className = "settings-row-status idle";
    }
    // Camera dropdown — populate + select the current index.
    await _settingsLoadCameras(st.camera_index);
  } catch (exc) {
    console.warn("[Settings] vision_status failed:", exc);
  }
}

async function _settingsLoadCameras(currentIdx) {
  if (!window.__bridge || !window.__bridge.list_vision_cameras) return;
  const sel = document.getElementById("vision-camera-select");
  if (!sel) return;
  sel.disabled = true;
  sel.innerHTML = `<option value="-1">— probing —</option>`;
  try {
    const json = await window.__bridge.list_vision_cameras();
    const cams = JSON.parse(json || "[]");
    if (!cams || cams.length === 0) {
      sel.innerHTML = `<option value="-1">(no cameras found)</option>`;
      sel.disabled = true;
      return;
    }
    sel.innerHTML = cams.map(c =>
      `<option value="${c.index}">${_vaultEscape(c.name)}</option>`
    ).join("");
    if (typeof currentIdx === "number"
        && cams.some(c => c.index === currentIdx)) {
      sel.value = String(currentIdx);
    } else {
      sel.value = String(cams[0].index);
    }
    sel.disabled = false;
  } catch (exc) {
    console.warn("[Settings] list_vision_cameras failed:", exc);
    sel.innerHTML = `<option value="-1">(probe failed)</option>`;
    sel.disabled = true;
  }
}

function _settingsWireUI() {
  if (_settingsWired) return;
  _settingsWired = true;
  const cb = document.getElementById("vision-toggle");
  if (!cb) return;
  cb.addEventListener("change", () => {
    const on = cb.checked;
    if (!window.__bridge || !window.__bridge.set_vision_enabled) return;
    window.__bridge.set_vision_enabled(on);
    // Optimistic status update; the real state from sig_state will
    // overwrite this when the worker confirms. If no real state
    // change arrives in 10s, the optimistic text is misleading
    // ("Starting…" forever) — wipe it back to a neutral prompt.
    const status = document.getElementById("vision-status");
    if (status) {
      status.textContent = on ? "Starting camera…" : "Releasing camera…";
      status.className = "settings-row-status";
    }
    if (window._visionOptimisticTimer) {
      clearTimeout(window._visionOptimisticTimer);
    }
    window._visionOptimisticTimer = setTimeout(() => {
      const s = document.getElementById("vision-status");
      if (!s) return;
      const t = (s.textContent || "").trim();
      if (t === "Starting camera…" || t === "Releasing camera…") {
        s.textContent = on
          ? "Camera taking too long — try a different one from the dropdown."
          : "Worker still tearing down. If it's stuck, restart G.";
        s.className = "settings-row-status error";
      }
    }, 10000);
  });

  // Camera dropdown — change picks the new index (worker reopens on
  // next tick when currently tracking). Refresh re-probes the OS for
  // newly plugged cameras without restarting the app.
  const sel = document.getElementById("vision-camera-select");
  if (sel) {
    sel.addEventListener("change", () => {
      const idx = parseInt(sel.value, 10);
      if (!Number.isFinite(idx) || idx < 0) return;
      if (window.__bridge && window.__bridge.set_vision_camera_index) {
        window.__bridge.set_vision_camera_index(idx);
        const status = document.getElementById("vision-status");
        if (status && cb.checked) {
          status.textContent = `Switching to camera ${idx}…`;
          status.className = "settings-row-status";
        }
      }
    });
  }
  const refresh = document.getElementById("vision-camera-refresh");
  if (refresh) {
    refresh.addEventListener("click", async () => {
      const sel2 = document.getElementById("vision-camera-select");
      const current = sel2 ? parseInt(sel2.value, 10) : 0;
      await _settingsLoadCameras(Number.isFinite(current) ? current : 0);
    });
  }
  // Subscribe to live vision_state updates so the status text
  // tracks the worker (not just our optimistic flip).
  if (window.__bridge && window.__bridge.vision_state
      && window.__bridge.vision_state.connect) {
    window.__bridge.vision_state.connect((state) => {
      const status = document.getElementById("vision-status");
      if (!status) return;
      const cb2 = document.getElementById("vision-toggle");
      const label = ({
        off:      "Off — camera released. Zero idle cost.",
        starting: "Starting camera…",
        tracking: "Tracking active. Hand visible.",
        no_hand:  "Camera on. No hand in frame.",
        error:    "Vision error — check the console.",
      })[state] || state;
      status.textContent = label;
      status.className = "settings-row-status"
        + (state === "error" ? " error" : (state === "off" ? " idle" : ""));
      if (cb2 && state === "error") {
        cb2.checked = false;
      }
    });
  }
}


// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Camera preview widget — shows webcam feed while gesture
// control is active. Draggable, minimizable, ~8fps polling.
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
(function () {
  const FRAME_INTERVAL = 125; // ms (~8fps)
  let _frameTimer = null;
  let _minimized = false;

  const el      = () => document.getElementById("cam-preview");
  const body    = () => document.getElementById("cam-preview-body");
  const img     = () => document.getElementById("cam-preview-img");
  const dot     = () => document.getElementById("cam-preview-dot");
  const minBtn  = () => document.getElementById("cam-minimize-btn");
  const closeBtn= () => document.getElementById("cam-close-btn");
  const bar     = () => document.getElementById("cam-preview-bar");

  function _startPolling() {
    if (_frameTimer) return;
    _frameTimer = setInterval(_fetchFrame, FRAME_INTERVAL);
    _fetchFrame(); // immediate first frame
  }

  function _stopPolling() {
    if (_frameTimer) { clearInterval(_frameTimer); _frameTimer = null; }
  }

  async function _fetchFrame() {
    if (!window.__bridge || !window.__bridge.get_camera_frame) return;
    if (_minimized) return;
    try {
      const b64 = await window.__bridge.get_camera_frame();
      if (b64 && b64.length > 0) {
        const i = img();
        if (i) i.src = "data:image/jpeg;base64," + b64;
        const d = dot();
        if (d) { d.classList.remove("starting"); d.classList.add("active"); }
      }
    } catch (_) {}
  }

  function showPreview() {
    const e = el();
    if (e) {
      e.style.display = "block";
      const d = dot();
      if (d) { d.classList.remove("active"); d.classList.add("starting"); }
    }
    _startPolling();
  }

  function hidePreview() {
    const e = el();
    if (e) e.style.display = "none";
    _stopPolling();
  }

  function _wireControls() {
    const mb = minBtn();
    if (mb && !mb._wired) {
      mb._wired = true;
      mb.addEventListener("click", () => {
        _minimized = !_minimized;
        const b = body();
        if (b) b.classList.toggle("minimized", _minimized);
        mb.textContent = _minimized ? "+" : "—";
        if (!_minimized) _fetchFrame();
      });
    }

    const cb = closeBtn();
    if (cb && !cb._wired) {
      cb._wired = true;
      cb.addEventListener("click", () => {
        // Turn the toggle off — same as the user flipping the switch
        const toggle = document.getElementById("vision-toggle");
        if (toggle) { toggle.checked = false; toggle.dispatchEvent(new Event("change")); }
        hidePreview();
      });
    }

    // Drag support on the title bar
    const b = bar();
    if (b && !b._dragWired) {
      b._dragWired = true;
      let startX, startY, startLeft, startBottom;
      b.addEventListener("mousedown", (e) => {
        if (e.target === minBtn() || e.target === closeBtn()) return;
        const p = el();
        if (!p) return;
        startX = e.clientX; startY = e.clientY;
        const rect = p.getBoundingClientRect();
        startLeft   = rect.left;
        startBottom = window.innerHeight - rect.bottom;
        document.addEventListener("mousemove", onMove);
        document.addEventListener("mouseup", onUp, { once: true });
      });
      function onMove(e) {
        const p = el();
        if (!p) return;
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;
        p.style.left   = Math.max(0, startLeft + dx) + "px";
        p.style.right  = "auto";
        p.style.bottom = Math.max(0, startBottom - dy) + "px";
        p.style.top    = "auto";
      }
      function onUp() { document.removeEventListener("mousemove", onMove); }
    }
  }

  // Expose for use by _settingsWireUI toggle handler
  window._camPreview = { show: showPreview, hide: hidePreview };

  // Wire controls once DOM is ready
  document.addEventListener("DOMContentLoaded", _wireControls);

  // Also patch the existing vision_state signal to show/hide the preview
  function _hookVisionState() {
    if (!window.__bridge || !window.__bridge.vision_state
        || !window.__bridge.vision_state.connect) {
      setTimeout(_hookVisionState, 500);
      return;
    }
    window.__bridge.vision_state.connect((state) => {
      if (state === "tracking" || state === "starting") {
        _wireControls();
        showPreview();
      } else if (state === "off") {
        hidePreview();
      }
    });
  }
  _hookVisionState();
})();
