const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const micBtn = document.getElementById("micBtn");
const voiceCallBtn = document.getElementById("voiceCallBtn");
const newChatBtn = document.getElementById("newChatBtn");
const newChatSidebarBtn = document.getElementById("newChatSidebarBtn");
const autoSpeakToggle = document.getElementById("autoSpeakToggle");
const statusLine = document.getElementById("statusLine");
const ttsAudio = document.getElementById("ttsAudio");
const starterChips = document.getElementById("starterChips");
const starterPanel = document.getElementById("starterPanel");
const sidebar = document.getElementById("sidebar");
const menuToggleBtn = document.getElementById("menuToggleBtn");
const sidebarTopics = document.getElementById("sidebarTopics");
const topbarDot = document.getElementById("topbarDot");
const topbarStatus = document.getElementById("topbarStatus");
const sessionBadge = document.getElementById("sessionBadge");

const stepSafety = document.getElementById("stepSafety");
const stepRetrieval = document.getElementById("stepRetrieval");
const stepGeneration = document.getElementById("stepGeneration");
const railStateLabel = document.getElementById("railStateLabel");
const matchModeLabel = document.getElementById("matchModeLabel");
const matchCategory = document.getElementById("matchCategory");
const matchScore = document.getElementById("matchScore");
const matchSource = document.getElementById("matchSource");
const scoreBarFill = document.getElementById("scoreBarFill");

const voiceCallModal = document.getElementById("voiceCallModal");
const callStage = document.getElementById("callStage");
const callDuration = document.getElementById("callDuration");
const callStatePill = document.getElementById("callStatePill");
const callHint = document.getElementById("callHint");
const callUserLine = document.getElementById("callUserLine");
const callUserText = document.getElementById("callUserText");
const callBotLine = document.getElementById("callBotLine");
const callBotText = document.getElementById("callBotText");
const callMetaLine = document.getElementById("callMetaLine");
const callMuteBtn = document.getElementById("callMuteBtn");
const callActionBtn = document.getElementById("callActionBtn");
const callEndBtn = document.getElementById("callEndBtn");

let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let recordTimerId = null;
let recordSeconds = 0;
let activePlayButton = null;
let pipelineTimerIds = [];
let serverSttAvailable = true;
let serverTtsAvailable = true;
let activeRecognition = null;
let ttsCancelToken = 0;

let callActive = false;
let callMuted = false;
let callState = "idle";
let callStream = null;
let callAudioCtx = null;
let callAnalyser = null;
let callTimerId = null;
let callSeconds = 0;
let callTurnRecorder = null;
let callTurnChunks = [];
let callVadInterval = null;
let callTurnAbort = null;
let callRecognition = null;
let callTurnResolveStop = null;

function getSessionId() {
  let sid = sessionStorage.getItem("psych_chat_session_id");
  if (!sid) {
    sid = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    sessionStorage.setItem("psych_chat_session_id", sid);
  }
  sessionBadge.textContent = `Session ${sid.slice(0, 8)}`;
  return sid;
}

function clearPipelineTimers() {
  pipelineTimerIds.forEach((id) => clearTimeout(id));
  pipelineTimerIds = [];
}

function setPipelineLoading() {
  clearPipelineTimers();
  [stepSafety, stepRetrieval, stepGeneration].forEach((el) => {
    el.className = "pipeline-step";
  });
  stepSafety.classList.add("active");
  railStateLabel.textContent = "Running";
  topbarDot.classList.add("busy");
  topbarStatus.textContent = "Checking safety and guides";

  pipelineTimerIds.push(
    setTimeout(() => {
      stepSafety.className = "pipeline-step done";
      stepRetrieval.classList.add("active");
    }, 350),
    setTimeout(() => {
      stepRetrieval.className = "pipeline-step done";
      stepGeneration.classList.add("active");
    }, 800)
  );
}

function updatePipelineOutcome(data) {
  clearPipelineTimers();
  topbarDot.classList.remove("busy");
  topbarStatus.textContent = "Safety screen active";

  if (data.mode === "crisis") {
    stepSafety.className = "pipeline-step alert";
    stepRetrieval.className = "pipeline-step";
    stepGeneration.className = "pipeline-step";
    railStateLabel.textContent = "Crisis route";
    matchModeLabel.textContent = "Crisis priority";
    matchCategory.textContent = "Crisis support";
    matchScore.textContent = "-";
    matchSource.textContent = "Helpline config";
    scoreBarFill.style.width = "0%";
    return;
  }

  stepSafety.className = "pipeline-step done";
  stepRetrieval.className = "pipeline-step done";
  stepGeneration.className = "pipeline-step done";
  railStateLabel.textContent = "Complete";

  const modeLabels = {
    rag: "Verified RAG",
    fallback: "General fallback",
    no_answer: "No match",
  };
  matchModeLabel.textContent = modeLabels[data.mode] || data.mode;
  matchCategory.textContent = data.matched_category || "None above threshold";
  matchScore.textContent = typeof data.score === "number" ? `${(data.score * 100).toFixed(1)}%` : "-";
  matchSource.textContent =
    Array.isArray(data.sources) && data.sources.length
      ? data.sources.map((s) => s.source).join(", ")
      : "-";
  const pct = typeof data.score === "number" ? Math.min(100, Math.max(0, data.score * 100)) : 0;
  scoreBarFill.style.width = `${pct}%`;
}

function resetPipelineIdle() {
  clearPipelineTimers();
  [stepSafety, stepRetrieval, stepGeneration].forEach((el) => {
    el.className = "pipeline-step";
  });
  railStateLabel.textContent = "Ready";
  topbarDot.classList.remove("busy");
  topbarStatus.textContent = "Safety screen active";
  matchModeLabel.textContent = "Idle";
  matchCategory.textContent = "-";
  matchScore.textContent = "-";
  matchSource.textContent = "-";
  scoreBarFill.style.width = "0%";
}

function buildWelcomeGreeting() {
  const box = document.createElement("div");
  box.className = "msg msg-bot";
  box.id = "welcomeGreeting";
  box.innerHTML = `
    <div class="msg-meta"><span class="pill pos">Ready to listen</span></div>
    <div>Tell me what feels heavy right now, or pick one of the four situations above. When a verified guide matches your situation, I cite the source and category directly. Otherwise, I clearly mark general AI guidance.</div>
  `;
  return box;
}

function resetSession() {
  sessionStorage.removeItem("psych_chat_session_id");
  chatMessages.innerHTML = "";
  chatMessages.appendChild(buildWelcomeGreeting());
  starterPanel.hidden = false;
  resetPipelineIdle();
  getSessionId();
  setStatus("");
}

function setStatus(content, kind = "text") {
  statusLine.innerHTML = "";
  if (!content) return;
  if (kind === "recording") {
    const waves = document.createElement("span");
    waves.className = "voice-waves";
    for (let i = 0; i < 5; i += 1) waves.appendChild(document.createElement("span"));
    const label = document.createElement("span");
    label.className = "mono-num";
    label.textContent = content;
    statusLine.append(waves, label);
  } else if (kind === "spinner") {
    const spin = document.createElement("span");
    spin.className = "spinner";
    const label = document.createElement("span");
    label.textContent = content;
    statusLine.append(spin, label);
  } else {
    statusLine.textContent = content;
  }
}

function createPill(text, variant) {
  const span = document.createElement("span");
  span.className = `pill ${variant}`;
  span.textContent = text;
  return span;
}

function appendLoadingBubble() {
  const box = document.createElement("div");
  box.className = "msg msg-bot";
  box.id = "pendingReplyBubble";

  const row = document.createElement("div");
  row.style.display = "flex";
  row.style.alignItems = "center";
  row.style.gap = "10px";

  const dots = document.createElement("span");
  dots.className = "typing-cadence";
  dots.append(document.createElement("span"), document.createElement("span"), document.createElement("span"));

  const label = document.createElement("span");
  label.style.color = "var(--muted)";
  label.style.fontSize = "13px";
  label.textContent = "Checking safety and searching verified support documents...";

  row.append(dots, label);
  box.appendChild(row);
  chatMessages.appendChild(box);
  box.scrollIntoView({ behavior: "smooth", block: "end" });
  return { box, label };
}

function cleanForSpeech(rawText) {
  return (rawText || "")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/\*([^*\n]+)\*/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^[\*\-\u2022]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitSpeechSentences(text) {
  const clean = cleanForSpeech(text);
  if (!clean) return [];
  const rawParts = clean.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [clean];
  const chunks = [];
  let buf = "";
  for (const part of rawParts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    if ((buf + " " + trimmed).trim().length <= 180) {
      buf = (buf + " " + trimmed).trim();
    } else {
      if (buf) chunks.push(buf);
      buf = trimmed;
    }
  }
  if (buf) chunks.push(buf);
  return chunks;
}

function pickPreferredBrowserVoice() {
  if (!("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  return (
    voices.find((v) => v.lang && v.lang.startsWith("en") && /Samantha|Natural|Google|Karen|Serena|Daniel/i.test(v.name)) ||
    voices.find((v) => v.lang && v.lang.startsWith("en")) ||
    null
  );
}

function stopSpeaking() {
  ttsCancelToken += 1;
  ttsAudio.pause();
  ttsAudio.currentTime = 0;
  ttsAudio.onended = null;
  ttsAudio.onerror = null;
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  if (activePlayButton) {
    activePlayButton.disabled = false;
    activePlayButton.textContent = "Listen";
    activePlayButton = null;
  }
}

function speakWithBrowserFallback(text, buttonEl = null) {
  if (!("speechSynthesis" in window)) return Promise.resolve(false);
  const chunks = splitSpeechSentences(text);
  if (!chunks.length) return Promise.resolve(false);

  const token = ++ttsCancelToken;
  window.speechSynthesis.cancel();
  if (activePlayButton && activePlayButton !== buttonEl) {
    activePlayButton.textContent = "Listen";
  }
  if (buttonEl) {
    buttonEl.disabled = false;
    buttonEl.innerHTML = '<span class="voice-waves playing"><span></span><span></span><span></span></span><span>Playing</span>';
    activePlayButton = buttonEl;
  }

  const preferredVoice = pickPreferredBrowserVoice();
  return new Promise((resolve) => {
    let idx = 0;
    const finishAll = (ok) => {
      if (buttonEl && activePlayButton === buttonEl) {
        buttonEl.textContent = "Listen";
        activePlayButton = null;
      }
      resolve(ok);
    };

    const speakNext = () => {
      if (token !== ttsCancelToken) {
        finishAll(false);
        return;
      }
      if (idx >= chunks.length) {
        finishAll(true);
        return;
      }
      try {
        const utterance = new SpeechSynthesisUtterance(chunks[idx]);
        utterance.rate = 0.99;
        if (preferredVoice) utterance.voice = preferredVoice;
        idx += 1;
        utterance.onend = speakNext;
        utterance.onerror = () => finishAll(false);
        window.speechSynthesis.speak(utterance);
      } catch {
        finishAll(false);
      }
    };
    speakNext();
  });
}

async function speakText(text, buttonEl = null) {
  if (!text) return false;

  const browserSpeaking = "speechSynthesis" in window && window.speechSynthesis.speaking;
  if (activePlayButton && activePlayButton === buttonEl && (!ttsAudio.paused || browserSpeaking)) {
    stopSpeaking();
    return false;
  }

  stopSpeaking();
  const token = ttsCancelToken;

  if (!serverTtsAvailable) {
    const ok = await speakWithBrowserFallback(text, buttonEl);
    if (!ok && token === ttsCancelToken) {
      setStatus("Voice output unavailable in this browser.");
    }
    return ok;
  }

  if (buttonEl) {
    buttonEl.disabled = true;
    buttonEl.innerHTML = '<span class="spinner"></span><span>Synthesizing</span>';
  }
  try {
    const res = await fetch("/api/voice/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleanForSpeech(text) }),
    });
    if (token !== ttsCancelToken) return false;
    if (!res.ok) {
      if (res.status === 503) serverTtsAvailable = false;
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Voice playback failed.");
    }
    const blob = await res.blob();
    if (token !== ttsCancelToken) return false;
    const url = URL.createObjectURL(blob);
    ttsAudio.src = url;
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.innerHTML = '<span class="voice-waves playing"><span></span><span></span><span></span></span><span>Playing</span>';
      activePlayButton = buttonEl;
    }
    return await new Promise((resolve) => {
      const done = (played) => {
        URL.revokeObjectURL(url);
        if (activePlayButton === buttonEl && buttonEl) {
          buttonEl.textContent = "Listen";
          activePlayButton = null;
        }
        resolve(played);
      };
      ttsAudio.onended = () => done(true);
      ttsAudio.onerror = () => done(false);
      ttsAudio.play().catch(() => done(false));
    });
  } catch (err) {
    if (token !== ttsCancelToken) return false;
    const ok = await speakWithBrowserFallback(text, buttonEl);
    if (ok) {
      return true;
    }
    setStatus(`Voice output unavailable: ${err.message}`);
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.textContent = "Listen";
    }
    return false;
  }
}

function appendInlineMarkdown(parent, line) {
  const tokenPattern = /(\*\*[^*]+?\*\*|__[^_]+?__|`[^`]+?`|\*[^*\n]+?\*)/g;
  let lastIndex = 0;
  let match;
  while ((match = tokenPattern.exec(line)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(line.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") || token.startsWith("__")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else {
      const em = document.createElement("em");
      em.textContent = token.slice(1, -1);
      parent.appendChild(em);
    }
    lastIndex = tokenPattern.lastIndex;
  }
  if (lastIndex < line.length) {
    parent.appendChild(document.createTextNode(line.slice(lastIndex)));
  }
}

function renderFormattedMarkdown(container, rawText) {
  container.innerHTML = "";
  const text = (rawText || "").replace(/\r\n/g, "\n");
  if (!text) return;

  const lines = text.split("\n");
  let paragraphLines = [];
  let listEl = null;
  let listType = null;

  const flushParagraph = () => {
    if (!paragraphLines.length) return;
    const p = document.createElement("p");
    paragraphLines.forEach((line, idx) => {
      if (idx > 0) p.appendChild(document.createElement("br"));
      appendInlineMarkdown(p, line);
    });
    container.appendChild(p);
    paragraphLines = [];
  };

  const flushList = () => {
    listEl = null;
    listType = null;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    const headingMatch = trimmed.match(/^#{1,3}\s+(.+)$/);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const heading = document.createElement("p");
      heading.className = "msg-heading";
      appendInlineMarkdown(heading, headingMatch[1]);
      container.appendChild(heading);
      continue;
    }

    const bulletMatch = trimmed.match(/^[\*\-\u2022]\s+(.+)$/);
    if (bulletMatch) {
      flushParagraph();
      if (listType !== "ul") {
        listEl = document.createElement("ul");
        listType = "ul";
        container.appendChild(listEl);
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, bulletMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    const orderedMatch = trimmed.match(/^\d+[\.\)]\s+(.+)$/);
    if (orderedMatch) {
      flushParagraph();
      if (listType !== "ol") {
        listEl = document.createElement("ol");
        listType = "ol";
        container.appendChild(listEl);
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, orderedMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    if (listEl && listEl.lastElementChild && /^\s{2,}\S/.test(rawLine)) {
      listEl.lastElementChild.appendChild(document.createTextNode(" "));
      appendInlineMarkdown(listEl.lastElementChild, trimmed);
      continue;
    }

    flushList();
    paragraphLines.push(trimmed);
  }

  flushParagraph();
  flushList();
}

function setBubbleText(bodyEl, role, text) {
  const value = text || "";
  bodyEl.dataset.rawText = value;
  if (role === "bot") {
    renderFormattedMarkdown(bodyEl, value);
  } else {
    bodyEl.textContent = value;
  }
}

function appendMessageBubble({
  role,
  text,
  mode = "rag",
  matched_category = null,
  score = null,
  sources = [],
  log_id = null,
  feedback = null,
}) {
  starterPanel.hidden = true;
  const box = document.createElement("div");
  box.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;

  let metaEl = null;
  if (role === "bot") {
    if (mode === "fallback") box.classList.add("msg-fallback");
    if (mode === "crisis") box.classList.add("msg-crisis");

    metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    renderMetaPills(metaEl, { mode, matched_category, score });
    box.appendChild(metaEl);
  }

  const body = document.createElement("div");
  body.className = "msg-body";
  setBubbleText(body, role, text);
  box.appendChild(body);

  const srcDiv = document.createElement("div");
  srcDiv.className = "msg-sources";
  if (role === "bot" && Array.isArray(sources) && sources.length > 0) {
    srcDiv.textContent = `Sources: ${sources.map((s) => `${s.source} (${s.category})`).join(" | ")}`;
  } else {
    srcDiv.hidden = true;
  }
  box.appendChild(srcDiv);

  let actionsEl = null;
  if (role === "bot") {
    actionsEl = document.createElement("div");
    actionsEl.className = "msg-actions";
    if (text) {
      populateBotActions(actionsEl, { getText: () => body.dataset.rawText || body.textContent, log_id, feedback });
    }
    box.appendChild(actionsEl);
  }

  chatMessages.appendChild(box);
  box.scrollIntoView({ behavior: "smooth", block: "end" });
  return { box, body, metaEl, srcDiv, actionsEl };
}

function renderMetaPills(metaEl, { mode, matched_category, score }) {
  metaEl.innerHTML = "";
  if (mode === "crisis") {
    metaEl.appendChild(createPill("Crisis priority support", "neg"));
  } else if (mode === "rag") {
    metaEl.appendChild(createPill("Verified document answer", "pos"));
    if (matched_category) {
      metaEl.appendChild(createPill(matched_category, "accent"));
    }
    if (typeof score === "number") {
      metaEl.appendChild(createPill(`Match ${(score * 100).toFixed(0)}%`, ""));
    }
  } else if (mode === "fallback") {
    metaEl.appendChild(createPill("General AI fallback (not from verified docs)", "warn"));
    if (typeof score === "number") {
      metaEl.appendChild(createPill(`Best doc ${(score * 100).toFixed(0)}%`, ""));
    }
  } else if (mode === "pending") {
    metaEl.appendChild(createPill("Processing", ""));
  } else if (mode === "error") {
    metaEl.appendChild(createPill("Service error", "neg"));
  } else {
    metaEl.appendChild(createPill("No document match", ""));
  }
}

async function submitFeedback(logId, value, helpfulBtn, notHelpfulBtn) {
  if (!logId) return;
  helpfulBtn.disabled = true;
  notHelpfulBtn.disabled = true;
  try {
    const res = await fetch(`/api/chat/${logId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ feedback: value }),
    });
    if (!res.ok) throw new Error("Failed to save feedback");
    helpfulBtn.classList.toggle("feedback-active", value === "helpful");
    notHelpfulBtn.classList.toggle("feedback-active", value === "not_helpful");
  } catch {
    // Allow retry quietly if temporary error occurred.
  } finally {
    helpfulBtn.disabled = false;
    notHelpfulBtn.disabled = false;
  }
}

function populateBotActions(actionsEl, { getText, log_id = null, feedback = null }) {
  actionsEl.innerHTML = "";
  const listenBtn = document.createElement("button");
  listenBtn.type = "button";
  listenBtn.className = "btn sm";
  listenBtn.textContent = "Listen";
  listenBtn.addEventListener("click", () => speakText(getText(), listenBtn));
  actionsEl.appendChild(listenBtn);

  if (log_id) {
    const helpfulBtn = document.createElement("button");
    helpfulBtn.type = "button";
    helpfulBtn.className = `btn sm${feedback === "helpful" ? " feedback-active" : ""}`;
    helpfulBtn.textContent = "Helpful";

    const notHelpfulBtn = document.createElement("button");
    notHelpfulBtn.type = "button";
    notHelpfulBtn.className = `btn sm${feedback === "not_helpful" ? " feedback-active" : ""}`;
    notHelpfulBtn.textContent = "Not helpful";

    helpfulBtn.addEventListener("click", () => submitFeedback(log_id, "helpful", helpfulBtn, notHelpfulBtn));
    notHelpfulBtn.addEventListener("click", () => submitFeedback(log_id, "not_helpful", helpfulBtn, notHelpfulBtn));
    actionsEl.append(helpfulBtn, notHelpfulBtn);
  }
}

function applyStageToRail(stage) {
  [stepSafety, stepRetrieval, stepGeneration].forEach((el) => {
    el.className = "pipeline-step";
  });
  topbarDot.classList.add("busy");
  railStateLabel.textContent = "Running";
  if (stage === "safety") {
    stepSafety.classList.add("active");
    topbarStatus.textContent = "Checking crisis safety";
  } else if (stage === "retrieval") {
    stepSafety.className = "pipeline-step done";
    stepRetrieval.classList.add("active");
    topbarStatus.textContent = "Searching verified guides";
  } else if (stage === "generation") {
    stepSafety.className = "pipeline-step done";
    stepRetrieval.className = "pipeline-step done";
    stepGeneration.classList.add("active");
    topbarStatus.textContent = "Drafting reply";
  }
}

async function sendMessage(text, { autoSpeak = autoSpeakToggle.checked, abortSignal = null } = {}) {
  const trimmed = text.trim();
  if (!trimmed) return null;

  sidebar.classList.remove("open");
  appendMessageBubble({ role: "user", text: trimmed });
  messageInput.value = "";
  sendBtn.disabled = true;
  sendBtn.innerHTML = '<span class="spinner"></span><span>Sending</span>';
  setPipelineLoading();

  const pending = appendLoadingBubble();
  let streamBubble = null;

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      signal: abortSignal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: trimmed,
        session_id: getSessionId(),
      }),
    });

    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || "Failed to connect to chat stream.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let donePayload = null;

    const processFrame = (frame) => {
      const lines = frame.split("\n");
      let eventName = "message";
      let dataLine = "";
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) return;
      const payload = JSON.parse(dataLine);

      if (eventName === "stage") {
        clearPipelineTimers();
        applyStageToRail(payload.stage);
        pending.label.textContent = payload.label || "Working...";
      } else if (eventName === "meta") {
        if (pending.box.parentNode) pending.box.remove();
        streamBubble = appendMessageBubble({
          role: "bot",
          text: "",
          mode: payload.mode,
          matched_category: payload.matched_category,
          score: payload.score,
          sources: payload.sources,
        });
        updatePipelineOutcome(payload);
      } else if (eventName === "token") {
        if (!streamBubble) {
          if (pending.box.parentNode) pending.box.remove();
          streamBubble = appendMessageBubble({ role: "bot", text: "", mode: "rag" });
        }
        const nextRaw = (streamBubble.body.dataset.rawText || "") + payload.text;
        setBubbleText(streamBubble.body, "bot", nextRaw);
        streamBubble.box.scrollIntoView({ behavior: "smooth", block: "end" });
      } else if (eventName === "replace" && streamBubble) {
        setBubbleText(streamBubble.body, "bot", payload.text);
      } else if (eventName === "error") {
        throw new Error(payload.detail || "Streaming error.");
      } else if (eventName === "done") {
        donePayload = payload;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        processFrame(frame);
      }
    }

    buffer += decoder.decode().replace(/\r\n/g, "\n");
    if (buffer.trim()) {
      for (const frame of buffer.split("\n\n")) {
        if (frame.trim()) processFrame(frame);
      }
    }

    if (pending.box.parentNode) pending.box.remove();
    if (donePayload) {
      updatePipelineOutcome(donePayload);
      if (!streamBubble) {
        streamBubble = appendMessageBubble({
          role: "bot",
          text: donePayload.answer,
          mode: donePayload.mode,
          matched_category: donePayload.matched_category,
          score: donePayload.score,
          sources: donePayload.sources,
          log_id: donePayload.log_id,
        });
      } else {
        setBubbleText(streamBubble.body, "bot", donePayload.answer);
        populateBotActions(streamBubble.actionsEl, {
          getText: () => streamBubble.body.dataset.rawText || streamBubble.body.textContent,
          log_id: donePayload.log_id,
        });
      }
      if (autoSpeak) {
        speakText(donePayload.answer);
      }
    }
    setStatus("");
    return donePayload;
  } catch (err) {
    if (pending.box.parentNode) pending.box.remove();
    if (
      streamBubble &&
      streamBubble.box.parentNode &&
      !(streamBubble.body.dataset.rawText || streamBubble.body.textContent).trim()
    ) {
      streamBubble.box.remove();
    }
    resetPipelineIdle();
    if (err.name === "AbortError") {
      setStatus("");
      return null;
    }
    appendMessageBubble({
      role: "bot",
      text: `Request failed: ${err.message}`,
      mode: "error",
    });
    setStatus("Check that the backend service and configured LLM provider are reachable.");
    return null;
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Send message";
    if (!callActive) messageInput.focus();
  }
}

function startBrowserSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setStatus("Browser voice input is unavailable here (try Chrome/Edge or enable server Whisper).");
    return;
  }

  const recognition = new SpeechRec();
  recognition.lang = navigator.language || "en-US";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  activeRecognition = recognition;
  isRecording = true;
  micBtn.classList.add("recording");
  micBtn.textContent = "Stop listening";
  setStatus("Listening via browser speech recognition...", "recording");

  const resetUi = () => {
    activeRecognition = null;
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtn.textContent = "Record voice";
  };

  recognition.onresult = async (event) => {
    const transcript = event.results?.[0]?.[0]?.transcript?.trim();
    resetUi();
    if (!transcript) {
      setStatus("No speech detected. Please try speaking closer to the mic.");
      return;
    }
    messageInput.value = transcript;
    setStatus("Voice recognized. Sending...");
    await sendMessage(transcript);
  };
  recognition.onerror = (event) => {
    resetUi();
    setStatus(`Browser voice error: ${event.error || "unable to transcribe"}`);
  };
  recognition.onend = () => {
    if (activeRecognition === recognition) resetUi();
  };

  try {
    recognition.start();
  } catch (err) {
    resetUi();
    setStatus(`Voice input error: ${err.message}`);
  }
}

async function toggleRecording() {
  if (activeRecognition) {
    activeRecognition.stop();
    activeRecognition = null;
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtn.textContent = "Record voice";
    setStatus("");
    return;
  }

  if (isRecording && mediaRecorder) {
    mediaRecorder.stop();
    isRecording = false;
    clearInterval(recordTimerId);
    micBtn.classList.remove("recording");
    micBtn.textContent = "Record voice";
    setStatus("Transcribing audio...", "spinner");
    return;
  }

  if (!serverSttAvailable) {
    startBrowserSpeechRecognition();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    startBrowserSpeechRecognition();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) recordedChunks.push(event.data);
    };

    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const mimeType = mediaRecorder.mimeType || "audio/webm";
      const ext = mimeType.includes("mp4") ? "m4a" : mimeType.includes("ogg") ? "ogg" : "webm";
      const audioBlob = new Blob(recordedChunks, { type: mimeType });
      const formData = new FormData();
      formData.append("audio", audioBlob, `recording.${ext}`);

      try {
        const res = await fetch("/api/voice/transcribe", {
          method: "POST",
          body: formData,
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 503) {
          serverSttAvailable = false;
          throw new Error("Server Whisper unavailable; click Record voice again to use browser voice input.");
        }
        if (!res.ok) throw new Error(data.detail || "Transcription failed.");
        messageInput.value = data.text;
        setStatus("Voice transcribed. Sending...");
        await sendMessage(data.text);
      } catch (err) {
        setStatus(`Voice input error: ${err.message}`);
      }
    };

    mediaRecorder.start();
    isRecording = true;
    recordSeconds = 0;
    micBtn.classList.add("recording");
    micBtn.textContent = "Stop recording";
    setStatus("Recording 00:00 (click Stop recording when finished)", "recording");
    recordTimerId = setInterval(() => {
      recordSeconds += 1;
      const mins = String(Math.floor(recordSeconds / 60)).padStart(2, "0"); // taste-skill-ignore: elapsed timer
      const secs = String(recordSeconds % 60).padStart(2, "0"); // taste-skill-ignore: elapsed timer
      setStatus(`Recording ${mins}:${secs} (click Stop recording when finished)`, "recording");
    }, 1000);
  } catch (err) {
    setStatus(`Microphone permission denied: ${err.message}`);
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(messageInput.value);
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage(messageInput.value);
  }
});

micBtn.addEventListener("click", toggleRecording);
voiceCallBtn.addEventListener("click", startVoiceCall);
callMuteBtn.addEventListener("click", toggleCallMute);
callActionBtn.addEventListener("click", handleCallAction);
callEndBtn.addEventListener("click", endVoiceCall);
voiceCallModal.addEventListener("click", (event) => {
  if (event.target === voiceCallModal) endVoiceCall();
});
document.addEventListener("keydown", (event) => {
  if (!callActive) return;
  if (event.key === "Escape") endVoiceCall();
});
newChatBtn.addEventListener("click", resetSession);
newChatSidebarBtn.addEventListener("click", resetSession);

function setCallVisualState(state, hintText) {
  callState = state;
  callStage.setAttribute("data-state", state);
  callStage.style.setProperty("--voice-level", "0");
  if (state === "listening") {
    callStatePill.className = "pill accent";
    callStatePill.textContent = "Listening...";
    callHint.textContent = hintText || "Speak naturally; brief pauses send automatically.";
    callActionBtn.hidden = false;
    callActionBtn.disabled = false;
    callActionBtn.textContent = "Send now";
  } else if (state === "thinking") {
    callStatePill.className = "pill";
    callStatePill.textContent = "Thinking...";
    callHint.textContent = hintText || "Checking safety and searching support guides...";
    callActionBtn.hidden = false;
    callActionBtn.disabled = true;
    callActionBtn.textContent = "Working...";
  } else if (state === "speaking") {
    callStatePill.className = "pill pos";
    callStatePill.textContent = "Speaking...";
    callHint.textContent = hintText || "Tap Interrupt anytime to jump back in.";
    callActionBtn.hidden = false;
    callActionBtn.disabled = false;
    callActionBtn.textContent = "Interrupt";
  } else {
    callStatePill.className = "pill";
    callStatePill.textContent = "Microphone muted";
    callHint.textContent = hintText || "Tap Unmute when you are ready to talk.";
    callActionBtn.hidden = true;
  }
}

function stopCurrentVadLoop() {
  if (callVadInterval) {
    clearInterval(callVadInterval);
    callVadInterval = null;
  }
  if (callTurnRecorder && callTurnRecorder.state !== "inactive") {
    try {
      callTurnRecorder.stop();
    } catch {
      // Ignore already-stopped recorder.
    }
  }
  callTurnRecorder = null;
  if (callRecognition) {
    try {
      callRecognition.stop();
    } catch {
      // Ignore already-stopped SpeechRecognition.
    }
    callRecognition = null;
  }
}

function updateCallMetaCaption(payload) {
  if (!payload) {
    callMetaLine.hidden = true;
    return;
  }
  callMetaLine.hidden = false;
  if (payload.mode === "crisis") {
    callMetaLine.textContent = "Crisis priority support · Helpline notice";
  } else if (payload.mode === "rag") {
    const src = (payload.sources || []).map((s) => s.source).join(", ");
    callMetaLine.textContent = `Verified guide · ${payload.matched_category || "Matched"}${src ? ` (${src})` : ""}`;
  } else if (payload.mode === "fallback") {
    callMetaLine.textContent = "General AI fallback (not from verified docs)";
  } else {
    callMetaLine.textContent = "No verified document match";
  }
}

async function handleVoiceCallTranscript(transcript) {
  if (!callActive) return;
  callUserLine.hidden = false;
  callUserText.textContent = transcript;
  callBotLine.hidden = true;
  callMetaLine.hidden = true;
  setCallVisualState("thinking");

  callTurnAbort = new AbortController();
  const payload = await sendMessage(transcript, {
    autoSpeak: false,
    abortSignal: callTurnAbort.signal,
  });
  callTurnAbort = null;
  if (!callActive) return;

  if (!payload || !payload.answer) {
    setCallVisualState("listening", "Could not get a reply. Ready when you are...");
    setTimeout(() => {
      if (callActive && !callMuted) beginCallListeningTurn();
    }, 650);
    return;
  }

  callBotLine.hidden = false;
  callBotText.textContent = cleanForSpeech(payload.answer);
  updateCallMetaCaption(payload);
  setCallVisualState("speaking");

  await speakText(payload.answer);
  if (!callActive) return;
  if (callMuted) {
    setCallVisualState("muted");
    return;
  }
  setTimeout(() => {
    if (callActive && !callMuted && callState !== "listening") {
      beginCallListeningTurn();
    }
  }, 280);
}

function beginBrowserCallRecognitionTurn() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setCallVisualState("muted", "Voice transcription requires Gemini/Groq/Whisper or Chrome SpeechRecognition.");
    return;
  }
  setCallVisualState("listening");
  const rec = new SpeechRec();
  rec.lang = navigator.language || "en-US";
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  callRecognition = rec;
  let capturedFinal = "";

  rec.onresult = (event) => {
    if (!callActive) return;
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const piece = event.results[i][0]?.transcript || "";
      if (event.results[i].isFinal) capturedFinal += " " + piece;
      else interim += piece;
    }
    const preview = (capturedFinal + " " + interim).trim();
    if (preview) {
      callUserLine.hidden = false;
      callUserText.textContent = preview;
      callStage.style.setProperty("--voice-level", "0.55");
    }
    if (capturedFinal.trim()) {
      stopCurrentVadLoop();
      handleVoiceCallTranscript(capturedFinal.trim());
    }
  };
  rec.onerror = () => {
    if (callActive && !callMuted && callState === "listening") {
      setTimeout(() => {
        if (callActive && !callMuted && callState === "listening") beginCallListeningTurn();
      }, 450);
    }
  };
  rec.onend = () => {
    if (callActive && !callMuted && callState === "listening" && !capturedFinal.trim()) {
      beginCallListeningTurn();
    }
  };
  try {
    rec.start();
  } catch {
    setCallVisualState("muted", "Could not start browser microphone listener.");
  }
}

function beginCallListeningTurn() {
  if (!callActive) return;
  if (callMuted) {
    setCallVisualState("muted");
    return;
  }
  stopCurrentVadLoop();

  if (!serverSttAvailable || !callStream || typeof MediaRecorder === "undefined") {
    beginBrowserCallRecognitionTurn();
    return;
  }

  setCallVisualState("listening");
  callTurnChunks = [];
  let submitOnStop = false;
  let silentRestart = false;

  const recorder = new MediaRecorder(callStream);
  callTurnRecorder = recorder;

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) callTurnChunks.push(ev.data);
  };

  callTurnResolveStop = (shouldSubmit) => {
    submitOnStop = shouldSubmit;
    if (callVadInterval) {
      clearInterval(callVadInterval);
      callVadInterval = null;
    }
    if (recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // Ignore already-inactive recorder.
      }
    }
  };

  recorder.onstop = async () => {
    if (silentRestart && callActive && !callMuted) {
      beginCallListeningTurn();
      return;
    }
    if (!submitOnStop || !callActive) return;

    const mimeType = recorder.mimeType || "audio/webm";
    const ext = mimeType.includes("mp4") ? "m4a" : mimeType.includes("ogg") ? "ogg" : "webm";
    const audioBlob = new Blob(callTurnChunks, { type: mimeType });
    if (audioBlob.size < 400) {
      if (callActive && !callMuted) beginCallListeningTurn();
      return;
    }

    setCallVisualState("thinking", "Transcribing your voice...");
    const formData = new FormData();
    formData.append("audio", audioBlob, `call-turn.${ext}`);

    callTurnAbort = new AbortController();
    try {
      const res = await fetch("/api/voice/transcribe", {
        method: "POST",
        signal: callTurnAbort.signal,
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      callTurnAbort = null;
      if (!callActive) return;

      if (res.status === 503) {
        serverSttAvailable = false;
        beginBrowserCallRecognitionTurn();
        return;
      }
      if (!res.ok) {
        setCallVisualState("listening", "Didn't catch any speech — still listening...");
        setTimeout(() => {
          if (callActive && !callMuted) beginCallListeningTurn();
        }, 450);
        return;
      }
      await handleVoiceCallTranscript(data.text);
    } catch (err) {
      callTurnAbort = null;
      if (!callActive || err.name === "AbortError") return;
      setCallVisualState("listening", `Voice check paused (${err.message}). Listening again...`);
      setTimeout(() => {
        if (callActive && !callMuted) beginCallListeningTurn();
      }, 750);
    }
  };

  recorder.start(250);

  if (callAnalyser) {
    const buffer = new Uint8Array(callAnalyser.fftSize);
    const startedAt = performance.now();
    let noiseSamples = [];
    let noiseFloor = 0.012;
    let speechFrames = 0;
    let speechDetected = false;
    let lastSpeechAt = startedAt;

    callVadInterval = setInterval(() => {
      if (!callActive || callMuted || callState !== "listening") {
        clearInterval(callVadInterval);
        callVadInterval = null;
        return;
      }
      callAnalyser.getByteTimeDomainData(buffer);
      let sumSq = 0;
      for (let i = 0; i < buffer.length; i += 1) {
        const centered = (buffer[i] - 128) / 128;
        sumSq += centered * centered;
      }
      const rms = Math.sqrt(sumSq / buffer.length);
      callStage.style.setProperty("--voice-level", String(Math.min(1, rms * 6.5).toFixed(3)));

      const now = performance.now();
      if (now - startedAt < 320) {
        noiseSamples.push(rms);
        const avg = noiseSamples.reduce((a, b) => a + b, 0) / noiseSamples.length;
        noiseFloor = Math.min(0.05, Math.max(0.008, avg));
        return;
      }

      const threshold = Math.max(0.024, noiseFloor * 2.3);
      if (rms > threshold) {
        speechFrames += 1;
        if (speechFrames >= 3) {
          speechDetected = true;
          lastSpeechAt = now;
        }
      } else {
        speechFrames = Math.max(0, speechFrames - 1);
      }

      if (speechDetected && (now - lastSpeechAt >= 1350 || now - startedAt >= 45000)) {
        if (callTurnResolveStop) callTurnResolveStop(true);
      } else if (!speechDetected && now - startedAt >= 20000) {
        silentRestart = true;
        if (callTurnResolveStop) callTurnResolveStop(false);
      }
    }, 80);
  }
}

async function startVoiceCall() {
  if (callActive) return;
  if (isRecording) await toggleRecording();
  stopSpeaking();

  try {
    if (serverSttAvailable && navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      callStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        callAudioCtx = new AudioCtx();
        const source = callAudioCtx.createMediaStreamSource(callStream);
        callAnalyser = callAudioCtx.createAnalyser();
        callAnalyser.fftSize = 512;
        source.connect(callAnalyser);
      }
    }
  } catch (err) {
    setStatus(`Microphone permission denied: ${err.message}`);
    return;
  }

  callActive = true;
  callMuted = false;
  callMuteBtn.textContent = "Mute";
  callUserLine.hidden = true;
  callBotLine.hidden = true;
  callMetaLine.hidden = true;
  callSeconds = 0;
  callDuration.textContent = "00:00";
  voiceCallModal.classList.add("open");

  callTimerId = setInterval(() => {
    callSeconds += 1;
    const mins = String(Math.floor(callSeconds / 60)).padStart(2, "0"); // taste-skill-ignore: elapsed timer
    const secs = String(callSeconds % 60).padStart(2, "0"); // taste-skill-ignore: elapsed timer
    callDuration.textContent = `${mins}:${secs}`;
  }, 1000);

  beginCallListeningTurn();
}

function toggleCallMute() {
  if (!callActive) return;
  callMuted = !callMuted;
  callMuteBtn.textContent = callMuted ? "Unmute" : "Mute";
  if (callStream) {
    callStream.getAudioTracks().forEach((track) => {
      track.enabled = !callMuted;
    });
  }
  if (callMuted) {
    if (callTurnResolveStop) callTurnResolveStop(false);
    stopCurrentVadLoop();
    if (callState === "speaking") stopSpeaking();
    if (callTurnAbort) {
      callTurnAbort.abort();
      callTurnAbort = null;
    }
    setCallVisualState("muted");
  } else {
    beginCallListeningTurn();
  }
}

function handleCallAction() {
  if (!callActive) return;
  if (callState === "listening") {
    if (callTurnResolveStop) {
      callTurnResolveStop(true);
    } else if (callRecognition) {
      callRecognition.stop();
    }
  } else if (callState === "speaking") {
    stopSpeaking();
    if (!callMuted) {
      beginCallListeningTurn();
    } else {
      setCallVisualState("muted");
    }
  }
}

function endVoiceCall() {
  if (!callActive) return;
  callActive = false;
  callMuted = false;
  callState = "idle";
  if (callTimerId) {
    clearInterval(callTimerId);
    callTimerId = null;
  }
  if (callTurnResolveStop) {
    callTurnResolveStop(false);
    callTurnResolveStop = null;
  }
  stopCurrentVadLoop();
  if (callTurnAbort) {
    callTurnAbort.abort();
    callTurnAbort = null;
  }
  stopSpeaking();
  if (callAudioCtx) {
    callAudioCtx.close().catch(() => {});
    callAudioCtx = null;
    callAnalyser = null;
  }
  if (callStream) {
    callStream.getTracks().forEach((track) => track.stop());
    callStream = null;
  }
  voiceCallModal.classList.remove("open");
  messageInput.focus();
}

menuToggleBtn.addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

[starterChips, sidebarTopics].forEach((container) => {
  container.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-prompt]");
    if (!btn) return;
    const prompt = btn.getAttribute("data-prompt");
    if (prompt) sendMessage(prompt);
  });
});

async function loadExistingSession() {
  const existingSid = sessionStorage.getItem("psych_chat_session_id");
  if (!existingSid) {
    getSessionId();
    return;
  }
  const sid = getSessionId();
  try {
    const res = await fetch(`/api/chat/history/${encodeURIComponent(sid)}`);
    if (!res.ok) return;
    const items = await res.json();
    if (!items.length) return;
    chatMessages.innerHTML = "";
    items.forEach((item) => {
      appendMessageBubble({ role: "user", text: item.user_message });
      appendMessageBubble({
        role: "bot",
        text: item.answer,
        mode: item.mode,
        matched_category: item.matched_category,
        score: item.score,
        sources: item.sources,
        log_id: item.id,
        feedback: item.feedback,
      });
    });
    updatePipelineOutcome(items[items.length - 1]);
  } catch {
    // Keep clean initial state when offline/static.
  }
}

async function loadHealthCapabilities() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    if (typeof data.stt_available === "boolean") {
      serverSttAvailable = data.stt_available;
    }
    if (typeof data.tts_available === "boolean") {
      serverTtsAvailable = data.tts_available;
    }
  } catch {
    // Default capability assumptions stand if health probe is unreachable.
  }
}

loadHealthCapabilities();
loadExistingSession();
