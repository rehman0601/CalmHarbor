const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const micBtn = document.getElementById("micBtn");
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

let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let recordTimerId = null;
let recordSeconds = 0;
let activePlayButton = null;
let pipelineTimerIds = [];
let serverSttAvailable = true;
let activeRecognition = null;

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

function speakWithBrowserFallback(text, buttonEl) {
  if (!("speechSynthesis" in window)) return false;
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.98;
    if (activePlayButton && activePlayButton !== buttonEl) {
      activePlayButton.textContent = "Listen";
    }
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.innerHTML = '<span class="voice-waves playing"><span></span><span></span><span></span></span><span>Playing</span>';
      activePlayButton = buttonEl;
    }
    const finish = () => {
      if (buttonEl) buttonEl.textContent = "Listen";
      if (activePlayButton === buttonEl) activePlayButton = null;
    };
    utterance.onend = finish;
    utterance.onerror = finish;
    window.speechSynthesis.speak(utterance);
    return true;
  } catch {
    return false;
  }
}

async function speakText(text, buttonEl = null) {
  if (!text) return;

  const browserSpeaking = "speechSynthesis" in window && window.speechSynthesis.speaking;
  if (activePlayButton && activePlayButton === buttonEl && (!ttsAudio.paused || browserSpeaking)) {
    ttsAudio.pause();
    ttsAudio.currentTime = 0;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    buttonEl.textContent = "Listen";
    activePlayButton = null;
    return;
  }

  ttsAudio.pause();
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (activePlayButton && activePlayButton !== buttonEl) {
    activePlayButton.textContent = "Listen";
    activePlayButton = null;
  }

  if (buttonEl) {
    buttonEl.disabled = true;
    buttonEl.innerHTML = '<span class="spinner"></span><span>Synthesizing</span>';
  }
  try {
    const res = await fetch("/api/voice/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Voice playback failed.");
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    ttsAudio.src = url;
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.innerHTML = '<span class="voice-waves playing"><span></span><span></span><span></span></span><span>Playing</span>';
      activePlayButton = buttonEl;
    }
    ttsAudio.onended = () => {
      if (activePlayButton) activePlayButton.textContent = "Listen";
      activePlayButton = null;
    };
    await ttsAudio.play();
  } catch (err) {
    if (speakWithBrowserFallback(text, buttonEl)) {
      setStatus("Using browser voice synthesis fallback.");
      return;
    }
    setStatus(`Voice output unavailable: ${err.message}`);
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.textContent = "Listen";
    }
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

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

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
      if (autoSpeakToggle.checked) {
        speakText(donePayload.answer);
      }
    }
    setStatus("");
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
    appendMessageBubble({
      role: "bot",
      text: `Request failed: ${err.message}`,
      mode: "error",
    });
    setStatus("Check that the backend service and configured LLM provider are reachable.");
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Send message";
    messageInput.focus();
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
    setStatus("Transcribing audio with local Whisper...", "spinner");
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
newChatBtn.addEventListener("click", resetSession);
newChatSidebarBtn.addEventListener("click", resetSession);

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
  } catch {
    // Default capability assumptions stand if health probe is unreachable.
  }
}

loadHealthCapabilities();
loadExistingSession();
