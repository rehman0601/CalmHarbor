let cachedCategories = [];
let cachedDocs = [];
let logsOffset = 0;
const LOGS_PAGE_SIZE = 25;

const VIEW_META = {
  overview: {
    title: "Overview",
    sub: "Live conversation volume, document coverage, and safety triage status.",
  },
  documents: {
    title: "Documents",
    sub: "Upload PDF, HTML, or TXT guides, assign categories, or rebuild ChromaDB embeddings.",
  },
  categories: {
    title: "Categories",
    sub: "Manage situation categories used to tag guides and classify matched answers.",
  },
  logs: {
    title: "Chat logs",
    sub: "Filter exchanges by fallback, crisis flag, or category, and inspect full threads.",
  },
  settings: {
    title: "Settings",
    sub: "Configure similarity threshold, fallback policy, system prompt, and crisis helpline notice.",
  },
};

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (res.status === 401) {
    window.location.href = "/admin/login";
    throw new Error("Unauthorized");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function setMsg(elId, text, isError = false) {
  const el = document.getElementById(elId);
  el.textContent = text || "";
  el.className = isError ? "inline-msg err" : "inline-msg ok";
}

function setBusy(isBusy, label = null) {
  const dot = document.getElementById("adminTopDot");
  const progress = document.getElementById("globalProgress");
  dot.classList.toggle("busy", isBusy);
  progress.classList.toggle("active", isBusy);
  if (label) document.getElementById("freshnessStamp").textContent = label;
}

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function statusPillHtml(log) {
  if (log.crisis_triggered || log.mode === "crisis") {
    return '<span class="pill neg">Crisis</span>';
  }
  if (log.fallback_used || log.mode === "fallback") {
    return '<span class="pill warn">Fallback</span>';
  }
  if (log.mode === "rag") {
    return '<span class="pill pos">Verified RAG</span>';
  }
  return '<span class="pill">No match</span>';
}

function switchView(viewName) {
  document.querySelectorAll("#adminNav .nav-item").forEach((btn) => {
    const active = btn.getAttribute("data-view") === viewName;
    btn.classList.toggle("active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });

  const meta = VIEW_META[viewName] || VIEW_META.overview;
  document.getElementById("viewTitle").textContent = meta.title;
  document.getElementById("viewSubtitle").textContent = meta.sub;
  document.getElementById("adminSidebar").classList.remove("open");
}

function setupNav() {
  document.querySelectorAll("#adminNav .nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });
  document.getElementById("viewAllLogsBtn").addEventListener("click", () => switchView("logs"));
  document.getElementById("adminMenuBtn").addEventListener("click", () => {
    document.getElementById("adminSidebar").classList.toggle("open");
  });
}

async function loadStats() {
  const stats = await apiFetch("/api/admin/stats");
  document.getElementById("statTotal").textContent = String(stats.total_chats);
  document.getElementById("statRagPct").textContent = `${stats.rag_percentage}%`;
  document.getElementById("statRagCount").textContent = `${stats.rag_count} exchanges`;
  document.getElementById("statFallbackPct").textContent = `${stats.fallback_percentage}%`;
  document.getElementById("statFallbackCount").textContent = `${stats.fallback_count} exchanges`;

  const crisisEl = document.getElementById("statCrisisCount");
  crisisEl.textContent = String(stats.crisis_count);
  crisisEl.classList.toggle("alert", stats.crisis_count > 0);
  document.getElementById("statCrisisPct").textContent = `${stats.crisis_percentage}% of total`;

  const badge = document.getElementById("navCrisisBadge");
  badge.textContent = String(stats.crisis_count);
  badge.hidden = stats.crisis_count === 0;

  document.getElementById("routeRagVal").textContent = String(stats.rag_count);
  document.getElementById("routeFallbackVal").textContent = String(stats.fallback_count);
  document.getElementById("routeCrisisVal").textContent = String(stats.crisis_count);

  const stack = document.getElementById("routingStackedBar");
  stack.innerHTML = "";
  if (stats.total_chats > 0) {
    const parts = [
      { cls: "seg-rag", val: stats.rag_count },
      { cls: "seg-fallback", val: stats.fallback_count },
      { cls: "seg-crisis", val: stats.crisis_count },
      { cls: "seg-none", val: stats.no_answer_count },
    ];
    parts.forEach((p) => {
      if (p.val > 0) {
        const div = document.createElement("div");
        div.className = p.cls;
        div.style.width = `${(p.val / stats.total_chats) * 100}%`;
        stack.appendChild(div);
      }
    });
  }

  const bars = document.getElementById("categoryBars");
  bars.innerHTML = "";
  const entries = Object.entries(stats.chats_per_category || {}).sort((a, b) => b[1] - a[1]);
  if (!entries.length) {
    bars.innerHTML = '<div class="empty-box">No categorized document matches logged yet.</div>';
    return;
  }
  const maxCount = Math.max(...entries.map((e) => e[1]), 1);
  entries.forEach(([cat, count]) => {
    const item = document.createElement("div");
    const head = document.createElement("div");
    head.className = "bar-item-head";
    const nameSpan = document.createElement("span");
    nameSpan.textContent = cat;
    const valSpan = document.createElement("span");
    valSpan.className = "num";
    valSpan.style.fontWeight = "500";
    valSpan.textContent = String(count);
    head.append(nameSpan, valSpan);

    const track = document.createElement("div");
    track.className = "bar-item-track";
    const fill = document.createElement("div");
    fill.className = "bar-item-fill";
    fill.style.width = `${(count / maxCount) * 100}%`;
    track.appendChild(fill);

    item.append(head, track);
    bars.appendChild(item);
  });
}

async function loadCategories() {
  cachedCategories = await apiFetch("/api/admin/categories");
  document.getElementById("catTotalMeta").textContent = `${cachedCategories.length} categories`;

  const uploadSel = document.getElementById("docCategorySelect");
  const filterSel = document.getElementById("filterCategory");
  const prevFilter = filterSel.value;
  uploadSel.innerHTML = "";
  filterSel.innerHTML = '<option value="">All categories</option>';

  cachedCategories.forEach((cat) => {
    const opt1 = document.createElement("option");
    opt1.value = cat.id;
    opt1.textContent = cat.name;
    uploadSel.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = cat.name;
    opt2.textContent = cat.name;
    filterSel.appendChild(opt2);
  });
  filterSel.value = prevFilter;

  const tbody = document.getElementById("categoriesBody");
  tbody.innerHTML = "";
  cachedCategories.forEach((cat) => {
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    tdName.style.fontWeight = "500";
    tdName.textContent = cat.name;

    const tdCount = document.createElement("td");
    tdCount.className = "n";
    tdCount.textContent = String(cat.document_count);

    const tdActions = document.createElement("td");
    tdActions.className = "n";
    const wrap = document.createElement("div");
    wrap.style.display = "inline-flex";
    wrap.style.gap = "6px";

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "btn sm";
    renameBtn.textContent = "Rename";
    renameBtn.addEventListener("click", async () => {
      const next = prompt("Enter new category name:", cat.name);
      if (!next || next.trim() === cat.name) return;
      try {
        await apiFetch(`/api/admin/categories/${cat.id}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: next.trim() }),
        });
        setMsg("categoryMessage", `Renamed '${cat.name}' to '${next.trim()}'.`);
        await refreshAll();
      } catch (err) {
        setMsg("categoryMessage", err.message, true);
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn sm danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      if (!confirm(`Delete category "${cat.name}"?`)) return;
      try {
        await apiFetch(`/api/admin/categories/${cat.id}`, { method: "DELETE" });
        setMsg("categoryMessage", `Deleted category '${cat.name}'.`);
        await refreshAll();
      } catch (err) {
        setMsg("categoryMessage", err.message, true);
      }
    });

    wrap.append(renameBtn, delBtn);
    tdActions.appendChild(wrap);
    tr.append(tdName, tdCount, tdActions);
    tbody.appendChild(tr);
  });
}

async function loadDocuments() {
  cachedDocs = await apiFetch("/api/admin/documents");
  const totalChunks = cachedDocs.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
  document.getElementById("docTotalMeta").textContent = `${cachedDocs.length} files`;
  document.getElementById("corpusSummaryMeta").textContent = `${cachedDocs.length} docs`;
  document.getElementById("totalChunksVal").textContent = String(totalChunks);

  const tbody = document.getElementById("documentsBody");
  tbody.innerHTML = "";
  if (!cachedDocs.length) {
    tbody.innerHTML = '<tr><td colspan="6"><div class="empty-box">No documents indexed yet. Upload a guide above to begin.</div></td></tr>';
    return;
  }

  cachedDocs.forEach((doc) => {
    const tr = document.createElement("tr");

    const tdFile = document.createElement("td");
    tdFile.style.fontWeight = "500";
    tdFile.textContent = doc.filename;

    const tdType = document.createElement("td");
    tdType.innerHTML = `<span class="pill">${doc.file_type.toUpperCase()}</span>`;

    const tdCat = document.createElement("td");
    const sel = document.createElement("select");
    sel.className = "input";
    sel.style.height = "30px";
    sel.style.padding = "2px 8px";
    cachedCategories.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = c.name;
      if (c.id === doc.category_id) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", async () => {
      try {
        await apiFetch(`/api/admin/documents/${doc.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ category_id: Number(sel.value) }),
        });
        setMsg("docMessage", `Moved '${doc.filename}' to updated category.`);
        await refreshAll();
      } catch (err) {
        setMsg("docMessage", err.message, true);
      }
    });
    tdCat.appendChild(sel);

    const tdChunks = document.createElement("td");
    tdChunks.className = "n";
    tdChunks.textContent = String(doc.chunk_count);

    const tdDate = document.createElement("td");
    tdDate.className = "n";
    tdDate.textContent = formatDate(doc.uploaded_at);

    const tdAct = document.createElement("td");
    tdAct.className = "n";
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn sm danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      if (!confirm(`Delete "${doc.filename}" and remove its embeddings?`)) return;
      try {
        await apiFetch(`/api/admin/documents/${doc.id}`, { method: "DELETE" });
        setMsg("docMessage", `Deleted '${doc.filename}'.`);
        await refreshAll();
      } catch (err) {
        setMsg("docMessage", err.message, true);
      }
    });
    tdAct.appendChild(delBtn);

    tr.append(tdFile, tdType, tdCat, tdChunks, tdDate, tdAct);
    tbody.appendChild(tr);
  });
}

function buildLogFilterParams(includePaging = true) {
  const params = new URLSearchParams();
  const fallbackVal = document.getElementById("filterFallback").value;
  const crisisVal = document.getElementById("filterCrisis").value;
  const categoryVal = document.getElementById("filterCategory").value;
  const feedbackVal = document.getElementById("filterFeedback").value;
  const searchVal = document.getElementById("filterSearch").value.trim();

  if (fallbackVal) params.set("fallback_used", fallbackVal);
  if (crisisVal) params.set("crisis_triggered", crisisVal);
  if (categoryVal) params.set("category", categoryVal);
  if (feedbackVal) params.set("feedback", feedbackVal);
  if (searchVal) params.set("search", searchVal);
  if (includePaging) {
    params.set("limit", String(LOGS_PAGE_SIZE));
    params.set("offset", String(logsOffset));
  }
  return params;
}

async function loadLogs() {
  const params = buildLogFilterParams(true);
  const res = await fetch(`/api/admin/logs?${params.toString()}`);
  if (res.status === 401) {
    window.location.href = "/admin/login";
    throw new Error("Unauthorized");
  }
  const logs = await res.json().catch(() => []);
  if (!res.ok) {
    throw new Error(logs.detail || `Failed to load logs (${res.status})`);
  }

  const totalCount = Number(res.headers.get("X-Total-Count") || logs.length);
  document.getElementById("logsTotalMeta").textContent = `${totalCount} exchanges`;

  const prevBtn = document.getElementById("prevLogsBtn");
  const nextBtn = document.getElementById("nextLogsBtn");
  const rangeLabel = document.getElementById("logsRangeLabel");
  if (totalCount === 0) {
    rangeLabel.textContent = "0 rows";
  } else {
    const start = logsOffset + 1;
    const end = logsOffset + logs.length;
    rangeLabel.textContent = `Showing ${start} to ${end} of ${totalCount}`;
  }
  prevBtn.disabled = logsOffset <= 0;
  nextBtn.disabled = logsOffset + logs.length >= totalCount;

  const tbody = document.getElementById("logsBody");
  const recentBody = document.getElementById("recentLogsBody");
  tbody.innerHTML = "";
  if (logsOffset === 0) recentBody.innerHTML = "";

  if (!logs.length) {
    tbody.innerHTML = '<tr><td colspan="6"><div class="empty-box">No logged exchanges match the selected filters.</div></td></tr>';
    if (logsOffset === 0) {
      recentBody.innerHTML = '<tr><td colspan="5"><div class="empty-box">No logged exchanges match the selected filters.</div></td></tr>';
    }
    return;
  }

  const renderRows = (targetBody, rows, includeFeedback) => {
    rows.forEach((log) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      tr.addEventListener("click", () => openConversationModal(log.session_id));

      const tdTime = document.createElement("td");
      tdTime.textContent = formatDate(log.timestamp);

      const tdStatus = document.createElement("td");
      tdStatus.innerHTML = statusPillHtml(log);

      const tdCat = document.createElement("td");
      tdCat.textContent = log.matched_category || "-";

      const tdScore = document.createElement("td");
      tdScore.className = "n";
      tdScore.textContent = typeof log.score === "number" ? `${(log.score * 100).toFixed(1)}%` : "-";

      const tdMsg = document.createElement("td");
      tdMsg.textContent = log.user_message.length > 88 ? `${log.user_message.slice(0, 88)}...` : log.user_message;

      if (includeFeedback) {
        const tdFb = document.createElement("td");
        tdFb.textContent = log.feedback === "helpful" ? "Helpful" : log.feedback === "not_helpful" ? "Not helpful" : "-";
        tr.append(tdTime, tdStatus, tdCat, tdScore, tdFb, tdMsg);
      } else {
        tr.append(tdTime, tdStatus, tdCat, tdScore, tdMsg);
      }
      targetBody.appendChild(tr);
    });
  };

  renderRows(tbody, logs, true);
  if (logsOffset === 0) renderRows(recentBody, logs.slice(0, 5), false);
}

async function openConversationModal(sessionId) {
  const modal = document.getElementById("conversationModal");
  const modalBody = document.getElementById("modalBody");
  document.getElementById("modalSessionId").textContent = `session ${sessionId}`;
  modalBody.innerHTML = '<div style="display:flex;align-items:center;gap:8px;color:var(--muted);"><span class="spinner"></span><span>Loading conversation thread...</span></div>';
  modal.classList.add("open");

  try {
    const turns = await apiFetch(`/api/admin/logs/session/${encodeURIComponent(sessionId)}`);
    modalBody.innerHTML = "";
    turns.forEach((turn, idx) => {
      const card = document.createElement("div");
      card.className = "thread-turn";

      const meta = document.createElement("div");
      meta.style.display = "flex";
      meta.style.flexWrap = "wrap";
      meta.style.alignItems = "center";
      meta.style.gap = "8px";
      meta.style.marginBottom = "8px";
      meta.innerHTML = `
        <span class="num" style="font-weight:600;font-size:12px;">Turn ${idx + 1}</span>
        ${statusPillHtml(turn)}
        <span style="font-size:12px;color:var(--muted);">${formatDate(turn.timestamp)}</span>
        <span class="num" style="font-size:12px;color:var(--muted);">Score: ${typeof turn.score === "number" ? (turn.score * 100).toFixed(1) + "%" : "-"}</span>
      `;

      const userP = document.createElement("p");
      userP.style.marginBottom = "8px";
      userP.innerHTML = "<strong>User:</strong> ";
      userP.appendChild(document.createTextNode(turn.user_message));

      const botP = document.createElement("p");
      botP.style.whiteSpace = "pre-wrap";
      botP.innerHTML = "<strong>Assistant:</strong> ";
      botP.appendChild(document.createTextNode(turn.answer));

      card.append(meta, userP, botP);
      if (turn.sources && turn.sources.length) {
        const srcP = document.createElement("div");
        srcP.style.fontSize = "12px";
        srcP.style.color = "var(--muted)";
        srcP.style.marginTop = "8px";
        srcP.textContent = `Sources: ${turn.sources.map((s) => `${s.source} (${s.category})`).join(" | ")}`;
        card.appendChild(srcP);
      }
      if (turn.safety_reason || turn.feedback) {
        const noteP = document.createElement("div");
        noteP.style.fontSize = "12px";
        noteP.style.color = "var(--muted)";
        noteP.style.marginTop = "6px";
        const parts = [];
        if (turn.safety_reason) parts.push(`Safety note: ${turn.safety_reason}`);
        if (turn.feedback) parts.push(`Feedback: ${turn.feedback}`);
        noteP.textContent = parts.join(" | ");
        card.appendChild(noteP);
      }
      modalBody.appendChild(card);
    });
  } catch (err) {
    modalBody.textContent = `Failed to load conversation: ${err.message}`;
  }
}

function updatePlaceholderNotice(helplineText) {
  const notice = document.getElementById("placeholderHelplineNotice");
  notice.hidden = !(helplineText || "").includes("[PLACEHOLDER:");
}

async function loadSettings() {
  const cfg = await apiFetch("/api/admin/settings");
  document.getElementById("settingThreshold").value = cfg.similarity_threshold;
  document.getElementById("settingFallback").value = cfg.fallback_enabled ? "true" : "false";
  document.getElementById("settingSystemPrompt").value = cfg.system_prompt;
  document.getElementById("settingHelplineText").value = cfg.helpline_text;
  updatePlaceholderNotice(cfg.helpline_text);
}

async function refreshAll() {
  setBusy(true, "Refreshing console data...");
  try {
    await loadCategories();
    await Promise.all([loadStats(), loadDocuments(), loadLogs()]);
    const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    setBusy(false, `Updated ${stamp}`);
  } catch (err) {
    setBusy(false, "Refresh failed");
    setMsg("globalActionMsg", err.message, true);
  }
}

document.getElementById("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("docFile");
  const catId = document.getElementById("docCategorySelect").value;
  const btn = document.getElementById("uploadBtn");
  if (!fileInput.files.length) return;

  const form = new FormData();
  form.append("file", fileInput.files[0]);
  form.append("category_id", catId);

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>Indexing</span>';
  setBusy(true, "Extracting and indexing document...");
  setMsg("docMessage", "");

  try {
    const created = await apiFetch("/api/admin/documents", { method: "POST", body: form });
    fileInput.value = "";
    setMsg("docMessage", `Indexed '${created.filename}' (${created.chunk_count} chunks).`);
    await refreshAll();
  } catch (err) {
    setMsg("docMessage", err.message, true);
    setBusy(false);
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload & index";
  }
});

document.getElementById("reindexBtn").addEventListener("click", async () => {
  const btn = document.getElementById("reindexBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>Re-indexing</span>';
  setBusy(true, "Rebuilding ChromaDB embeddings...");
  setMsg("globalActionMsg", "");

  try {
    const res = await apiFetch("/api/admin/reindex", { method: "POST" });
    setMsg("globalActionMsg", `Re-indexed ${res.documents_indexed} files (${res.total_chunks} chunks).`);
    await refreshAll();
  } catch (err) {
    setMsg("globalActionMsg", err.message, true);
    setBusy(false);
  } finally {
    btn.disabled = false;
    btn.textContent = "Re-index embeddings";
  }
});

document.getElementById("categoryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("newCategoryName");
  const btn = document.getElementById("createCatBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>Saving</span>';
  try {
    const created = await apiFetch("/api/admin/categories", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: input.value.trim() }),
    });
    input.value = "";
    setMsg("categoryMessage", `Created category '${created.name}'.`);
    await refreshAll();
  } catch (err) {
    setMsg("categoryMessage", err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Add category";
  }
});

document.getElementById("settingsForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("saveSettingsBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span><span>Saving</span>';
  const payload = {
    similarity_threshold: Number(document.getElementById("settingThreshold").value),
    fallback_enabled: document.getElementById("settingFallback").value === "true",
    system_prompt: document.getElementById("settingSystemPrompt").value,
    helpline_text: document.getElementById("settingHelplineText").value,
  };
  try {
    await apiFetch("/api/admin/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    updatePlaceholderNotice(payload.helpline_text);
    setMsg("settingsMessage", "Saved to SQLite.");
  } catch (err) {
    setMsg("settingsMessage", err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Save settings";
  }
});

document.getElementById("refreshBtn").addEventListener("click", refreshAll);
document.getElementById("applyLogFiltersBtn").addEventListener("click", () => {
  logsOffset = 0;
  loadLogs().catch((err) => setMsg("globalActionMsg", err.message, true));
});
document.getElementById("filterSearch").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    logsOffset = 0;
    loadLogs().catch((err) => setMsg("globalActionMsg", err.message, true));
  }
});
document.getElementById("prevLogsBtn").addEventListener("click", () => {
  logsOffset = Math.max(0, logsOffset - LOGS_PAGE_SIZE);
  loadLogs().catch((err) => setMsg("globalActionMsg", err.message, true));
});
document.getElementById("nextLogsBtn").addEventListener("click", () => {
  logsOffset += LOGS_PAGE_SIZE;
  loadLogs().catch((err) => setMsg("globalActionMsg", err.message, true));
});
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  const params = buildLogFilterParams(false);
  window.location.href = `/api/admin/logs/export?${params.toString()}`;
});

document.getElementById("closeModalBtn").addEventListener("click", () => {
  document.getElementById("conversationModal").classList.remove("open");
});

document.getElementById("conversationModal").addEventListener("click", (e) => {
  if (e.target.id === "conversationModal") e.currentTarget.classList.remove("open");
});

document.getElementById("logoutBtn").addEventListener("click", async () => {
  await fetch("/api/admin/logout", { method: "POST" });
  window.location.href = "/admin/login";
});

(async function init() {
  setupNav();
  const me = await apiFetch("/api/admin/me");
  document.getElementById("adminUserLabel").textContent = `Signed in: ${me.username}`;
  await refreshAll();
  await loadSettings();
})();
