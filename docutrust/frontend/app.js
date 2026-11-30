// DocuTrust frontend. Vanilla JS, no build step.
// Talks to FastAPI: REST for documents/history, WebSocket for live answers.
//
// Safety: every piece of user- or document-derived text is inserted with
// textContent / text nodes, never innerHTML, so uploaded PDFs can't inject markup.

(() => {
  "use strict";

  const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/query`;
  const MAX_UPLOAD_MB = 25;

  const $ = (id) => document.getElementById(id);
  const el = {
    statusDot: $("statusDot"), statusText: $("statusText"), modePill: $("modePill"), statusPill: $("statusPill"),
    newChatBtn: $("newChatBtn"), brandHome: $("brandHome"),
    infoPanel: $("infoPanel"), infoConnection: $("infoConnection"), infoProviders: $("infoProviders"), infoDemo: $("infoDemo"),
    clearAllBtn: $("clearAllBtn"), libActions: $("libActions"),
    keyDialog: $("keyDialog"), keyForm: $("keyForm"), keyInput: $("keyInput"), keyText: $("keyDialogText"),
    keyRemember: $("keyRemember"), keyCancel: $("keyCancel"),
    sidebar: $("sidebar"), sidebarToggle: $("sidebarToggle"), scrim: $("scrim"),
    dropzone: $("dropzone"), fileInput: $("fileInput"), uploadQueue: $("uploadQueue"),
    docList: $("docList"), docEmpty: $("docEmpty"), docCount: $("docCount"),
    historySection: $("historySection"), historyList: $("historyList"),
    thread: $("thread"), welcome: $("welcome"), suggestions: $("suggestions"),
    composer: $("composer"), input: $("queryInput"), sendBtn: $("sendBtn"),
    hint: $("composerHint"), charCount: $("charCount"), toasts: $("toasts"),
    tplQuestion: $("tplQuestion"), tplAnswer: $("tplAnswer"),
  };

  const state = {
    ws: null,
    connected: false,
    reconnectDelay: 1000,
    busy: false,
    card: null,          // the answer card currently being filled
    docCount: 0,         // searchable documents
    docTotal: 0,
    health: null,
    reconnectTimer: null,
    memoryKey: "",       // access key when the browser won't let us store it
    keyPrompt: null,     // shared promise so parallel 401s show one dialog
  };

  // ---------------------------------------------------------------- helpers
  function h(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c == null || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  const ICONS = {
    check: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    redo: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 12a8 8 0 11-2.3-5.6M20 4v4h-4"/></svg>',
    globe: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z"/></svg>',
    search: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/></svg>',
    info: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/></svg>',
    alert: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M12 9v4M12 16.5v.5"/><path d="M10.3 3.9L2.5 18a2 2 0 001.7 3h15.6a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z"/></svg>',
    trash: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 002 2h6a2 2 0 002-2l1-12M9 7V4h6v3"/></svg>',
  };
  const icon = (name) => { const s = document.createElement("span"); s.innerHTML = ICONS[name]; s.style.display = "contents"; return s; };

  function toast(message, kind = "info", ms = 4200) {
    const t = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status", text: message });
    el.toasts.append(t);
    setTimeout(() => t.remove(), ms);
  }

  function setStatus(kind, text) {
    el.statusDot.className = `status-dot ${kind}`;
    el.statusText.textContent = text;
  }

  function scrollToBottom() {
    el.thread.scrollTop = el.thread.scrollHeight;
  }

  function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }

  // ---------------------------------------------------------------- access key
  // Only used when the server sets DOCUTRUST_ACCESS_KEY. The key is sent as
  // a header on API calls and as the first WebSocket message, never in a URL.
  const KEY_STORAGE = "docutrust.accessKey";
  function getKey() {
    try { return localStorage.getItem(KEY_STORAGE) || state.memoryKey; } catch { return state.memoryKey; }
  }
  function setKey(key, remember) {
    state.memoryKey = key;
    try {
      if (key && remember) localStorage.setItem(KEY_STORAGE, key);
      else localStorage.removeItem(KEY_STORAGE);
    } catch { /* storage blocked: keep it in memory for this tab */ }
  }
  const authHeaders = () => (getKey() ? { "X-DocuTrust-Key": getKey() } : {});

  function askForKey(message) {
    if (state.keyPrompt) return state.keyPrompt;
    state.keyPrompt = new Promise((resolve) => {
      el.keyText.textContent = message || "This DocuTrust server is protected. Enter the access key you were given.";
      el.keyInput.value = "";
      const done = (ok) => {
        el.keyForm.removeEventListener("submit", onSubmit);
        el.keyCancel.removeEventListener("click", onCancel);
        el.keyDialog.removeEventListener("cancel", onCancel);
        if (el.keyDialog.open) el.keyDialog.close();
        state.keyPrompt = null;
        resolve(ok);
      };
      const onSubmit = (e) => {
        e.preventDefault();
        const key = el.keyInput.value.trim();
        if (!key) return;
        setKey(key, el.keyRemember.checked);
        done(true);
      };
      const onCancel = (e) => { e?.preventDefault(); done(false); };
      el.keyForm.addEventListener("submit", onSubmit);
      el.keyCancel.addEventListener("click", onCancel);
      el.keyDialog.addEventListener("cancel", onCancel);
      el.keyDialog.showModal();
      el.keyInput.focus();
    });
    return state.keyPrompt;
  }

  async function api(path, options = {}, retried = false) {
    const res = await fetch(path, { ...options, headers: { ...(options.headers || {}), ...authHeaders() } });
    let body = null;
    try { body = await res.json(); } catch { /* non-JSON error page */ }
    if (res.status === 401 && body && body.auth_required && !retried) {
      const unlocked = await askForKey(getKey() ? "That access key didn't work. Please try again." : null);
      if (unlocked) {
        connect(); // re-authenticate the live connection with the new key
        return api(path, options, true);
      }
      throw new Error("An access key is required.");
    }
    if (!res.ok) throw new Error((body && body.detail) || `Request failed (${res.status})`);
    return body;
  }

  // ---------------------------------------------------------------- connection
  function connect() {
    clearTimeout(state.reconnectTimer);
    if (state.ws && state.ws.readyState <= WebSocket.OPEN) {
      state.ws.onclose = null; // replacing this socket on purpose; don't trigger a reconnect loop
      state.ws.close();
    }
    setStatus("", "Connecting…");
    const ws = new WebSocket(WS_URL);
    state.ws = ws;

    // Always authenticate first; a server without an access key ignores it.
    ws.onopen = () => ws.send(JSON.stringify({ type: "auth", key: getKey() }));

    ws.onclose = (event) => {
      state.connected = false;
      if (event.code === 4401) {
        setStatus("error", "Access key needed");
        updateComposer();
        askForKey(getKey() ? "That access key didn't work. Please try again." : null).then((ok) => { if (ok) connect(); });
        return;
      }
      if (state.busy) failCard("The connection dropped before the answer finished. Please ask again.");
      setStatus("error", "Offline · reconnecting");
      updateComposer();
      refreshInfoPanel();
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = setTimeout(connect, state.reconnectDelay);
      state.reconnectDelay = Math.min(state.reconnectDelay * 2, 15000);
    };

    ws.onmessage = (event) => {
      let msg;
      try { msg = JSON.parse(event.data); } catch { return; }
      if (msg.type === "ready") {
        state.connected = true;
        state.reconnectDelay = 1000;
        setStatus("online", "Ready");
        updateComposer();
        // Refresh after (re)connecting: the server may have restarted, or an
        // access key may have just been entered, unlocking provider details.
        loadHealth();
        loadDocuments();
        return;
      }
      if (!state.card) return;
      if (msg.type === "trace") addStep(state.card, msg.node, msg.data);
      else if (msg.type === "final") finishCard(state.card, msg.data);
      else if (msg.type === "error") failCard(msg.data);
    };
  }

  // ---------------------------------------------------------------- health
  async function loadHealth() {
    try {
      const health = await api("/api/health");
      state.health = health;
      const usingMocks = [health.provider_mode, health.llm_provider].some((m) => m === "mock");
      el.modePill.hidden = !usingMocks;
    } catch { state.health = null; }
    refreshInfoPanel();
  }

  // ---------------------------------------------------------------- documents
  async function loadDocuments() {
    try {
      const { documents } = await api("/api/documents");
      renderDocuments(documents);
    } catch (err) {
      toast(`Couldn't load your documents: ${err.message}`, "error");
    }
  }

  function renderDocuments(documents) {
    state.docCount = documents.filter((d) => d.searchable !== false).length;
    state.docTotal = documents.length;
    el.docCount.textContent = documents.length;
    el.docEmpty.hidden = documents.length > 0;
    resetClearAll();
    el.docList.replaceChildren(...documents.map(docItem));
    updateComposer();
  }

  function docItem(doc) {
    const del = h("button", { class: "doc-delete", type: "button", "aria-label": `Remove ${doc.filename}`, title: "Remove" });
    del.append(icon("trash"));
    const searchable = doc.searchable !== false;
    const subParts = [plural(doc.page_count, "page")];
    if (searchable) subParts.push(plural(doc.chunk_count, "section"));
    if (doc.uploaded_at) subParts.push(formatDate(doc.uploaded_at));
    const item = h("li", { class: `doc-item${searchable ? "" : " unsearchable"}` },
      h("span", { class: "doc-icon", "aria-hidden": "true", text: "PDF" }),
      h("span", { class: "doc-meta" },
        h("span", { class: "doc-name", title: doc.filename, text: doc.filename }),
        h("span", { class: "doc-sub", text: subParts.join(" · ") }),
        searchable ? null : h("span", { class: "doc-warn",
          title: "This entry has no searchable content (its text index is missing). Remove it, or upload the file again.",
          text: "⚠ Not searchable · remove or re-upload" }),
      ),
      del,
    );

    del.addEventListener("click", () => {
      const confirmBox = h("span", { class: "doc-confirm" },
        h("button", { type: "button", class: "danger", text: "Remove", onclick: () => removeDocument(doc, item) }),
        h("button", { type: "button", text: "Cancel", onclick: () => confirmBox.replaceWith(del) }),
      );
      del.replaceWith(confirmBox);
      confirmBox.querySelector(".danger").focus();
    });
    return item;
  }

  function formatDate(epochSeconds) {
    const d = new Date(epochSeconds * 1000);
    const sameDay = d.toDateString() === new Date().toDateString();
    const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    return sameDay ? `today ${time}` : `${d.toLocaleDateString([], { day: "numeric", month: "short" })} ${time}`;
  }

  // ---- Clear all
  function resetClearAll() {
    el.libActions.querySelector(".lib-confirm")?.remove();
    el.clearAllBtn.hidden = state.docTotal < 2;
  }

  el.clearAllBtn.addEventListener("click", () => {
    el.clearAllBtn.hidden = true;
    const confirmBox = h("span", { class: "lib-confirm" },
      `Remove all ${state.docTotal}?`,
      h("button", { type: "button", class: "danger", text: "Remove all", onclick: clearLibrary }),
      h("button", { type: "button", text: "Cancel", onclick: resetClearAll }),
    );
    el.libActions.append(confirmBox);
    confirmBox.querySelector(".danger").focus();
  });

  async function clearLibrary() {
    try {
      await api("/api/documents", { method: "DELETE" });
      toast("Library cleared", "success");
    } catch (err) {
      toast(`Couldn't clear the library: ${err.message}`, "error");
    }
    await loadDocuments();
    loadHealth();
  }

  async function removeDocument(doc, item) {
    item.style.opacity = "0.5";
    try {
      await api(`/api/documents/${encodeURIComponent(doc.document_id)}`, { method: "DELETE" });
      toast(`Removed ${doc.filename}`, "success");
      await loadDocuments();
      loadHealth();
    } catch (err) {
      item.style.opacity = "";
      toast(`Couldn't remove ${doc.filename}: ${err.message}`, "error");
    }
  }

  function uploadFile(file, retried = false) {
    const row = h("li", { class: "upload-item" },
      h("span", { class: "spinner", "aria-hidden": "true" }),
      h("span", { class: "name", title: file.name, text: file.name }),
      h("span", { class: "state", text: "Waiting…" }),
    );
    el.uploadQueue.prepend(row);
    const setRow = (cls, text) => {
      row.className = `upload-item ${cls}`;
      row.querySelector(".state").textContent = text;
      if (cls) row.querySelector(".spinner")?.remove();
    };

    if (!/\.pdf$/i.test(file.name)) {
      setRow("failed", "Only PDF files are supported.");
      return Promise.resolve();
    }
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setRow("failed", `Too large (limit ${MAX_UPLOAD_MB} MB).`);
      return Promise.resolve();
    }

    return new Promise((resolve) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/upload");
      for (const [name, value] of Object.entries(authHeaders())) xhr.setRequestHeader(name, value);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const pct = Math.round((e.loaded / e.total) * 100);
          row.querySelector(".state").textContent = pct < 100 ? `Uploading ${pct}%` : "Reading & indexing…";
        }
      };
      xhr.onload = () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
        if (xhr.status === 401 && body && body.auth_required && !retried) {
          row.remove();
          askForKey(getKey() ? "That access key didn't work. Please try again." : null)
            .then((ok) => (ok ? uploadFile(file, true) : null))
            .then(resolve);
          return;
        }
        if (xhr.status >= 200 && xhr.status < 300 && body) {
          setRow("done", `✓ ${plural(body.page_count, "page")} indexed`);
          setTimeout(() => row.remove(), 6000);
        } else {
          setRow("failed", (body && body.detail) || "Upload failed.");
        }
        resolve();
      };
      xhr.onerror = () => { setRow("failed", "Network error. Is the server running?"); resolve(); };
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    });
  }

  async function handleFiles(fileList) {
    const files = [...fileList];
    if (!files.length) return;
    for (const file of files) await uploadFile(file); // sequential: keeps server load predictable
    await loadDocuments();
    loadHealth();
  }

  el.fileInput.addEventListener("change", () => { handleFiles(el.fileInput.files); el.fileInput.value = ""; });
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
  });
  ["dragenter", "dragover"].forEach((t) => el.dropzone.addEventListener(t, (e) => {
    e.preventDefault(); el.dropzone.classList.add("dragging");
  }));
  ["dragleave", "dragend", "drop"].forEach((t) => el.dropzone.addEventListener(t, () => el.dropzone.classList.remove("dragging")));
  el.dropzone.addEventListener("drop", (e) => { e.preventDefault(); handleFiles(e.dataTransfer.files); });
  // Dropping a file anywhere else would make the browser navigate away to it.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { if (!el.dropzone.contains(e.target)) e.preventDefault(); });

  // ---------------------------------------------------------------- history
  async function loadHistory() {
    try {
      const { runs } = await api("/api/runs");
      const seen = new Set();
      const questions = [];
      for (const r of runs) {
        const q = (r.original_query || "").trim();
        if (q && !seen.has(q.toLowerCase())) { seen.add(q.toLowerCase()); questions.push(q); }
        if (questions.length >= 8) break;
      }
      el.historySection.hidden = questions.length === 0;
      el.historyList.replaceChildren(...questions.map((q) =>
        h("li", {}, h("button", { type: "button", title: q, text: q, onclick: () => { closeSidebar(); ask(q); } }))));
    } catch { /* non-critical */ }
  }

  // ---------------------------------------------------------------- asking
  function updateComposer() {
    const len = el.input.value.length;
    el.sendBtn.disabled = state.busy || !state.connected || el.input.value.trim() === "";
    el.charCount.textContent = len > 800 ? `${len}/1000` : "";
    el.charCount.classList.toggle("warn", len > 900);
    el.suggestions.querySelectorAll(".chip").forEach((c) => { c.disabled = state.busy || !state.connected; });
    el.newChatBtn.disabled = state.busy;
    el.newChatBtn.title = state.busy ? "Wait for the current answer to finish" : "Clear this conversation and start over";

    if (!state.connected) el.hint.textContent = "Reconnecting to the server…";
    else if (state.docCount === 0) el.hint.textContent = state.docTotal
      ? "None of your documents are searchable yet. Re-upload them to ask questions."
      : "Upload a PDF in the library to start asking questions.";
    else el.hint.replaceChildren(
      "Answers come only from your documents. ",
      h("span", { class: "kbd-help" }, h("kbd", { text: "Enter" }), " to ask · ", h("kbd", { text: "Shift" }), "+", h("kbd", { text: "Enter" }), " new line"),
    );
  }

  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = `${Math.min(el.input.scrollHeight, 160)}px`;
  }

  el.input.addEventListener("input", () => { autosize(); updateComposer(); });
  el.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); el.composer.requestSubmit(); }
  });
  el.composer.addEventListener("submit", (e) => { e.preventDefault(); ask(el.input.value); });
  el.suggestions.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (chip && !chip.disabled) ask(chip.textContent);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement !== el.input && !/input|textarea/i.test(document.activeElement.tagName)) {
      e.preventDefault(); el.input.focus();
    }
  });

  function ask(raw) {
    const query = raw.trim();
    if (!query || state.busy) return;
    if (!state.connected) { toast("Not connected to the server yet. Retrying…", "error"); return; }

    el.welcome.hidden = true;
    el.newChatBtn.hidden = false;
    const q = el.tplQuestion.content.firstElementChild.cloneNode(true);
    q.querySelector(".bubble").textContent = query;
    el.thread.append(q);

    const card = createCard();
    el.thread.append(card.root);
    state.card = card;
    state.busy = true;
    setStatus("busy", "Verifying…");

    el.input.value = "";
    autosize();
    updateComposer();
    scrollToBottom();

    state.ws.send(JSON.stringify({ query }));
  }

  // ---------------------------------------------------------------- answer card
  function createCard() {
    const root = el.tplAnswer.content.firstElementChild.cloneNode(true);
    const card = {
      root,
      badge: root.querySelector(".badge"),
      meta: root.querySelector(".answer-meta"),
      body: root.querySelector(".answer-body"),
      sources: root.querySelector(".sources"),
      sourceList: root.querySelector(".source-list"),
      timeline: root.querySelector(".timeline"),
      toggle: root.querySelector(".steps-toggle"),
      copyBtn: root.querySelector(".copy-btn"),
      steps: 0,
      answer: "",
    };
    card.toggle.addEventListener("click", () => setTimelineOpen(card, card.timeline.hidden));
    card.copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(card.answer); toast("Answer copied", "success", 1800); }
      catch { toast("Couldn't copy to the clipboard.", "error"); }
    });
    return card;
  }

  function setTimelineOpen(card, open) {
    card.timeline.hidden = !open;
    card.toggle.setAttribute("aria-expanded", String(open));
  }

  const STATUS = {
    verified:  { cls: "badge-verified",  icon: "check",  text: "Verified from your documents" },
    corrected: { cls: "badge-corrected", icon: "redo",   text: "Verified after refining the search" },
    web:       { cls: "badge-web",       icon: "globe",  text: "Web-assisted answer" },
    low_confidence: { cls: "badge-corrected", icon: "alert", text: "Possible match · low confidence" },
    not_found: { cls: "badge-not_found", icon: "search", text: "Not found in your documents" },
    triaged:   { cls: "badge-triaged",   icon: "info",   text: "DocuTrust" },
    error:     { cls: "badge-error",     icon: "alert",  text: "Something went wrong" },
  };

  function setBadge(card, status) {
    const s = STATUS[status] || STATUS.verified;
    card.badge.className = `badge ${s.cls}`;
    card.badge.replaceChildren(icon(s.icon), h("span", { text: s.text }));
  }

  function renderAnswerText(text, sources) {
    const byN = new Map(sources.map((s) => [s.n, s]));
    const container = h("div", { class: "answer-text" });
    const re = /\[(\d+)\]/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      container.append(text.slice(last, m.index));
      const n = Number(m[1]);
      const src = byN.get(n);
      if (src) {
        container.append(h("button", {
          type: "button",
          class: `cite${src.is_web ? " web" : ""}`,
          title: `${src.document_name}${src.page_number ? `, page ${src.page_number}` : ""}`,
          "aria-label": `Source ${n}: ${src.document_name}`,
          "data-n": n,
          text: n,
        }));
      } else {
        container.append(m[0]);
      }
      last = m.index + m[0].length;
    }
    container.append(text.slice(last));
    return container;
  }

  function sourceItem(src) {
    const pct = Math.max(0, Math.min(100, Math.round(src.score * 100)));
    return h("li", { class: `source${src.is_web ? " web" : ""}`, "data-n": src.n },
      h("span", { class: "source-n", text: src.n }),
      h("div", { class: "source-title" },
        h("span", { class: "doc", title: src.document_name, text: src.document_name }),
        !src.is_web && src.page_number ? h("span", { class: "page", text: `· page ${src.page_number}` }) : null,
        src.is_web ? h("span", { class: "page", text: "· web" }) : null,
        h("span", { class: "relevance", title: "How closely this passage matches your question" },
          "relevance",
          h("span", { class: "relevance-track" }, (() => { const f = h("span", { class: "relevance-fill" }); f.style.width = `${pct}%`; return f; })()),
          `${pct}%`),
      ),
      h("div", { class: "source-snippet", text: src.snippet }),
    );
  }

  function finishCard(card, data) {
    const status = data.status || "verified";
    setBadge(card, status);
    card.answer = data.answer || "";

    const metaBits = [];
    if (data.duration_ms != null) metaBits.push(data.duration_ms < 1000 ? `${data.duration_ms} ms` : `${(data.duration_ms / 1000).toFixed(1)} s`);
    if (card.steps) metaBits.push(plural(card.steps, "check"));
    card.meta.textContent = metaBits.join(" · ");

    const sources = data.sources || [];
    card.body.replaceChildren(renderAnswerText(card.answer, sources));

    if (status === "not_found") {
      card.body.append(h("div", { class: "answer-note",
        text: "Tip: use the words your document would use, or ask about one specific policy, number or date." }));
    } else if (status === "low_confidence") {
      card.body.append(h("div", { class: "answer-note",
        text: "None of your documents clearly answers this. Open the source below and judge for yourself whether it's relevant." }));
    } else if (status === "web") {
      card.body.append(h("div", { class: "answer-note",
        text: "Your documents didn't fully cover this, so part of this answer comes from a web search. Check the web sources below before relying on it." }));
    }

    card.sources.hidden = sources.length === 0;
    card.sourceList.replaceChildren(...sources.map(sourceItem));
    card.body.addEventListener("click", (e) => {
      const btn = e.target.closest(".cite");
      if (!btn) return;
      const target = card.sourceList.querySelector(`.source[data-n="${btn.dataset.n}"]`);
      if (!target) return;
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      target.classList.remove("flash");
      void target.offsetWidth; // restart the highlight animation
      target.classList.add("flash");
      setTimeout(() => target.classList.remove("flash"), 1600);
    });

    card.copyBtn.hidden = status === "triaged" || !card.answer;
    if (status === "triaged") card.root.querySelector(".answer-foot").hidden = true;
    setTimelineOpen(card, false);

    endRun();
    loadHistory();
  }

  function failCard(message) {
    const card = state.card;
    if (!card) return;
    setBadge(card, "error");
    card.body.replaceChildren(h("div", { class: "answer-text", text: message || "Something went wrong. Please try again." }));
    endRun();
  }

  function endRun() {
    state.busy = false;
    state.card = null;
    if (state.connected) setStatus("online", "Ready");
    updateComposer();
    scrollToBottom();
    el.input.focus();
  }

  // ---------------------------------------------------------------- timeline
  function gradeBar(data) {
    const pct = (v) => `${Math.max(0, Math.min(100, v * 100))}%`;
    const color = data.grade === "correct" ? "var(--verified)" : data.grade === "ambiguous" ? "var(--correcting)" : "var(--escalated)";
    const fill = h("div", { class: "grade-fill" });
    fill.style.width = pct(data.top_score);
    fill.style.background = color;
    const t1 = h("span", { class: "grade-tick", title: "Weak-match threshold" });
    t1.style.left = pct(data.threshold_ambiguous);
    const t2 = h("span", { class: "grade-tick", title: "Strong-match threshold" });
    t2.style.left = pct(data.threshold_correct);
    return h("div", { class: "grade-bar" }, fill, t1, t2);
  }

  function describeStep(node, d) {
    switch (node) {
      case "triage":
        return { tone: "info", glyph: "i", title: "Not a document question", detail: "Answered directly. No search needed." };
      case "retrieve":
        return { tone: "", glyph: "⌕", title: "Searched your documents",
          detail: [h("q", { text: d.query }), ` · ${plural(d.candidates_found, "passage")} scanned, best ${d.reranked_to} kept`] };
      case "grade_documents": {
        const label = d.grade === "correct" ? "Strong match found" : d.grade === "ambiguous" ? "Only a weak match" : "No good match";
        const tone = d.grade === "correct" ? "ok" : d.grade === "ambiguous" ? "warn" : "bad";
        return { tone, glyph: tone === "ok" ? "✓" : tone === "warn" ? "~" : "✕", title: `${label}`,
          detail: [`Best relevance score ${Number(d.top_score).toFixed(2)} (needs ${d.threshold_correct} to answer)`, gradeBar(d)] };
      }
      case "rewrite_query":
        return d.stalled
          ? { tone: "warn", glyph: "⟲", title: "Couldn't refine the search further", detail: "Skipping another identical search." }
          : { tone: "warn", glyph: "⟲", title: `Refined the search (attempt ${d.iteration})`,
              detail: [h("q", { text: d.original_query }), " → ", h("q", { text: d.rewritten_query })] };
      case "web_fallback":
        return d.provider === "disabled"
          ? { tone: "", glyph: "⊘", title: "Web search is off", detail: "Nothing outside your documents was used." }
          : { tone: "bad", glyph: "⚑", title: "Searched the web", detail: `${plural(d.results_found, "result")} found` };
      case "generate":
      case "corrective_generate": {
        const used = d.chunks_used ?? d.internal_chunks_used ?? 0;
        const dropped = d.chunks_dropped ?? d.internal_chunks_dropped ?? 0;
        const web = d.web_chunks_used || 0;
        if (!d.citations_count) return { tone: "", glyph: "∅", title: "Not enough evidence to answer", detail: "Declined rather than guessing." };
        const parts = [`${plural(used + web, "passage")} used`, `${plural(d.citations_count, "citation")}`];
        if (dropped) parts.push(`${dropped} weak ${dropped === 1 ? "passage" : "passages"} left out`);
        return { tone: "ok", glyph: "✎", title: "Wrote the answer", detail: parts.join(" · ") };
      }
      default:
        return { tone: "", glyph: "•", title: node, detail: "" };
    }
  }

  function addStep(card, node, data) {
    const s = describeStep(node, data || {});
    card.steps += node === "triage" ? 0 : 1;
    const detail = h("div", { class: "step-detail" });
    detail.append(...[].concat(s.detail || []));
    card.timeline.append(h("li", { class: "step" },
      h("span", { class: `step-icon ${s.tone}`, "aria-hidden": "true", text: s.glyph }),
      h("div", {}, h("div", { class: "step-title", text: s.title }), detail),
    ));
    const label = card.badge.querySelector(".badge-text");
    if (label) label.textContent = s.title + "…";
    scrollToBottom();
  }

  // ---------------------------------------------------------------- new chat
  function newChat() {
    if (state.busy) { toast("Wait for the current answer to finish first.", "info", 2500); return; }
    el.thread.querySelectorAll(".msg").forEach((m) => m.remove());
    el.welcome.hidden = false;
    el.newChatBtn.hidden = true;
    el.thread.scrollTop = 0;
    el.input.value = "";
    autosize();
    updateComposer();
    closeSidebar();
    el.input.focus();
  }
  el.newChatBtn.addEventListener("click", newChat);
  el.brandHome.addEventListener("click", (e) => { e.preventDefault(); newChat(); });

  // ---------------------------------------------------------------- status / demo panel
  const PROVIDER_LABELS = {
    retrieval: { mock: ["Demo (offline stand-in)", "warn"], local: ["Local BGE models", "ok"] },
    llm: { mock: ["Demo (extracts sentences)", "warn"], anthropic: ["Claude (Anthropic)", "ok"], ollama: ["Ollama (local)", "ok"] },
    web: { mock: ["Off", ""], tavily: ["Tavily", "ok"] },
  };
  const providerRow = (label, kind, value) => {
    const [text, tone] = (PROVIDER_LABELS[kind] || {})[value] || [value || "unknown", ""];
    return h("div", { class: "info-row" }, h("span", { text: label }), h("span", { class: `val ${tone}`, text }));
  };

  function renderInfoPanel() {
    const hs = state.health;
    const conn = state.connected;

    // replaceChildren() would render a null as the text "null", so drop them.
    el.infoConnection.replaceChildren(...[
      h("h4", { text: "Connection" }),
      h("div", { class: "info-row" }, h("span", { text: "Server" }),
        h("span", { class: `val ${conn ? "ok" : "bad"}`, text: conn ? "Connected · ready for questions" : "Offline · reconnecting…" })),
      h("div", { class: "info-row" }, h("span", { text: "Searchable documents" }),
        h("span", { class: "val", text: `${state.docCount}${state.docTotal > state.docCount ? ` of ${state.docTotal}` : ""}` })),
      hs ? h("div", { class: "info-row" }, h("span", { text: "Indexed sections" }), h("span", { class: "val", text: String(hs.indexed_chunks ?? "–") })) : null,
      hs && hs.auth_required ? h("div", { class: "info-row" }, h("span", { text: "Access" }),
        h("span", { class: "val ok" }, "Protected by access key · ",
          h("button", { type: "button", class: "text-btn", text: "Forget key", onclick: () => {
            setKey("", false); closeInfoPanel(); toast("Access key removed from this browser", "success"); connect();
          } }))) : null,
      conn ? null : h("div", { class: "info-actions" },
        h("button", { type: "button", class: "btn primary", text: "Reconnect now", onclick: () => {
          clearTimeout(state.reconnectTimer); state.reconnectDelay = 1000; connect();
        } })),
    ].filter(Boolean));

    el.infoProviders.replaceChildren(...(hs ? [
      h("h4", { text: "Models in use" }),
      providerRow("Search & relevance grading", "retrieval", hs.provider_mode),
      providerRow("Answer writing", "llm", hs.llm_provider),
      providerRow("Web search fallback", "web", hs.web_search_provider),
    ] : []));

    const demo = hs && [hs.provider_mode, hs.llm_provider].includes("mock");
    const cfg = (hs && hs.configured) || {};
    const fellBack = [];
    if (hs && cfg.llm_provider && cfg.llm_provider !== "mock" && hs.llm_provider === "mock") {
      fellBack.push(`LLM_PROVIDER is set to "${cfg.llm_provider}", but it couldn't start (usually a missing or placeholder API key), so demo answers are used. Check the server log.`);
    }
    if (hs && cfg.provider_mode === "local" && hs.provider_mode === "mock") {
      fellBack.push("DOCUTRUST_PROVIDER_MODE is \"local\", but the local models couldn't load (are the packages in requirements.txt installed?), so the demo search is used.");
    }
    el.infoDemo.replaceChildren(...(demo ? [
      h("h4", { text: "About demo mode" }),
      ...fellBack.map((t) => h("p", { class: "info-warn", text: t })),
      h("p", { text: "DocuTrust is running on lightweight offline stand-ins, so it works with no API keys or downloads. Answers are pasted straight from your documents rather than written, and relevance is judged by word overlap rather than meaning." }),
      h("p", { text: "For real answers, set these in the project's .env file and restart the server:" }),
      h("pre", { text: "DOCUTRUST_PROVIDER_MODE=local\nLLM_PROVIDER=anthropic   # or ollama\nANTHROPIC_API_KEY=…" }),
    ] : []));
  }

  function refreshInfoPanel() { if (!el.infoPanel.hidden) renderInfoPanel(); }

  function openInfoPanel(trigger) {
    renderInfoPanel();
    el.infoPanel.hidden = false;
    [el.modePill, el.statusPill].forEach((b) => b.setAttribute("aria-expanded", String(b === trigger)));
    loadHealth(); // refresh the numbers in the background
  }
  function closeInfoPanel() {
    el.infoPanel.hidden = true;
    [el.modePill, el.statusPill].forEach((b) => b.setAttribute("aria-expanded", "false"));
  }
  [el.modePill, el.statusPill].forEach((btn) => btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = !el.infoPanel.hidden && btn.getAttribute("aria-expanded") === "true";
    if (open) closeInfoPanel(); else openInfoPanel(btn);
  }));
  document.addEventListener("click", (e) => {
    if (!el.infoPanel.hidden && !el.infoPanel.contains(e.target)) closeInfoPanel();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeInfoPanel(); });

  // ---------------------------------------------------------------- mobile sidebar
  function openSidebar() {
    el.sidebar.classList.add("open"); el.scrim.hidden = false;
    el.sidebarToggle.setAttribute("aria-expanded", "true");
  }
  function closeSidebar() {
    el.sidebar.classList.remove("open"); el.scrim.hidden = true;
    el.sidebarToggle.setAttribute("aria-expanded", "false");
  }
  el.sidebarToggle.addEventListener("click", () => (el.sidebar.classList.contains("open") ? closeSidebar() : openSidebar()));
  el.scrim.addEventListener("click", closeSidebar);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSidebar(); });

  // ---------------------------------------------------------------- init
  updateComposer();
  connect();
  loadHealth();
  loadDocuments();
  loadHistory();
})();
