"use strict";

const $ = (id) => document.getElementById(id);
const state = { revision: null, demo: false, busy: false };
const names = {
  access: "Account access", accounts: "Accounts", address: "Address changes",
  atm: "ATM services", card: "Debit cards", complaints: "Complaints",
  identity: "Identity verification", limits: "Transaction limits",
  payments: "Payments", transfers: "Transfers"
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function displayName(name, demo) {
  const match = demo && /^riverglass\/([^/]+)\/v\d+$/i.exec(name);
  return match ? (names[match[1]] || match[1].replace(/[-_]/g, " ")) : name;
}

function setBusy(busy) {
  state.busy = busy;
  $("ask-button").disabled = busy || !state.revision;
  $("dropzone").disabled = busy;
  $("file-input").disabled = busy;
  document.querySelectorAll(".sample").forEach((button) => { button.disabled = busy; });
}

function connection(status, text) {
  $("connection").className = "connection " + status;
  $("connection-text").textContent = text;
}

function clearAnswer() {
  $("answer-area").replaceChildren();
  $("answer-area").hidden = true;
  $("welcome").hidden = false;
}

function renderLibrary(data) {
  if (!data || !Array.isArray(data.documents) || typeof data.revision !== "string") {
    throw new Error("The library response was invalid.");
  }
  if (state.revision && state.revision !== data.revision) clearAnswer();
  state.revision = data.revision;
  state.demo = Boolean(data.demo);
  $("library-mode").textContent = state.demo ? "Demo library" : "Uploaded library";
  $("doc-count").textContent = data.documents.length + (data.documents.length === 1 ? " document" : " documents");
  const count = data.documents.reduce((sum, doc) => sum + (Number(doc.chunks) || 0), 0);
  $("chunk-count").textContent = count + (count === 1 ? " passage" : " passages");
  const list = $("document-list");
  list.replaceChildren();
  for (const doc of data.documents) {
    const item = element("li");
    const mark = element("span", "doc-icon");
    mark.append(icon("file"));
    const info = element("div", "doc-info");
    info.append(element("div", "doc-name", displayName(doc.name, state.demo)));
    info.append(element("div", "doc-meta", doc.chunks + (doc.chunks === 1 ? " passage" : " passages")));
    item.append(mark, info);
    list.append(item);
  }
  if (!data.documents.length) list.append(element("li", "empty-library", "No documents yet. Upload files to begin."));
  $("samples").hidden = !state.demo;
  document.querySelector(".prompt-label").hidden = !state.demo;
  connection("ready", "Library ready");
  setBusy(state.busy);
}

async function request(url, options) {
  const response = await fetch(url, options);
  let body;
  try { body = await response.json(); } catch { body = {}; }
  if (!response.ok) {
    const error = new Error(typeof body.detail === "string" ? body.detail : "The request could not be completed.");
    error.status = response.status;
    throw error;
  }
  return body;
}

async function refreshLibrary() {
  renderLibrary(await request("/api/library"));
}

function showLibraryError(message) {
  $("library-error").textContent = message;
  $("library-error").hidden = !message;
}

function showAnswerError(message) {
  const area = $("answer-area");
  $("welcome").hidden = true;
  area.hidden = false;
  const alert = element("div", "inline-alert", message);
  alert.setAttribute("role", "alert");
  alert.dataset.testid = "ask-error";
  area.replaceChildren(alert);
}

function renderAnswer(question, data) {
  const area = $("answer-area");
  area.replaceChildren();
  $("welcome").hidden = true;
  area.hidden = false;
  area.append(element("div", "answer-kicker", "Question"));
  area.append(element("div", "asked-question", question));
  const header = element("div", "answer-header");
  header.append(element("h3", "", "Answer"));
  const status = element("span", "answer-status", data.status);
  status.dataset.testid = "answer-status";
  header.append(status);
  area.append(header);
  const answer = element("p", "answer-text", data.answer || "No answer was returned.");
  answer.dataset.testid = "answer-text";
  area.append(answer);

  const citations = element("section", "evidence-section");
  citations.dataset.testid = "citations";
  citations.append(element("h3", "", "Supporting citations"));
  if (Array.isArray(data.citations) && data.citations.length) {
    const list = element("ul", "citation-list");
    for (const citation of data.citations) {
      const item = element("li", "citation");
      item.append(element("div", "citation-source", citation.source));
      item.append(element("blockquote", "citation-quote", citation.quote));
      list.append(item);
    }
    citations.append(list);
  } else {
    citations.append(element("p", "empty-state", "No supporting citations were returned."));
  }
  area.append(citations);

  const evidence = element("section", "evidence-section");
  evidence.append(element("h3", "", "Retrieval comparison"));
  const grid = element("div", "rank-grid");
  const previousRanks = new Map((Array.isArray(data.before) ? data.before : []).map((entry, index) => [entry.source, index + 1]));
  for (const [key, title] of [["before", "Before re-ranking"], ["after", "After re-ranking"]]) {
    const column = element("div", "rank-column");
    column.append(element("h4", "", title));
    const list = element("ol", "rank-list");
    list.dataset.testid = key + "-list";
    const entries = Array.isArray(data[key]) ? data[key] : [];
    entries.forEach((entry, index) => {
      const item = element("li", "rank-item");
      const top = element("div", "rank-top");
      top.append(element("span", "rank-number", String(index + 1)));
      top.append(element("span", "rank-source", entry.source));
      if (key === "after") {
        const oldRank = previousRanks.get(entry.source);
        const change = oldRank === undefined ? null : oldRank - (index + 1);
        const label = change === null ? "New" : change > 0 ? "↑ " + change : change < 0 ? "↓ " + Math.abs(change) : "Same";
        const movement = element("span", "rank-movement", label);
        movement.title = change === null ? "Not in the previous list" : change > 0 ? "Moved up " + change : change < 0 ? "Moved down " + Math.abs(change) : "Rank unchanged";
        top.append(movement);
      }
      item.append(top, element("p", "rank-quote", entry.quote));
      list.append(item);
    });
    column.append(list);
    if (!entries.length) column.append(element("p", "empty-state", "No passages returned."));
    grid.append(column);
  }
  evidence.append(grid);
  area.append(evidence);
}

async function askQuestion(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || state.busy || !state.revision) return;
  setBusy(true);
  $("welcome").hidden = true;
  const area = $("answer-area");
  area.hidden = false;
  const loading = element("div", "loading-state");
  loading.setAttribute("role", "status");
  loading.append(element("span", "spinner"), element("span", "", "Searching and checking evidence…"));
  area.replaceChildren(element("div", "asked-question", question), loading);
  $("research-body").scrollTop = 0;
  if (window.matchMedia("(max-width: 620px)").matches) {
    area.scrollIntoView({ block: "start", behavior: "instant" });
  }
  try {
    const data = await request("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, revision: state.revision })
    });
    renderAnswer(question, data);
    $("question").value = "";
    $("research-body").scrollTop = 0;
    if (area.getBoundingClientRect().top < 0) area.scrollIntoView({ block: "start", behavior: "instant" });
  } catch (error) {
    if (error.status === 409) {
      try {
        await refreshLibrary();
        showAnswerError("The library changed. Review the current documents and ask again.");
      } catch {
        state.revision = null;
        connection("offline", "Unavailable");
        showAnswerError("The library changed and could not be refreshed. Reload the page to reconnect.");
      }
    } else {
      showAnswerError(error.message || "Unable to ask the library. Please try again.");
    }
  } finally {
    setBusy(false);
  }
}

async function uploadFiles(fileList) {
  if (state.busy) return;
  const files = Array.from(fileList || []);
  if (!files.length) return;
  showLibraryError("");
  if (files.length > 10 || files.some((file) => !/\.(pdf|md|txt)$/i.test(file.name) || !file.size || file.size > 5 * 1024 * 1024)) {
    showLibraryError("Choose up to 10 nonempty PDF, MD or TXT files, each at most 5 MiB.");
    $("file-input").value = "";
    return;
  }
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  setBusy(true);
  $("library-mode").textContent = "Indexing files…";
  try {
    const data = await request("/api/library", { method: "POST", body: form });
    renderLibrary(data);
    clearAnswer();
    $("question").value = "";
  } catch (error) {
    $("library-mode").textContent = state.demo ? "Demo library" : "Uploaded library";
    showLibraryError(error.message || "Upload failed. Please try again.");
  } finally {
    $("file-input").value = "";
    setBusy(false);
  }
}

$("ask-form").addEventListener("submit", askQuestion);
$("question").addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});
document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", () => {
    $("question").value = button.querySelector("span").textContent;
    $("question").focus();
  });
});
$("dropzone").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => uploadFiles(event.target.files));
let dragDepth = 0;
const drop = $("dropzone");
drop.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth++;
  if (!state.busy) drop.classList.add("dragging");
});
drop.addEventListener("dragover", (event) => { event.preventDefault(); });
drop.addEventListener("dragleave", (event) => {
  event.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) drop.classList.remove("dragging");
});
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  drop.classList.remove("dragging");
  uploadFiles(event.dataTransfer.files);
});
window.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});

setBusy(true);
refreshLibrary().catch(() => {
  state.revision = null;
  connection("offline", "Unavailable");
  $("library-mode").textContent = "Unavailable";
  $("document-list").replaceChildren(element("li", "empty-library", "Library could not be loaded."));
  showLibraryError("Could not connect to the library. Reload the page to retry.");
}).finally(() => setBusy(false));
