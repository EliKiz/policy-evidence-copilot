"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  roleKey: "", revision: null, demo: false, asking: false, uploading: false, jobId: null,
  roleSequence: 0, askSequence: 0, librarySequence: 0, luna: false
};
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
  return match ? (names[match[1]] || match[1][0].toUpperCase() + match[1].slice(1).replace(/[-_]/g, " ")) : name;
}

function updateControls() {
  $("ask-button").disabled = state.asking || !state.revision;
  $("dropzone").disabled = state.uploading || Boolean(state.jobId) || !state.revision || !$("editor-key").value;
  $("file-input").disabled = $("dropzone").disabled;
  document.querySelectorAll(".sample").forEach((button) => { button.disabled = state.asking; });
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

function invalidateAnswers() {
  state.askSequence++;
  state.asking = false;
  clearAnswer();
  updateControls();
}

function indexingStatus(message, phase = "working") {
  const status = $("indexing-status");
  status.hidden = !message;
  status.className = "indexing-status" + (phase === "working" ? "" : " " + phase);
  status.replaceChildren();
  if (!message) return;
  if (phase === "working") {
    const spinner = element("span", "spinner");
    spinner.setAttribute("aria-hidden", "true");
    status.append(spinner);
  }
  status.append(element("span", "", message));
}

function renderLibrary(data) {
  if (!data || !Array.isArray(data.documents) || typeof data.revision !== "string") {
    throw new Error("The library response was invalid.");
  }
  if (state.revision && state.revision !== data.revision) invalidateAnswers();
  state.revision = data.revision;
  state.demo = Boolean(data.demo);
  state.luna = data.answer_model === "gpt-6-luna";
  $("luna-badge").hidden = !state.luna;
  $("answer-hint").textContent = state.luna
    ? "OpenAI receives your question and matching excerpts. Use synthetic data only."
    : "Answers are grounded in the current library";
  $("editor").hidden = !data.uploads;
  $("access").hidden = !data.role_access;
  $("access-role").textContent = data.role || "everyone";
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
    if (doc.skipped_pages?.length) {
      const pages = doc.skipped_pages.join(", ");
      info.append(element("div", "doc-meta", "No extractable text on pages " + pages + ". Run OCR to include them."));
    }
    item.append(mark, info);
    list.append(item);
  }
  if (!data.documents.length) list.append(element("li", "empty-library", "No documents yet."));
  $("samples").hidden = !state.demo;
  document.querySelector(".prompt-label").hidden = !state.demo;
  connection("ready", "Library ready");
  updateControls();
}

async function request(url, options) {
  const response = await fetch(url, options);
  let body;
  try { body = await response.json(); } catch { body = {}; }
  if (!response.ok) {
    const error = new Error(body && typeof body.detail === "string" ? body.detail : "The request could not be completed.");
    error.status = response.status;
    throw error;
  }
  return body;
}

function roleHeaders() {
  return state.roleKey ? { Authorization: "Bearer " + state.roleKey } : {};
}

async function changeRole(event) {
  event.preventDefault();
  const key = $("access-key").value;
  const sequence = ++state.roleSequence;
  const problem = (text) => {
    $("access-error").textContent = text;
    $("access-error").hidden = !text;
  };
  $("access-key").value = "";
  problem("");
  // Hide what the previous role could see before anything else happens.
  invalidateAnswers();
  $("access-role").textContent = "loading";
  $("doc-count").textContent = "—";
  $("chunk-count").textContent = "";
  $("document-list").replaceChildren(element("li", "empty-library", "Loading documents…"));
  // A header can carry only these characters.
  state.roleKey = /^[\x21-\x7e]*$/.test(key) ? key : "";
  let message = state.roleKey === key ? "" : "Check the access key. You now see the public rules.";
  try {
    try {
      await refreshLibrary();
    } catch (error) {
      if (sequence !== state.roleSequence || error.status !== 401) throw error;
      state.roleKey = "";
      message = "Unknown access key. You now see the public rules.";
      await refreshLibrary();
    }
  } catch {
    message = "Could not load the library. Please try again.";
    if (sequence === state.roleSequence) {
      $("access-role").textContent = "unknown";
      $("document-list").replaceChildren();
    }
  }
  if (sequence === state.roleSequence) problem(message);
}

async function refreshLibrary() {
  const sequence = ++state.librarySequence;
  const data = await request("/api/library", { headers: roleHeaders() });
  if (sequence === state.librarySequence) {
    renderLibrary(data);
    if (typeof data.job_id === "string" && !state.jobId) startJob(data.job_id);
  }
  return data;
}

function showLibraryError(message) {
  $("library-error").textContent = message;
  $("library-error").hidden = !message;
}

function startJob(jobId) {
  state.jobId = jobId;
  showLibraryError("");
  indexingStatus("Queued for indexing. You can keep asking the current library.");
  updateControls();
  pollJob(jobId);
}

async function pollJob(jobId) {
  if (state.jobId !== jobId) return;
  try {
    const job = await request("/api/jobs/" + encodeURIComponent(jobId));
    if (state.jobId !== jobId) return;
    if (job.status === "queued" || job.status === "indexing") {
      indexingStatus((job.status === "queued" ? "Queued for indexing." : "Indexing documents.") +
        " You can keep asking the current library.");
    } else if (job.status === "ready") {
      // Read the current library from the server before switching the interface.
      const library = await refreshLibrary();
      if (state.jobId !== jobId) return;
      if (state.revision !== library.revision) throw new Error("Library refresh was superseded.");
      invalidateAnswers();
      state.jobId = null;
      // Another tab may have submitted the next job before this refresh.
      if (typeof library.job_id === "string" && library.job_id !== jobId) {
        startJob(library.job_id);
        return;
      }
      indexingStatus("Indexing complete. The new library is ready.", "complete");
      updateControls();
      return;
    } else if (job.status === "failed") {
      state.jobId = null;
      indexingStatus("Indexing failed. The previous library remains available.", "failed");
      showLibraryError(typeof job.detail === "string" ? job.detail : "Could not index these documents.");
      updateControls();
      return;
    } else {
      throw new Error("Unexpected indexing status.");
    }
  } catch (error) {
    if (state.jobId !== jobId) return;
    // A missing job can occur after a server restart. Reconnect to the library.
    if (error.status === 404) {
      try {
        const library = await refreshLibrary();
        if (state.jobId !== jobId) return;
        state.jobId = null;
        indexingStatus("", "failed");
        showLibraryError("The indexing job is no longer available. Check the current library before uploading again.");
        updateControls();
        if (typeof library.job_id === "string" && library.job_id !== jobId) startJob(library.job_id);
        return;
      } catch { /* Retry the connection below. */ }
    }
    indexingStatus("Cannot check indexing progress. Retrying… The current library remains available.");
  }
  if (state.jobId === jobId) window.setTimeout(() => pollJob(jobId), 1500);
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
  if (typeof data.answer_id === "string") area.append(ratingForm(data));
}

function ratingForm(data) {
  const box = element("div", "rating");
  box.dataset.testid = "rating";
  const status = element("span", "rating-status");
  status.setAttribute("role", "status");
  const reasons = element("div", "rating-row");
  reasons.hidden = true;
  reasons.setAttribute("role", "group");
  reasons.setAttribute("aria-label", "What went wrong?");
  let saving = false;
  const choices = (row, options) => options.forEach(([label, rating]) => {
    const button = element("button", "access-button", label);
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", async () => {
      // One at a time: two requests could arrive in the wrong order.
      if (saving) return;
      saving = true;
      status.textContent = "Saving…";
      try {
        await request("/api/ratings", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answer_id: data.answer_id, ...rating })
        });
        box.querySelectorAll("button").forEach((other) => {
          if (row.contains(other) || !rating.reason) other.setAttribute("aria-pressed", String(other === button));
        });
        reasons.hidden = rating.helpful;
        status.textContent = rating.helpful || rating.reason ? "Thank you." : "Saved. What went wrong?";
      } catch (error) {
        status.textContent = error.message;
      } finally {
        saving = false;
      }
    });
    row.append(button);
  });
  const main = element("div", "rating-row");
  main.setAttribute("role", "group");
  main.setAttribute("aria-label", "Was this helpful?");
  main.append(element("span", "", "Was this helpful?"));
  choices(main, [["Yes", { helpful: true }], ["No", { helpful: false }]]);
  choices(reasons, [
    ...(data.status === "answered"
      ? [["It is about another product", "other product"], ["It is incomplete", "incomplete"]]
      : [["The documents have the answer", "answer exists"]]),
    ["My question was unclear", "unclear question"]
  ].map(([label, reason]) => [label, { helpful: false, reason }]));
  main.append(status);
  box.append(main, reasons);
  return box;
}

async function askQuestion(event) {
  event.preventDefault();
  const draft = $("question").value;
  const question = draft.trim();
  if (!question || state.asking || !state.revision) return;
  const sequence = ++state.askSequence;
  const revision = state.revision;
  state.asking = true;
  updateControls();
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
      headers: { "Content-Type": "application/json", ...roleHeaders(),
        ...(state.luna ? { "X-Policy-Model": "gpt-6-luna" } : {}) },
      body: JSON.stringify({ question, revision })
    });
    if (sequence !== state.askSequence || revision !== state.revision) return;
    renderAnswer(question, data);
    if ($("question").value === draft) $("question").value = "";
    $("research-body").scrollTop = 0;
    if (area.getBoundingClientRect().top < 0) area.scrollIntoView({ block: "start", behavior: "instant" });
  } catch (error) {
    if (sequence !== state.askSequence || revision !== state.revision) return;
    if (error.status === 409) {
      try {
        await refreshLibrary();
        if (!state.asking || sequence === state.askSequence) {
          showAnswerError("The library changed. Review the current documents and ask again.");
        }
      } catch {
        if (sequence === state.askSequence) {
          state.revision = null;
          connection("offline", "Unavailable");
          showAnswerError("The library changed and could not be refreshed. Reload the page to reconnect.");
        }
      }
    } else {
      showAnswerError(error.message || "Unable to ask the library. Please try again.");
    }
  } finally {
    if (sequence === state.askSequence) {
      state.asking = false;
      updateControls();
    }
  }
}

async function uploadFiles(fileList) {
  const key = $("editor-key").value;
  if (state.uploading || state.jobId || !state.revision) return;
  const files = Array.from(fileList || []);
  if (!files.length) return;
  // A header can carry only these characters.
  if (!/^[\x21-\x7e]+$/.test(key)) {
    showLibraryError(key ? "Check the editor key. It has only Latin letters, digits and signs." : "Enter the editor key first.");
    $("file-input").value = "";
    return;
  }
  showLibraryError("");
  if (files.length > 10 || files.some((file) => !/\.(pdf|md|txt)$/i.test(file.name) || !file.size || file.size > 5 * 1024 * 1024)) {
    showLibraryError("Choose up to 10 nonempty PDF, MD or TXT files, each at most 5 MiB.");
    $("file-input").value = "";
    return;
  }
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  state.uploading = true;
  updateControls();
  indexingStatus("Uploading documents…");
  try {
    const data = await request("/api/library", {
      method: "POST", headers: { Authorization: "Bearer " + key }, body: form
    });
    if (typeof data.job_id === "string" && data.status === "queued") {
      startJob(data.job_id);
    } else {
      // Invalidate any older library request before applying a synchronous upload.
      state.librarySequence++;
      // Uploaded files are public, but the caller keeps the role.
      renderLibrary({ ...data, role: state.roleKey && $("access-role").textContent });
      invalidateAnswers();
      indexingStatus("Indexing complete. The new library is ready.", "complete");
    }
  } catch (error) {
    indexingStatus("", "failed");
    showLibraryError(error.message || "Upload failed. Please try again.");
    // A lost response or a conflict may still leave a job running on the server.
    if (!error.status || error.status === 409) {
      try { await refreshLibrary(); } catch { /* Keep the current library available. */ }
    }
  } finally {
    $("file-input").value = "";
    state.uploading = false;
    updateControls();
  }
}

$("ask-form").addEventListener("submit", askQuestion);
$("access-form").addEventListener("submit", changeRole);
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
$("editor-key").addEventListener("input", updateControls);
$("dropzone").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => uploadFiles(event.target.files));
let dragDepth = 0;
const drop = $("dropzone");
drop.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth++;
  if (!drop.disabled) drop.classList.add("dragging");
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

updateControls();
refreshLibrary().catch(() => {
  state.revision = null;
  connection("offline", "Unavailable");
  $("library-mode").textContent = "Unavailable";
  $("document-list").replaceChildren(element("li", "empty-library", "Library could not be loaded."));
  showLibraryError("Could not connect to the library. Reload the page to retry.");
}).finally(updateControls);
