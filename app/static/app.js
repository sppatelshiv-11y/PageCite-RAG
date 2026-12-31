"use strict";
const $ = (id) => document.getElementById(id);
let token = null; // memory-only; reload requires sign-in
let registerMode = false;
const showStatus = (id, text, error = false) => {
  $(id).textContent = text;
  $(id).classList.toggle("error", error);
};
function logout(message = "") {
  token = null;
  $("workspace").hidden = true; $("auth-view").hidden = false; $("logout").hidden = true;
  $("documents").replaceChildren();
  $("doc-select").replaceChildren(new Option("All ready PDFs", ""));
  $("answer-panel").hidden = true;
  $("question").value = ""; $("account").textContent = ""; $("answer-text").textContent = "";
  $("citations").replaceChildren(); $("pdf-file").value = ""; $("file-name").textContent = "Select a text-based PDF";
  showStatus("upload-status", ""); showStatus("ask-status", ""); showStatus("auth-status", message);
}
async function api(path, opts = {}) {
  const headers = new Headers(opts.headers || {});
  if (token) headers.set("Authorization", "Bearer " + token);
  if (opts.body && !(opts.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...opts, headers });
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && token) logout("Session expired. Please sign in again.");
    const error = typeof data.detail === "string" ? data.detail :
      Array.isArray(data.detail) ? data.detail.map(x => x.msg).join("; ") : "Request failed (" + response.status + ")";
    throw new Error(error);
  }
  return data;
}
function busy(id, state, label) { $(id).disabled = state; $(id).textContent = label; }
$("auth-toggle").addEventListener("click", () => {
  registerMode = !registerMode;
  $("auth-heading").textContent = registerMode ? "Create an account" : "Welcome back";
  $("auth-subheading").textContent = registerMode ? "Start your private document workspace." : "Sign in to your private document workspace.";
  $("auth-submit").textContent = registerMode ? "Register" : "Sign in";
  $("auth-toggle").textContent = registerMode ? "Already have an account? Sign in" : "Create an account";
  $("password").autocomplete = registerMode ? "new-password" : "current-password";
  $("password").minLength = registerMode ? 8 : 1;
  showStatus("auth-status", "");
});
$("auth-form").addEventListener("submit", async event => {
  event.preventDefault();
  busy("auth-submit", true, "Please wait…"); showStatus("auth-status", "");
  const body = JSON.stringify({ email: $("email").value, password: $("password").value });
  try {
    const data = await api(registerMode ? "/auth/register" : "/auth/login", { method: "POST", body });
    token = data.access_token;
    const user = await api("/auth/me");
    $("account").textContent = user.email;
    $("auth-view").hidden = true; $("workspace").hidden = false; $("logout").hidden = false;
    $("password").value = "";
    await refreshDocs();
  } catch (error) { showStatus("auth-status", error.message, true); }
  finally { busy("auth-submit", false, registerMode ? "Register" : "Sign in"); }
});
$("logout").addEventListener("click", () => logout());
$("pdf-file").addEventListener("change", () => {
  $("file-name").textContent = $("pdf-file").files[0]?.name || "Select a text-based PDF";
});
async function refreshDocs() {
  if (!token) return;
  const docs = await api("/documents");
  const selected = $("doc-select").value;
  $("doc-select").replaceChildren(new Option("All ready PDFs", ""));
  $("documents").replaceChildren();
  if (!docs.length) {
    const empty = document.createElement("p"); empty.textContent = "No documents yet."; $("documents").append(empty);
  }
  for (const doc of docs) {
    if (doc.status === "ready") $("doc-select").append(new Option(doc.filename, doc.doc_id));
    const row = document.createElement("div"); row.className = "doc";
    const details = document.createElement("div");
    const name = document.createElement("div"); name.className = "doc-name"; name.textContent = doc.filename;
    const meta = document.createElement("p"); meta.className = "doc-meta";
    meta.textContent = doc.status === "ready" ? doc.total_pages + " pages · " + doc.chunk_count + " chunks" : doc.status + (doc.error ? " · " + doc.error : "");
    details.append(name, meta);
    const del = document.createElement("button"); del.className = "danger"; del.textContent = "Delete";
    del.disabled = doc.status === "processing";
    del.addEventListener("click", async () => {
      if (!window.confirm("Delete " + doc.filename + " and its indexed evidence?")) return;
      try { await api("/documents/" + doc.doc_id, { method: "DELETE" }); await refreshDocs(); }
      catch (error) { showStatus("upload-status", error.message, true); }
    });
    row.append(details, del); $("documents").append(row);
  }
  if ([...$("doc-select").options].some(o => o.value === selected)) $("doc-select").value = selected;
}
$("refresh").addEventListener("click", () => refreshDocs().catch(e => showStatus("upload-status", e.message, true)));
$("upload-form").addEventListener("submit", async event => {
  event.preventDefault(); const file = $("pdf-file").files[0]; if (!file) return;
  const form = new FormData(); form.append("file", file);
  busy("upload-button", true, "Indexing…"); showStatus("upload-status", "Extracting pages and building embeddings. First upload may take longer.");
  try {
    const doc = await api("/documents/upload", { method: "POST", body: form });
    showStatus("upload-status", doc.total_pages + " pages indexed successfully.");
    $("pdf-file").value = ""; $("file-name").textContent = "Select a text-based PDF";
    await refreshDocs(); $("doc-select").value = doc.doc_id;
  } catch (error) {
    showStatus("upload-status", error.message, true);
    await refreshDocs().catch(() => {});
  } finally { busy("upload-button", false, "Upload & index"); }
});
let nextAskMode = "auto";
$("overview-button").addEventListener("click", () => {
  nextAskMode = "overview";
  $("question").value = "What is this PDF about?";
  $("ask-form").requestSubmit();
  // A browser validation failure must not leave the next manual question in overview mode.
  nextAskMode = "auto";
});
$("ask-form").addEventListener("submit", async event => {
  event.preventDefault();
  const mode = nextAskMode;
  nextAskMode = "auto";
  busy("ask-button", true, mode === "overview" ? "Reading pages…" : "Searching…");
  $("overview-button").disabled = true;
  showStatus("ask-status", "Checking document evidence. The first translated answer can take longer.");
  $("answer-panel").hidden = true;
  const payload = {question: $("question").value, top_k: Number($("top-k").value), mode};
  if ($("doc-select").value) payload.doc_id = $("doc-select").value;
  try {
    const result = await api("/chat/ask", {method: "POST", body: JSON.stringify(payload)});
    $("answer-text").textContent = result.answer; $("answer-text").lang = result.language;
    $("answer-heading").textContent = result.answer_mode === "overview" ? "Document overview" : "Answer";
    $("evidence-badge").textContent = result.found_evidence ? (result.answer_mode === "overview" ? "Page excerpts" : "Evidence found") : "No evidence";
    $("evidence-badge").classList.toggle("no", !result.found_evidence);
    $("citations").replaceChildren();
    $("citations-heading").hidden = result.citations.length === 0;
    for (const cit of result.citations) {
      const box = document.createElement("div"); box.className = "citation";
      const title = document.createElement("div"); title.className = "citation-title"; title.textContent = cit.filename + " · Page " + cit.page_number;
      const meta = document.createElement("div"); meta.className = "citation-meta"; meta.textContent = typeof cit.score === "number" ? "Cosine similarity " + cit.score.toFixed(3) : "Sampled page excerpt";
      const snippet = document.createElement("p"); snippet.textContent = cit.snippet;
      box.append(title, meta, snippet); $("citations").append(box);
    }
    $("answer-panel").hidden = false;
    showStatus("ask-status", result.found_evidence ? "" :
      "Try a question about a specific topic in the PDF, or click Document overview.");
  } catch (error) { showStatus("ask-status", error.message, true); }
  finally { busy("ask-button", false, "Find answer"); $("overview-button").disabled = false; }
});
