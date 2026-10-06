"use strict";

// ---------- helpers ----------
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v);
  }
  for (const c of children.flat()) node.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return node;
}

async function api(path, options = {}) {
  const opts = { ...options, headers: { "Content-Type": "application/json" } };
  if (opts.body && typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let msg = data.detail ?? res.statusText;
    if (Array.isArray(msg)) msg = msg.map(d => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ");
    throw new Error(msg);
  }
  return data;
}

const fmtNum = n => n == null ? "–" : n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n);
const fmtLoss = l => l == null ? "–" : l.toFixed(3);
const ACTIVE = new Set(["queued", "collecting", "training"]);

// ---------- tabs ----------
function showTab(name) {
  $$(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach(t => t.classList.toggle("active", t.id === `tab-${name}`));
  try { localStorage.setItem("myllm-tab", name); } catch {}
  if (name === "jobs") refreshJobs();
  if (name === "models") refreshModels();
  if (name === "chat") refreshModels().then(() => $("#chat-text").focus());
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ---------- train form ----------
const form = $("#train-form");
let source = "file";

function setSource(kind) {
  source = kind;
  $$("#source-picker button").forEach(b => b.classList.toggle("active", b.dataset.source === kind));
  $$(".source-fields").forEach(f => { f.hidden = f.dataset.source !== kind; });
  $("#submit-btn").textContent = kind === "file" ? "Train" : "Learn";
  $("#form-status").textContent = "";
}
$$("#source-picker button").forEach(b => b.addEventListener("click", () => setSource(b.dataset.source)));

form.base_model.addEventListener("change", () => {
  const cont = !!form.base_model.value;
  $("#new-model-fields").hidden = cont;
  $("#continue-hint").hidden = !cont;
  if (cont) form.model_name.value = form.base_model.value;
});

async function loadConfig() {
  const cfg = await api("/api/config");
  $("#datasets-dir").textContent = cfg.datasets_dir;
  form.bootstrap_servers.value = cfg.kafka_bootstrap;
  form.topics.value = cfg.kafka_topic;
  form.db_url.value = cfg.database_url;
  const files = await api("/api/files");
  $("#file-list").replaceChildren(...files.map(f => el("option", { value: f.path }, `${fmtNum(f.bytes)}B`)));
  if (files.length && !form.path.value) form.path.value = files[0].path;
}

const splitNames = text => text.split(",").map(t => t.trim()).filter(Boolean);

$("#load-tables").addEventListener("click", async () => {
  const status = $("#form-status");
  status.className = "status-text";
  status.textContent = "Loading tables…";
  try {
    const tables = await api("/api/db/tables", { method: "POST", body: { db_url: form.db_url.value } });
    renderTableChips(tables);
    status.textContent = `${Object.keys(tables).length} table(s) found`;
  } catch (e) {
    status.className = "status-text error";
    status.textContent = e.message;
  }
});

// Clicking a chip adds/removes that table in the comma-separated "Tables" field.
function renderTableChips(tables) {
  const box = $("#table-chips");
  const chosen = new Set(splitNames(form.tables.value));
  const names = Object.keys(tables);
  box.hidden = false;
  box.replaceChildren(
    el("span", { class: "muted" }, names.length ? "Click to add or remove (none selected = all tables):" : "No tables found."),
    ...names.map(t => el("button", {
      type: "button", class: `chip${chosen.has(t) ? " on" : ""}`, title: tables[t].join(", "),
      onclick: () => {
        const cur = splitNames(form.tables.value);
        form.tables.value = (cur.includes(t) ? cur.filter(x => x !== t) : [...cur, t]).join(", ");
        renderTableChips(tables);
      },
    }, t, el("small", {}, `${tables[t].length} cols`))));
}

function buildSource() {
  const v = name => form[name].value.trim();
  switch (source) {
    case "file": return { type: "file", path: v("path") };
    case "url": return { type: "url", url: v("url") };
    case "kafka": return {
      type: "kafka", bootstrap_servers: v("bootstrap_servers"), topics: splitNames(v("topics")),
      json_field: v("json_field") || null, max_messages: +v("max_messages"), timeout_s: +v("timeout_s"),
    };
    case "db": return {
      type: "db", db_url: v("db_url"), tables: splitNames(v("tables")), max_rows: +v("max_rows"),
    };
  }
}

form.addEventListener("submit", async ev => {
  ev.preventDefault();
  const status = $("#form-status");
  const btn = $("#submit-btn");
  status.className = "status-text";
  status.textContent = "Submitting…";
  btn.disabled = true;
  try {
    const job = await api("/api/train", {
      method: "POST",
      body: {
        source: buildSource(),
        model_name: form.model_name.value.trim(),
        base_model: form.base_model.value || null,
        preset: form.preset.value,
        max_steps: +form.max_steps.value,
        vocab_size: +form.vocab_size.value,
      },
    });
    status.textContent = `Job #${job.id} queued`;
    liveJobId = job.id;
    pollLive();
  } catch (e) {
    status.className = "status-text error";
    status.textContent = e.message;
  } finally {
    btn.disabled = false;
  }
});

// ---------- live job panel ----------
let liveJobId = null;

function lossChart(losses) {
  const W = 600, H = 180, P = { l: 36, r: 8, t: 8, b: 20 };
  if (losses.length < 2) return el("div", { class: "muted" }, "Loss chart appears after the second evaluation.");
  const maxStep = losses.at(-1).step || 1;
  const vals = losses.flatMap(l => [l.train, l.val]);
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  const x = s => P.l + (s / maxStep) * (W - P.l - P.r);
  const y = v => P.t + (1 - (v - lo) / span) * (H - P.t - P.b);
  const path = key => losses.map((l, i) => `${i ? "L" : "M"}${x(l.step).toFixed(1)},${y(l[key]).toFixed(1)}`).join("");
  const svg = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Training and validation loss">
      <line class="axis" x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}"/>
      <line class="axis" x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${H - P.b}"/>
      <text x="${P.l - 4}" y="${P.t + 8}" text-anchor="end">${hi.toFixed(2)}</text>
      <text x="${P.l - 4}" y="${H - P.b}" text-anchor="end">${lo.toFixed(2)}</text>
      <text x="${W - P.r}" y="${H - 4}" text-anchor="end">step ${maxStep}</text>
      <path class="train" d="${path("train")}" fill="none" stroke-width="2" vector-effect="non-scaling-stroke"/>
      <path class="val" d="${path("val")}" fill="none" stroke-width="2" vector-effect="non-scaling-stroke"/>
    </svg>`;
  const wrap = el("div");
  wrap.innerHTML = svg;  // built only from numbers above
  wrap.append(el("div", { class: "legend" },
    el("span", {}, el("i", { style: "background:var(--series-train)" }), "train loss"),
    el("span", {}, el("i", { style: "background:var(--series-val)" }), "validation loss")));
  return wrap;
}

function renderLive(job) {
  $("#live-empty").hidden = true;
  $("#live-body").hidden = false;
  $("#live-title").textContent = `#${job.id} · ${job.model_name}`;
  $("#live-source").textContent = job.source;
  const badge = $("#live-status");
  badge.textContent = job.status;
  badge.className = `badge ${job.status}`;
  const last = job.losses.at(-1);
  const pct = job.status === "done" ? 100 : last ? Math.round(100 * last.step / job.max_steps) : 0;
  $("#live-progress").style.width = `${pct}%`;
  const best = job.losses.length ? Math.min(...job.losses.map(l => l.val)) : null;
  $("#live-stats").replaceChildren(
    el("div", {}, el("b", {}, last ? `${last.step} / ${job.max_steps}` : "–"), "steps"),
    el("div", {}, el("b", {}, fmtLoss(last?.train)), "train loss"),
    el("div", {}, el("b", {}, fmtLoss(last?.val)), "val loss"),
    el("div", {}, el("b", {}, fmtLoss(best)), "best val"),
  );
  $("#live-chart").replaceChildren(lossChart(job.losses));
  const log = $("#live-log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = job.logs.join("\n") + (job.error ? `\nERROR: ${job.error}` : "");
  if (atBottom) log.scrollTop = log.scrollHeight;
  $("#live-cancel").hidden = !ACTIVE.has(job.status);
}

$("#live-cancel").addEventListener("click", async () => {
  if (liveJobId != null) await api(`/api/jobs/${liveJobId}/cancel`, { method: "POST" }).catch(() => {});
  pollLive();
});

let pollTimer = null;
async function pollLive() {
  clearTimeout(pollTimer);
  if (liveJobId == null) return;
  try {
    const job = await api(`/api/jobs/${liveJobId}`);
    renderLive(job);
    if (ACTIVE.has(job.status)) pollTimer = setTimeout(pollLive, 1500);
    else refreshModels();
  } catch {
    pollTimer = setTimeout(pollLive, 3000);
  }
  if ($("#tab-jobs").classList.contains("active")) refreshJobs();
}

// ---------- jobs tab ----------
async function refreshJobs() {
  const list = await api("/api/jobs").catch(() => []);
  $("#jobs-empty").hidden = list.length > 0;
  $("#jobs-body").replaceChildren(...list.map(j => {
    const pct = j.status === "done" ? 100 : j.last_loss ? Math.round(100 * j.last_loss.step / j.max_steps) : 0;
    return el("tr", {},
      el("td", { class: "num" }, String(j.id)),
      el("td", {}, j.model_name),
      el("td", { class: "wrap" }, j.source),
      el("td", {}, el("span", { class: `badge ${j.status}` }, j.status), j.error ? el("div", { class: "muted" }, j.error) : ""),
      el("td", { class: "num" }, `${pct}%`),
      el("td", { class: "num" }, fmtLoss(j.last_loss?.val)),
      el("td", {},
        el("button", { class: "secondary small", onclick: () => { liveJobId = j.id; showTab("train"); pollLive(); } }, "View"),
        " ",
        ACTIVE.has(j.status) ? el("button", { class: "danger small", onclick: async () => {
          await api(`/api/jobs/${j.id}/cancel`, { method: "POST" }).catch(() => {}); refreshJobs();
        } }, "Stop") : ""));
  }));
}

// ---------- models tab ----------
let models = [];
async function refreshModels() {
  models = await api("/api/models").catch(() => []);
  $("#models-empty").hidden = models.length > 0;
  $("#models-body").replaceChildren(...models.map(m => el("tr", {},
    el("td", {}, el("b", {}, m.name), m.training ? el("span", { class: "badge training" }, " training") : ""),
    el("td", { class: "wrap" }, m.source ?? "–", m.base_model ? el("div", { class: "muted" }, `continued from ${m.base_model}`) : ""),
    el("td", { class: "num" }, fmtNum(m.parameters)),
    el("td", { class: "num" }, fmtNum(m.tokens)),
    el("td", { class: "num" }, fmtLoss(m.best_val_loss)),
    el("td", {}, m.created ?? "–"),
    el("td", {},
      el("button", { class: "secondary small", onclick: () => { $("#chat-model").value = m.name; showTab("chat"); } }, "Chat"),
      " ",
      el("button", { class: "danger small", disabled: m.training, onclick: async () => {
        if (!confirm(`Delete model "${m.name}"?`)) return;
        await api(`/api/models/${encodeURIComponent(m.name)}`, { method: "DELETE" }).catch(e => alert(e.message));
        refreshModels();
      } }, "Delete")))));

  // keep the model pickers in sync
  const keepBase = form.base_model.value;
  form.base_model.replaceChildren(el("option", { value: "" }, "New model"),
    ...models.map(m => el("option", { value: m.name }, `Continue training ${m.name}`)));
  form.base_model.value = models.some(m => m.name === keepBase) ? keepBase : "";
  const chatSel = $("#chat-model");
  const keepChat = chatSel.value;
  chatSel.replaceChildren(...(models.length ? models.map(m => el("option", { value: m.name }, m.name))
                                            : [el("option", { value: "" }, "No models yet")]));
  if (models.some(m => m.name === keepChat)) chatSel.value = keepChat;
  return models;
}

// ---------- chat tab ----------
$("#chat-temp").addEventListener("input", e => { $("#temp-out").textContent = e.target.value; });
$("#chat-clear").addEventListener("click", () => {
  $("#chat-log").replaceChildren(el("div", { class: "empty", id: "chat-empty" }, "Pick a model and type a message. The model continues your text."));
});
$("#chat-text").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); }
});

function addMessage(who, text, cls = "") {
  $("#chat-empty")?.remove();
  const log = $("#chat-log");
  const node = el("div", { class: `msg ${who} ${cls}` }, el("span", { class: "who" }, who === "user" ? "You" : $("#chat-model").value), text);
  log.append(node);
  log.scrollTop = log.scrollHeight;
  return node;
}

$("#chat-form").addEventListener("submit", async ev => {
  ev.preventDefault();
  const text = $("#chat-text").value;
  const model = $("#chat-model").value;
  if (!text.trim()) return;
  if (!model) { addMessage("bot", "Train a model first (Train tab).", "error"); return; }
  addMessage("user", text);
  $("#chat-text").value = "";
  const pending = addMessage("bot", "…");
  $("#chat-send").disabled = true;
  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: { model, message: text, temperature: +$("#chat-temp").value, max_new_tokens: +$("#chat-max").value, top_k: +$("#chat-topk").value },
    });
    pending.lastChild.textContent = res.reply.replace(/^\n+/, "") || "(empty reply)";
  } catch (e) {
    pending.classList.add("error");
    pending.lastChild.textContent = e.message;
  } finally {
    $("#chat-send").disabled = false;
    $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
  }
});

// ---------- start ----------
(async function init() {
  setSource("file");
  await Promise.all([loadConfig().catch(() => {}), refreshModels()]);
  const jobs = await api("/api/jobs").catch(() => []);
  if (jobs.length) { liveJobId = jobs[0].id; pollLive(); }
  let tab = "train";
  try { tab = localStorage.getItem("myllm-tab") || "train"; } catch {}
  showTab(tab);
})();
