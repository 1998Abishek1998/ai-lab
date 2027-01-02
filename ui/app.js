// Shell: router, the one fetch wrapper, errors, live updates, charts, CSV.
// Pages live in pages.js. Plan and reasons: contexts/ui_plan.md
import * as pages from "./pages.js";
import { hashFor, parseHash, remember, ticks } from "./logic.js";

// API key or session token from /login: sessionStorage, gone when the tab closes, never in a URL. One at a time.
const KEY = "ai-lab-key";
const SESSION = "ai-lab-session";
export const getKey = () => sessionStorage.getItem(KEY);
const getSession = () => sessionStorage.getItem(SESSION);
export const signedIn = () => Boolean(getKey() || getSession());
export const logOut = () => { sessionStorage.removeItem(KEY); sessionStorage.removeItem(SESSION); };
export const setKey = (k) => { logOut(); sessionStorage.setItem(KEY, k); };
export const setSession = (t) => { logOut(); sessionStorage.setItem(SESSION, t); };

// set when a session token is refused; the Connect page says so once
let ended = false;
export const takeEnded = () => { const e = ended; ended = false; return e; };

// ---------- DOM ----------

// el("p", {class: "note"}, "text", child): text always goes in as a text node, never as HTML
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    // CSP blocks style="" attributes; setting properties through CSSOM is allowed
    else if (k === "style") for (const [prop, val] of Object.entries(v)) node.style.setProperty(prop, val);
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat().filter((c) => c != null && c !== false));
  return node;
}

// ---------- API ----------

export class ApiError extends Error {
  constructor(status, message, { fields = [], requestId = null } = {}) {
    super(message);
    this.status = status;
    this.fields = fields;
    this.requestId = requestId;
  }
}

function requestId() {
  // same charset the server keeps (A-Z a-z 0-9 . _ -), so the id in the log is this one
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The only place that calls fetch. GET when body is undefined, else POST JSON.
export async function api(path, body, { signal, retried = false } = {}) {
  const key = getKey(), session = getSession();
  const rid = requestId();
  const open = path === "/health" || path === "/login";
  if (!key && !session && !open) {
    throw new ApiError(401, "Log in first, on the Connect page.");
  }
  const headers = { "X-Request-ID": rid };
  if (!open && session) headers.Authorization = `Bearer ${session}`;
  else if (!open && key) headers["X-API-Key"] = key;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let r;
  try {
    r = await fetch(path, { method: body === undefined ? "GET" : "POST", headers, body: body === undefined ? undefined : JSON.stringify(body), signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    setStatus("bad", "Server unreachable");
    throw new ApiError(0, "Can't reach the server. Check that it's running and that this page came from it.");
  }
  if (r.ok) return r.json();
  const id = r.headers.get("X-Request-ID") || rid;
  if ((r.status === 429 || r.status === 503) && !retried) {
    await sleep(1000);  // one retry: a burst past nginx's limit usually clears in a second
    return api(path, body, { signal, retried: true });
  }
  const detail = await r.json().then((j) => j.detail, () => null);
  if (r.status === 401 && !open && session) return sessionEnded(id);
  throw toError(r.status, detail, path, id);
}

// a refused token has expired (12 hours) or the password changed: back to Connect to log in again
function sessionEnded(requestId) {
  logOut();
  setStatus("off", "Session ended");
  ended = true;
  if (current !== "connect") location.hash = "#/connect";  // already there: the Connect page shows it itself
  throw new ApiError(401, "Session ended, log in again.", { requestId });
}

function toError(status, detail, path, requestId) {
  const opts = { requestId };
  if (path === "/login" && status === 401) return new ApiError(401, "Wrong password.", opts);
  if (path === "/login" && status === 404) {
    return new ApiError(404, "This server has no password login (UI_PASSWORD_HASH isn't set). Use an API key instead.", opts);
  }
  switch (status) {
    case 401:
      setStatus("bad", "Key refused");
      return new ApiError(401, "The server refused the key. Paste it again on the Connect page.", opts);
    case 404:
      // the server's own 404s (unknown user or item) carry a message; a route it doesn't serve says "Not Found"
      return new ApiError(404, typeof detail === "string" && detail !== "Not Found"
        ? `Not found: ${detail}.`
        : `This server doesn't serve ${path}. Its ROUTES setting leaves it out.`, opts);
    case 413:
      return new ApiError(413, "Too big for one request (over 32 MB). Split it into smaller files.", opts);
    case 422: {
      const fields = Array.isArray(detail) ? detail.map((d) => ({
        name: String(d.loc?.[1] ?? ""),
        where: (d.loc ?? []).slice(1).map((p) => (typeof p === "number" ? `row ${p + 1}` : p)).join(", "),
        msg: d.msg,
      })) : [];
      return new ApiError(422, "The server refused some inputs:", { ...opts, fields });
    }
    case 429:
    case 503:
      return new ApiError(status, "The server is busy. Wait a few seconds and try again.", opts);
    default:
      return new ApiError(status, `The server failed with status ${status}. Quote the request id below when reporting it.`, opts);
  }
}

// ---------- errors on the page ----------

// A 422 message goes under its own field when the page has an input by that name; the rest (rows of a
// batch, the body as a whole) stay listed in the panel.
export function showError(box, err, root) {
  if (!box) return;
  box.hidden = false;
  const left = [];
  for (const f of err.fields ?? []) {
    // input, textarea or select, never the <output> of the same name beside a slider
    const input = f.where === f.name && root?.querySelector(`input[name="${CSS.escape(f.name)}"], textarea[name="${CSS.escape(f.name)}"], select[name="${CSS.escape(f.name)}"]`);
    if (!input) { left.push(f); continue; }
    input.setAttribute("aria-invalid", "true");
    // inside the label, so it is read with the field's name and sits under the input
    (input.closest("label") ?? input.parentElement).append(el("span", { class: "field-error" }, f.msg));
  }
  box.replaceChildren(el("p", {}, err.fields?.length && !left.length ? "The server refused some inputs. See the marked fields." : err.message || String(err)));
  if (left.length) box.append(el("ul", {}, left.map((f) => el("li", {}, `${f.where || "body"}: ${f.msg}`))));
  if (err.requestId) {
    const copy = el("button", { type: "button", class: "quiet", onclick: () => navigator.clipboard?.writeText(err.requestId).then(() => (copy.textContent = "Copied")) }, "Copy");
    box.append(el("p", { class: "rid" }, "Request id ", el("code", {}, err.requestId), copy));
  }
}

export function clearError(box, root) {
  if (box) { box.hidden = true; box.replaceChildren(); }
  root?.querySelectorAll("[aria-invalid]").forEach((n) => n.removeAttribute("aria-invalid"));
  root?.querySelectorAll(".field-error").forEach((n) => n.remove());
}

// ---------- live updates ----------

// Debounce, then abort the request still in flight, so a slow answer never paints over a newer one.
// Also keeps a dragged slider well under nginx's 20 requests/s.
export function live(run, wait = 150) {
  let timer, ctrl;
  return () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      ctrl?.abort();
      ctrl = new AbortController();
      try { await run(ctrl.signal); } catch (e) { if (e.name !== "AbortError") throw e; }
    }, wait);
  };
}

// ---------- status in the sidebar ----------

export function setStatus(state, text) {
  document.getElementById("status").dataset.state = state;
  document.getElementById("status-text").textContent = text;
}

export async function checkServer() {
  try {
    await api("/health");
  } catch {
    return;  // api() already set "Server unreachable"
  }
  if (!signedIn()) return setStatus("off", "Online, not logged in");
  try {
    const v = await api("/version");
    setStatus("on", `Connected, ${v.git_sha.slice(0, 7)}`);
    return v;
  } catch { /* api() set "Key refused" or "Session ended" */ }
}

// ---------- charts (plain SVG) ----------

const NS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

// plot(svg, {line: [[x, y], ...], dots: [[x, y], ...], marker: [x, y], x: [lo, hi], y: [lo, hi], xTicks, xFmt, yFmt})
// Redraw a chart when its width changes (window resize, mobile rotation), with the data it last drew.
const drawn = new WeakMap();  // svg -> {args, width}
const resized = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    if (!target.isConnected) { resized.unobserve(target); continue; }  // page left: let the old chart go
    const last = drawn.get(target);
    if (last && target.clientWidth !== last.width) plot(target, last.args);
  }
});

export function plot(svg, args) {
  const { line = [], dots = [], marker, x, y, xTicks, xFmt = String, yFmt = String, quiet = false } = args;
  const W = svg.clientWidth || 600, H = svg.clientHeight || 260;
  if (!drawn.has(svg)) resized.observe(svg);
  drawn.set(svg, { args, width: svg.clientWidth });
  const L = 44, R = 8, T = 8, B = 24;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const sx = (v) => L + ((v - x[0]) / (x[1] - x[0] || 1)) * (W - L - R);
  const sy = (v) => H - B - ((v - y[0]) / (y[1] - y[0] || 1)) * (H - T - B);
  const parts = [];
  for (const t of ticks(y[0], y[1], 4)) {
    parts.push(s("line", { class: "axis", x1: L, x2: W - R, y1: sy(t), y2: sy(t), "stroke-opacity": 0.6 }));
    const label = s("text", { class: "tick", x: L - 8, y: sy(t) + 4, "text-anchor": "end" });
    label.textContent = yFmt(t);
    parts.push(label);
  }
  for (const t of xTicks ?? ticks(x[0], x[1], 6)) {
    const label = s("text", { class: "tick", x: sx(t), y: H - 6, "text-anchor": "middle" });
    label.textContent = xFmt(t);
    parts.push(label);
  }
  if (line.length) {
    parts.push(s("polyline", { class: `line draw${quiet ? " quiet" : ""}`, points: line.map(([a, b]) => `${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join(" ") }));
  }
  for (const [a, b] of dots) parts.push(s("circle", { class: "flag", cx: sx(a), cy: sy(b), r: 5 }));
  if (marker) {
    parts.push(s("line", { class: "marker", x1: sx(marker[0]), x2: sx(marker[0]), y1: T, y2: H - B }));
    parts.push(s("circle", { class: "marker-dot", cx: sx(marker[0]), cy: sy(marker[1]), r: 6 }));
  }
  svg.replaceChildren(...parts);
}

// ---------- files and tables ----------

export function download(name, rows) {
  const url = URL.createObjectURL(new Blob([rows.map((r) => r.join(",")).join("\n") + "\n"], { type: "text/csv" }));
  el("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function table(headers, rows, { limit = 50, bad } = {}) {
  const shown = rows.slice(0, limit);
  return el("div", { class: "table-wrap" },
    el("table", { class: "table" },
      el("thead", {}, el("tr", {}, headers.map((h) => el("th", { scope: "col" }, h)))),
      el("tbody", {}, shown.map((r) => el("tr", {}, r.map((c, i) => el("td", { class: bad?.(r, i) ? "bad" : null }, String(c))))))),
    rows.length > limit ? el("p", { class: "note" }, `Showing ${limit} of ${rows.length.toLocaleString()} rows. The download has all of them.`) : null);
}

// A batch section: choose file, parse it here, post it, show a table and offer the CSV.
export function wireBatch(section, { parse, run, name }) {
  const file = section.querySelector('input[type="file"]');
  const btn = section.querySelector("[data-run]");
  const box = section.querySelector(".error");
  const out = section.querySelector("[data-out]");
  btn.addEventListener("click", async () => {
    clearError(box);
    out.replaceChildren();
    if (!file.files[0]) return showError(box, { message: "Choose a file first." });
    let input;
    try { input = parse(await file.files[0].text()); } catch (e) { return showError(box, e); }
    btn.disabled = true;
    btn.textContent = "Running…";
    try {
      const { headers, rows, bad } = await run(input);
      out.append(
        el("div", { class: "row" }, el("button", { type: "button", class: "quiet", onclick: () => download(name, [headers, ...rows]) }, `Download ${name}`)),
        table(headers, rows, { bad }));
    } catch (e) {
      showError(box, e);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run file";
    }
  });
}

// ---------- router ----------

const TITLES = { connect: "Connect", digits: "Digits", delivery: "Delivery time", delivery_v2: "Delivery time v2", anomaly: "Anomalies", search: "Glossary search", recommend: "Recommendations", generate: "Text generator" };

let current = null;  // the page on screen

// Shareable links: a page writes its inputs into the hash after a run, so the address bar can be sent.
// replaceState: no history entry per slider move, and no hashchange, so the page isn't rebuilt.
// The summary goes in the page's "Recent runs" list (localStorage), so runs can be compared and reopened.
export function share(name, params, summary) {
  if (name !== current) return;  // a late answer from a page left behind writes nothing
  const hash = hashFor(name, params);
  history.replaceState(null, "", hash);
  clearTimeout(pending);
  // ponytail: saved once the inputs rest 1 s, so a dragged slider keeps its last stop, not every step
  pending = setTimeout(() => {
    saveRuns(remember(runs(), { name, hash, summary, at: Date.now() }));
    if (name === current) drawRuns(name);
  }, 1000);
}

// Saved history in localStorage: questions, prompts, settings and a one-line result. Never the key.
const RUNS = "ai-lab-runs";
let pending;
// storage can hold anything (another version, a hand edit): keep only entries drawRuns can show
const runs = () => {
  try {
    const list = JSON.parse(localStorage.getItem(RUNS));
    return Array.isArray(list) ? list.filter((r) => typeof r?.name === "string" && typeof r.hash === "string" && Number.isFinite(r.at)) : [];
  } catch { return []; }
};
const saveRuns = (list) => { try { localStorage.setItem(RUNS, JSON.stringify(list)); } catch { /* storage off or full: no history */ } };

function drawRuns(name) {
  const main = document.getElementById("main");
  main.querySelector(":scope > .recent")?.remove();
  const mine = runs().filter((r) => r.name === name);
  if (!mine.length) return;
  const when = (t) => new Date(t).toLocaleString([], { dateStyle: "short", timeStyle: "short" });
  main.append(el("section", { class: "recent", "aria-label": "Recent runs" },
    el("div", { class: "head" },
      el("h2", {}, "Recent runs"),
      el("button", { type: "button", class: "quiet", onclick: () => { saveRuns(runs().filter((r) => r.name !== name)); drawRuns(name); } }, "Clear")),
    el("p", { class: "note" }, "Kept in this browser. Open one to run it again."),
    el("ol", {}, mine.map((r) => el("li", {},
      el("a", { href: r.hash, "aria-current": r.hash === location.hash ? "true" : null }, r.summary),
      el("time", { datetime: new Date(r.at).toISOString() }, when(r.at)))))));
}

// Fill the named controls from the link and return its params. Range inputs clamp a value out of range themselves.
// A radio group picks the radio with that value, a checkbox is ticked by "1", "true" or "on", and a select or radio
// value that isn't an option is ignored, so the default stays instead of a blank.
export function fromLink(root, names) {
  const { params } = parseHash(location.hash);
  for (const n of names) {
    if (!params.has(n)) continue;
    const v = params.get(n);
    const input = root.querySelector(`input[name="${n}"], textarea[name="${n}"], select[name="${n}"]`);
    if (!input) continue;
    if (input.type === "radio") {
      const pick = [...root.querySelectorAll(`input[type="radio"][name="${n}"]`)].find((r) => r.value === v);
      if (pick) pick.checked = true;
    } else if (input.type === "checkbox") {
      input.checked = ["1", "true", "on"].includes(v);
    } else if (input.tagName !== "SELECT" || [...input.options].some((o) => o.value === v)) {
      input.value = v;
    }
  }
  return params;
}

function route(focus) {
  const name = parseHash(location.hash).name || (signedIn() ? "digits" : "connect");
  current = name;
  const main = document.getElementById("main");
  const tpl = document.getElementById(`page-${name}`) ?? document.getElementById("page-missing");
  main.replaceChildren(tpl.content.cloneNode(true));
  for (const a of document.querySelectorAll('nav[aria-label="Models"] a')) {
    if (a.getAttribute("href") === `#/${name}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[name] ?? "Not found"}, ai-lab`;
  pages[name]?.(main);
  drawRuns(name);
  if (focus) main.focus();
}

// ---------- colours ----------

// Until one is picked, white or dark follows the system (CSS light-dark()). A pick is kept in localStorage.
// ponytail: set from this deferred module, so a picked theme that differs from the system flashes once on load;
// a tiny blocking script in <head> would fix it if that bites
const THEME = "ai-lab-theme";
const themes = document.getElementById("theme");
const picked = (() => { try { return localStorage.getItem(THEME); } catch { return null; } })();
if (["white", "dark", "teal"].includes(picked)) document.documentElement.dataset.theme = picked;
const system = matchMedia("(prefers-color-scheme: dark)");
const showTheme = () => (themes.elements.theme.value = document.documentElement.dataset.theme ?? (system.matches ? "dark" : "white"));
system.addEventListener("change", showTheme);
themes.addEventListener("change", (e) => {
  document.documentElement.dataset.theme = e.target.value;
  try { localStorage.setItem(THEME, e.target.value); } catch { /* storage off: kept for this visit */ }
});
showTheme();

window.addEventListener("hashchange", () => route(true));
route(false);
checkServer();
