// One function per page. Each gets the <main> with its template already cloned in.
// Model output always goes in as text (el(), textContent), never as HTML.
import { api, checkServer, clearError, el, forgetKey, getKey, live, parseCsv, plot, setKey, showError, table, wireBatch } from "./app.js";

const $ = (root, sel) => root.querySelector(sel);
const pct = (p) => `${(p * 100).toFixed(1)}%`;

// <output name="x"> beside every <input name="x">, kept in step
function outputs(root, fmt = {}) {
  const sync = () => {
    for (const o of root.querySelectorAll("output[name]")) {
      const input = root.querySelector(`input[name="${o.getAttribute("name")}"]`);
      o.textContent = (fmt[o.getAttribute("name")] ?? String)(Number(input.value));
    }
  };
  root.addEventListener("input", sync);
  sync();
  return sync;
}

// a bar row: label, track with fill, value
function bar(label, fraction, value) {
  return [el("span", {}, label), el("span", { class: "track" }, el("span", { class: "fill", style: { width: `${Math.max(0, Math.min(1, fraction)) * 100}%` } })), el("span", { class: "val" }, value)];
}

// ---------- Connect ----------

export function connect(root) {
  const form = $(root, "#key-form");
  const box = $(root, ".error");
  const facts = $(root, "#facts");

  const show = (v) => {
    facts.hidden = false;
    $(root, "#facts-list").replaceChildren(
      el("dt", {}, "Commit"), el("dd", {}, v.git_sha),
      ...Object.entries(v.models).flatMap(([file, hash]) => [el("dt", {}, file), el("dd", {}, hash)]));
  };

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError(box);
    setKey(form.key.value.trim());
    const v = await checkServer();
    if (v) {
      form.reset();
      show(v);
    } else {
      showError(box, { message: document.getElementById("status").dataset.state === "bad" && getKey()
        ? "The server refused this key, or can't be reached. Check the key the server was started with (API_KEY or API_KEYS)."
        : "Can't reach the server." });
      forgetKey();
    }
  });

  $(root, "#forget").addEventListener("click", () => {
    forgetKey();
    facts.hidden = true;
    checkServer();
  });

  if (getKey()) checkServer().then((v) => v && show(v));
}

// ---------- Digits ----------

// the handwritten 3 from theories/api.md
const SAMPLE = [0,0,7,15,13,1,0,0, 0,8,13,6,15,4,0,0, 0,2,1,13,13,0,0,0, 0,0,2,15,11,1,0,0, 0,0,0,1,12,12,1,0, 0,0,0,0,1,10,8,0, 0,0,8,4,5,14,9,0, 0,0,7,13,13,9,0,0];

export function digits(root) {
  const pad = $(root, "#pad");
  const box = root.querySelector(":scope > .error");
  const v = new Array(64).fill(0);

  const cells = v.map((_, i) => el("button", { type: "button", tabindex: i === 0 ? 0 : -1, "aria-label": `row ${(i >> 3) + 1}, column ${(i & 7) + 1}` }));
  pad.append(...cells);
  const bars = Array.from({ length: 10 }, () => el("li"));
  $(root, "#bars").append(...bars);

  const draw = () => cells.forEach((c, i) => {
    c.style.setProperty("--v", v[i]);
    c.setAttribute("aria-pressed", v[i] > 0 ? "true" : "false");
  });

  const render = (r) => {
    $(root, "#digit").textContent = r ? r.digit : "–";
    $(root, "#conf").replaceChildren(!r ? "Draw a digit to see what the model thinks it is."
      : r.unsure ? el("span", {}, el("span", { class: "unsure" }, "Unsure. "), `Only ${pct(r.probability)} for this digit: don't trust it.`)
      : `${pct(r.probability)} sure`);
    bars.forEach((li, d) => {
      const p = r ? r.probabilities[d] : 0;
      li.className = r && d === r.digit ? "top" : "";
      li.replaceChildren(...bar(String(d), p, r ? p.toFixed(3) : ""));
    });
  };

  const go = live(async (signal) => {
    clearError(box);
    if (v.every((x) => x === 0)) return render(null);
    try { render(await api("/classify", { pixels: v }, { signal })); } catch (e) { if (e.name === "AbortError") throw e; showError(box, e); }
  }, 80);

  // a stroke: full ink in the cell, some in its neighbours, like the soft edges of the training scans
  const ink = (i, erase) => {
    if (erase) { v[i] = 0; return; }
    v[i] = 16;
    const r = i >> 3, c = i & 7;
    for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const rr = r + dr, cc = c + dc;
      if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) v[rr * 8 + cc] = Math.max(v[rr * 8 + cc], 6);
    }
  };

  let painting = false, erasing = false, last = -1;
  const at = (e) => {
    const b = pad.getBoundingClientRect();
    const c = Math.min(7, Math.max(0, Math.floor(((e.clientX - b.left) / b.width) * 8)));
    const r = Math.min(7, Math.max(0, Math.floor(((e.clientY - b.top) / b.height) * 8)));
    return r * 8 + c;
  };
  const stroke = (e) => {
    if (!painting) return;
    const i = at(e);
    if (i === last) return;
    last = i;
    ink(i, erasing);
    draw();
    go();
  };
  pad.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    pad.setPointerCapture(e.pointerId);
    painting = true;
    erasing = e.altKey || e.button === 2;
    last = -1;
    stroke(e);
  });
  pad.addEventListener("pointermove", stroke);
  pad.addEventListener("pointerup", () => (painting = false));
  pad.addEventListener("pointercancel", () => (painting = false));
  pad.addEventListener("contextmenu", (e) => e.preventDefault());

  // keyboard: roving tabindex, arrows move, Space or Enter toggles one cell
  pad.addEventListener("keydown", (e) => {
    const i = cells.indexOf(document.activeElement);
    if (i < 0) return;
    const move = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 8, ArrowUp: -8 }[e.key];
    if (move !== undefined) {
      e.preventDefault();
      const j = i + move;
      if (j < 0 || j > 63 || (Math.abs(move) === 1 && (j >> 3) !== (i >> 3))) return;
      cells[i].tabIndex = -1;
      cells[j].tabIndex = 0;
      cells[j].focus();
    } else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      v[i] = v[i] > 0 ? 0 : 16;
      draw();
      go();
    }
  });

  $(root, "#clear").addEventListener("click", () => { v.fill(0); draw(); go(); });
  $(root, "#sample").addEventListener("click", () => { SAMPLE.forEach((x, i) => (v[i] = x)); draw(); go(); });

  draw();
  render(null);

  wireBatch($(root, "#batch-digits"), {
    name: "digits_results.csv",
    parse: (text) => {
      const t = text.trim();
      let images;
      if (t.startsWith("{") || t.startsWith("[")) {
        const j = JSON.parse(t);
        images = Array.isArray(j) ? j : j.images;
      } else {
        images = parseCsv(t).map((r) => r.map(Number)).filter((r, n) => n > 0 || r.every(Number.isFinite));  // skip a header row
      }
      if (!Array.isArray(images) || !images.length) throw new Error("No images found in the file.");
      if (images.length > 1000) throw new Error(`The file has ${images.length.toLocaleString()} images. Up to 1,000 per run: split it.`);
      images.forEach((img, n) => {
        if (!Array.isArray(img) || img.length !== 64 || !img.every((x) => typeof x === "number" && x >= 0 && x <= 16)) {
          throw new Error(`Row ${n + 1} needs exactly 64 numbers from 0 to 16.`);
        }
      });
      return images;
    },
    run: async (images) => {
      const { results } = await api("/classify/batch", { images });
      return {
        headers: ["row", "digit", "probability", "unsure"],
        rows: results.map((r, n) => [n + 1, r.digit, r.probability.toFixed(4), r.unsure ? "yes" : "no"]),
        bad: (row, i) => i === 3 && row[3] === "yes",
      };
    },
  });
}

// ---------- Delivery ----------

const clock = (h) => `${Math.floor(h)}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const HOURS = Array.from({ length: 96 }, (_, i) => i / 4);  // every 15 minutes

export function delivery(root) {
  const box = root.querySelector(":scope > .error");
  const val = (n) => Number($(root, `input[name="${n}"]`).value);
  outputs(root, { distance_km: (x) => x.toFixed(1), traffic: (x) => `${x.toFixed(2)} ${x < 0.2 ? "(empty roads)" : x > 0.8 ? "(jammed)" : ""}`, hour: clock });

  let curve = null, curveFor = "", now = null;
  const drawChart = () => plot($(root, "#curve"), {
    line: curve ? HOURS.map((h, i) => [h, curve[i]]) : [],
    marker: now,
    x: [0, 24], y: [0, 120],  // fixed axis: a longer trip visibly lifts the curve
    xTicks: [0, 6, 12, 18, 24], xFmt: (h) => `${h}:00`, yFmt: (m) => `${m}`,
  });

  const go = live(async (signal) => {
    clearError(box);
    const trip = { distance_km: val("distance_km"), traffic: val("traffic"), hour: val("hour") };
    try {
      const key = `${trip.distance_km}|${trip.traffic}`;
      const [single, batch] = await Promise.all([
        api("/delivery", trip, { signal }),
        key === curveFor ? null : api("/delivery/batch", { deliveries: HOURS.map((hour) => ({ ...trip, hour })) }, { signal }),
      ]);
      if (batch) { curve = batch.minutes; curveFor = key; }
      now = [trip.hour, single.minutes];
      $(root, "#minutes").textContent = single.minutes.toFixed(1);
      drawChart();
    } catch (e) {
      if (e.name === "AbortError") throw e;
      showError(box, e, root);
    }
  });
  root.addEventListener("input", (e) => { if (e.target.type === "range") go(); });
  go();

  wireBatch($(root, "#batch-delivery"), {
    name: "delivery_results.csv",
    parse: (text) => {
      const [head, ...rows] = parseCsv(text);
      const cols = ["distance_km", "traffic", "hour"].map((c) => head?.indexOf(c));
      if (!head || cols.some((c) => c < 0)) throw new Error("The first row must name the columns: distance_km,traffic,hour.");
      if (!rows.length) throw new Error("No trips found under the header row.");
      if (rows.length > 1000) throw new Error(`The file has ${rows.length.toLocaleString()} trips. Up to 1,000 per run: split it.`);
      return rows.map((r, n) => {
        const [distance_km, traffic, hour] = cols.map((c) => Number(r[c]));
        if (![distance_km, traffic, hour].every((x) => r.length && Number.isFinite(x))) throw new Error(`Row ${n + 2} has a value that isn't a number.`);
        return { distance_km, traffic, hour };
      });
    },
    run: async (deliveries) => {
      const { minutes } = await api("/delivery/batch", { deliveries });
      return {
        headers: ["distance_km", "traffic", "hour", "minutes"],
        rows: deliveries.map((d, i) => [d.distance_km, d.traffic, d.hour, minutes[i]]),
      };
    },
  });
}

// ---------- Anomalies ----------

function gauss() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

function sampleSeries() {
  const xs = Array.from({ length: 400 }, (_, i) => +(100 + 8 * Math.sin(i / 20) + 2.5 * gauss()).toFixed(1));
  xs[120] += 30; xs[261] -= 28; xs[330] += 22;  // two spikes and a drop
  return xs;
}

export function anomaly(root) {
  const box = root.querySelector(":scope > .error");
  const area = $(root, 'textarea[name="values"]');
  const win = $(root, 'input[name="window"]');
  const sync = outputs(root, { k: (x) => x.toFixed(1) });

  const parse = () => {
    const tokens = area.value.split(/[\s,;]+/).filter(Boolean);
    const xs = tokens.map(Number);
    const bad = xs.findIndex((x) => !Number.isFinite(x));
    if (bad >= 0) throw new Error(`Value ${bad + 1} isn't a number.`);
    return xs;
  };

  const go = live(async (signal) => {
    clearError(box, root);
    let values;
    try { values = parse(); } catch (e) { return showError(box, e); }
    if (values.length < 3) {
      $(root, "#summary").textContent = "Paste at least 3 values, or make sample data.";
      $(root, "#chart").replaceChildren();
      $(root, "#table").replaceChildren();
      return;
    }
    // the window has to be smaller than the series: cap the slider to fit
    win.max = Math.min(500, values.length - 1);
    if (Number(win.value) > Number(win.max)) win.value = win.max;
    sync();
    let r;
    try {
      r = await api("/anomaly", { values, window: Number(win.value), k: Number($(root, 'input[name="k"]').value) }, { signal });
    } catch (e) {
      if (e.name === "AbortError") throw e;
      return showError(box, e, root);
    }
    // ponytail: stride-sample the line past 2,000 points; flagged points are always drawn. Min/max per bucket if spikes hide
    const step = Math.ceil(values.length / 2000);
    const line = [];
    for (let i = 0; i < values.length; i += step) line.push([i, values[i]]);
    const lo = Math.min(...line.map((p) => p[1]), ...r.anomalies.map((a) => a.value));
    const hi = Math.max(...line.map((p) => p[1]), ...r.anomalies.map((a) => a.value));
    const padY = (hi - lo) * 0.08 || 1;
    plot($(root, "#chart"), { line, quiet: true, dots: r.anomalies.map((a) => [a.index, a.value]), x: [0, values.length - 1], y: [lo - padY, hi + padY] });
    $(root, "#summary").textContent = r.count
      ? `${r.count.toLocaleString()} of ${values.length.toLocaleString()} points flagged. The first ${win.value} have no history and are never flagged.`
      : `No points flagged out of ${values.length.toLocaleString()}. Lower k to flag more.`;
    const t = $(root, "#table");
    t.replaceChildren();
    if (r.count) {
      t.append(el("h2", {}, "Flagged points"), table(["index", "value"], r.anomalies.map((a) => [a.index, a.value]), { limit: 200, bad: (_, i) => i === 1 }));
    }
  }, 250);

  root.addEventListener("input", (e) => { if (e.target.type === "range" || e.target === area) go(); });
  $(root, "#make").addEventListener("click", () => { area.value = sampleSeries().join(", "); go(); });
  $(root, "#file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const col = Math.max(1, Number($(root, "#column").value) || 1) - 1;
    const xs = parseCsv(await f.text()).map((r) => Number(r[col])).filter(Number.isFinite);  // drops a header row and blanks
    if (!xs.length) return showError(box, { message: `Column ${col + 1} of that file has no numbers.` });
    area.value = xs.join(", ");
    e.target.value = "";
    go();
  });

  area.value = sampleSeries().join(", ");
  go();
}

// ---------- Glossary search ----------

// enough markdown for glossary entries: paragraphs, "- " lists, **bold**, `code`. Built as nodes, not HTML
function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((part) =>
    part.startsWith("**") && part.endsWith("**") ? el("strong", {}, part.slice(2, -2))
      : part.startsWith("`") && part.endsWith("`") ? el("code", {}, part.slice(1, -1))
      : part);
}

function markdown(text) {
  const out = [];
  let list = null;
  for (const line of text.split("\n")) {
    const l = line.trim();
    if (!l) { list = null; continue; }
    if (/^[-*] /.test(l)) {
      if (!list) out.push((list = el("ul")));
      list.append(el("li", {}, inline(l.slice(2))));
    } else {
      list = null;
      out.push(el("p", {}, inline(l)));
    }
  }
  return out;
}

export function search(root) {
  const form = $(root, "#search-form");
  const box = $(root, ".error");
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError(box, root);
    const btn = form.querySelector("button");
    btn.disabled = true;
    try {
      const { results } = await api("/search", { question: form.question.value, k: Number(form.k.value) });
      $(root, "#weak").hidden = !(results[0]?.score < 0.3);
      $(root, "#hits").replaceChildren(...results.map((h) => el("li", {},
        el("div", { class: "head" },
          el("h3", {}, h.term),
          el("span", { class: "score", title: "Cosine: ranks entries for this question only" },
            el("span", { class: "track" }, el("span", { class: "fill", style: { width: `${Math.max(0, h.score) * 100}%` } })),
            `match ${h.score.toFixed(2)}`)),
        el("p", { class: "section" }, h.section),
        el("div", { class: "reading" }, markdown(h.text)))));
    } catch (err) {
      showError(box, err, root);
    } finally {
      btn.disabled = false;
    }
  });
}

// ---------- Recommendations ----------

export function recommend(root) {
  const form = $(root, "#rec-form");
  const box = $(root, ".error");
  let trail = [];
  let current = null;

  const itemList = (list, items, scale, fmt) => list.replaceChildren(...items.map(({ item, score }) =>
    el("li", {}, el("button", { type: "button", "aria-pressed": item === current ? "true" : "false", onclick: () => similar(item, true) },
      ...bar(`Item ${item}`, score / scale, fmt(score))))));

  const mark = () => root.querySelectorAll(".items button").forEach((b) =>
    b.setAttribute("aria-pressed", b.firstChild.textContent === `Item ${current}` ? "true" : "false"));

  const drawTrail = () => $(root, "#trail").replaceChildren(...trail.map((item, i) =>
    el("button", { type: "button", class: "quiet", "aria-current": i === trail.length - 1 ? "true" : null, onclick: () => { trail = trail.slice(0, i + 1); similar(item, false); } }, `Item ${item}`)));

  async function similar(item, push) {
    clearError(box, root);
    try {
      const r = await api("/recommend/similar", { item, n: 10 });
      current = item;
      if (push && trail.at(-1) !== item) trail.push(item);
      drawTrail();
      $(root, "#sim-note").textContent = `People who liked item ${item} also liked these. Score is how alike, up to 1. Pick one to keep going.`;
      itemList($(root, "#sim-items"), r.items, 1, (s) => s.toFixed(3));
      mark();
    } catch (e) {
      showError(box, e, root);
    }
  }

  async function picks(user) {
    clearError(box, root);
    try {
      const body = { n: Number(form.n.value) };
      if (user !== null) body.user = user;
      const r = await api("/recommend", body);
      $(root, "#rec-title").textContent = r.cold_start ? "Best overall, for a new user" : `Picks for user ${r.user}`;
      $(root, "#rec-note").textContent = r.cold_start
        ? "No ratings to go on, so these are the best-rated items overall, not personal."
        : "Predicted rating, about 1 to 5. Items the user already rated are left out.";
      itemList($(root, "#rec-items"), r.items, 5, (s) => s.toFixed(2));
    } catch (e) {
      showError(box, e, root);
    }
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); picks(Number(form.user.value)); });
  $(root, "#new-user").addEventListener("click", () => picks(null));
  picks(Number(form.user.value));
}

// ---------- Text generator ----------

export function generate(root) {
  const form = $(root, "#gen-form");
  const box = root.querySelector(":scope > .error");
  const again = $(root, "#again");
  outputs(root, { temperature: (x) => x.toFixed(1) });
  let last = null;

  const run = async (body) => {
    clearError(box, root);
    const btn = form.querySelector("button");
    btn.disabled = true;
    try {
      const r = await api("/generate", body);
      last = body;
      again.disabled = false;
      $(root, "#out").replaceChildren(el("span", {}, r.prompt), el("span", { class: "new" }, r.text));
      form.seed.placeholder = `last seed ${body.seed}`;
    } catch (e) {
      showError(box, e, root);
    } finally {
      btn.disabled = false;
    }
  };

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    // always send a seed, a random one when left blank, so "Same seed again" can repeat any run
    const seed = form.seed.value === "" ? Math.floor(Math.random() * 1e6) : Number(form.seed.value);
    run({ prompt: form.prompt.value, length: Number($(form, 'input[name="length"]').value), temperature: Number(form.temperature.value), seed });
  });
  again.addEventListener("click", () => last && run(last));
}
