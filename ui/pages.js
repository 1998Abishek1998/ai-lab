// One function per page. Each gets the <main> with its template already cloned in.
// Model output always goes in as text (el(), textContent), never as HTML.
import { api, checkServer, clearError, el, fromLink, live, logOut, plot, setKey, setSession, share, showError, signedIn, table, takeEnded, wireBatch } from "./app.js";
import { MAX_VALUES, decimate, extent, inlineRuns, parseColumn, parseImages, parseOrders, parseTrips, parseValues, photoToPixels, windowCap } from "./logic.js";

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
  const login = $(root, "#login-form");
  const form = $(root, "#key-form");
  const box = $(root, ".error");
  const facts = $(root, "#facts");
  const logout = $(root, "#logout");

  const show = (v) => {
    facts.hidden = false;
    logout.hidden = false;
    $(root, "#facts-list").replaceChildren(
      el("dt", {}, "Commit"), el("dd", {}, v.git_sha),
      ...Object.entries(v.models).flatMap(([file, hash]) => [el("dt", {}, file), el("dd", {}, hash)]));
  };

  if (takeEnded()) showError(box, { message: "Session ended, log in again." });

  login.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError(box, root);
    const btn = login.querySelector("button");
    btn.disabled = true;
    try {
      const { token } = await api("/login", { password: login.password.value });
      setSession(token);
      login.reset();
      const v = await checkServer();
      if (v) show(v);
    } catch (err) {
      if (err.status === 404) $(root, "#use-key").open = true;  // no password login on this server
      showError(box, err, root);
    } finally {
      btn.disabled = false;
    }
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError(box, root);
    setKey(form.key.value.trim());
    const v = await checkServer();
    if (v) {
      form.reset();
      show(v);
    } else {
      showError(box, { message: document.getElementById("status").dataset.state === "bad" && signedIn()
        ? "The server refused this key, or can't be reached. Check the key the server was started with (API_KEY or API_KEYS)."
        : "Can't reach the server." });
      logOut();
    }
  });

  logout.addEventListener("click", () => {
    logOut();
    facts.hidden = true;
    logout.hidden = true;
    clearError(box, root);
    checkServer();
  });

  const ok = (v) => (v ? show(v) : takeEnded() && showError(box, { message: "Session ended, log in again." }));
  if (signedIn()) checkServer().then(ok);
}

// ---------- Digits ----------

// brightness 0..1 per pixel of a canvas, for photoToPixels
function grayOf(ctx, w, h) {
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < gray.length; i++) gray[i] = (0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]) / 255;
  return gray;
}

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

  // no extra wait: strokes are already throttled below, and live() aborts an older request so answers
  // stay in order. A stroke that doesn't change the 8x8 image (most moves) sends nothing.
  let sent = "";
  const go = live(async (signal) => {
    const key = v.join(",");
    if (key === sent) return;
    sent = key;
    clearError(box);
    if (v.every((x) => x === 0)) return render(null);
    try { render(await api("/classify", { pixels: v }, { signal })); } catch (e) {
      if (e.name === "AbortError") throw e;
      sent = "";  // let the same image be tried again
      showError(box, e);
    }
  }, 0);

  // Draw on a 256 px canvas, not on the 8x8 grid: the training digits were written large, then cropped,
  // scaled to full height and centred before being counted down to 8x8. photoToPixels does the same here,
  // so a digit drawn small, off-centre or flat still reaches the model looking like training data.
  // Measured on the 360 unseen test digits drawn those ways: 31% right when counted straight to 8x8, 91% after.
  const canvas = $(root, "#draw");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const BRUSH = 18;  // px on the 256 canvas: about the stroke of a pen on a digit filling the box
  const blank = () => { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height); };
  blank();

  const fromCanvas = () => {
    try {
      v.splice(0, 64, ...photoToPixels(grayOf(ctx, canvas.width, canvas.height), canvas.width, canvas.height));
    } catch {
      v.fill(0);  // nothing drawn yet (or all erased)
    }
    draw();
    go();
  };
  // throttle, not debounce: while drawing, convert at most every 100 ms (a debounce restarted on every
  // move and only answered once the pen stopped). Lifting the pen converts at once.
  let lastConvert = 0, convertTimer = null;
  const convertSoon = () => {
    const wait = 100 - (performance.now() - lastConvert);
    if (wait <= 0) { lastConvert = performance.now(); fromCanvas(); }
    else convertTimer ??= setTimeout(() => { convertTimer = null; lastConvert = performance.now(); fromCanvas(); }, wait);
  };
  const convertNow = () => { clearTimeout(convertTimer); convertTimer = null; lastConvert = performance.now(); fromCanvas(); };

  let painting = false, prev = null;
  const point = (e) => {
    const b = canvas.getBoundingClientRect();
    return [((e.clientX - b.left) / b.width) * canvas.width, ((e.clientY - b.top) / b.height) * canvas.height];
  };
  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    painting = true;
    const erase = e.altKey || e.button === 2;
    ctx.strokeStyle = ctx.fillStyle = erase ? "#fff" : "#16243F";
    ctx.lineWidth = erase ? BRUSH * 2 : BRUSH;
    ctx.lineCap = ctx.lineJoin = "round";
    prev = point(e);
    ctx.beginPath();
    ctx.arc(prev[0], prev[1], ctx.lineWidth / 2, 0, 2 * Math.PI);
    ctx.fill();
    $(root, "#photo-note").textContent = "";
    convertSoon();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!painting) return;
    // every point the browser sampled since the last event, so a fast stroke stays smooth
    ctx.beginPath();
    ctx.moveTo(...prev);
    for (const ev of e.getCoalescedEvents?.() ?? [e]) ctx.lineTo(...(prev = point(ev)));
    ctx.stroke();
    convertSoon();
  });
  const stop = () => { if (painting) { painting = false; convertNow(); } };
  canvas.addEventListener("pointerup", stop);
  canvas.addEventListener("pointercancel", stop);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // the 8x8 grid is what the model gets; clicking or Space on a cell edits it directly (the keyboard way in)
  pad.addEventListener("click", (e) => {
    const i = cells.indexOf(e.target);
    if (i < 0) return;
    v[i] = v[i] > 0 ? 0 : 16;
    draw();
    go();
  });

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
    }
  });

  const note = $(root, "#photo-note");
  // a sample, a photo or Clear replaces the grid directly, so the canvas is wiped to match
  const load = (pixels, text) => { blank(); pixels.forEach((x, i) => (v[i] = x)); note.textContent = text; draw(); go(); };
  $(root, "#clear").addEventListener("click", () => load(new Array(64).fill(0), ""));
  $(root, "#sample").addEventListener("click", () => load(SAMPLE, ""));

  // photo: decode with createImageBitmap (a blob: image URL would break the CSP), shrink to 256 px on a
  // canvas over white (so transparent PNGs read as paper), grayscale, then photoToPixels does the rest
  $(root, "#photo").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    e.target.value = "";   // the same photo can be chosen again
    clearError(box);
    let bmp;
    try { bmp = await createImageBitmap(f); } catch {
      return showError(box, { message: `Can't read ${f.name} as an image. Use a JPG, PNG or WebP.` });
    }
    const scale = Math.min(1, 256 / Math.max(bmp.width, bmp.height));
    const w = Math.max(1, Math.round(bmp.width * scale)), h = Math.max(1, Math.round(bmp.height * scale));
    const pc = el("canvas", { width: w, height: h }).getContext("2d", { willReadFrequently: true });
    pc.fillStyle = "#fff";
    pc.fillRect(0, 0, w, h);
    pc.drawImage(bmp, 0, 0, w, h);
    bmp.close();
    try {
      load(photoToPixels(grayOf(pc, w, h), w, h), `Converted from ${f.name}. Check the pad looks like your digit; fix cells by hand if it doesn't.`);
    } catch (err) {
      showError(box, err);
    }
  });

  draw();
  render(null);

  wireBatch($(root, "#batch-digits"), {
    name: "digits_results.csv",
    parse: parseImages,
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
  fromLink(root, ["distance_km", "traffic", "hour"]);
  outputs(root, { distance_km: (x) => x.toFixed(1), traffic: (x) => `${x.toFixed(2)} ${x < 0.2 ? "(empty roads)" : x > 0.8 ? "(jammed)" : ""}`, hour: clock });

  let curve = null, curveFor = "", now = null;
  const drawChart = () => plot($(root, "#curve"), {
    line: curve ? HOURS.map((h, i) => [h, curve[i]]) : [],
    marker: now,
    x: [0, 24], y: [0, 120],  // fixed axis: a longer trip visibly lifts the curve
    xTicks: [0, 6, 12, 18, 24], xFmt: (h) => `${h}:00`, yFmt: (m) => `${m}`,
  });

  const go = live(async (signal) => {
    clearError(box, root);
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
      share("delivery", trip, `${trip.distance_km} km, traffic ${trip.traffic}, ${clock(trip.hour)}: ${single.minutes.toFixed(1)} min`);
    } catch (e) {
      if (e.name === "AbortError") throw e;
      showError(box, e, root);
    }
  });
  root.addEventListener("input", (e) => { if (e.target.type === "range") go(); });
  go();

  wireBatch($(root, "#batch-delivery"), {
    name: "delivery_results.csv",
    parse: parseTrips,
    run: async (deliveries) => {
      const { minutes } = await api("/delivery/batch", { deliveries });
      return {
        headers: ["distance_km", "traffic", "hour", "minutes"],
        rows: deliveries.map((d, i) => [d.distance_km, d.traffic, d.hour, minutes[i]]),
      };
    },
  });
}

// ---------- Delivery v2 ----------

const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

export function delivery_v2(root) {
  const box = root.querySelector(":scope > .error");
  const field = (n) => $(root, `[name="${n}"]`);
  const weight = field("weight_kg"), unknown = field("weight_unknown");
  const params = fromLink(root, ["distance_km", "zone", "hour", "weekday", "weight_kg", "weight_unknown", "payment"]);
  if (!params.has("weekday")) field("weekday").value = String((new Date().getDay() + 6) % 7);  // JS: 0 = Sunday; API: 0 = Monday
  outputs(root, { distance_km: (x) => x.toFixed(1), hour: clock, weight_kg: (x) => x.toFixed(1) });

  const read = () => ({
    distance_km: Number(field("distance_km").value),
    zone: field("zone").value,
    hour: Number(field("hour").value),
    weekday: Number(field("weekday").value),
    weight_kg: unknown.checked ? null : Number(weight.value),
    payment: $(root, 'input[name="payment"]:checked').value,
  });

  let curve = null, curveFor = "", now = null;
  const drawChart = () => plot($(root, "#curve"), {
    line: curve ? HOURS.map((h, i) => [h, curve[i]]) : [],
    marker: now,
    x: [0, 24], y: [0, 120],  // fixed axis, as on v1: a slower zone visibly lifts the curve
    xTicks: [0, 6, 12, 18, 24], xFmt: (h) => `${h}:00`, yFmt: (m) => `${m}`,
  });

  const go = live(async (signal) => {
    clearError(box, root);
    weight.disabled = unknown.checked;
    const order = read();
    try {
      const { hour, ...rest } = order;
      const key = JSON.stringify(rest);  // every field but hour: dragging the hour only moves the marker
      const [single, batch] = await Promise.all([
        api("/delivery/v2", order, { signal }),
        key === curveFor ? null : api("/delivery/v2/batch", { deliveries: HOURS.map((h) => ({ ...rest, hour: h })) }, { signal }),
      ]);
      if (batch) { curve = batch.minutes; curveFor = key; }
      now = [hour, single.minutes];
      $(root, "#minutes").textContent = single.minutes.toFixed(1);
      drawChart();
      // hashFor drops nulls, so an unknown weight travels as weight_unknown=1
      share("delivery_v2", { ...order, weight_unknown: order.weight_kg === null ? 1 : null },
        `${order.distance_km} km, ${order.zone.replace("_", " ")}, ${DAYS[order.weekday]} ${clock(hour)}, ` +
        `${order.weight_kg === null ? "weight not known" : `${order.weight_kg} kg`}, ${order.payment}: ${single.minutes.toFixed(1)} min`);
    } catch (e) {
      if (e.name === "AbortError") throw e;
      showError(box, e, root);
    }
  });
  // every control: sliders fire input, selects, radios and the checkbox fire change
  root.querySelector(".controls").addEventListener("input", go);
  root.querySelector(".controls").addEventListener("change", go);
  go();

  wireBatch($(root, "#batch-delivery_v2"), {
    name: "delivery_v2_results.csv",
    parse: parseOrders,
    run: async (deliveries) => {
      const { minutes } = await api("/delivery/v2/batch", { deliveries });
      return {
        headers: ["distance_km", "zone", "hour", "weekday", "weight_kg", "payment", "minutes"],
        rows: deliveries.map((d, i) => [d.distance_km, d.zone, d.hour, d.weekday, d.weight_kg ?? "", d.payment, minutes[i]]),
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
  const source = $(root, "#source");
  const PLACEHOLDER = area.placeholder;

  // Where the values come from. Typed or sample values live in the box and are parsed once per edit,
  // not on every slider move. A file or a big paste stays in memory and the box shows a summary,
  // because a textarea holding 1,000,000 numbers (about 20 MB) is slow to show and to edit.
  let typed = null;     // parsed box contents, null when the box changed since
  let held = null;      // {values, from} for a file or a big paste
  let file = null;      // the last file, re-read when the column changes

  const hold = (values, from) => {
    held = { values, from };
    area.value = "";
    area.placeholder = `${values.length.toLocaleString()} values from ${from}. Type here to use your own instead.`;
    source.textContent = `Using ${values.length.toLocaleString()} values from ${from}.`;
  };
  const release = () => {
    held = null;
    area.placeholder = PLACEHOLDER;
    source.textContent = "";
  };

  const go = live(async (signal) => {
    clearError(box, root);
    let values = held?.values;
    if (!values) {
      try { values = typed ??= parseValues(area.value); } catch (e) { return showError(box, e); }
    }
    if (values.length > MAX_VALUES) {
      return showError(box, { message: `The server takes up to 1,000,000 values; this series has ${values.length.toLocaleString()}. Use the most recent 1,000,000.` });
    }
    if (values.length < 3) {
      $(root, "#summary").textContent = "Paste at least 3 values, or make sample data.";
      $(root, "#chart").replaceChildren();
      $(root, "#table").replaceChildren();
      return;
    }
    // the window has to be smaller than the series: cap the slider to fit
    win.max = windowCap(values.length);
    if (Number(win.value) > Number(win.max)) win.value = win.max;
    sync();
    let r;
    try {
      r = await api("/anomaly", { values, window: Number(win.value), k: Number($(root, 'input[name="k"]').value) }, { signal });
    } catch (e) {
      if (e.name === "AbortError") throw e;
      return showError(box, e, root);
    }
    // at most 2,000 line points (min and max per bucket, so no spike is lost); flagged points are in values, so extent covers them
    const [lo, hi] = extent(values);
    const padY = (hi - lo) * 0.08 || 1;
    // ponytail: dots capped at 5,000 so a low k on a huge series doesn't make 1M SVG nodes; the table and count have them all
    const dots = r.anomalies.slice(0, 5000).map((a) => [a.index, a.value]);
    plot($(root, "#chart"), { line: decimate(values), quiet: true, dots, x: [0, values.length - 1], y: [lo - padY, hi + padY] });
    $(root, "#summary").textContent = r.count
      ? `${r.count.toLocaleString()} of ${values.length.toLocaleString()} points flagged. The first ${win.value} have no history and are never flagged.`
      : `No points flagged out of ${values.length.toLocaleString()}. Lower k to flag more.`;
    const t = $(root, "#table");
    t.replaceChildren();
    if (r.count) {
      t.append(el("h2", {}, "Flagged points"), table(["index", "value"], r.anomalies.map((a) => [a.index, a.value]), { limit: 200, bad: (_, i) => i === 1 }));
    }
  }, 250);

  root.addEventListener("input", (e) => {
    if (e.target === area) { typed = null; if (held) release(); file = null; }
    if (e.target.type === "range" || e.target === area) go();
  });

  // a paste over 200 KB (about 10,000 values) skips the box and goes to memory
  area.addEventListener("paste", (e) => {
    const text = e.clipboardData?.getData("text") ?? "";
    if (text.length < 200_000) return;
    e.preventDefault();
    try { hold(parseValues(text), "the pasted text"); } catch (err) { return showError(box, err); }
    typed = null;
    file = null;
    go();
  });

  const readFile = async () => {
    const col = Number($(root, "#column").value) || 1;
    let xs;
    try { xs = parseColumn(await file.text(), col); } catch (err) { return showError(box, err); }  // skips a header row and blank cells
    if (!xs.length) return showError(box, { message: `Column ${col} of ${file.name} has no numbers.` });
    hold(xs, `${file.name}, column ${col}`);
    go();
  };
  $(root, "#file").addEventListener("change", (e) => {
    if (!e.target.files[0]) return;
    file = e.target.files[0];
    e.target.value = "";   // the same file can be chosen again
    readFile();
  });
  $(root, "#column").addEventListener("change", () => file && readFile());

  const sample = () => { release(); file = null; typed = null; area.value = sampleSeries().join(", "); go(); };
  $(root, "#make").addEventListener("click", sample);
  sample();
}

// ---------- Glossary search ----------

// enough markdown for glossary entries: paragraphs, "- " lists, **bold**, `code`. Built as nodes, not HTML
function inline(text) {
  return inlineRuns(text).map(([kind, t]) => (kind === "text" ? t : el(kind, {}, t)));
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
      const body = { question: form.question.value, k: Number(form.k.value) };
      const { results } = await api("/search", body);
      share("search", body, `"${body.question}": ${results[0] ? `${results[0].term} (${results[0].score.toFixed(2)})` : "no match"}`);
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
  if (fromLink(root, ["question", "k"]).get("question")) form.requestSubmit();
}

// ---------- Recommendations ----------

export function recommend(root) {
  const form = $(root, "#rec-form");
  const box = $(root, ".error");
  let trail = [];
  let current = null;
  let shown = {};  // what the link carries: user ("new" for cold start), n, and the item when one is open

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
      share("recommend", { ...shown, item }, `Item ${item}: most alike item ${r.items[0]?.item ?? "none"}`);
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
      shown = { user: user ?? "new", n: body.n };
      share("recommend", current === null ? shown : { ...shown, item: current },
        `${r.cold_start ? "New user" : `User ${r.user}`}: top item ${r.items[0]?.item ?? "none"} (${r.items[0]?.score.toFixed(2) ?? "–"})`);
    } catch (e) {
      showError(box, e, root);
    }
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); picks(Number(form.user.value)); });
  $(root, "#new-user").addEventListener("click", () => picks(null));
  const link = fromLink(root, ["user", "n"]);
  // picks first, then the item: share() writes what's shown, so the link keeps both
  picks(link.get("user") === "new" ? null : Number(form.user.value))
    .then(() => link.has("item") && similar(Number(link.get("item")), true));
}

// ---------- Text generator ----------

export function generate(root) {
  const form = $(root, "#gen-form");
  const box = root.querySelector(":scope > .error");
  const again = $(root, "#again");
  const link = fromLink(root, ["prompt", "length", "temperature", "seed"]);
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
      share("generate", body, `Seed ${body.seed}, t ${body.temperature}: ${(r.prompt + r.text).slice(0, 60)}…`);
      $(root, "#out").replaceChildren(el("span", {}, r.prompt), el("span", { class: "new" }, r.text));
      $(root, "#seed-used").textContent = `Seed ${body.seed}. Put it in the seed box to get this text again later.`;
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
    run({ prompt: form.prompt.value, length: Number($(form, 'input[name="length"]').value), temperature: Number($(form, 'input[name="temperature"]').value), seed });
  });
  again.addEventListener("click", () => last && run(last));
  // a link carries the seed, so opening it writes the same text again
  if (link.has("seed")) form.requestSubmit();
}
