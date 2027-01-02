// Pure logic, no DOM: parsing files and pasted values, chart ticks, the anomaly window cap.
// Kept apart so tests/test_ui.mjs can run it under node.

// A cell is a number only if it looks like one. Number("") and Number(" ") are 0, which would
// turn a blank cell into a real-looking 0, so blanks are NaN here.
export function num(cell) {
  const t = String(cell ?? "").trim();
  return t === "" ? NaN : Number(t);
}

// CSV as rows of string cells (RFC 4180): "quoted, fields", "" for a quote inside one, new lines inside
// quotes, CRLF or LF, a UTF-8 BOM (Excel adds one). Unquoted cells are trimmed; blank lines are skipped.
export function parseCsv(text) {
  text = text.replace(/^\uFEFF/, "");
  // fast path: no quotes anywhere, so a plain split is exact (a 1,000,000-row export takes this path)
  if (!text.includes('"')) {
    return text.split(/\r?\n|\r/).map((l) => l.trim()).filter(Boolean).map((l) => l.split(",").map((c) => c.trim()));
  }
  const rows = [];
  let row = [], cell = "", quoted = false, wasQuoted = false;
  const endCell = () => { row.push(wasQuoted ? cell : cell.trim()); cell = ""; wasQuoted = false; };
  const endRow = () => {
    endCell();
    if (row.length > 1 || row[0] !== "") rows.push(row);  // skip blank lines
    row = [];
  };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') { cell += '"'; i++; }   // "" is one quote
      else quoted = false;
    } else if (c === '"' && !wasQuoted && cell.trim() === "") {
      quoted = wasQuoted = true;
      cell = "";
    } else if (c === ",") {
      endCell();
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      endRow();
    } else if (!(wasQuoted && (c === " " || c === "\t"))) {
      cell += c;   // spaces after a closing quote are dropped
    }
  }
  if (quoted) throw new Error("The file ends inside a quoted field: a closing quote is missing.");
  endRow();
  return rows;
}

export const MAX_BATCH = 1000;        // same as api/core/config.py
export const MAX_VALUES = 1_000_000;  // /anomaly, same as api/core/config.py

// /classify/batch file: CSV of 64 numbers per row (a header row is skipped), or JSON {"images": [...]} or [[...]]
export function parseImages(text) {
  const t = text.trim();
  let images;
  if (t.startsWith("{") || t.startsWith("[")) {
    let j;
    try { j = JSON.parse(t); } catch { throw new Error("The file starts like JSON but isn't valid JSON."); }
    images = Array.isArray(j) ? j : j?.images;
  } else {
    const rows = parseCsv(t);
    // a header has no blank cells and some text; a data row with a blank is an error, not a header
    const header = rows[0]?.every((c) => c !== "") && rows[0].some((c) => !Number.isFinite(num(c)));
    images = rows.slice(header ? 1 : 0).map((r) => r.map(num));
  }
  if (!Array.isArray(images) || !images.length) throw new Error("No images found in the file.");
  if (images.length > MAX_BATCH) throw new Error(`The file has ${images.length.toLocaleString()} images. Up to 1,000 per run: split it.`);
  images.forEach((img, n) => {
    if (!Array.isArray(img) || img.length !== 64 || !img.every((x) => typeof x === "number" && x >= 0 && x <= 16)) {
      throw new Error(`Image ${n + 1} needs exactly 64 numbers from 0 to 16, with no blanks.`);
    }
  });
  return images;
}

// /delivery/batch file: CSV with a header naming distance_km, traffic, hour (any order, extra columns ignored)
export function parseTrips(text) {
  const [head, ...rows] = parseCsv(text);
  const names = ["distance_km", "traffic", "hour"];
  const cols = names.map((c) => head?.indexOf(c) ?? -1);
  if (cols.some((c) => c < 0)) throw new Error("The first row must name the columns: distance_km,traffic,hour.");
  if (!rows.length) throw new Error("No trips found under the header row.");
  if (rows.length > MAX_BATCH) throw new Error(`The file has ${rows.length.toLocaleString()} trips. Up to 1,000 per run: split it.`);
  return rows.map((r, n) => {
    const [distance_km, traffic, hour] = cols.map((c) => num(r[c]));
    const bad = names.find((_, i) => !Number.isFinite([distance_km, traffic, hour][i]));
    if (bad) throw new Error(`Line ${n + 2}: ${bad} is blank or not a number.`);
    return { distance_km, traffic, hour };
  });
}

// same lists as api/schemas/delivery_v2.py
export const ZONES = ["centre", "old_town", "harbour", "university", "suburbs", "airport", "unknown"];
export const PAYMENTS = ["card", "cash", "wallet"];

// /delivery/v2/batch file: CSV with a header naming distance_km,zone,hour,weekday,weight_kg,payment (any order,
// extra columns ignored). A blank weight_kg means not known (null). Ranges are left to the server's 422.
export function parseOrders(text) {
  const [head, ...rows] = parseCsv(text);
  const names = ["distance_km", "zone", "hour", "weekday", "weight_kg", "payment"];
  const cols = names.map((c) => head?.indexOf(c) ?? -1);
  if (cols.some((c) => c < 0)) throw new Error(`The first row must name the columns: ${names.join(",")}.`);
  if (!rows.length) throw new Error("No orders found under the header row.");
  if (rows.length > MAX_BATCH) throw new Error(`The file has ${rows.length.toLocaleString()} orders. Up to 1,000 per run: split it.`);
  return rows.map((r, n) => {
    const [distance_km, zone, hour, weekday, weight, payment] = cols.map((c) => r[c] ?? "");
    const fail = (msg) => { throw new Error(`Line ${n + 2}: ${msg}`); };
    const o = { distance_km: num(distance_km), zone, hour: num(hour), weekday: num(weekday),
                weight_kg: weight === "" ? null : num(weight), payment };
    for (const k of ["distance_km", "hour", "weight_kg"]) {
      if (o[k] !== null && !Number.isFinite(o[k])) fail(`${k} is blank or not a number.`);
    }
    if (!ZONES.includes(zone)) fail(`zone '${zone}' isn't one of ${ZONES.join(", ")}.`);
    if (!PAYMENTS.includes(payment)) fail(`payment '${payment}' isn't one of ${PAYMENTS.join(", ")}.`);
    if (!Number.isInteger(o.weekday) || o.weekday < 0 || o.weekday > 6) fail(`weekday '${weekday}' must be a whole number 0 (Monday) to 6 (Sunday).`);
    return o;
  });
}

// pasted anomaly values: commas, spaces, semicolons or new lines between them
export function parseValues(text) {
  const xs = text.split(/[\s,;]+/).filter(Boolean).map(num);
  const bad = xs.findIndex((x) => !Number.isFinite(x));
  if (bad >= 0) throw new Error(`Value ${bad + 1} isn't a number.`);
  return xs;
}

// one column of a CSV (1-based), for anomalies. Rows where it's blank or text (a header) are skipped
export function parseColumn(text, column) {
  const col = Math.max(1, Math.floor(column) || 1) - 1;
  return parseCsv(text).map((r) => num(r[col])).filter(Number.isFinite);
}

// the anomaly window must be smaller than the number of values (the server says so), and at most 500
export function windowCap(n) {
  return Math.max(2, Math.min(500, n - 1));
}

// Points for a line chart of a long series: the min and the max of each bucket, in index order,
// so a one-point spike survives (stride sampling would skip it). Short series come back whole.
export function decimate(values, buckets = 1000) {
  const n = values.length;
  if (n <= 2 * buckets) return values.map((v, i) => [i, v]);
  const out = [];
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor((b * n) / buckets), end = Math.floor(((b + 1) * n) / buckets);
    let lo = start, hi = start;
    for (let i = start + 1; i < end; i++) {
      if (values[i] < values[lo]) lo = i;
      if (values[i] > values[hi]) hi = i;
    }
    if (lo === hi) out.push([lo, values[lo]]);
    else for (const i of lo < hi ? [lo, hi] : [hi, lo]) out.push([i, values[i]]);
  }
  return out;
}

// min and max with a loop: Math.min(...xs) throws RangeError past ~100k arguments
export function extent(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}

// round tick values between lo and hi: steps of 1, 2 or 5 times a power of ten
export function ticks(lo, hi, count = 5) {
  const raw = (hi - lo) / count || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((x) => x >= raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) {
    out.push(+t.toFixed(10));
    if (t + step === t) break;  // step under float precision at t (e.g. values near 1e20): would loop forever
  }
  return out;
}

// split glossary text into plain, **bold** and `code` runs; the page turns them into nodes
export function inlineRuns(text) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((part) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4 ? ["strong", part.slice(2, -2)]
      : part.startsWith("`") && part.endsWith("`") && part.length > 2 ? ["code", part.slice(1, -1)]
      : ["text", part]);
}

// Photo to the 64 pixels /classify takes, the way the training scans were made (UCI optdigits):
// a 32x32 black-and-white bitmap, then the count of ink pixels in each 4x4 block, 0..16.
// gray: brightness per pixel, 0 = black .. 1 = white, row by row, w x h.
//   1. background = median of the border pixels; ink = distance from it (dark on light and light on dark both work)
//   2. ink pixel = more than half of the strongest ink
//   3. square crop around the ink, centred, like the centred training digits
//      (a drawing wider than 0.8 x its height is squeezed sideways first: training digits are tall)
//   4. 32x32: a cell is on when over half of the photo pixels it covers are ink
//   5. thin pen strokes vanish at 32x32, so thicken them, half a cell at a time, until MIN_ON cells are on
//   6. 8x8: on-cells per 4x4 block
// ponytail: one global background level; a shadow across the photo reads as ink. Adaptive (local) threshold if that bites
// calibration knob. sklearn's training digits have ~310 of 1,024 cells on, in every class. Measured on the
// 360 unseen test digits as blurred, rotated, noisy photos: 0 (never thicken) 92%, 250 92%, 300 94%;
// on 160 font digits 62%, 62%, 65%. Above 300 adds nothing. (Measured with the first model, before it was trained
// on varied copies; with the current one: photos 97%, fonts 85%.)
// 250, not 300: at 300 a real training-style digit (the sample 3 has 267 cells on) gets thickened and altered.
// A digit that already looks like the training data must come through unchanged; pen strokes still get thickened.
export const MIN_ON = 250;

// calibration knob. Training digits fill all 8 rows and 5-6 of 8 columns. Measured on the 360 unseen test
// digits drawn flat and wide: no squeeze 41%, 1.0 72%, 0.8 88%, 0.7 90% (but 0.7 costs centred digits a little).
// Photos unchanged at 92%; font digits 62% -> 66%.
// Not lower: 0.6 would make round and flat 0s read as 0 (they read as 3), but it also squeezes real digits
// (the sample 3 and the average training 0 are ~0.72-0.75 wide), and digits that already look right must not change.
export const MAX_ASPECT = 0.8;

export function photoToPixels(gray, w, h, minOn = MIN_ON, maxAspect = MAX_ASPECT) {
  const border = [];
  for (let x = 0; x < w; x++) border.push(gray[x], gray[(h - 1) * w + x]);
  for (let y = 1; y < h - 1; y++) border.push(gray[y * w], gray[y * w + w - 1]);
  border.sort((a, b) => a - b);
  const bg = border[border.length >> 1];

  let strongest = 0;
  for (let i = 0; i < w * h; i++) strongest = Math.max(strongest, Math.abs(gray[i] - bg));
  if (strongest < 0.15) throw new Error("No digit found: the photo is nearly one shade. Use dark ink on light paper, or the reverse.");
  let mask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) mask[i] = Math.abs(gray[i] - bg) > strongest / 2 ? 1 : 0;

  ({ mask, w, h } = squeezeWide(mask, w, h, maxAspect));
  let bits = toBits(mask, w, h);
  const step = Math.max(1, Math.round(bits.side / 64));  // half a 32x32 cell, in photo pixels
  for (let grown = 0; bits.on < minOn && grown < bits.side / 4; grown += step) {
    mask = dilate(mask, w, h, step);
    bits = toBits(mask, w, h);
  }

  const pixels = new Array(64).fill(0);
  for (let i = 0; i < 32 * 32; i++) pixels[((i >> 7) << 3) + ((i & 31) >> 2)] += bits.cells[i];
  return pixels;
}

// Training digits are taller than wide (about 5-6 of 8 columns, all 8 rows). A drawing wider than
// maxAspect x its height is squeezed sideways to that, so a flat oval reads like a written 0.
function squeezeWide(mask, w, h, maxAspect) {
  let top = h, bottom = -1, left = w, right = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!mask[y * w + x]) continue;
    if (y < top) top = y;
    if (y > bottom) bottom = y;
    if (x < left) left = x;
    if (x > right) right = x;
  }
  const bh = bottom - top + 1, bw = right - left + 1, nw = Math.round(bh * maxAspect);
  if (!(bw > nw)) return { mask, w, h };
  const out = new Uint8Array(nw * bh);
  for (let y = 0; y < bh; y++) for (let x = 0; x < nw; x++) {
    // a squeezed pixel is ink if any photo pixel it covers is: thin strokes must not vanish
    const xa = left + Math.floor((x * bw) / nw), xb = left + Math.floor(((x + 1) * bw) / nw);
    for (let k = xa; k < Math.max(xa + 1, xb); k++) if (mask[(top + y) * w + k]) { out[y * nw + x] = 1; break; }
  }
  return { mask: out, w: nw, h: bh };
}

// square crop around the mask's ink, resampled to 32x32 on/off cells
function toBits(mask, w, h) {
  let top = h, bottom = -1, left = w, right = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      if (y < top) top = y;
      if (y > bottom) bottom = y;
      if (x < left) left = x;
      if (x > right) right = x;
    }
  }
  const side = Math.max(bottom - top + 1, right - left + 1);
  const y0 = (top + bottom + 1) / 2 - side / 2, x0 = (left + right + 1) / 2 - side / 2;
  const cell = side / 32;
  const cells = new Uint8Array(32 * 32);
  let on = 0;
  for (let ty = 0; ty < 32; ty++) {
    for (let tx = 0; tx < 32; tx++) {
      // the photo pixels whose centres fall in this cell (at least one); outside the photo is background
      const ya = Math.ceil(y0 + ty * cell - 0.5), yb = Math.max(ya + 1, Math.ceil(y0 + (ty + 1) * cell - 0.5));
      const xa = Math.ceil(x0 + tx * cell - 0.5), xb = Math.max(xa + 1, Math.ceil(x0 + (tx + 1) * cell - 0.5));
      let count = 0;
      for (let y = ya; y < yb; y++) {
        if (y < 0 || y >= h) continue;
        for (let x = Math.max(0, xa); x < Math.min(w, xb); x++) count += mask[y * w + x];
      }
      if (count * 2 > (yb - ya) * (xb - xa)) { cells[ty * 32 + tx] = 1; on++; }
    }
  }
  return { cells, on, side };
}

// grow the ink by r pixels in every direction: a max filter across rows, then down columns
function dilate(mask, w, h, r) {
  const across = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) across[y * w + k] = 1;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!across[y * w + x]) continue;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) out[k * w + x] = 1;
    }
  }
  return out;
}

// shareable links: "#/search?question=...&k=5" <-> {name, params}. Values are URL-encoded, so a "?" or "&"
// typed in a question can't split the hash.
export function parseHash(hash) {
  const h = hash.replace(/^#\/?/, "");
  const i = h.indexOf("?");
  return i < 0 ? { name: h, params: new URLSearchParams() } : { name: h.slice(0, i), params: new URLSearchParams(h.slice(i + 1)) };
}

// saved history: newest first, a run already in the list moves to the top, at most `cap` per page
export function remember(list, entry, cap = 10) {
  let n = 0;
  return [entry, ...list.filter((e) => e.hash !== entry.hash)].filter((e) => e.name !== entry.name || ++n <= cap);
}

export const hashFor = (name, params) =>
  `#/${name}?${new URLSearchParams(Object.entries(params).filter(([, v]) => v != null))}`;
