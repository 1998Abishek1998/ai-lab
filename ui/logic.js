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
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

// split glossary text into plain, **bold** and `code` runs; the page turns them into nodes
export function inlineRuns(text) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((part) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4 ? ["strong", part.slice(2, -2)]
      : part.startsWith("`") && part.endsWith("`") && part.length > 2 ? ["code", part.slice(1, -1)]
      : ["text", part]);
}
