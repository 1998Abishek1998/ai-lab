// Checks the UI's pure logic (ui/logic.js) and the CSP rule. No browser needed.
// Run: node tests/test_ui.mjs   (prints ok)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { hashFor, parseHash, remember, MIN_ON, photoToPixels, MAX_VALUES, parseCsv, decimate, extent, inlineRuns, num, parseColumn, parseImages, parseOrders, parseTrips, parseValues, ZONES, PAYMENTS, ticks, windowCap } from "../ui/logic.js";

const throws = (fn, part) => assert.throws(fn, (e) => e.message.includes(part), part);
const row = (x) => Array(64).fill(x).join(",");

// CSV: quoted fields, "" inside quotes, new lines inside quotes, CRLF, BOM, blank lines
assert.deepEqual(parseCsv('a,b\n1,2\n'), [["a", "b"], ["1", "2"]]);
assert.deepEqual(parseCsv('name,score\n"Smith, Jo",3\n"say ""hi""",4'), [["name", "score"], ["Smith, Jo", "3"], ['say "hi"', "4"]]);
assert.deepEqual(parseCsv('note,x\r\n"line one\nline two",5\r\n\r\n,6'), [["note", "x"], ["line one\nline two", "5"], ["", "6"]]);
assert.deepEqual(parseCsv('\uFEFFdistance_km,traffic'), [["distance_km", "traffic"]]);   // Excel's BOM is not part of the name
assert.deepEqual(parseCsv('" padded " , "x" ,y'), [[" padded ", "x", "y"]]);            // quoted spaces kept, outside ones dropped
assert.deepEqual(parseCsv('a\n\n  \nb'), [["a"], ["b"]]);
assert.deepEqual(parseCsv('a,"b"\n"",c'), [["a", "b"], ["", "c"]]);                      // "" alone is an empty cell
throws(() => parseCsv('a,"never closed\n1,2'), "closing quote is missing");

// text columns with commas no longer shift the numbers
assert.deepEqual(parseTrips('city,distance_km,traffic,hour\n"Kathmandu, Thamel",5,0,3'), [{ distance_km: 5, traffic: 0, hour: 3 }]);
assert.deepEqual(parseColumn('ts,"label, long",value\n1,"spike, big",180\n2,ok,100', 3), [180, 100]);

// a 1,000,000-row export: fast path, quick
const big = "value\n" + Array.from({ length: MAX_VALUES }, (_, i) => i % 100).join("\n");
let t0 = Date.now();
assert.equal(parseColumn(big, 1).length, MAX_VALUES);
assert.ok(Date.now() - t0 < 3000, `1M-row column took ${Date.now() - t0} ms`);
const bigQuoted = 'value\n' + Array.from({ length: 200_000 }, (_, i) => `"${i}"`).join("\n");
t0 = Date.now();
assert.equal(parseColumn(bigQuoted, 1).length, 200_000);
assert.ok(Date.now() - t0 < 3000, `200k quoted rows took ${Date.now() - t0} ms`);

// blanks are not zeros: Number("") is 0, num("") must not be
assert.ok(Number.isNaN(num("")) && Number.isNaN(num("  ")) && Number.isNaN(num(undefined)));
assert.equal(num(" 3.5 "), 3.5);

// digits batch: CSV, CSV with header, JSON object, JSON list
assert.equal(parseImages(`${row(0)}\n${row(16)}`).length, 2);
assert.equal(parseImages(`${Array.from({ length: 64 }, (_, i) => `p${i}`).join(",")}\n${row(1)}`).length, 1);  // header skipped
assert.deepEqual(parseImages(JSON.stringify({ images: [Array(64).fill(2)] })), [Array(64).fill(2)]);
assert.equal(parseImages(JSON.stringify([Array(64).fill(2)])).length, 1);
throws(() => parseImages(`${row(0)}\n${row(0).replace(/^0/, "")}`), "Image 2");  // blank cell in row 2: an error, not a 0
throws(() => parseImages(`${row(0).replace(/^0/, "")}\n${row(0)}`), "Image 1");  // blank in the first row: not taken for a header
throws(() => parseImages(row(17)), "0 to 16");
throws(() => parseImages(Array(63).fill(0).join(",")), "exactly 64");
throws(() => parseImages(`{"images": [`), "isn't valid JSON");
throws(() => parseImages(JSON.stringify({ images: [Array(64).fill(true)] })), "Image 1");  // true is not a number
throws(() => parseImages(Array(1001).fill(row(0)).join("\n")), "Up to 1,000");
throws(() => parseImages("  "), "No images");

// delivery batch: any column order, extra columns ignored, blanks refused
assert.deepEqual(parseTrips("hour,id,distance_km,traffic\n3,a,5,0\n17.5,b,10,1"),
  [{ distance_km: 5, traffic: 0, hour: 3 }, { distance_km: 10, traffic: 1, hour: 17.5 }]);
throws(() => parseTrips("distance_km,traffic,hour\n5,,3"), "Line 2: traffic is blank");
throws(() => parseTrips("distance_km,traffic\n5,0"), "must name the columns");
throws(() => parseTrips("distance_km,traffic,hour"), "No trips");
throws(() => parseTrips("distance_km,traffic,hour\n" + Array(1001).fill("5,0,3").join("\n")), "Up to 1,000");

// /delivery/v2 orders: any column order, extra columns ignored, blank weight is null, lists match the server
const H = "distance_km,zone,hour,weekday,weight_kg,payment\n";
assert.deepEqual(parseOrders("payment,id,weight_kg,weekday,hour,zone,distance_km\ncash,a,2,4,17.5,centre,5\ncard,b,,6,3,suburbs,12"), [
  { distance_km: 5, zone: "centre", hour: 17.5, weekday: 4, weight_kg: 2, payment: "cash" },
  { distance_km: 12, zone: "suburbs", hour: 3, weekday: 6, weight_kg: null, payment: "card" }]);
throws(() => parseOrders(H + "5,moon,17.5,4,2,cash"), "Line 2: zone 'moon' isn't one of centre, old_town");
throws(() => parseOrders(H + "5,centre,17.5,4,2,crypto"), "payment 'crypto'");
throws(() => parseOrders(H + "5,centre,17.5,7,2,cash"), "weekday '7'");
throws(() => parseOrders(H + "5,centre,17.5,2.5,2,cash"), "weekday '2.5'");
throws(() => parseOrders(H + "5,centre,17.5,,2,cash"), "weekday ''");
throws(() => parseOrders(H + "5,centre,,4,2,cash"), "hour is blank");
throws(() => parseOrders(H + "5,centre,17.5,4,heavy,cash"), "weight_kg is blank or not a number");
throws(() => parseOrders("distance_km,zone,hour\n5,centre,3"), "must name the columns");
throws(() => parseOrders(H), "No orders");
throws(() => parseOrders(H + Array(1001).fill("5,centre,3,0,2,card").join("\n")), "Up to 1,000");
const schema = readFileSync(new URL("../api/schemas/delivery_v2.py", import.meta.url), "utf8");
const literal = (name) => [...schema.match(new RegExp(`${name} = Literal\\[(.*)\\]`))[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
assert.deepEqual(ZONES, literal("Zone"));
assert.deepEqual(PAYMENTS, literal("Payment"));

// anomaly values and CSV columns
assert.deepEqual(parseValues("1, 2;3\n4  5"), [1, 2, 3, 4, 5]);
throws(() => parseValues("1, x, 3"), "Value 2");
assert.deepEqual(parseColumn("ts,latency\n1,10\n2,\n3,30", 2), [10, 30]);  // header and blank skipped, never 0
assert.deepEqual(parseColumn("5\n6", 0), [5, 6]);                         // column below 1 means the first

// window cap: always smaller than the number of values, at most 500, at least the slider's 2
assert.equal(windowCap(400), 399);
assert.equal(windowCap(10_000), 500);
assert.equal(windowCap(3), 2);

// decimate: short series whole; long ones keep every bucket's min and max, so a lone spike survives
assert.deepEqual(decimate([5, 6, 7]), [[0, 5], [1, 6], [2, 7]]);
const long = Array(1_000_000).fill(100);
long[123_457] = 900;   // between any two stride samples of step 500
long[777_777] = -50;
const pts = decimate(long);
assert.ok(pts.length <= 2000, "at most 2 points per bucket");
assert.ok(pts.some(([i, v]) => i === 123_457 && v === 900), "spike kept");
assert.ok(pts.some(([i, v]) => i === 777_777 && v === -50), "drop kept");
assert.ok(pts.every(([i], k) => k === 0 || i > pts[k - 1][0]), "points in index order");
assert.deepEqual(extent(long), [-50, 900]);   // no RangeError on 1M values, unlike Math.min(...xs)

// ticks: round steps inside the range
assert.deepEqual(ticks(0, 120, 4), [0, 50, 100]);
assert.deepEqual(ticks(0, 24, 6), [0, 5, 10, 15, 20]);
assert.deepEqual(ticks(-1.3, 1.3, 4), [-1, 0, 1]);          // raw step 0.65 rounds up to 1
assert.equal(ticks(1e20 - 1, 1e20 + 1, 4).length, 1);        // step below float precision: ends, no hang

// glossary markdown runs
assert.deepEqual(inlineRuns("**Vector**: a list, `[5, 2]`."), [["strong", "Vector"], ["text", ": a list, "], ["code", "[5, 2]"], ["text", "."]]);
assert.deepEqual(inlineRuns("a ** b"), [["text", "a ** b"]]);

// photo to 8x8: a "photo" of the sample 3 from theories/api.md comes back exactly
const SAMPLE = [0,0,7,15,13,1,0,0, 0,8,13,6,15,4,0,0, 0,2,1,13,13,0,0,0, 0,0,2,15,11,1,0,0, 0,0,0,1,12,12,1,0, 0,0,0,0,1,10,8,0, 0,0,8,4,5,14,9,0, 0,0,7,13,13,9,0,0];
function photoOf(pixels, { darkInk = true, scale = 5, W = 260, H = 240, ox = 50, oy = 40 } = {}) {
  const bits = new Uint8Array(1024);  // a 32x32 bitmap whose 4x4 block counts are the pixels
  pixels.forEach((v, b) => { for (let k = 0; k < v; k++) bits[((b >> 3) * 4 + (k >> 2)) * 32 + (b & 7) * 4 + (k & 3)] = 1; });
  let seed = 1;
  const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.1;
  const g = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const by = Math.floor((y - oy) / scale), bx = Math.floor((x - ox) / scale);
    const ink = Boolean(by >= 0 && by < 32 && bx >= 0 && bx < 32 && bits[by * 32 + bx]);
    g[y * W + x] = Math.min(1, Math.max(0, (ink === darkInk ? 0.1 : 0.85) + noise()));
  }
  return [g, W, H];
}
assert.deepEqual(photoToPixels(...photoOf(SAMPLE)), SAMPLE);                                    // dark ink on light paper
assert.deepEqual(photoToPixels(...photoOf(SAMPLE, { darkInk: false })), SAMPLE);                // chalk on a blackboard
assert.deepEqual(photoToPixels(...photoOf(SAMPLE, { scale: 7, W: 400, H: 300, ox: 13, oy: 61 })), SAMPLE);  // elsewhere, bigger
throws(() => photoToPixels(new Float32Array(100 * 100).fill(0.8), 100, 100), "No digit found");
// a thin pen line is thickened toward the training digits' ink (~310 of 1,024 cells), and stays centred
const thin = new Float32Array(200 * 200).fill(0.9);
for (let y = 30; y < 170; y++) thin[y * 200 + 99] = thin[y * 200 + 100] = 0.1;   // a 2 px "1"
const one = photoToPixels(thin, 200, 200);
assert.ok(one.reduce((a, b) => a + b) >= MIN_ON * 0.9, `thin stroke thickened: ${one.reduce((a, b) => a + b)} cells`);
assert.ok([0, 1, 6, 7].every((c) => one.filter((_, i) => (i & 7) === c).every((x) => x === 0)), "ink only in the middle columns");
assert.ok(photoToPixels(...photoOf(SAMPLE, { scale: 0.75, W: 40, H: 40, ox: 8, oy: 8 })).reduce((a, b) => a + b) > 100, "a tiny photo still works");

// the flat oval from the bug report (a 0 drawn in rows 1-4, full width, at the top: the model said 7 at 98%).
// After normalising it must fill the height, sit in the centre and be narrower than tall, like a training 0
const oval = [0,0,6,6,6,6,6,6, 0,6,16,16,16,16,16,16, 6,16,16,6,6,6,6,16, 6,16,6,6,6,6,16,16, 6,16,16,16,16,16,16,6, 0,6,6,6,6,6,6,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0];
const ovalPhoto = new Float32Array(256 * 256).fill(1);
for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) if (oval[(y >> 5) * 8 + (x >> 5)] === 16) ovalPhoto[y * 256 + x] = 0;
const fixed = photoToPixels(ovalPhoto, 256, 256);
const rowsInked = [0, 1, 2, 3, 4, 5, 6, 7].filter((r) => fixed.slice(r * 8, r * 8 + 8).some((x) => x > 4));
const colsInked = [0, 1, 2, 3, 4, 5, 6, 7].filter((c) => fixed.some((x, i) => (i & 7) === c && x > 4));
assert.deepEqual(rowsInked, [0, 1, 2, 3, 4, 5, 6, 7], "fills all 8 rows");
assert.ok(colsInked.length < 8, `narrower than tall, not edge to edge: columns ${colsInked}`);
assert.ok(Math.abs((colsInked[0] + colsInked.at(-1)) / 2 - 3.5) <= 0.5, "centred");
// a digit the same shape anywhere on the canvas, at any size, gives the same 8x8
const at = (ox, oy, scale) => { const g = new Float32Array(256 * 256).fill(1);
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) { const by = Math.floor((y - oy) / scale), bx = Math.floor((x - ox) / scale);
    if (by >= 0 && by < 32 && bx >= 0 && bx < 32 && SAMPLE[(by >> 2) * 8 + (bx >> 2)] >= 8) g[y * 256 + x] = 0; } return photoToPixels(g, 256, 256); };
assert.deepEqual(at(0, 0, 3), at(150, 120, 3), "position doesn't matter");
assert.ok(at(10, 10, 7).reduce((a, b, i) => a + Math.abs(b - at(160, 150, 3)[i]), 0) / 64 < 1.5, "size barely matters");

// shareable links: a "?", "&", "#" or "=" typed in a question survives the round trip, and the page name ignores the query
const q = "what is a? b & c #d =e ünï";
const link = hashFor("search", { question: q, k: 5, item: null });
assert.equal(link.split("?").length, 2, link);
assert.equal(parseHash(link).name, "search");
assert.equal(parseHash(link).params.get("question"), q);
assert.equal(parseHash(link).params.get("k"), "5");
assert.ok(!parseHash(link).params.has("item"));                                   // null left out
assert.equal(parseHash(hashFor("generate", { prompt: "The " })).params.get("prompt"), "The ");  // trailing space kept
assert.equal(parseHash("#/delivery").name, "delivery");
const v2 = parseHash(hashFor("delivery_v2", { distance_km: 5, zone: "old_town", weekday: 4, weight_kg: null, payment: "cash" }));
assert.equal(v2.name, "delivery_v2");
assert.deepEqual(Object.fromEntries(v2.params), { distance_km: "5", zone: "old_town", weekday: "4", payment: "cash" });  // unknown weight left out
assert.equal(parseHash("").name, "");

// saved history: newest first, a repeat moves up, at most cap per page, other pages untouched
const run = (name, hash) => ({ name, hash, summary: hash, at: 0 });
let runs = [];
for (let i = 0; i < 12; i++) runs = remember(runs, run("search", `#s${i}`));
runs = remember(runs, run("delivery", "#d"));
assert.equal(runs.filter((r) => r.name === "search").length, 10);
assert.equal(runs[1].hash, "#s11");
runs = remember(runs, run("search", "#s5"));
assert.deepEqual(runs.slice(0, 3).map((r) => r.hash), ["#s5", "#d", "#s11"]);
assert.equal(runs.filter((r) => r.hash === "#s5").length, 1);
runs = remember(runs, run("search", "#s99"));
assert.ok(runs.some((r) => r.hash === "#d"), "another page's runs don't count toward the cap");

// CSP (default-src 'self') blocks style="" attributes: none in the page, none built in JS
assert.ok(!/style="/.test(readFileSync("ui/index.html", "utf8")), "inline style attribute in index.html");
for (const f of ["ui/app.js", "ui/pages.js"]) {
  assert.ok(!/style: [`"']/.test(readFileSync(f, "utf8")), `style string in ${f}: pass an object, set through CSSOM`);
  assert.ok(!/innerHTML/.test(readFileSync(f, "utf8")), `innerHTML in ${f}: model output must go in as text`);
}

console.log("ok");
